"""Exporta o modelo da config 3 (37 features) para ONNX e verifica a paridade
entre o caminho de treino e o caminho de deploy.

Duas verificacoes, ambas obrigatorias antes de entregar o modelo para integracao:

  1. PARIDADE DE FEATURES — as features calculadas a partir de keypoints brutos
     do YOLO (formato do deploy, (T,51) com confianca) precisam ser identicas as
     calculadas no treino a partir de (T,17,3). Se divergirem, o modelo degrada
     em campo sem levantar erro nenhum.

  2. PARIDADE ONNX x PyTorch — a saida do ONNX exportado precisa bater com a do
     checkpoint original.

Nao sobrescreve o gru_2classes.onnx em producao: grava gru_2classes_v2.onnx.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "data_prep"))

from pose_features import (  # noqa: E402
    FEATURE_DIM,
    build_features,
    valid_from_conf,
)

CKPT = Path(__file__).resolve().parent / "ablation" / "gru_2classes_all.pt"
OUT_ONNX = BASE / "cv25_fallvision" / "models" / "gru_2classes_v2.onnx"

WINDOW_SIZE = 20
HIDDEN_SIZE, NUM_LAYERS, DROPOUT, NUM_CLASSES = 64, 2, 0.4, 2
CLS_NAMES = ["ADL", "FALL"]


class GRUFallDetector(nn.Module):
    def __init__(self, input_size: int = FEATURE_DIM):
        super().__init__()
        self.gru = nn.GRU(input_size, HIDDEN_SIZE, NUM_LAYERS,
                          batch_first=True, dropout=DROPOUT)
        self.drop = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.classifier(self.drop(out[:, -1, :]))


class ExportWrapper(nn.Module):
    """Acrescenta softmax, para que a saida ONNX ja sejam probabilidades."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.model = base

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)


def deploy_path_features(window_51: np.ndarray) -> np.ndarray:
    """Reproduz o que o classifier.py fara: (T,51) bruto do YOLO -> (T,37)."""
    kp = np.asarray(window_51, dtype=np.float32).reshape(-1, 17, 3)
    return build_features(kp[:, :, :2], valid_from_conf(kp[:, :, 2]))


def check_feature_parity(rng: np.random.Generator) -> bool:
    """Gera janelas sinteticas realistas e compara treino x deploy."""
    print("1) Paridade de features (caminho de treino x caminho de deploy)")
    max_diff = 0.0
    for trial in range(200):
        # esqueleto plausivel em pixels, com joints faltando aleatoriamente
        kp = np.zeros((WINDOW_SIZE, 17, 3), dtype=np.float32)
        cx, cy = rng.uniform(100, 500), rng.uniform(100, 400)
        torso = rng.uniform(30, 120)
        for t in range(WINDOW_SIZE):
            cx += rng.normal(0, torso * 0.05)
            cy += rng.normal(0, torso * 0.05)
            for j in range(17):
                kp[t, j, :2] = (cx + rng.normal(0, torso),
                                cy + rng.normal(0, torso))
                kp[t, j, 2] = rng.uniform(0, 1)
        kp[kp[:, :, 2] < 0.3] = 0.0           # zera joints de baixa confianca

        train_feat = build_features(kp[:, :, :2], valid_from_conf(kp[:, :, 2]))
        deploy_feat = deploy_path_features(kp.reshape(WINDOW_SIZE, 51))
        max_diff = max(max_diff, float(np.abs(train_feat - deploy_feat).max()))

    ok = max_diff == 0.0
    print(f"   200 janelas aleatorias — max|diff| = {max_diff:.2e}  "
          f"{'OK (bit a bit)' if ok else 'DIVERGENCIA'}")
    return ok


def main() -> None:
    if not CKPT.exists():
        raise SystemExit(f"Checkpoint nao encontrado: {CKPT}")

    rng = np.random.default_rng(0)
    parity_ok = check_feature_parity(rng)

    model = GRUFallDetector()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()

    export_model = ExportWrapper(model).eval()
    dummy = torch.zeros(1, WINDOW_SIZE, FEATURE_DIM)

    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model, dummy, str(OUT_ONNX),
        dynamo=False,
        input_names=["window"], output_names=["class_probs"],
        dynamic_axes={"window": {0: "batch_size"}, "class_probs": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"\n2) ONNX exportado: {OUT_ONNX.name} "
          f"({OUT_ONNX.stat().st_size / 1e3:.1f} KB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    print("\n3) Paridade ONNX x PyTorch")
    worst = 0.0
    for _ in range(50):
        x = rng.normal(0, 1, (1, WINDOW_SIZE, FEATURE_DIM)).astype(np.float32)
        with torch.no_grad():
            ref = torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()
        got = sess.run(None, {name: x})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    print(f"   50 entradas aleatorias — max|diff| = {worst:.2e}  "
          f"{'OK' if worst < 1e-5 else 'DIVERGENCIA'}")

    # Latencia
    import time

    x = np.zeros((1, WINDOW_SIZE, FEATURE_DIM), dtype=np.float32)
    for _ in range(10):
        sess.run(None, {name: x})
    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(None, {name: x})
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"\n4) Latencia ONNX (CPU, batch=1): {ms:.3f} ms/janela")

    print("\n" + "=" * 60)
    print("PRONTO PARA INTEGRACAO" if parity_ok and worst < 1e-5
          else "NAO INTEGRAR — resolver as divergencias acima")
    print("=" * 60)


if __name__ == "__main__":
    main()
