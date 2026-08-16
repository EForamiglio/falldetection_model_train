"""Valida a heuristica geometrica de "baixa-parada" contra o ERRO REAL do modelo.

Duas perguntas que decidem se o Pacote A (reponderacao semantica) faz sentido:

  Q1. No treino, a regiao geometrica "baixa-parada" e realmente dominada por FALL?
      Se ADL e FALL tiverem volume parecido nessa regiao, o problema nao e
      desbalanceamento e reponderar nao vai ajudar.

  Q2. Os falsos positivos do modelo (ADL classificado como FALL) se concentram
      justamente nas janelas que a heuristica marca como "baixa-parada"?
      Se sim, a heuristica captura o modo de falha real — e passa a ser uma
      justificativa empirica, nao um limiar escolhido no olho.

Nao altera nenhum artefato existente: le windows_*.npz e o checkpoint
gru_2classes_best.pt em modo leitura.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_adl_baixa import (  # noqa: E402
    analyze_window,
    KNEE_FLEXED_DEG,
    MOTION_STATIC_THRESH,
    TRUNK_HORIZONTAL_DEG,
)

BASE = Path(__file__).resolve().parent.parent
WIN_DIR = BASE / "cv25_fallvision" / "windows"
CKPT = BASE / "training" / "gru" / "gru_2classes_best.pt"

HIDDEN_SIZE, NUM_LAYERS, DROPOUT, INPUT_SIZE, NUM_CLASSES = 64, 2, 0.4, 34, 2


class GRUFallDetector(nn.Module):
    """Mesma arquitetura de training/gru/gru_2classes.ipynb."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
                          batch_first=True, dropout=DROPOUT)
        self.drop = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.classifier(self.drop(out[:, -1, :]))


def is_low_static(metrics: dict | None) -> bool | None:
    """None = sem dado geometrico suficiente (nao conta em nenhum lado)."""
    if metrics is None:
        return None
    if np.isnan(metrics["motion"]):
        return None
    static = metrics["motion"] < MOTION_STATIC_THRESH
    deitado = metrics["trunk_angle"] > TRUNK_HORIZONTAL_DEG
    sentado = (not np.isnan(metrics["knee_flexion"])) and metrics["knee_flexion"] < KNEE_FLEXED_DEG
    return static and (deitado or sentado)


def load_split(name: str):
    data = np.load(WIN_DIR / f"windows_{name}.npz", allow_pickle=True)
    X = np.nan_to_num(data["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = (data["y"].astype(np.int64) > 0).astype(np.int64)   # remap 3->2 classes
    X_raw = data["X"].astype(np.float32)   # com NaN, para a heuristica geometrica
    return X, y, X_raw


def q1_train_composition() -> None:
    print("=" * 70)
    print("Q1 — Composicao da regiao geometrica 'baixa-parada' no TREINO")
    print("=" * 70)

    data = np.load(WIN_DIR / "windows_train.npz", allow_pickle=True)
    X_raw = data["X"].astype(np.float32)
    y2 = (data["y"].astype(np.int64) > 0).astype(np.int64)

    counts = {0: 0, 1: 0}       # baixa-parada por classe
    totals = {0: 0, 1: 0}       # total avaliavel por classe
    for i in range(len(y2)):
        flag = is_low_static(analyze_window(X_raw[i]))
        if flag is None:
            continue
        totals[y2[i]] += 1
        if flag:
            counts[y2[i]] += 1

    tot_low = counts[0] + counts[1]
    print(f"{'classe':<8} {'avaliaveis':>12} {'baixa-parada':>14} {'% da classe':>13} {'% da regiao':>13}")
    for cls, name in [(0, "ADL"), (1, "FALL")]:
        pct_cls = 100 * counts[cls] / totals[cls] if totals[cls] else 0
        pct_reg = 100 * counts[cls] / tot_low if tot_low else 0
        print(f"{name:<8} {totals[cls]:>12,} {counts[cls]:>14,} {pct_cls:>12.1f}% {pct_reg:>12.1f}%")
    print(f"\nTotal de janelas na regiao 'baixa-parada': {tot_low:,}")
    if tot_low:
        ratio = counts[1] / counts[0] if counts[0] else float("inf")
        print(f"Razao FALL:ADL dentro da regiao = {ratio:.2f} : 1")


def q2_error_concentration() -> None:
    print("\n" + "=" * 70)
    print("Q2 — Os falsos positivos se concentram na regiao 'baixa-parada'?")
    print("=" * 70)

    model = GRUFallDetector()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()

    for split in ["val", "test"]:
        X, y, X_raw = load_split(split)
        with torch.no_grad():
            preds = model(torch.from_numpy(X)).argmax(dim=1).numpy()

        adl_idx = np.where(y == 0)[0]
        fp_low = fp_not = ok_low = ok_not = 0
        for i in adl_idx:
            flag = is_low_static(analyze_window(X_raw[i]))
            if flag is None:
                continue
            if preds[i] == 1:                       # falso positivo
                fp_low += flag
                fp_not += not flag
            else:                                    # ADL classificado certo
                ok_low += flag
                ok_not += not flag

        n_low, n_not = fp_low + ok_low, fp_not + ok_not
        rate_low = 100 * fp_low / n_low if n_low else 0
        rate_not = 100 * fp_not / n_not if n_not else 0

        print(f"\n[{split}] janelas ADL avaliaveis: {n_low + n_not:,}")
        print(f"  {'grupo':<26} {'total':>8} {'falsos pos.':>12} {'taxa FP':>10}")
        print(f"  {'baixa-parada':<26} {n_low:>8,} {fp_low:>12,} {rate_low:>9.1f}%")
        print(f"  {'demais ADL':<26} {n_not:>8,} {fp_not:>12,} {rate_not:>9.1f}%")
        if rate_not > 0:
            print(f"  -> ADL baixa-parada erra {rate_low / rate_not:.1f}x mais que o restante")


if __name__ == "__main__":
    q1_train_composition()
    q2_error_concentration()
