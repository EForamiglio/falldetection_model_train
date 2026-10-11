"""Gera o held-out cv25_instability no formato v2 (37 features).

Equivalente ao evaluation/instability_held_out.ipynb, mas usando o pipeline
corrigido (pixels + continuidade de pessoa + regra de validade do deploy) e
acrescentando os canais de movimento. Nao altera o notebook nem o
windows_instability.npz antigo — grava windows_v2_instability.npz ao lado.

Os clipes do instability tem ~50 frames a 25fps, ou seja ~18 frames a 10fps.
Como isso e menor que WINDOW_SIZE=20, cada clipe e preenchido repetindo o ultimo
frame e produz exatamente UMA janela — foi por isso que o held-out original
resultou em 98 amostras para 98 clipes.

Os rotulos vem dos *_labels.npy ja existentes (pose-based labeling calculado
pelo notebook original), para nao reimplementar aquela heuristica.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from build_windows_v2 import (
    DEPLOY_FPS,
    WINDOW_SIZE,
    WINDOW_STEP,
    resample_indices,
)
from pose_features import FEATURE_DIM, build_features, valid_from_conf

BASE = Path(__file__).resolve().parent.parent
PX_DIR = BASE / "cv25_instability" / "sequences_px"
SEQ_DIR = BASE / "cv25_instability" / "sequences"
OUT_PATH = BASE / "cv25_fallvision" / "windows" / "windows_v2_instability.npz"

SRC_FPS = 25.0
FALL_PREFIXES = ("pf", "fa")


def pad_to_window(px: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repete o ultimo frame ate atingir WINDOW_SIZE (igual ao notebook original)."""
    if len(px) >= WINDOW_SIZE:
        return px, labels
    pad_n = WINDOW_SIZE - len(px)
    px = np.concatenate([px, np.repeat(px[-1:], pad_n, axis=0)])
    labels = np.concatenate([labels, np.full(pad_n, labels[-1], dtype=labels.dtype)])
    return px, labels


def main() -> None:
    X_list, y_list, cid_list = [], [], []
    n_skipped = 0

    for px_path in sorted(PX_DIR.glob("*.npy")):
        clip_id = px_path.stem
        lbl_path = SEQ_DIR / f"{clip_id}_labels.npy"
        if not lbl_path.exists():
            n_skipped += 1
            continue

        px = np.load(px_path)
        labels = np.load(lbl_path)
        n = min(len(px), len(labels))
        px, labels = px[:n], labels[:n]
        if n == 0:
            n_skipped += 1
            continue

        idx = resample_indices(n, SRC_FPS)
        px, labels = px[idx], labels[idx]
        px, labels = pad_to_window(px, labels)

        for s in range(0, len(px) - WINDOW_SIZE + 1, WINDOW_STEP):
            w = px[s: s + WINDOW_SIZE]
            X_list.append(build_features(w[:, :, :2], valid_from_conf(w[:, :, 2])))
            y_list.append(labels[s + WINDOW_SIZE - 1])
            cid_list.append(clip_id)

    if not X_list:
        print("Nenhuma janela gerada — verifique sequences_px do instability.")
        return

    X = np.stack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int8)
    cids = np.array(cid_list, dtype=object)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, X=X, y=y, clip_ids=cids)

    y2 = (y > 0).astype(int)
    print(f"X: {X.shape}  (esperado (N, {WINDOW_SIZE}, {FEATURE_DIM}))")
    print(f"clipes: {len(set(cids))}   janelas: {len(X)}   pulados: {n_skipped}")
    print(f"rotulos 3 classes: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"rotulos 2 classes: ADL={int((y2 == 0).sum())}  FALL={int((y2 == 1).sum())}")
    print(f"\n{OUT_PATH.name}: {OUT_PATH.stat().st_size / 1e3:.1f} KB")
    print(f"|v_y| medio  ADL={np.abs(X[y2 == 0][:, :, 35]).mean():.4f}  "
          f"FALL={np.abs(X[y2 == 1][:, :, 35]).mean():.4f}")


if __name__ == "__main__":
    main()
