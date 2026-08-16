"""Testa a hipotese de que o modelo aprendeu "TRANSICAO de forma" como sinal de
queda, e nao "queda" propriamente dita.

Contexto: a normalizacao hip-centered apaga a translacao do corpo (o centro do
quadril e (0,0) em todo frame, e a escala ombro-quadril e travada em 1.0). Logo o
modelo nao pode ver o corpo descendo na cena. O unico proxy de "descida" que
sobrevive na entrada e a ROTACAO DO TRONCO: o vetor quadril->ombro saindo da
vertical em direcao a horizontal ao longo da janela.

Se a hipotese estiver certa:
  T1. No treino, janelas com grande rotacao do tronco para a horizontal devem ser
      esmagadoramente rotuladas FALL — e o modelo aprende "tronco girando = queda".
  T2. Em val/test, os falsos positivos de ADL devem se concentrar exatamente nas
      janelas com essa rotacao — mesmo sendo ADL (sentar/deitar/agachar tambem
      giram o tronco, so que mais devagar).

Se T2 falhar, a causa do falso alarme e outra (ex: ruido de keypoint, oclusao).

Nao altera nenhum artefato existente: apenas le windows_*.npz e o checkpoint.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent.parent
WIN_DIR = BASE / "cv25_fallvision" / "windows"
CKPT = BASE / "training" / "gru" / "gru_2classes_best.pt"

HIDDEN_SIZE, NUM_LAYERS, DROPOUT, INPUT_SIZE, NUM_CLASSES = 64, 2, 0.4, 34, 2
L_SHOULDER, R_SHOULDER = 5, 6

# Faixas de rotacao do tronco (graus, do inicio ao fim da janela).
# Positivo = tronco saindo da vertical para a horizontal ("descendo" em forma).
DELTA_BINS = [(-1e9, -15), (-15, -5), (-5, 5), (5, 15), (15, 30), (30, 60), (60, 1e9)]
BIN_NAMES = ["< -15 (subindo)", "-15 a -5", "-5 a 5 (estavel)", "5 a 15",
             "15 a 30", "30 a 60", "> 60 (deitando)"]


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


def trunk_angle_series(X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X_raw: (N, T, 34) normalizado (quadril na origem).

    Como o centro do quadril e (0,0), o vetor do tronco E o proprio centro dos
    ombros. Retorna (angulos (N,T) em graus, mascara de frames validos (N,T)).
    """
    kp = X_raw.reshape(X_raw.shape[0], X_raw.shape[1], 17, 2)
    sho_c = (kp[:, :, L_SHOULDER, :] + kp[:, :, R_SHOULDER, :]) / 2.0   # (N, T, 2)

    norm = np.linalg.norm(sho_c, axis=-1)                                # (N, T)
    valid = np.isfinite(norm) & (norm > 1e-3)
    safe_norm = np.where(valid, norm, 1.0)
    cos_theta = np.clip(-sho_c[..., 1] / safe_norm, -1.0, 1.0)
    angles = np.degrees(np.arccos(cos_theta))
    return np.where(valid, angles, np.nan), valid


def delta_trunk(X_raw: np.ndarray) -> np.ndarray:
    """Rotacao do tronco entre o primeiro e o ultimo frame valido da janela."""
    angles, valid = trunk_angle_series(X_raw)
    n = angles.shape[0]
    out = np.full(n, np.nan, dtype=np.float32)
    has_any = valid.any(axis=1)
    first_idx = valid.argmax(axis=1)
    last_idx = valid.shape[1] - 1 - valid[:, ::-1].argmax(axis=1)
    rows = np.arange(n)
    enough = has_any & (last_idx > first_idx)
    out[enough] = (angles[rows[enough], last_idx[enough]]
                   - angles[rows[enough], first_idx[enough]])
    return out


def bin_of(delta: float) -> int | None:
    if not np.isfinite(delta):
        return None
    for i, (lo, hi) in enumerate(DELTA_BINS):
        if lo <= delta < hi:
            return i
    return None


def load_split(name: str):
    data = np.load(WIN_DIR / f"windows_{name}.npz", allow_pickle=True)
    X_raw = data["X"].astype(np.float32)
    X = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    y = (data["y"].astype(np.int64) > 0).astype(np.int64)
    return X, y, X_raw


def t1_training_composition() -> None:
    print("=" * 78)
    print("T1 - No TREINO, quem ocupa as faixas de rotacao do tronco?")
    print("=" * 78)

    _, y, X_raw = load_split("train")
    deltas = delta_trunk(X_raw)

    n_adl = np.zeros(len(DELTA_BINS), dtype=int)
    n_fall = np.zeros(len(DELTA_BINS), dtype=int)
    for d, label in zip(deltas, y):
        b = bin_of(d)
        if b is None:
            continue
        (n_fall if label == 1 else n_adl)[b] += 1

    print(f"{'rotacao do tronco (graus)':<22} {'ADL':>9} {'FALL':>9} {'total':>9} {'% FALL':>9}")
    print("-" * 78)
    for i, name in enumerate(BIN_NAMES):
        tot = n_adl[i] + n_fall[i]
        pct = 100 * n_fall[i] / tot if tot else 0.0
        print(f"{name:<22} {n_adl[i]:>9,} {n_fall[i]:>9,} {tot:>9,} {pct:>8.1f}%")
    print("-" * 78)
    tot_all = n_adl.sum() + n_fall.sum()
    print(f"{'TOTAL':<22} {n_adl.sum():>9,} {n_fall.sum():>9,} {tot_all:>9,} "
          f"{100 * n_fall.sum() / tot_all:>8.1f}%")


def t2_error_concentration() -> None:
    print("\n" + "=" * 78)
    print("T2 - Os falsos positivos de ADL se concentram nas faixas de rotacao?")
    print("=" * 78)

    model = GRUFallDetector()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()

    for split in ["val", "test"]:
        X, y, X_raw = load_split(split)
        with torch.no_grad():
            preds = model(torch.from_numpy(X)).argmax(dim=1).numpy()
        deltas = delta_trunk(X_raw)

        n_tot = np.zeros(len(DELTA_BINS), dtype=int)
        n_fp = np.zeros(len(DELTA_BINS), dtype=int)
        for i in np.where(y == 0)[0]:
            b = bin_of(deltas[i])
            if b is None:
                continue
            n_tot[b] += 1
            if preds[i] == 1:
                n_fp[b] += 1

        print(f"\n[{split}]  janelas ADL avaliaveis: {n_tot.sum():,}")
        print(f"  {'rotacao do tronco (graus)':<22} {'ADL':>8} {'falsos+':>9} {'taxa FP':>10}")
        print("  " + "-" * 52)
        for i, name in enumerate(BIN_NAMES):
            rate = 100 * n_fp[i] / n_tot[i] if n_tot[i] else float("nan")
            rate_s = f"{rate:>9.1f}%" if n_tot[i] else f"{'--':>10}"
            print(f"  {name:<22} {n_tot[i]:>8,} {n_fp[i]:>9,} {rate_s}")

        stable = n_tot[2]
        stable_fp = n_fp[2]
        moving = n_tot.sum() - stable
        moving_fp = n_fp.sum() - stable_fp
        if stable and moving:
            r_stable = 100 * stable_fp / stable
            r_moving = 100 * moving_fp / moving
            print(f"\n  estavel (-5 a 5): {r_stable:.1f}% FP   |   "
                  f"com rotacao: {r_moving:.1f}% FP", end="")
            if r_stable > 0:
                print(f"   -> {r_moving / r_stable:.1f}x")
            else:
                print()


if __name__ == "__main__":
    t1_training_composition()
    t2_error_concentration()
