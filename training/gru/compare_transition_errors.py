"""Compara as configuracoes da ablacao no modo de falha que motivou o trabalho:
o falso positivo em ADL com rotacao de tronco.

Motivacao: test F1 e held-out F1 nao previram o comportamento de campo — o
baseline tinha held-out F1 = 0.71 e FALL recall = 0.78 e ainda assim produziu
76% de falso alarme em campo, concentrado em sentar/deitar/agachar. Logo, um
empate nessas metricas nao significa empate no que importa.

Este script mede diretamente a hipotese confirmada em
data_prep/test_transition_hypothesis.py: o modelo aprendeu "tronco girando =
queda". Se as features de movimento cumpriram seu papel, a taxa de falso
positivo em janelas ADL COM rotacao deve cair em relacao a config sem elas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parents[2]
WIN_DIR = BASE / "cv25_fallvision" / "windows"
CKPT_DIR = Path(__file__).resolve().parent / "ablation"

HIDDEN_SIZE, NUM_LAYERS, DROPOUT, NUM_CLASSES = 64, 2, 0.4, 2
SHO_L, SHO_R = 5, 6

DELTA_BINS = [(-1e9, -15), (-15, -5), (-5, 5), (5, 15), (15, 30), (30, 60), (60, 1e9)]
BIN_NAMES = ["< -15 (subindo)", "-15 a -5", "-5 a 5 (estavel)", "5 a 15",
             "15 a 30", "30 a 60", "> 60 (deitando)"]

CONFIGS = {"pose": 34, "all": 37}


class GRUFallDetector(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.gru = nn.GRU(input_size, HIDDEN_SIZE, NUM_LAYERS,
                          batch_first=True, dropout=DROPOUT)
        self.drop = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.classifier(self.drop(out[:, -1, :]))


def delta_trunk(X: np.ndarray) -> np.ndarray:
    """Rotacao do tronco (graus) entre o primeiro e o ultimo frame valido.

    Usa apenas as 34 colunas de pose, identicas nas duas configuracoes. Como o
    quadril esta na origem, o vetor do tronco e o proprio centro dos ombros.
    """
    kp = X[:, :, :34].reshape(X.shape[0], X.shape[1], 17, 2)
    sho = (kp[:, :, SHO_L, :] + kp[:, :, SHO_R, :]) / 2.0
    norm = np.linalg.norm(sho, axis=-1)
    valid = np.isfinite(norm) & (norm > 1e-3)
    safe = np.where(valid, norm, 1.0)
    ang = np.degrees(np.arccos(np.clip(-sho[..., 1] / safe, -1.0, 1.0)))
    ang = np.where(valid, ang, np.nan)

    n = ang.shape[0]
    out = np.full(n, np.nan, dtype=np.float32)
    first = valid.argmax(axis=1)
    last = valid.shape[1] - 1 - valid[:, ::-1].argmax(axis=1)
    rows = np.arange(n)
    ok = valid.any(axis=1) & (last > first)
    out[ok] = ang[rows[ok], last[ok]] - ang[rows[ok], first[ok]]
    return out


def bin_of(d: float) -> int | None:
    if not np.isfinite(d):
        return None
    for i, (lo, hi) in enumerate(DELTA_BINS):
        if lo <= d < hi:
            return i
    return None


def load_split(name: str):
    data = np.load(WIN_DIR / f"windows_v2_{name}.npz", allow_pickle=True)
    X = np.nan_to_num(data["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = (data["y"].astype(np.int64) > 0).astype(np.int64)
    return X, y


def predictions(cfg: str, seed: int, X: np.ndarray) -> np.ndarray:
    n_feat = CONFIGS[cfg]
    ckpt = CKPT_DIR / f"gru_2classes_{cfg}_seed{seed}.pt"
    model = GRUFallDetector(n_feat)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i:i + 512, :, :n_feat])
            preds.append(model(xb).argmax(1).numpy())
    return np.concatenate(preds)


def fp_rates_by_bin(preds: np.ndarray, adl: np.ndarray, bins: np.ndarray,
                    n_bins: int) -> np.ndarray:
    """Taxa de falso positivo (%) por faixa, para uma seed."""
    tot = np.zeros(n_bins)
    fp = np.zeros(n_bins)
    for i in adl:
        b = bins[i]
        if b < 0:
            continue
        tot[b] += 1
        if preds[i] == 1:
            fp[b] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, 100 * fp / tot, np.nan), tot


def main() -> None:
    seeds = sorted({int(p.stem.split("seed")[-1])
                    for p in CKPT_DIR.glob("gru_2classes_pose_seed*.pt")})
    if not seeds:
        print("Nenhum checkpoint por seed encontrado — rode train_ablation.py antes.")
        return
    print(f"Agregando sobre {len(seeds)} seeds: {seeds}")

    n_bins = len(DELTA_BINS)
    for split in ["val", "test"]:
        X, y = load_split(split)
        deltas = delta_trunk(X)
        bins = np.array([bin_of(d) if bin_of(d) is not None else -1 for d in deltas])
        adl = np.where(y == 0)[0]

        rates = {c: [] for c in CONFIGS}
        tot = None
        for c in CONFIGS:
            for s in seeds:
                r, tot = fp_rates_by_bin(predictions(c, s, X), adl, bins, n_bins)
                rates[c].append(r)

        m = {c: np.nanmean(np.stack(rates[c]), axis=0) for c in CONFIGS}
        sd = {c: np.nanstd(np.stack(rates[c]), axis=0) for c in CONFIGS}

        print(f"\n[{split}]  janelas ADL avaliaveis: {int(np.nansum(tot)):,}  "
              f"(media +/- desvio sobre {len(seeds)} seeds)")
        print(f"  {'rotacao do tronco':<22} {'ADL':>6} {'FP 34f':>14} {'FP 37f':>14} "
              f"{'delta':>9}")
        print("  " + "-" * 70)
        for i, name in enumerate(BIN_NAMES):
            if not tot[i]:
                continue
            d = m["all"][i] - m["pose"][i]
            # Diferenca so e informativa se maior que a dispersao entre seeds
            noise = np.hypot(sd["pose"][i], sd["all"][i])
            flag = "" if abs(d) > noise else "  (ruido)"
            print(f"  {name:<22} {int(tot[i]):>6,} "
                  f"{m['pose'][i]:>7.1f}+/-{sd['pose'][i]:<5.1f} "
                  f"{m['all'][i]:>7.1f}+/-{sd['all'][i]:<5.1f} "
                  f"{d:>+8.1f}pp{flag}")

        # Agregado estavel vs com rotacao
        print("  " + "-" * 70)
        stable_i = 2
        for c, label in [("pose", "34 features"), ("all", "37 features")]:
            est, mov = [], []
            for s in seeds:
                p = predictions(c, s, X)
                n_t = np.zeros(n_bins)
                n_f = np.zeros(n_bins)
                for i in adl:
                    b = bins[i]
                    if b < 0:
                        continue
                    n_t[b] += 1
                    if p[i] == 1:
                        n_f[b] += 1
                est.append(100 * n_f[stable_i] / n_t[stable_i])
                mov.append(100 * (n_f.sum() - n_f[stable_i]) /
                           (n_t.sum() - n_t[stable_i]))
            print(f"  {label:<22} estavel={np.mean(est):5.1f}+/-{np.std(est):<4.1f} "
                  f"com rotacao={np.mean(mov):5.1f}+/-{np.std(mov):<4.1f} "
                  f"({np.mean(mov)/np.mean(est):.1f}x)")


if __name__ == "__main__":
    main()
