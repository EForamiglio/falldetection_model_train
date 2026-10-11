"""Treina as configuracoes da ablacao de tres pontos, sem tocar em
gru_2classes.ipynb nem no checkpoint atual.

    config 1  baseline ja existente (dados antigos, 34 features)
              -> nao e re-treinado aqui; os numeros vem do notebook:
                 test F1 macro = 0.8363 | held-out F1 = 0.7137 | FALL recall = 0.7759

    config 2  dados corrigidos, 34 features   (--features pose)
              isola o efeito das correcoes de dados

    config 3  dados corrigidos, 37 features   (--features all)
              isola o efeito das features de movimento

As correcoes de dados da config 2 estao descritas em data_prep/build_windows_v2.py:
regra de validade unificada com o deploy, sem preenchimento de buracos,
continuidade de pessoa no parsing e reamostragem por vizinho mais proximo.

Arquitetura e hiperparametros identicos ao gru_2classes.ipynb, exceto input_size,
que acompanha o numero de features. Isso mantem a ablacao limpa: entre config 2 e
3 muda apenas a informacao disponivel na entrada.

Uso:
    python train_ablation.py --features pose --seed 42
    python train_ablation.py --features all  --seed 42
    python train_ablation.py --features all  --seeds 42,43,44   # media +/- desvio
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parents[2]
WIN_DIR = BASE / "cv25_fallvision" / "windows"
OUT_DIR = Path(__file__).resolve().parent / "ablation"

# ── Hiperparametros identicos ao gru_2classes.ipynb ───────────────────────────
WINDOW_SIZE = 20
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.4
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 10
LR_PATIENCE = 5
LR_FACTOR = 0.5
GRAD_CLIP = 1.0
NUM_CLASSES = 2
CLS_NAMES = ["ADL", "FALL"]

BASELINE = {"test_f1": 0.8363, "heldout_f1": 0.7137, "heldout_fall_recall": 0.7759}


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


def load_split(name: str, n_features: int):
    data = np.load(WIN_DIR / f"windows_v2_{name}.npz", allow_pickle=True)
    X = data["X"].astype(np.float32)[:, :, :n_features]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = (data["y"].astype(np.int64) > 0).astype(np.int64)   # remap 3 -> 2 classes
    return X, y


def loader(X, y, shuffle: bool):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    preds, labels = [], []
    for xb, yb in dl:
        logits = model(xb.to(device))
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(yb.numpy())
    return np.array(labels), np.array(preds)


def train_once(n_features: int, seed: int, device) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, y_tr = load_split("train", n_features)
    X_va, y_va = load_split("val", n_features)
    X_te, y_te = load_split("test", n_features)

    dl_tr = loader(X_tr, y_tr, True)
    dl_va = loader(X_va, y_va, False)
    dl_te = loader(X_te, y_te, False)

    weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_tr)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(device))

    model = GRUFallDetector(n_features).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=LR_PATIENCE, factor=LR_FACTOR)

    best_f1, best_state, patience = 0.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

        yv, pv = evaluate(model, dl_va, device)
        va_f1 = f1_score(yv, pv, average="macro", zero_division=0)
        sched.step(va_f1)

        if va_f1 > best_f1:
            best_f1, patience = va_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                break

    model.load_state_dict(best_state)
    yt, pt = evaluate(model, dl_te, device)
    res = {
        "seed": seed,
        "epochs": epoch,
        "val_f1": float(best_f1),
        "test_f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
        "test_fall_recall": float(recall_score(yt, pt, pos_label=1, zero_division=0)),
        "_report": classification_report(yt, pt, target_names=CLS_NAMES,
                                          digits=4, zero_division=0),
        "_state": best_state,
    }

    inst = WIN_DIR / "windows_v2_instability.npz"
    if inst.exists():
        Xi, yi = load_split("instability", n_features)
        yh, ph = evaluate(model, loader(Xi, yi, False), device)
        res["heldout_f1"] = float(f1_score(yh, ph, average="macro", zero_division=0))
        res["heldout_fall_recall"] = float(recall_score(yh, ph, pos_label=1,
                                                        zero_division=0))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", choices=["pose", "all"], required=True,
                    help="pose = 34 (config 2) | all = 37 (config 3)")
    ap.add_argument("--seeds", default="42", help="lista separada por virgula")
    args = ap.parse_args()

    n_features = 34 if args.features == "pose" else 37
    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"config: {args.features} ({n_features} features)  device={device}  "
          f"seeds={seeds}\n")

    runs = []
    for seed in seeds:
        r = train_once(n_features, seed, device)
        runs.append(r)
        extra = ""
        if "heldout_f1" in r:
            extra = (f"  held-out F1={r['heldout_f1']:.4f}  "
                     f"recall={r['heldout_fall_recall']:.4f}")
        print(f"  seed {seed}: {r['epochs']} epocas  val F1={r['val_f1']:.4f}  "
              f"test F1={r['test_f1']:.4f}{extra}")

    best = max(runs, key=lambda r: r["val_f1"])
    torch.save(best["_state"], OUT_DIR / f"gru_2classes_{args.features}.pt")

    # Um checkpoint por seed: comparar configuracoes usando uma unica seed de
    # cada lado mistura o efeito real com ruido de inicializacao, que aqui chega
    # a +/-0.03 no held-out F1.
    for r in runs:
        torch.save(r["_state"],
                   OUT_DIR / f"gru_2classes_{args.features}_seed{r['seed']}.pt")

    print("\n" + "=" * 62)
    print(f"Test set — config {args.features} ({n_features} features), "
          f"melhor seed {best['seed']}")
    print("=" * 62)
    print(best["_report"])

    def agg(key: str) -> str:
        vals = [r[key] for r in runs if key in r]
        if not vals:
            return "--"
        return (f"{np.mean(vals):.4f}" if len(vals) == 1
                else f"{np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    print(f"{'metrica':<24} {'config ' + args.features:>18} {'baseline (config 1)':>20}")
    print("-" * 64)
    for key, label in [("test_f1", "test F1 macro"),
                       ("heldout_f1", "held-out F1 macro"),
                       ("heldout_fall_recall", "held-out FALL recall")]:
        print(f"{label:<24} {agg(key):>18} {BASELINE.get(key, float('nan')):>20.4f}")

    summary = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    (OUT_DIR / f"results_{args.features}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nResultados salvos em {OUT_DIR / f'results_{args.features}.json'}")


if __name__ == "__main__":
    main()
