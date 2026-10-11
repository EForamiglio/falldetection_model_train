"""Verifica que pose_features.normalize_pose reproduz EXATAMENTE os .npy ja
existentes, e mostra o que as novas features de movimento capturam.

Sem isso nao ha garantia de que os indices 0..33 mantiveram o significado
original — e se mudarem, toda a comparacao com o modelo baseline fica invalida.

Usa o MCFD porque seu pose_json (pixels brutos) esta disponivel e o parsing e
conhecido (mcfd_data_prep.ipynb).
"""

import json
from pathlib import Path

import numpy as np

from pose_features import (
    FEATURE_DIM,
    build_features,
    motion_features,
    normalize_pose,
    valid_from_zeros,
)

BASE = Path(__file__).resolve().parent.parent
JSON_DIR = BASE / "cv25_mcfd" / "pose_json"
SEQ_DIR = BASE / "cv25_mcfd" / "sequences"

CONF_THRESHOLD = 0.15    # identico a mcfd_data_prep.ipynb
WINDOW_SIZE = 20


def parse_json_clip(json_path: Path) -> np.ndarray:
    """Copia fiel de parse_json_clip do mcfd_data_prep.ipynb (sem o fps)."""
    with open(json_path) as f:
        data = json.load(f)
    n_frames = data["n_frames"]
    frames_dict = data["frames"]
    raw = np.zeros((n_frames, 17, 3), dtype=np.float32)
    for t in range(n_frames):
        persons = frames_dict.get(str(t), [])
        if not persons:
            continue
        best, best_count = None, -1
        for person in persons:
            kpts = person["keypoints"]
            count = sum(1 for k in kpts if k["conf"] >= CONF_THRESHOLD)
            if count > best_count:
                best_count, best = count, kpts
        if best is None:
            continue
        for kp in best:
            raw[t, kp["joint_id"]] = [kp["x"], kp["y"], kp["conf"]]
    raw[raw[:, :, 2] < CONF_THRESHOLD] = 0.0
    return raw[:, :, :2]


def trim_invalid_edges(seq: np.ndarray) -> np.ndarray:
    valid = np.any(seq != 0, axis=(1, 2))
    if not valid.any():
        return seq[:0]
    first = int(np.argmax(valid))
    last = len(valid) - 1 - int(np.argmax(valid[::-1]))
    return seq[first: last + 1]


def fill_invalid_inner(seq: np.ndarray) -> np.ndarray:
    out, last_valid = seq.copy(), None
    for t in range(len(out)):
        if np.any(out[t] != 0):
            last_valid = out[t].copy()
        elif last_valid is not None:
            out[t] = last_valid
    return out


def main() -> None:
    clips = sorted(JSON_DIR.glob("*.json"))[:5]
    print(f"Verificando {len(clips)} clipes do MCFD\n")
    print(f"{'clipe':<42} {'frames':>7} {'max |diff|':>12} {'resultado':>10}")
    print("-" * 76)

    all_ok = True
    pixel_seqs = []
    for jp in clips:
        stored_path = SEQ_DIR / f"{jp.stem}.npy"
        if not stored_path.exists():
            print(f"{jp.stem:<42} {'--':>7} {'sem .npy':>12} {'PULADO':>10}")
            continue

        px = fill_invalid_inner(trim_invalid_edges(parse_json_clip(jp)))
        mine = normalize_pose(px, valid_from_zeros(px))
        stored = np.load(stored_path).reshape(len(np.load(stored_path)), 34)

        n = min(len(mine), len(stored))
        diff = float(np.nanmax(np.abs(mine[:n] - stored[:n]))) if n else float("nan")
        ok = n > 0 and diff < 1e-5 and len(mine) == len(stored)
        all_ok &= ok
        print(f"{jp.stem:<42} {n:>7} {diff:>12.2e} {'OK' if ok else 'DIVERGE':>10}")
        pixel_seqs.append((jp.stem, px))

    print("-" * 76)
    print("Pose identica ao pipeline original." if all_ok
          else "ATENCAO: divergencia — os indices 0..33 NAO sao equivalentes.")

    if not pixel_seqs:
        return

    print("\n" + "=" * 76)
    print("O que as features de movimento capturam (janelas de 20 frames)")
    print("=" * 76)
    name, px = pixel_seqs[0]
    valid = valid_from_zeros(px)
    print(f"clipe: {name}   ({len(px)} frames)\n")
    print(f"{'janela':>8} {'|v_y| max':>11} {'|v_x| max':>11} {'|d_scale| max':>14}")
    for start in range(0, min(len(px) - WINDOW_SIZE, 120), 20):
        w_px = px[start:start + WINDOW_SIZE]
        w_valid = valid[start:start + WINDOW_SIZE]
        m = motion_features(w_px, w_valid)
        print(f"{start:>8} {np.abs(m[:, 1]).max():>11.3f} "
              f"{np.abs(m[:, 0]).max():>11.3f} {np.abs(m[:, 2]).max():>14.3f}")

    feats = build_features(px[:WINDOW_SIZE], valid[:WINDOW_SIZE])
    print(f"\nshape final por janela: {feats.shape}  (esperado (20, {FEATURE_DIM}))")
    print(f"pose  [0..33] varia entre {feats[:, :34].min():.2f} e {feats[:, :34].max():.2f}")
    print(f"movim [34..36] varia entre {feats[:, 34:].min():.3f} e {feats[:, 34:].max():.3f}")


if __name__ == "__main__":
    main()
