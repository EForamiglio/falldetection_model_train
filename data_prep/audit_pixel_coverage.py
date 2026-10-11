"""Audita as sequencias em pixels recem-extraidas: cobertura real e qualidade do
sinal de velocidade, por dataset, na taxa de deploy (10fps).

Responde duas perguntas que decidem o desenho do treino:

  1. COBERTURA — que fracao dos frames tem os 4 joints do tronco realmente
     detectados? Essa e a fracao em que as features de movimento existem de
     fato. O que o pipeline original mostrava era maior porque o MCFD preenchia
     buracos copiando o ultimo frame valido (fabricando dado estatico) e porque
     MCFD/NTU aceitavam frames com apenas um quadril, contrariando a regra do
     deploy.

  2. VELOCIDADE — a distribuicao de |v_y| e fisicamente plausivel? Valores muito
     acima de ~0.5 troncos por frame indicam troca de identidade ou deteccao
     espuria, nao movimento humano.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DEPLOY_FPS = 10.0

SHO_L, SHO_R = 5, 6
HIP_L, HIP_R = 11, 12
VELOCITY_CLIP = 1.5

SOURCES = {
    "fallvision": {
        "px_dir": "cv25_fallvision/sequences_px",
        "meta": "cv25_fallvision/meta/seq_meta_fv.csv",
        "id_col": "clip_id",
        "src_fps": 30.0,
    },
    "mcfd": {
        "px_dir": "cv25_mcfd/sequences_px",
        "meta": "cv25_mcfd/meta/seq_meta_mcfd.csv",
        "id_col": "seq_id",
        "src_fps": None,          # vem do meta (coluna src_fps)
    },
    "ntu": {
        "px_dir": "cv25_ntu/sequences_px",
        "meta": "cv25_ntu/meta/seq_meta_ntu.csv",
        "id_col": "seq_id",
        "src_fps": 30.0,
    },
    "instability": {
        "px_dir": "cv25_instability/sequences_px",
        "meta": None,             # sem meta: usa todos os arquivos
        "id_col": None,
        "src_fps": 25.0,
    },
}


def analyze_clip(seq: np.ndarray, step: int) -> tuple[int, int, np.ndarray]:
    """Retorna (frames, frames_validos, |v_y| dos pares validos) a 10fps."""
    s = seq[::max(1, step)]
    if len(s) < 2:
        return len(s), 0, np.empty(0, dtype=np.float32)

    xy = s[:, :, :2]
    ok = s[:, :, 2] > 0
    hip = (xy[:, HIP_L] + xy[:, HIP_R]) * 0.5
    sho = (xy[:, SHO_L] + xy[:, SHO_R]) * 0.5
    sh = np.linalg.norm(sho - hip, axis=-1)

    valid = (ok[:, HIP_L] & ok[:, HIP_R] & ok[:, SHO_L] & ok[:, SHO_R]
             & (sh > 1e-6))
    if valid.sum() < 2:
        return len(s), int(valid.sum()), np.empty(0, dtype=np.float32)

    ref = float(np.median(sh[valid]))
    if ref < 1e-6:
        return len(s), int(valid.sum()), np.empty(0, dtype=np.float32)

    dv = np.abs(np.diff(hip[:, 1])) / ref
    pair = valid[1:] & valid[:-1]
    return len(s), int(valid.sum()), dv[pair].astype(np.float32)


def run_source(name: str) -> dict | None:
    cfg = SOURCES[name]
    px_dir = BASE / cfg["px_dir"]
    if not px_dir.exists():
        print(f"[{name}] {cfg['px_dir']} nao encontrado — pulando")
        return None

    fps_by_id: dict[str, float] = {}
    if cfg["meta"]:
        meta = pd.read_csv(BASE / cfg["meta"])
        ids = list(meta[cfg["id_col"]])
        if cfg["src_fps"] is None and "src_fps" in meta.columns:
            fps_by_id = dict(zip(meta[cfg["id_col"]], meta["src_fps"]))
    else:
        ids = [p.stem for p in sorted(px_dir.glob("*.npy"))]

    tot_frames = tot_valid = 0
    vels: list[np.ndarray] = []
    n_clips = 0

    for cid in ids:
        path = px_dir / f"{cid}.npy"
        if not path.exists():
            continue
        fps = fps_by_id.get(cid, cfg["src_fps"]) or 25.0
        step = int(round(float(fps) / DEPLOY_FPS))
        n, v, dv = analyze_clip(np.load(path), step)
        tot_frames += n
        tot_valid += v
        if len(dv):
            vels.append(dv)
        n_clips += 1

    if not vels:
        print(f"[{name}] sem pares de velocidade validos")
        return None

    v = np.concatenate(vels)
    return {
        "dataset": name,
        "clipes": n_clips,
        "frames_10fps": tot_frames,
        "cobertura": 100 * tot_valid / tot_frames if tot_frames else 0.0,
        "pares_v": len(v),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "pct_cortado": 100 * float((v > VELOCITY_CLIP).mean()),
    }


def main() -> None:
    rows = [r for r in (run_source(n) for n in SOURCES) if r]
    if not rows:
        return

    print(f"\n{'dataset':<13} {'clipes':>7} {'frames':>9} {'cobertura':>10} "
          f"{'pares v':>9} {'p50':>7} {'p90':>7} {'p99':>7} {'cortado':>8}")
    print("-" * 88)
    for r in rows:
        print(f"{r['dataset']:<13} {r['clipes']:>7,} {r['frames_10fps']:>9,} "
              f"{r['cobertura']:>9.1f}% {r['pares_v']:>9,} {r['p50']:>7.3f} "
              f"{r['p90']:>7.3f} {r['p99']:>7.3f} {r['pct_cortado']:>7.1f}%")

    tot_f = sum(r["frames_10fps"] for r in rows)
    tot_v = sum(r["pares_v"] for r in rows)
    print("-" * 88)
    print(f"{'TOTAL':<13} {sum(r['clipes'] for r in rows):>7,} {tot_f:>9,} "
          f"{'':>10} {tot_v:>9,}")
    print("\nCobertura = frames com os 4 joints do tronco realmente detectados "
          "(regra do deploy).")
    print(f"Cortado = pares de velocidade acima de {VELOCITY_CLIP} troncos/frame, "
          "limitados por pose_features.")


if __name__ == "__main__":
    main()
