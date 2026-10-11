"""Gera as janelas de treino v2, com 37 features (34 de pose + 3 de movimento).

Substitui gru_data_prep.ipynb SEM alterar nada dele: le as sequencias em pixels
produzidas por extract_pixel_sequences.py e grava windows_v2_*.npz ao lado dos
arquivos antigos.

O que muda em relacao ao pipeline original
------------------------------------------
1. FEATURES DE MOVIMENTO (34 -> 37). A normalizacao por frame apagava a
   translacao do corpo; ver pose_features.py. Como as 34 primeiras colunas
   continuam identicas, treinar com X[..., :34] reproduz a configuracao antiga
   sobre os dados corrigidos — e o que permite a ablacao de tres pontos.

2. REGRA DE VALIDADE UNIFICADA. Agora todo dataset exige os 4 joints do tronco,
   igual ao deploy (classifier.py). MCFD e NTU aceitavam frames com apenas um
   quadril, o que deslocava o centro do quadril para um ponto arbitrario.

3. SEM PREENCHIMENTO DE BURACOS. O MCFD copiava o ultimo frame valido para
   frente, fabricando frames perfeitamente estaticos (entre 35% e 69% do
   dataset). O deploy deixa frame invalido como zeros; passamos a fazer o mesmo.

4. CONTINUIDADE DE PESSOA no parsing (ver extract_pixel_sequences.py).

5. REAMOSTRAGEM POR VIZINHO MAIS PROXIMO em vez de interpolacao linear. Para
   coordenadas em pixels, interpolar entre um frame valido e um invalido (zeros)
   produziria posicoes inexistentes. Na pratica so afeta o cv25_instability
   (25fps -> 10fps, razao nao inteira); os demais tem razao inteira e a operacao
   e identica a decimacao original.

Augmentacao
-----------
* flip e jitter sao aplicados em PIXELS, antes de calcular as features, para que
  os canais de movimento saiam coerentes automaticamente (espelhar em pixels ja
  inverte o sinal de v_x; jitter em pixels ja propaga o ruido para a velocidade).
* synth_prefall e aplicado no espaco de features, como no original. Isso e
  valido tambem para os canais de movimento: a velocidade de uma combinacao
  linear e a mesma combinacao linear das velocidades.

ATENCAO — comportamento herdado: o flip original inverte o sinal de x mas NAO
troca os indices dos joints esquerdo/direito, entao o "ombro esquerdo" continua
no indice 5 mesmo aparecendo do lado direito do corpo. Isso e anatomicamente
inconsistente. Mantivemos igual ao original de proposito, para nao introduzir
mais uma variavel na ablacao — mas fica registrado como candidato a correcao.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pose_features import FEATURE_DIM, build_features, valid_from_conf

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "cv25_fallvision" / "windows"

# ── Parametros identicos ao gru_data_prep.ipynb ───────────────────────────────
WINDOW_SIZE = 20
WINDOW_STEP = 3
DEPLOY_FPS = 10.0
TRAIN_FRAC = 0.70
RANDOM_SEED = 42
BLEND_STARTS = [4, 6, 8, 10]
N_SYNTH_PAIRS = 600
JITTER_SIGMA = 0.05        # em unidades normalizadas (troncos)

SHO_L, SHO_R = 5, 6
HIP_L, HIP_R = 11, 12


# ── Metadados unificados ──────────────────────────────────────────────────────

def resolve(path: str) -> str:
    """Resolve caminhos gravados nos metas.

    Cada notebook gravou o caminho relativo ao diretorio de onde foi executado
    (uns com '../cv25_*', outros com 'cv25_*'). Normalizamos tudo contra a raiz
    do repositorio para nao depender do cwd.
    """
    p = Path(str(path))
    if p.is_absolute() and p.exists():
        return str(p)
    parts = [x for x in p.parts if x != ".."]
    candidate = BASE.joinpath(*parts)
    if candidate.exists():
        return str(candidate)
    return str(p)


def load_meta() -> pd.DataFrame:
    parts = []

    fv = pd.read_csv(BASE / "cv25_fallvision/meta/seq_meta_fv.csv")
    parts.append(pd.DataFrame({
        "clip_id": fv["clip_id"], "source": "fallvision", "is_fall": fv["is_fall"],
        "src_fps": 30.0, "lbl_path": [resolve(x) for x in fv["lbl_path"]], "group_id": fv["clip_id"],
        "px_path": [str(BASE / f"cv25_fallvision/sequences_px/{c}.npy") for c in fv["clip_id"]],
    }))

    ntu = pd.read_csv(BASE / "cv25_ntu/meta/seq_meta_ntu.csv")
    parts.append(pd.DataFrame({
        "clip_id": ntu["seq_id"], "source": "ntu", "is_fall": ntu["is_fall"],
        "src_fps": 30.0, "lbl_path": [resolve(x) for x in ntu["lbl_path"]], "group_id": ntu["seq_id"],
        "px_path": [str(BASE / f"cv25_ntu/sequences_px/{c}.npy") for c in ntu["seq_id"]],
    }))

    inst_dir = BASE / "cv25_instability/sequences"
    rows = []
    for npy in sorted(inst_dir.glob("*.npy")):
        if npy.stem.endswith("_labels"):
            continue
        lbl = npy.with_name(npy.stem + "_labels.npy")
        if not lbl.exists():
            continue
        rows.append({
            "clip_id": npy.stem, "source": "instability",
            "is_fall": npy.stem.split("_")[0] in ("pf", "fa"),
            "src_fps": 25.0, "lbl_path": str(lbl), "group_id": npy.stem,
            "px_path": str(BASE / f"cv25_instability/sequences_px/{npy.stem}.npy"),
        })
    parts.append(pd.DataFrame(rows))

    mcfd = pd.read_csv(BASE / "cv25_mcfd/meta/seq_meta_mcfd.csv")

    def _chute(cid: str) -> str:
        p = cid.split("__")
        return p[-2] if len(p) >= 2 else cid

    parts.append(pd.DataFrame({
        "clip_id": mcfd["seq_id"], "source": "mcfd", "is_fall": mcfd["is_fall"],
        "src_fps": mcfd["src_fps"], "lbl_path": [resolve(x) for x in mcfd["lbl_path"]],
        "group_id": mcfd["seq_id"].apply(_chute),
        "px_path": [str(BASE / f"cv25_mcfd/sequences_px/{c}.npy") for c in mcfd["seq_id"]],
    }))

    meta = pd.concat(parts, ignore_index=True)
    meta["is_fall"] = meta["is_fall"].astype(bool)
    return meta


# ── Reamostragem, augmentacao e janelas ───────────────────────────────────────

def resample_indices(n_src: int, src_fps: float) -> np.ndarray:
    """Indices para reamostrar de src_fps para DEPLOY_FPS (vizinho mais proximo)."""
    if abs(src_fps - DEPLOY_FPS) < 0.5 or n_src == 0:
        return np.arange(n_src)
    n_tgt = max(1, int(round(n_src * DEPLOY_FPS / src_fps)))
    return np.clip(np.round(np.linspace(0, n_src - 1, n_tgt)).astype(int), 0, n_src - 1)


def flip_pixels(px: np.ndarray) -> np.ndarray:
    """Espelho horizontal em pixels: x -> -x (ver nota no cabecalho)."""
    out = px.copy()
    out[:, :, 0] *= -1
    return out


def jitter_pixels(px: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ruido gaussiano em pixels, com sigma equivalente a JITTER_SIGMA troncos.

    O sigma original era definido em unidades normalizadas; convertemos usando o
    comprimento mediano do tronco do clipe para que o ruido tenha a mesma
    magnitude relativa de antes.
    """
    xy, conf = px[:, :, :2], px[:, :, 2]
    hip = (xy[:, HIP_L] + xy[:, HIP_R]) * 0.5
    sho = (xy[:, SHO_L] + xy[:, SHO_R]) * 0.5
    sh = np.linalg.norm(sho - hip, axis=-1)
    ok = ((conf[:, HIP_L] > 0) & (conf[:, HIP_R] > 0)
          & (conf[:, SHO_L] > 0) & (conf[:, SHO_R] > 0) & (sh > 1e-6))
    if not ok.any():
        return px
    sigma_px = JITTER_SIGMA * float(np.median(sh[ok]))

    out = px.copy()
    noise = rng.normal(0.0, sigma_px, xy.shape).astype(np.float32)
    out[:, :, :2] += noise * (conf > 0)[:, :, np.newaxis]
    return out


def windows_from_clip(px: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T,17,3) pixels + (T,) labels -> X (N,20,37), y (N,).

    As features sao calculadas POR JANELA — a escala de referencia da velocidade
    precisa usar o mesmo span do deploy (ver pose_features.py).
    """
    T = len(px)
    if T < WINDOW_SIZE:
        return (np.empty((0, WINDOW_SIZE, FEATURE_DIM), dtype=np.float32),
                np.empty((0,), dtype=np.int8))

    starts = range(0, T - WINDOW_SIZE + 1, WINDOW_STEP)
    xs, ys = [], []
    for s in starts:
        w = px[s: s + WINDOW_SIZE]
        xs.append(build_features(w[:, :, :2], valid_from_conf(w[:, :, 2])))
        ys.append(labels[s + WINDOW_SIZE - 1])
    return np.stack(xs), np.array(ys, dtype=np.int8)


def synth_prefall(adl_w: np.ndarray, fallen_w: np.ndarray, blend_start: int) -> np.ndarray:
    """Combinacao linear ADL -> FALLEN, identica ao original (agora em 37 dims)."""
    T = adl_w.shape[0]
    out = adl_w.copy()
    for t in range(blend_start, T):
        alpha = (t - blend_start) / (T - blend_start)
        out[t] = (1.0 - alpha) * adl_w[t] + alpha * fallen_w[t]
    return out


def process_split(clip_ids: set, meta: pd.DataFrame, augment: bool,
                  rng: np.random.Generator) -> tuple:
    X_list, y_list, cid_list, src_list = [], [], [], []
    sub = meta[meta["clip_id"].isin(clip_ids)]

    for _, row in sub.iterrows():
        px_path = Path(row["px_path"])
        if not px_path.exists():
            continue
        px = np.load(px_path)
        labels = np.load(row["lbl_path"])
        n = min(len(px), len(labels))
        px, labels = px[:n], labels[:n]

        idx = resample_indices(n, float(row["src_fps"]))
        px, labels = px[idx], labels[idx]

        def _add(p: np.ndarray) -> None:
            Xw, yw = windows_from_clip(p, labels)
            if len(Xw):
                X_list.append(Xw)
                y_list.append(yw)
                cid_list.extend([row["clip_id"]] * len(yw))
                src_list.extend([row["source"]] * len(yw))

        _add(px)
        if augment:
            _add(flip_pixels(px))
            if row["is_fall"]:
                _add(jitter_pixels(px, rng))

    if not X_list:
        empty = np.empty((0, WINDOW_SIZE, FEATURE_DIM), dtype=np.float32)
        return empty, np.empty((0,), np.int8), np.array([]), np.array([])

    X = np.concatenate(X_list)
    y = np.concatenate(y_list)
    cids = np.array(cid_list, dtype=object)
    srcs = np.array(src_list, dtype=object)

    if augment:
        adl_idx = np.where(y == 0)[0]
        fallen_idx = np.where(y == 2)[0]
        if len(adl_idx) and len(fallen_idx):
            ai = rng.choice(adl_idx, size=N_SYNTH_PAIRS, replace=True)
            fi = rng.choice(fallen_idx, size=N_SYNTH_PAIRS, replace=True)
            X_syn = [synth_prefall(X[a], X[f], bs)
                     for a, f in zip(ai, fi) for bs in BLEND_STARTS]
            n_syn = len(X_syn)
            X = np.concatenate([X, np.stack(X_syn)])
            y = np.concatenate([y, np.ones(n_syn, dtype=np.int8)])
            cids = np.concatenate([cids, np.full(n_syn, "synth_prefall", dtype=object)])
            srcs = np.concatenate([srcs, np.full(n_syn, "synth", dtype=object)])

    return X, y, cids, srcs


def make_splits(meta: pd.DataFrame) -> tuple[set, set, set]:
    """Split por group_id, por fonte, estratificado por is_fall (igual ao original)."""
    train, val, test = set(), set(), set()
    for source, grp in meta.groupby("source"):
        gdf = (grp.groupby("group_id")["is_fall"].any().reset_index()
               .rename(columns={"is_fall": "has_fall"}))
        if len(gdf) < 6:
            train.update(grp["clip_id"])
            continue
        g_tr, g_tmp = train_test_split(
            gdf, test_size=round(1 - TRAIN_FRAC, 2),
            stratify=gdf["has_fall"], random_state=RANDOM_SEED)
        g_va, g_te = train_test_split(
            g_tmp, test_size=0.50, stratify=g_tmp["has_fall"],
            random_state=RANDOM_SEED)
        for gids, dest in [(g_tr["group_id"], train), (g_va["group_id"], val),
                           (g_te["group_id"], test)]:
            dest.update(grp[grp["group_id"].isin(set(gids))]["clip_id"])
    return train, val, test


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    print(f"Clipes no meta: {len(meta)}")
    print(meta.groupby("source")["is_fall"].agg(["sum", "count"]).to_string())

    train_ids, val_ids, test_ids = make_splits(meta)
    assert not (train_ids & val_ids) and not (train_ids & test_ids) \
        and not (val_ids & test_ids), "Leakage entre splits!"
    print(f"\nSplit (clipes): train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")

    rng = np.random.default_rng(RANDOM_SEED)
    print("\nExtraindo janelas (flip + jitter + synth no treino)...")
    Xtr, ytr, ctr, str_ = process_split(train_ids, meta, True, rng)
    print(f"  train: {len(Xtr):,}")
    Xva, yva, cva, sva = process_split(val_ids, meta, False, rng)
    print(f"  val  : {len(Xva):,}")
    Xte, yte, cte, ste = process_split(test_ids, meta, False, rng)
    print(f"  test : {len(Xte):,}")

    counts = Counter(str_)
    real = {s: 1.0 / counts[s] for s in counts if s != "synth"}
    real["synth"] = float(np.mean(list(real.values()))) if real else 1.0
    sw = np.array([real[s] for s in str_], dtype=np.float32)

    print("\nJanelas de treino por fonte:")
    for s in sorted(counts):
        print(f"  {s:<14}: {counts[s]:>7,}  peso={real[s]:.2e}")

    print("\nDistribuicao de classes (3 rotulos internos):")
    for name, y in [("train", ytr), ("val", yva), ("test", yte)]:
        d = {c: int((y == c).sum()) for c in range(3)}
        tot = max(1, len(y))
        print(f"  {name:<6}: ADL={d[0]:,} ({100*d[0]/tot:.1f}%)  "
              f"PREFALL={d[1]:,} ({100*d[1]/tot:.1f}%)  "
              f"FALLEN={d[2]:,} ({100*d[2]/tot:.1f}%)")

    for name, X, y, c, s, extra in [
        ("train", Xtr, ytr, ctr, str_, {"source_weights": sw}),
        ("val", Xva, yva, cva, sva, {}),
        ("test", Xte, yte, cte, ste, {}),
    ]:
        path = OUT_DIR / f"windows_v2_{name}.npz"
        np.savez_compressed(path, X=X, y=y, clip_ids=c, sources=s, **extra)
        print(f"  {path.name}: {len(X):,} janelas  ({path.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
