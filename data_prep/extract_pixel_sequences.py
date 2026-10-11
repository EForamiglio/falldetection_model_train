"""Re-extrai as sequencias de keypoints em PIXELS, com continuidade de pessoa.

Por que isso e necessario
-------------------------
O pipeline original salvava apenas a pose ja normalizada (hip-centered, escala
ombro-quadril por frame), o que apaga a translacao do corpo. Sem os pixels nao
ha como calcular velocidade — ver pose_features.py.

Alem disso, o parsing original escolhia, A CADA FRAME INDEPENDENTEMENTE, a
pessoa com mais keypoints confiaveis. Em clipes com mais de uma pessoa detectada
(23% dos frames no MCFD chute01_cam1) a identidade trocava entre frames e o
centro do quadril teleportava. Isso era invisivel na pose normalizada (parecia
so uma mudanca de postura), mas corrompe qualquer medida de velocidade.

Este script corrige as duas coisas:
  1. salva (T, 17, 3) em pixels, com a confianca preservada
  2. mantem a mesma pessoa ao longo do clipe

Continuidade de pessoa
----------------------
* Se o JSON traz person_id (caso do cv25_instability, que ja passou por um
  tracker), seguimos o person_id presente no maior numero de frames.
* Caso contrario (cv25_mcfd), vizinho mais proximo: escolhemos, entre os
  candidatos do frame, aquele cujo centro do quadril esta mais perto do centro
  do frame anterior. O primeiro frame e escolhido por contagem de keypoints.

No deploy isso ja e resolvido pelo tracker BotSort do YOLO, entao nao ha
equivalente a espelhar no classifier.py.

Saida
-----
cv25_<dataset>/sequences_px/<clip_id>.npy  com shape (T, 17, 3) = x, y, conf.

A sequencia e TRIMADA (bordas invalidas removidas, igual ao pipeline original,
para manter o alinhamento com os rotulos ja existentes) mas NAO preenchida:
o preenchimento de buracos internos deve ser feito na hora de calcular a pose,
enquanto as features de movimento precisam saber onde estao os buracos reais
para nao inventar velocidade.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent

HIP_L, HIP_R = 11, 12
SHO_L, SHO_R = 5, 6
CONF_THRESHOLD = 0.15          # identico ao pipeline original

# Salto maximo aceito do centro do quadril entre frames CONSECUTIVOS do clipe
# (na taxa nativa), em comprimentos de tronco. Vizinho-mais-proximo sozinho nao
# basta: quando a pessoa certa nao e detectada num frame, ele aceita qualquer
# deteccao espuria, por mais distante que esteja. Acima deste limite preferimos
# marcar o frame como invalido a inventar um teleporte.
#
# Folga: uma queda a 25fps desloca ~0.17 comprimentos de tronco por frame; em
# clipes de 120fps, bem menos. 1.0 e varias vezes maior que qualquer movimento
# humano real e ainda assim corta os teleportes (que medem 5+).
#
# O limite e multiplicado pelo numero de frames desde a ultima observacao valida:
# durante uma lacuna de deteccao a pessoa continua andando, entao exigir o mesmo
# limite de um unico frame trava o rastreamento para sempre (a pessoa reaparece
# longe, e rejeitada, prev_hip nunca atualiza, e todo frame seguinte tambem e
# rejeitado). Medido: sem essa correcao o clipe chute01_cam3 caia de 46% para 2%
# de cobertura.
MAX_JUMP_PER_FRAME = 1.0

# Apos uma lacuna longa nao ha como manter identidade com confianca; recomecamos
# do zero, escolhendo por contagem de keypoints.
MAX_GAP_FRAMES = 30

DATASETS = {
    "mcfd": {
        "json_glob": "cv25_mcfd/pose_json/*.json",
        "out_dir": "cv25_mcfd/sequences_px",
        "use_person_id": False,
    },
    "instability": {
        "json_glob": "cv25_instability/pose_json/raw/YOLO/*.json",
        "out_dir": "cv25_instability/sequences_px",
        "use_person_id": True,
    },
}

# ── FallVision ────────────────────────────────────────────────────────────────
# Formato proprio: um .rar por categoria, contendo um CSV longo por clipe
# (Frame | Keypoint | X | Y | Confidence). Cada CSV ja e de uma unica pessoa,
# entao nao ha problema de continuidade — so precisamos dos pixels.
#
# CONF_THRESHOLD aqui e 0.3, nao 0.15: e o valor que o pipeline original usou
# para o FallVision (fallvision_integration.ipynb). Manter o mesmo limiar e o
# que garante que a pose derivada continue identica a ja existente.
FV_CONF_THRESHOLD = 0.3
FV_RAR_DIR = "cv25_fallvision/raw_rars"
FV_OUT_DIR = "cv25_fallvision/sequences_px"
UNRAR_TOOL = r"C:\Program Files\WinRAR\UnRAR.exe"

KP_NAME_TO_ID = {
    "Nose": 0, "Left Eye": 1, "Right Eye": 2, "Left Ear": 3, "Right Ear": 4,
    "Left Shoulder": 5, "Right Shoulder": 6, "Left Elbow": 7, "Right Elbow": 8,
    "Left Wrist": 9, "Right Wrist": 10, "Left Hip": 11, "Right Hip": 12,
    "Left Knee": 13, "Right Knee": 14, "Left Ankle": 15, "Right Ankle": 16,
}


def _hip_center(kp: np.ndarray) -> np.ndarray | None:
    """kp: (17, 3). Retorna centro do quadril ou None se algum quadril invalido."""
    if kp[HIP_L, 2] <= 0 or kp[HIP_R, 2] <= 0:
        return None
    return (kp[HIP_L, :2] + kp[HIP_R, :2]) * 0.5


def _torso_length(kp: np.ndarray) -> float | None:
    """Distancia ombro-quadril em pixels, ou None se indisponivel."""
    hip = _hip_center(kp)
    if hip is None or kp[SHO_L, 2] <= 0 or kp[SHO_R, 2] <= 0:
        return None
    sho = (kp[SHO_L, :2] + kp[SHO_R, :2]) * 0.5
    d = float(np.linalg.norm(sho - hip))
    return d if d > 1e-6 else None


def _person_to_array(kpts: list[dict]) -> np.ndarray:
    """Lista de keypoints do JSON -> (17, 3), zerando abaixo do limiar."""
    arr = np.zeros((17, 3), dtype=np.float32)
    for kp in kpts:
        arr[kp["joint_id"]] = [kp["x"], kp["y"], kp["conf"]]
    arr[arr[:, 2] < CONF_THRESHOLD] = 0.0
    return arr


def _n_confident(kpts: list[dict]) -> int:
    return sum(1 for k in kpts if k["conf"] >= CONF_THRESHOLD)


def _dominant_person_id(frames: dict) -> int | None:
    """person_id presente no maior numero de frames."""
    counts: dict[int, int] = {}
    for persons in frames.values():
        for p in persons:
            pid = p.get("person_id")
            if pid is not None:
                counts[pid] = counts.get(pid, 0) + 1
    return max(counts, key=counts.get) if counts else None


def parse_clip(json_path: Path, use_person_id: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Retorna ((T, 17, 3) em pixels com continuidade de pessoa, orig_valid, fps).

    orig_valid (T,) reproduz a regra de validade do parsing ORIGINAL (pessoa com
    mais keypoints confiaveis, sem continuidade). Ela e usada apenas para
    calcular as bordas do corte, garantindo que a sequencia resultante tenha
    exatamente o mesmo comprimento das labels ja gravadas. Sem isso, frames
    rejeitados pela continuidade nas pontas encurtariam a sequencia e
    desalinhariam os rotulos silenciosamente (media em 2 dos 192 clipes do MCFD).
    """
    with open(json_path) as f:
        data = json.load(f)

    n_frames = int(data["n_frames"])
    fps = float(data.get("fps", 25.0))
    frames = data["frames"]

    target_pid = _dominant_person_id(frames) if use_person_id else None

    out = np.zeros((n_frames, 17, 3), dtype=np.float32)
    orig_valid = np.zeros(n_frames, dtype=bool)
    prev_hip: np.ndarray | None = None
    prev_torso: float | None = None
    gap = 0            # frames desde a ultima observacao valida

    for t in range(n_frames):
        persons = frames.get(str(t), [])
        if not persons:
            gap += 1
            if gap > MAX_GAP_FRAMES:
                prev_hip, prev_torso = None, None   # perdeu a identidade
            continue

        # Regra do parsing original, so para as bordas do corte
        best_idx = int(np.argmax([_n_confident(p["keypoints"]) for p in persons]))
        orig_valid[t] = np.any(_person_to_array(persons[best_idx]["keypoints"]) != 0)

        chosen: np.ndarray | None = None

        if target_pid is not None:
            for p in persons:
                if p.get("person_id") == target_pid:
                    chosen = _person_to_array(p["keypoints"])
                    break

        if chosen is None:
            candidates = [_person_to_array(p["keypoints"]) for p in persons]
            if prev_hip is not None:
                # vizinho mais proximo do quadril anterior, com rejeicao de salto
                best, best_d = None, float("inf")
                for cand in candidates:
                    hip = _hip_center(cand)
                    if hip is None:
                        continue
                    d = float(np.linalg.norm(hip - prev_hip))
                    if d < best_d:
                        best_d, best = d, cand
                scale = prev_torso if prev_torso else None
                # A tolerancia cresce com a lacuna: a pessoa continuou se movendo
                # enquanto nao era detectada.
                budget = MAX_JUMP_PER_FRAME * max(1, gap + 1)
                if best is not None and scale and best_d / scale > budget:
                    # Nenhum candidato plausivel: frame fica invalido (zeros) em
                    # vez de registrar um teleporte.
                    best = None
                chosen = best
            elif candidates:
                # bootstrap: pessoa com mais keypoints confiaveis
                idx = int(np.argmax([_n_confident(p["keypoints"]) for p in persons]))
                chosen = candidates[idx]

        if chosen is None:
            gap += 1
            if gap > MAX_GAP_FRAMES:
                prev_hip, prev_torso = None, None   # perdeu a identidade
            continue

        gap = 0
        out[t] = chosen
        hip = _hip_center(chosen)
        if hip is not None:
            prev_hip = hip
            torso = _torso_length(chosen)
            if torso:
                prev_torso = torso

    return out, orig_valid, fps


def trim_invalid_edges(seq: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Remove bordas totalmente invalidas — igual ao pipeline original.

    Se `valid` for informado, ele define as bordas (ver docstring de parse_clip):
    o corte precisa seguir a regra do parsing ORIGINAL para que o comprimento
    resultante bata exatamente com o das labels ja gravadas.
    """
    if valid is None:
        valid = np.any(seq[:, :, 2] > 0, axis=1)
    if not valid.any():
        return seq[:0]
    first = int(np.argmax(valid))
    last = len(valid) - 1 - int(np.argmax(valid[::-1]))
    return seq[first: last + 1]


def run_dataset(name: str, limit: int | None = None) -> None:
    cfg = DATASETS[name]
    out_dir = BASE / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(BASE.glob(cfg["json_glob"]))
    if limit:
        paths = paths[:limit]
    if not paths:
        print(f"[{name}] nenhum JSON encontrado em {cfg['json_glob']}")
        return

    print(f"[{name}] {len(paths)} clipes  ->  {out_dir.relative_to(BASE)}")
    n_ok = n_empty = 0
    total_frames = 0

    for i, jp in enumerate(paths, 1):
        seq, orig_valid, _fps = parse_clip(jp, use_person_id=cfg["use_person_id"])
        seq = trim_invalid_edges(seq, orig_valid)
        if len(seq) == 0:
            n_empty += 1
            continue
        np.save(out_dir / f"{jp.stem}.npy", seq)
        n_ok += 1
        total_frames += len(seq)
        if i % 25 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)}  ({n_ok} salvos, {n_empty} vazios)")

    print(f"[{name}] concluido: {n_ok} sequencias, {total_frames:,} frames, "
          f"{n_empty} clipes sem deteccao")


def parse_fv_csv(fileobj) -> np.ndarray:
    """CSV longo do FallVision -> (T, 17, 3) em pixels.

    Vetorizado: o parser original percorria as linhas com iterrows, inviavel
    para os 5.097 clipes.
    """
    import pandas as pd

    df = pd.read_csv(fileobj)
    df["jid"] = df["Keypoint"].map(KP_NAME_TO_ID)
    df = df.dropna(subset=["jid"])
    if df.empty:
        return np.zeros((0, 17, 3), dtype=np.float32)

    frames = np.sort(df["Frame"].unique())
    row_of = {f: i for i, f in enumerate(frames)}

    out = np.zeros((len(frames), 17, 3), dtype=np.float32)
    rows = df["Frame"].map(row_of).to_numpy(dtype=int)
    cols = df["jid"].to_numpy(dtype=int)
    out[rows, cols] = df[["X", "Y", "Confidence"]].to_numpy(dtype=np.float32)

    out[out[:, :, 2] < FV_CONF_THRESHOLD] = 0.0
    return out


def run_fallvision(limit: int | None = None) -> None:
    import rarfile

    rarfile.UNRAR_TOOL = UNRAR_TOOL
    out_dir = BASE / FV_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rars = sorted((BASE / FV_RAR_DIR).glob("*/*.rar"))
    if not rars:
        print(f"[fallvision] nenhum .rar em {FV_RAR_DIR}")
        return

    print(f"[fallvision] {len(rars)} arquivos .rar  ->  {FV_OUT_DIR}")
    n_ok = n_short = 0
    total_frames = 0

    for rar_path in rars:
        rar_stem = rar_path.stem
        try:
            rf = rarfile.RarFile(str(rar_path))
        except Exception as exc:
            print(f"  ERRO ao abrir {rar_path.name}: {exc}")
            continue

        csv_names = sorted(n for n in rf.namelist() if n.endswith(".csv"))
        for csv_name in csv_names:
            clip_id = f"{rar_stem}__{Path(csv_name).stem}"
            dest = out_dir / f"{clip_id}.npy"
            if dest.exists():
                n_ok += 1
                continue
            try:
                with rf.open(csv_name) as fh:
                    seq = parse_fv_csv(fh)
            except Exception:
                continue
            if len(seq) < 20:          # MIN_FRAMES do pipeline original
                n_short += 1
                continue
            np.save(dest, seq)
            n_ok += 1
            total_frames += len(seq)

        rf.close()
        print(f"  {rar_path.name}: {len(csv_names)} clipes  (acumulado: {n_ok})")
        if limit and n_ok >= limit:
            break

    print(f"[fallvision] concluido: {n_ok} sequencias, {total_frames:,} frames novos, "
          f"{n_short} clipes curtos")


# ── NTU RGB+D ─────────────────────────────────────────────────────────────────
# Formato .skeleton nativo do Kinect: coordenadas 3D em METROS, nao pixels.
# Isso e compativel com o resto porque a velocidade e normalizada pelo
# comprimento do tronco — o resultado fica em "troncos por frame" nos dois casos.
# Em pixels o tronco encolhe com a distancia na mesma proporcao que o
# deslocamento aparente, entao a normalizacao cancela a perspectiva.
#
# Nao ha confianca por joint: validade e "joint nao-zero". Joints da face nao
# tem correspondente no NTU e ficam zerados (ja era assim no pipeline original).
NTU_RAW_DIR = "cv25_ntu/skeletons_raw"
NTU_OUT_DIR = "cv25_ntu/sequences_px"
NTU_META = "cv25_ntu/meta/seq_meta_ntu.csv"

NTU_TO_COCO = {
    0: 3, 5: 4, 6: 8, 7: 5, 8: 9, 9: 6, 10: 10,
    11: 12, 12: 16, 13: 13, 14: 17, 15: 14, 16: 18,
}


def parse_skeleton(path: Path) -> np.ndarray:
    """(T, 25, 3) com coords 3D do primeiro body. Copia do ntu_data_prep."""
    with open(path) as f:
        lines = f.read().split("\n")

    n_frames = int(lines[0].strip())
    out = np.zeros((n_frames, 25, 3), dtype=np.float32)

    li = 1
    for fr in range(n_frames):
        n_bodies = int(lines[li].strip())
        li += 1
        if n_bodies == 0:
            continue
        for b in range(n_bodies):
            li += 1
            n_joints = int(lines[li].strip())
            li += 1
            if b == 0:
                for j in range(n_joints):
                    parts = lines[li + j].split()
                    out[fr, j] = (float(parts[0]), float(parts[1]), float(parts[2]))
            li += n_joints
    return out


def run_ntu(limit: int | None = None) -> None:
    import pandas as pd

    meta_path = BASE / NTU_META
    if not meta_path.exists():
        print(f"[ntu] meta nao encontrado: {NTU_META}")
        return

    out_dir = BASE / NTU_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = BASE / NTU_RAW_DIR

    meta = pd.read_csv(meta_path)
    if limit:
        meta = meta.head(limit)
    print(f"[ntu] {len(meta)} clipes  ->  {NTU_OUT_DIR}")

    n_ok = n_missing = 0
    total_frames = 0
    for seq_id in meta["seq_id"]:
        src = raw_dir / f"{seq_id}.skeleton"
        if not src.exists():
            n_missing += 1
            continue
        ntu25 = parse_skeleton(src)

        coco = np.zeros((len(ntu25), 17, 3), dtype=np.float32)
        for c, n in NTU_TO_COCO.items():
            coco[:, c, :2] = ntu25[:, n, :2]
        coco[:, :, 1] *= -1                       # convencao de imagem (Y para baixo)
        # canal de "confianca": 1.0 onde o joint existe, 0 caso contrario
        coco[:, :, 2] = np.any(coco[:, :, :2] != 0, axis=-1).astype(np.float32)

        seq = trim_invalid_edges(coco)
        if len(seq) == 0:
            continue
        np.save(out_dir / f"{seq_id}.npy", seq)
        n_ok += 1
        total_frames += len(seq)

    print(f"[ntu] concluido: {n_ok} sequencias, {total_frames:,} frames, "
          f"{n_missing} .skeleton ausentes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",
                    choices=[*DATASETS, "fallvision", "ntu", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None,
                    help="processa so os N primeiros clipes (teste)")
    args = ap.parse_args()

    if args.dataset == "all":
        targets = [*DATASETS, "fallvision", "ntu"]
    else:
        targets = [args.dataset]

    for name in targets:
        if name == "fallvision":
            run_fallvision(args.limit)
        elif name == "ntu":
            run_ntu(args.limit)
        else:
            run_dataset(name, args.limit)


if __name__ == "__main__":
    main()
