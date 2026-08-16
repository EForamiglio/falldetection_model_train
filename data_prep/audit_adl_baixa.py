"""Auditoria: quanta janela de ADL "baixa e parada" (sentado/deitado/agachado
MANTIDO, nao em transicao) ja existe em windows_train.npz, por fonte.

Nao mexe em nenhum arquivo existente — so le windows_train.npz (gerado por
gru_data_prep.ipynb) e imprime um relatorio. Serve para decidir o Pacote A do
plano de melhoria: se a cobertura real ja for razoavel, o fix e so parar de
sub-representar essas janelas (ativar source_weights / reponderar); se for
proxima de zero, precisa de augmentacao sintetica (synth_adl_descida) ou
captura nova.

Metodologia (heuristica geometrica sobre os keypoints ja normalizados
hip-centered + escala ombro-quadril — nao ha rotulo de cenario nos datasets
publicos, entao isso e um proxy, nao ground truth):

- trunk_angle_deg: angulo do vetor ombro-central -> quadril-central em relacao
  a vertical. ~0 graus = tronco ereto (em pe/sentado ereto); perto de 90 graus
  = tronco horizontal (deitado).
- knee_flexion_deg: angulo no joelho entre quadril-joelho e tornozelo-joelho.
  ~180 graus = perna esticada (em pe/andando); bem menor = joelho dobrado
  (sentado/agachado).
- motion: deslocamento medio quadro-a-quadro de todos os joints validos ao
  longo da janela — proxy de "parado" vs. "em movimento/transicao".

Uma janela ADL e contada como "baixa-parada" se: tronco quase horizontal
(deitado) OU joelho bem flexionado (sentado/agachado) E baixo movimento
(nao e so alguem passando por uma flexao rapida durante a caminhada).
"""

from pathlib import Path

import numpy as np

WIN_PATH = Path(__file__).resolve().parent.parent / "cv25_fallvision" / "windows" / "windows_train.npz"

# Indices COCO-17 usados
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

TRUNK_HORIZONTAL_DEG = 55.0   # acima disso, tronco "deitado"
KNEE_FLEXED_DEG = 130.0       # abaixo disso, joelho "dobrado" (sentado/agachado)
MOTION_STATIC_THRESH = 0.05   # deslocamento medio por frame (unidades normalizadas)


def angle_from_vertical(vec: np.ndarray) -> np.ndarray:
    """vec: (..., 2) -> angulo em graus entre vec e o eixo vertical (0, -1)."""
    norm = np.linalg.norm(vec, axis=-1)
    norm = np.where(norm < 1e-6, 1.0, norm)
    cos_theta = np.clip(-vec[..., 1] / norm, -1.0, 1.0)   # y negativo = "para cima" em coords normalizadas
    return np.degrees(np.arccos(cos_theta))


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angulo em graus no vertice b, formado por a-b-c."""
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    denom = np.where((n1 * n2) < 1e-6, 1.0, n1 * n2)
    cos_theta = np.clip(np.sum(v1 * v2, axis=-1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def analyze_window(window_34: np.ndarray) -> dict | None:
    """window_34: (T, 34) ja normalizada. Retorna metricas do ultimo frame + movimento."""
    kp = window_34.reshape(-1, 17, 2)  # (T, 17, 2)
    last = kp[-1]

    sho_c = (last[L_SHOULDER] + last[R_SHOULDER]) / 2
    hip_c = (last[L_HIP] + last[R_HIP]) / 2
    if np.any(np.isnan(sho_c)) or np.any(np.isnan(hip_c)):
        return None
    trunk_vec = sho_c - hip_c
    trunk_angle = float(angle_from_vertical(trunk_vec[None, :])[0])

    knee_angles = []
    for hip_i, knee_i, ankle_i in [(L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)]:
        h, k, a = last[hip_i], last[knee_i], last[ankle_i]
        if np.any(np.isnan(h)) or np.any(np.isnan(k)) or np.any(np.isnan(a)):
            continue
        if np.all(k == 0) or np.all(a == 0):   # joint invalido (zerado na normalizacao)
            continue
        knee_angles.append(float(joint_angle(h[None], k[None], a[None])[0]))
    knee_flexion = min(knee_angles) if knee_angles else np.nan

    valid_frame = ~np.isnan(kp).any(axis=(1, 2)) & (np.abs(kp).sum(axis=(1, 2)) > 1e-6)
    diffs = np.diff(kp[valid_frame], axis=0)
    motion = float(np.nanmean(np.linalg.norm(diffs, axis=-1))) if diffs.shape[0] > 1 else np.nan

    return {"trunk_angle": trunk_angle, "knee_flexion": knee_flexion, "motion": motion}


def main() -> None:
    if not WIN_PATH.exists():
        raise SystemExit(f"Nao encontrado: {WIN_PATH} — rode gru_data_prep.ipynb antes.")

    data = np.load(WIN_PATH, allow_pickle=True)
    X, y, sources = data["X"], data["y"], data["sources"]

    adl_mask = y == 0
    print(f"Total janelas ADL no treino: {adl_mask.sum():,} de {len(y):,}\n")

    by_source: dict[str, dict[str, int]] = {}
    examples = {"deitado": [], "sentado_agachado": []}

    for i in np.where(adl_mask)[0]:
        src = str(sources[i])
        by_source.setdefault(src, {"total": 0, "deitado": 0, "sentado_agachado": 0, "sem_dado": 0})
        by_source[src]["total"] += 1

        m = analyze_window(X[i])
        if m is None:
            by_source[src]["sem_dado"] += 1
            continue

        is_static = (not np.isnan(m["motion"])) and m["motion"] < MOTION_STATIC_THRESH
        is_deitado = m["trunk_angle"] > TRUNK_HORIZONTAL_DEG
        is_sentado_agachado = (not np.isnan(m["knee_flexion"])) and m["knee_flexion"] < KNEE_FLEXED_DEG

        if is_deitado and is_static:
            by_source[src]["deitado"] += 1
            if len(examples["deitado"]) < 3:
                examples["deitado"].append((src, i, m))
        elif is_sentado_agachado and is_static:
            by_source[src]["sentado_agachado"] += 1
            if len(examples["sentado_agachado"]) < 3:
                examples["sentado_agachado"].append((src, i, m))

    header = f"{'fonte':<14} {'ADL total':>10} {'deitado':>10} {'sent/agach':>11} {'sem_dado':>9} {'baixa-parada %':>15}"
    print(header)
    print("-" * len(header))
    tot_adl = tot_low = 0
    for src, c in sorted(by_source.items()):
        low = c["deitado"] + c["sentado_agachado"]
        pct = 100 * low / c["total"] if c["total"] else 0.0
        tot_adl += c["total"]
        tot_low += low
        print(f"{src:<14} {c['total']:>10,} {c['deitado']:>10,} {c['sentado_agachado']:>11,} "
              f"{c['sem_dado']:>9,} {pct:>14.1f}%")
    print("-" * len(header))
    print(f"{'TOTAL':<14} {tot_adl:>10,} {'':<10} {'':<11} {'':<9} {100*tot_low/tot_adl:>14.1f}%")

    print("\nExemplos (fonte, idx, metricas):")
    for cat, exs in examples.items():
        print(f"  {cat}:")
        for src, i, m in exs:
            print(f"    {src} idx={i}  trunk={m['trunk_angle']:.1f} deg  "
                  f"knee={m['knee_flexion']:.1f} deg  motion={m['motion']:.3f}")


if __name__ == "__main__":
    main()
