# CLAUDE.md — Fall Detection Project

Arquivo de contexto para o Claude Code. Leia este arquivo antes de qualquer tarefa neste repositório.

---

## Objetivo do Projeto

Sistema de **detecção dinâmica de quedas** usando visão computacional e machine learning:

| Label | Código | Descrição |
|---|---|---|
| `ADL` | 0 | Atividade de vida diária (normal) |
| `FALL` | 1 | Queda (PREFALL + FALLEN unificados — modelo 2 classes) |

> O pipeline de dados interno ainda usa 3 classes (ADL/PREFALL/FALLEN). O remap para 2 classes acontece em `training/gru/gru_2classes.ipynb` na função `load_split()`.

**Target de deploy:** Raspberry Pi 5, inferência em tempo real via câmera.

---

## Estrutura de Diretórios

```
modelos/
├── CLAUDE.md                            ← este arquivo
│
├── data_prep/                           ← preparação e tratamento de dados
│   ├── fallvision_integration.ipynb     (integração dataset FallVision)
│   ├── ntu_data_prep.ipynb              (preparação dataset NTU RGB+D)
│   ├── mcfd_data_prep.ipynb             (preparação dataset MCFD)
│   ├── pose_based_labeling.ipynb        (re-labelagem pose-based para FallVision)
│   ├── gru_data_prep.ipynb              (sliding window → windows_*.npz para GRU)
│   ├── preprocessing_yolo_pose.ipynb    (Kaggle: YOLO pose inference, paths absolutos)
│   └── iam_processing.ipynb             (Kaggle: processamento IAM dataset)
│
├── training/                            ← treinamento por modelo
│   ├── gru/
│   │   ├── gru_3classes.ipynb           (baseline preservado — ADL/PREFALL/FALLEN)
│   │   └── gru_2classes.ipynb           (ATIVO — ADL vs FALL, checkpoint)
│   ├── xgboost/
│   │   ├── xgboost_dynamic.ipynb        (XGBoost 3 classes, UR Fall + Le2i)
│   │   └── xgboost_ntu.ipynb            (XGBoost 3 classes, NTU RGB+D)
│   └── svm_mpl/
│       └── svm_mpl.ipynb                (Kaggle: SVM + MLP baseline, paths absolutos)
│
├── evaluation/
│   └── instability_held_out.ipynb       (held-out: cv25_instability)
│
├── cv25_fallvision/                     (dados processados FallVision)
├── cv25_instability/                    (dados processados UR Fall + Le2i)
├── cv25_mcfd/                           (dados processados MCFD)
├── cv25_ntu/                            (dados processados NTU RGB+D)
└── rawData/                             (dados brutos)
```

### Regra de paths relativos

| Localização do notebook | Prefixo para `cv25_*` |
|---|---|
| `data_prep/` | `../cv25_*/` |
| `training/gru/`, `training/xgboost/`, `evaluation/` | `../../cv25_*/` |
| `training/svm_mpl/`, `data_prep/preprocessing_*`, `data_prep/iam_*` | paths absolutos Kaggle |

---

## Modelo Ativo: GRU 2 Classes (`training/gru/gru_2classes.ipynb`)

### Arquitetura

```
windows_*.npz  (N, 20, 34)
      │
      ▼
 load_split()  →  y = (y > 0).astype(int64)   # remap 3→2 classes
      │
      ▼
 GRUFallModel
   input_size = 34   (17 joints × 2 coords)
   hidden_size = 64
   num_layers = 2
   dropout = 0.4
   num_classes = 2
      │
      ▼
 CrossEntropyLoss(weight=class_weights)
 Adam(lr=1e-3, weight_decay=1e-4)
      │
      ▼
 gru_2classes.onnx  →  cv25_fallvision/models/
```

### Parâmetros-Chave (gru_2classes.ipynb)

```python
WINDOW_SIZE  = 20      # 2s @ 10fps
INPUT_SIZE   = 34      # 17 joints × 2 coords
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.4     # era 0.3
BATCH_SIZE   = 256     # era 64
LEARNING_RATE = 1e-3
weight_decay  = 1e-4   # regularização L2
NUM_CLASSES  = 2
CLS_NAMES    = ["ADL", "FALL"]
```

### Critérios de Sucesso (Checkpoint)

| Métrica | Mínimo | Alvo |
|---|---|---|
| Val F1 macro | ≥ 0.70 | ≥ 0.75 |
| Held-out FALL recall | > 0.50 | > 0.60 |
| Held-out ADL F1 | > 0.80 | > 0.85 |

**Baseline (gru_3classes, 3 classes):** val F1 = 0.6037, held-out F1 = 0.4404

---

## Pipeline de Dados (GRU)

```
FallVision + NTU + instability + MCFD
              │
              ▼
    data_prep/gru_data_prep.ipynb
    → cv25_fallvision/windows/windows_train/val/test.npz
      shape: (N, 20, 34), 58.925 janelas de treino
      classes: ADL 47.8% / PREFALL 9.1% / FALLEN 43.1%
              │
              ▼
    training/gru/gru_2classes.ipynb
    → y = (y > 0)  [remap para 2 classes no load]
    → gru_2classes_best.pt  (local, training/gru/)
    → cv25_fallvision/models/gru_2classes.onnx
```

---

## Datasets Utilizados

| Dataset | Fonte | Papel |
|---|---|---|
| **FallVision** | cv25_fallvision | Principal — pose-based labeled, 5.000+ clips |
| **NTU RGB+D** | cv25_ntu | Complementar — skeleton 3D, multi-câmera |
| **MCFD** | cv25_mcfd | Complementar — múltiplos ângulos |
| **instability (UR Fall + Le2i)** | cv25_instability | Held-out — 98 clips, zero shot |

---

## Convenções do Código

- **Keypoints:** COCO 17 joints (0=nariz, 5=ombro esq., 6=ombro dir., 11=quadril esq., 12=quadril dir.)
- **Normalização:** hip-centered + escala shoulder-hip ≈ 1.0 (invariante à câmera/distância)
- **Janela temporal:** 20 frames @ 10fps = 2s, stride=3 no treino
- **Balanceamento:** `CrossEntropyLoss(weight=class_weights)` — sem oversampling, sem WeightedRandomSampler
- **Leakage prevention:** splits sempre por `clip_id`, nunca por janela individual
- **GPU:** PyTorch usa CUDA se disponível; cai para CPU silenciosamente
- **Checkpoints:** `gru_2classes_best.pt` salvo localmente em `training/gru/` (não versionado)
- **ONNX:** exportado para `cv25_fallvision/models/gru_2classes.onnx`

---

## Dependências Principais

```
torch >= 2.0        # GRU + CUDA
onnx / onnxruntime  # export e inferência otimizada (deploy Pi 5)
xgboost >= 2.0      # XGBClassifier com device='cuda'
onnxmltools         # conversão XGBoost → ONNX
scikit-learn        # SVM, métricas, cross-validation
numpy / pandas
matplotlib
```
