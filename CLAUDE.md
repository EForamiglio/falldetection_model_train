# CLAUDE.md — Fall Detection Project

Arquivo de contexto para o Claude Code. Leia este arquivo antes de qualquer tarefa neste repositório.

---

## Objetivo do Projeto

Sistema de **detecção dinâmica de quedas em 3 classes** usando visão computacional e machine learning:

| Label | Código | Descrição |
|---|---|---|
| `ADL` | 0 | Atividade de vida diária (normal) |
| `PREFALL` | 1 | Evento de queda em andamento |
| `FALLEN` | 2 | Pessoa caída, sem recuperação |

**Target de deploy:** Raspberry Pi 5, inferência em tempo real via câmera.

---

## Versões do Pipeline

### v1 — Classificador Estático (baseline)
- **Modelo:** SVM com kernel RBF
- **Features:** 6 features estáticas por frame (postura instantânea)
- **Limitação:** Sem memória temporal — não distingue bem PREFALL de ADL

### v2 — Classificador Dinâmico com XGBoost ✅ *versão atual*
- **Modelo:** XGBoost multiclasse (3 classes)
- **Features:** 41 features temporais agregadas por janela deslizante de 30 frames
- **Validação:** `StratifiedGroupKFold` com 5 folds (sem data leakage entre clips)
- **Export:** ONNX para inferência otimizada na Pi 5
- **Arquivo principal:** `v2_xgboost_dynamic_fall_detection.ipynb`

### v3 — Planejado: Classificador Sequencial com GRU 🔜
- **Modelo:** Rede recorrente GRU (ou LSTM leve) sobre sequências de frames
- **Motivação:** Capturar dependência temporal fina sem depender de agregações manuais
- **Input esperado:** Sequência de vetores de features por frame (não agregados por janela)
- **Pontos de atenção para o v3:**
  - Aumentar volume de dados (datasets adicionais além de UR Fall e Le2i)
  - Avaliar se mantém SVM como feature intermediária (`prob_deitado`) ou substitui
  - Tratar sequências de tamanhos variáveis (padding/masking)
  - Manter compatibilidade com export ONNX ou TFLite para deploy na Pi 5
  - Avaliar latência da GRU vs XGBoost na Pi 5 antes de substituir

---

## Arquitetura do Pipeline (v2)

```
Vídeo / câmera ao vivo
        │
        ▼
  YOLOv8n-pose          → keypoints de 17 joints por pessoa por frame
        │
        ▼
extract_frame_full()    → 8 valores por frame:
                           6 features estáticas + com_y + head_y
        │
        ▼
  Sliding Window         → janela de 30 frames, passo de 5 frames
  (WINDOW_SIZE=30)
        │
        ▼
build_window_features() → 41 features temporais:
                           - 4 agregações × 6 features estáticas = 24
                           - velocidade + aceleração do CoM          =  6
                           - velocidade da cabeça                    =  3
                           - velocidade angular do tronco            =  3
                           - SVM prob_deitado (mean/std/max/delta)   =  4
                           - ar_range                                =  1
        │
        ▼
  XGBClassifier          → predição: ADL | PREFALL | FALLEN
  (+ sample_weight       → com probabilidades por classe
   balanceado)
        │
        ▼
  DynamicFallDetector    → classe de inferência para deploy
  (ONNX runtime)
```

---

## Features Estáticas (herdadas do v1)

Calculadas em `extract_frame_full()` a partir dos keypoints YOLO:

| Feature | Descrição |
|---|---|
| `angle_from_vertical` | Ângulo do tronco em relação à vertical |
| `aspect_ratio` | Largura / altura do bounding box do corpo |
| `trunk_ratio` | Comprimento do tronco normalizado pela largura |
| `head_hip_ratio` | Distância cabeça-quadril normalizada |
| `vert_alignment` | Alinhamento vertical do vetor tronco |
| `knee_angle` | Ângulo do joelho esquerdo (joints 11-13-15) |

---

## Estrutura de Diretórios

```
projeto/
├── CLAUDE.md                          ← este arquivo
├── v2_xgboost_dynamic_fall_detection.ipynb
├── cv25_instability/
│   ├── meta/
│   │   ├── meta_all.csv               ← metadados dos datasets brutos
│   │   ├── meta_clips.csv             ← metadados dos clips cortados
│   │   └── windows_dataset.csv        ← dataset de janelas (41 features)
│   ├── pose_json/raw/YOLO/            ← JSONs de keypoints por clip
│   ├── clips_raw/
│   │   ├── ADL/
│   │   ├── PREFALL/
│   │   └── FALLEN/
│   ├── clips_src/
│   │   ├── URFALL/
│   │   └── LE2I/
│   └── models/
│       ├── classifier_svm.joblib      ← SVM v1 (usado como feature no v2)
│       ├── fall_detector_xgb.onnx     ← modelo XGBoost exportado
│       ├── fall_detector_xgb.joblib
│       ├── fall_detector_xgb.json
│       ├── feature_cols.joblib        ← ordem das 41 features
│       └── fall_detector_dynamic.py   ← módulo de inferência para a Pi 5
```

---

## Datasets Utilizados (v2)

| Dataset | Tipo | Fonte |
|---|---|---|
| **UR Fall Detection** | Sequências RGB de quedas e ADL | Kaggle: `shahliza27/ur-fall-detection-dataset` |
| **Le2i Fall Dataset** | Vídeos de câmera fixa em ambientes internos | Kaggle: `tuyenldvn/falldataset-imvia` |

> **Para o v3:** ampliar com datasets adicionais para aumentar variabilidade de cenários, câmeras e perfis de usuários.

---

## Parâmetros-Chave

```python
WINDOW_SIZE     = 30     # frames por janela (≈ 1s a 30 FPS)
WINDOW_STEP     = 5      # passo do sliding window
MIN_FRAMES      = 20     # mínimo de frames válidos por janela
CONF_THRESHOLD  = 0.3    # confiança mínima dos keypoints YOLO
```

---

## Dependências Principais

```
ultralytics      # YOLOv8 pose estimation
xgboost >= 2.0   # XGBClassifier com suporte a device='cuda'
onnxruntime      # inferência otimizada (deploy)
onnxmltools      # conversão XGBoost → ONNX
scikit-learn     # SVM, métricas, cross-validation
opencv-python    # leitura e corte de vídeos
joblib           # serialização de modelos
kagglehub        # download dos datasets
```

---

## Convenções do Código

- **Keypoints YOLO:** índice COCO 17 joints (0=nariz, 5=ombro esq., 6=ombro dir., 11=quadril esq., 12=quadril dir., 13=joelho esq., 15=tornozelo esq.)
- **Pessoa principal por frame:** selecionada pelo maior número de keypoints com `conf > CONF_THRESHOLD`
- **Balanceamento de classes:** `compute_sample_weight("balanced")` no treino — não oversampling
- **Leakage prevention:** splits sempre por `clip_id`, nunca por janela individual
- **GPU:** XGBoost usa `device='cuda'` se versão >= 2.0 e RTX disponível; cai para CPU silenciosamente
