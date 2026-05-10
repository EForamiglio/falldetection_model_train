# Tutorial de Integração — Detector Dinâmico de Queda

## O que você vai receber

Copie a pasta `models/` para o seu projeto. Você vai precisar de **4 arquivos**:

```
models/
├── fall_detector_dynamic.py     ← módulo principal (único arquivo que você importa)
├── fall_detector_xgb.onnx       ← modelo XGBoost exportado
├── classifier_svm.joblib        ← modelo SVM usado internamente
└── feature_cols.joblib          ← ordem das features (necessário para a inferência)
```

> **Não renomeie e não mova os arquivos entre si.** O módulo espera que os 4 estejam na mesma pasta.

---

## Dependências

```bash
pip install onnxruntime scikit-learn joblib numpy
```

O `onnxruntime` é o único pacote pesado — sem ele não roda. O resto você provavelmente já tem.

---

## Como usar no seu código YOLO

O fluxo é simples: a cada frame que o YOLO processa, você passa os keypoints para o detector. Ele acumula internamente uma janela de 30 frames e, quando a janela está cheia, retorna a predição.

```python
from fall_detector_dynamic import DynamicFallDetector, build_keypoints_list

# 1. Inicializa uma vez (fora do loop)
detector = DynamicFallDetector(
    xgb_model_path   = "models/fall_detector_xgb.onnx",
    svm_model_path   = "models/classifier_svm.joblib",
    feature_cols_path= "models/feature_cols.joblib",
)

# 2. No seu loop de frames (onde você já roda o YOLO Pose):
results = model(frame)           # seu YOLO Pose já existente
res = results[0]

if res.keypoints is not None and res.keypoints.xy.shape[0] > 0:

    # Converte a saída do YOLO para o formato do detector
    kps_array   = res.keypoints.xy.cpu().numpy()    # shape (N_pessoas, 17, 2)
    kconf_array = res.keypoints.conf.cpu().numpy()  # shape (N_pessoas, 17)
    keypoints   = build_keypoints_list(kps_array, kconf_array, person_idx=0)

    # Passa para o detector — retorna None até a janela encher (primeiros ~1s)
    result = detector.update(keypoints)

    if result is not None:
        print(result["label"])   # "ADL", "PREFALL" ou "FALLEN"
```

---

## O que o `result` retorna

```python
{
    "label":     "PREFALL",   # classe predita: ADL / PREFALL / FALLEN
    "pred":      1,           # 0 = ADL, 1 = PREFALL, 2 = FALLEN
    "probs":     [0.05, 0.88, 0.07],  # probabilidade de cada classe
    "is_fall":   True,        # True se pred == 1 (queda em andamento)
    "is_fallen": False,       # True se pred == 2 (pessoa caída, sem recuperação)
}
```

---

## Exemplo completo com alerta

```python
from fall_detector_dynamic import DynamicFallDetector, build_keypoints_list
from ultralytics import YOLO
import cv2

model_yolo = YOLO("yolov8n-pose.pt")
detector   = DynamicFallDetector(
    xgb_model_path    = "models/fall_detector_xgb.onnx",
    svm_model_path    = "models/classifier_svm.joblib",
    feature_cols_path = "models/feature_cols.joblib",
)

cap = cv2.VideoCapture(0)   # ou caminho de vídeo

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model_yolo(frame, verbose=False)
    res = results[0]

    if res.keypoints is not None and res.keypoints.xy.shape[0] > 0:
        kps_array   = res.keypoints.xy.cpu().numpy()
        kconf_array = res.keypoints.conf.cpu().numpy()
        keypoints   = build_keypoints_list(kps_array, kconf_array, person_idx=0)

        result = detector.update(keypoints)

        if result is not None:
            label = result["label"]

            if result["is_fall"]:
                print("⚠️  QUEDA DETECTADA")
                # seu código de alerta aqui

            elif result["is_fallen"]:
                print("🚨  PESSOA CAÍDA — SEM RECUPERAÇÃO")
                # alerta de maior gravidade aqui

            # Exibe label no frame (opcional)
            color = (0, 255, 0)
            if result["is_fall"]:
                color = (0, 165, 255)
            if result["is_fallen"]:
                color = (0, 0, 255)
            cv2.putText(frame, label, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

    cv2.imshow("Fall Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Comportamento esperado

| Situação | `label` | `is_fall` | `is_fallen` |
|---|---|---|---|
| Pessoa caminhando / sentando | `ADL` | False | False |
| Pessoa caindo (movimento de queda) | `PREFALL` | **True** | False |
| Pessoa caída no chão sem se levantar | `FALLEN` | False | **True** |
| Primeiros ~1s de vídeo (janela enchendo) | `None` | — | — |

---

## Dúvidas frequentes

**O detector retorna `None` no começo — é bug?**
Não. Ele precisa acumular 30 frames (~1 segundo a 30 FPS) para fazer a primeira predição. Depois disso, prediz a cada 5 frames.

**Posso usar com múltiplas pessoas?**
O detector atual processa a **pessoa de índice 0** (a principal detectada pelo YOLO). Para múltiplas pessoas, instancie um `DynamicFallDetector` por pessoa e gerencie o `person_idx` de acordo com o tracking do seu YOLO.

**Preciso resetar o detector entre vídeos?**
Sim. Instancie um novo `DynamicFallDetector()` para cada vídeo ou sessão de câmera nova, ou chame `detector._buffer.clear()` manualmente.
