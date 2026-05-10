# -*- coding: utf-8 -*-
"""
Gera o PDF de checkpoint do projeto GRU v3 — Deteccao de Quedas.
"""

from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak, KeepTogether,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path("cv25_fallvision")
META_DIR  = BASE_DIR / "meta"
OUT_PATH  = Path("checkpoint_gru_v3.pdf")

IMG_LABEL    = META_DIR / "v4b_label_inspection.png"
IMG_WINDOWS  = META_DIR / "v5_window_distribution.png"
IMG_TRAINING = META_DIR / "v3_training_curves.png"
IMG_CM       = META_DIR / "v3_confusion_matrix.png"

# ── Estilos ───────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

BLUE       = colors.HexColor("#1a4f8a")
LIGHT_BLUE = colors.HexColor("#dce9f5")
ORANGE     = colors.HexColor("#e07b00")
GREEN      = colors.HexColor("#1a7a3c")
RED_DARK   = colors.HexColor("#8b1a1a")
GRAY_LINE  = colors.HexColor("#cccccc")
GRAY_BG    = colors.HexColor("#f5f5f5")

title_style = ParagraphStyle(
    "CustomTitle", parent=styles["Title"],
    fontSize=22, leading=28, textColor=BLUE,
    spaceAfter=4,
)
subtitle_style = ParagraphStyle(
    "Subtitle", parent=styles["Normal"],
    fontSize=11, leading=14, textColor=colors.HexColor("#444444"),
    spaceAfter=10,
)
h1_style = ParagraphStyle(
    "H1", parent=styles["Heading1"],
    fontSize=14, leading=18, textColor=BLUE,
    spaceBefore=18, spaceAfter=6,
    borderPad=4,
)
h2_style = ParagraphStyle(
    "H2", parent=styles["Heading2"],
    fontSize=11, leading=14, textColor=ORANGE,
    spaceBefore=12, spaceAfter=4,
)
body_style = ParagraphStyle(
    "Body", parent=styles["Normal"],
    fontSize=9.5, leading=14, textColor=colors.black,
    spaceAfter=6, alignment=TA_JUSTIFY,
)
body_left = ParagraphStyle(
    "BodyLeft", parent=body_style,
    alignment=TA_LEFT,
)
code_style = ParagraphStyle(
    "Code", parent=styles["Code"],
    fontSize=8, leading=11, backColor=GRAY_BG,
    leftIndent=12, rightIndent=12,
    spaceAfter=6,
)
caption_style = ParagraphStyle(
    "Caption", parent=styles["Normal"],
    fontSize=8, leading=10, textColor=colors.HexColor("#555555"),
    alignment=TA_CENTER, spaceAfter=8,
)
warn_style = ParagraphStyle(
    "Warn", parent=body_style,
    textColor=RED_DARK, leftIndent=10,
)
ok_style = ParagraphStyle(
    "OK", parent=body_style,
    textColor=GREEN, leftIndent=10,
)

# ── Helpers ───────────────────────────────────────────────────────────────────
PAGE_W = A4[0] - 4 * cm  # largura util

def hr():
    return HRFlowable(width="100%", thickness=0.5, color=GRAY_LINE, spaceAfter=6)

def section(title):
    return [Paragraph(title, h1_style), hr()]

def subsection(title):
    return [Paragraph(title, h2_style)]

def p(text):
    return Paragraph(text, body_style)

def pl(text):
    return Paragraph(text, body_left)

def sp(h=6):
    return Spacer(1, h)

def make_table(header, rows, col_widths=None, header_bg=LIGHT_BLUE):
    data = [header] + rows
    style = TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  header_bg),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  BLUE),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 8.5),
        ("GRID",         (0, 0), (-1, -1), 0.4, GRAY_LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GRAY_BG]),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ])
    t = Table(data, colWidths=col_widths, style=style, hAlign="LEFT")
    return t

def embed_image(path, width, caption=None):
    items = []
    if Path(path).exists():
        from PIL import Image as PILImage
        with PILImage.open(str(path)) as im:
            orig_w, orig_h = im.size
        height = width * orig_h / orig_w
        img = Image(str(path), width=width, height=height)
        img.hAlign = "CENTER"
        items.append(img)
        if caption:
            items.append(Paragraph(caption, caption_style))
    else:
        items.append(p(f"[Imagem nao encontrada: {path}]"))
    return items

# ── Conteudo ──────────────────────────────────────────────────────────────────
story = []

# ---------- CAPA ----------
story += [
    sp(30),
    Paragraph("Checkpoint — GRU v3", title_style),
    Paragraph("Sistema de Deteccao Dinamica de Quedas", subtitle_style),
    hr(),
    sp(4),
    Paragraph("Projeto Final de Curso (PFC)  |  2026", subtitle_style),
    sp(80),
    make_table(
        ["Item", "Detalhe"],
        [
            ["Dataset de treino",  "FallVision  (5.097 clips, ~492K frames, 30fps)"],
            ["Modelo",             "GRU bidimensional — PyTorch + export ONNX"],
            ["3 classes",          "ADL  |  PREFALL  |  FALLEN"],
            ["Deploy alvo",        "Raspberry Pi 5  |  10fps  |  ONNX Runtime"],
            ["Meta de qualidade",  "F1 macro >= 0.70 no test set"],
        ],
        col_widths=[5 * cm, PAGE_W - 5 * cm],
    ),
    PageBreak(),
]

# ---------- 1. DATASET ----------
story += section("1. Dataset")
story += [
    p("O treinamento da GRU v3 utilizou exclusivamente o <b>FallVision Dataset</b>, "
      "que contem videos de quedas e atividades de vida diaria gravados a 30fps em "
      "resolucao 720p/1080p. Um segundo conjunto de dados (<b>cv25_instability</b>, "
      "composto por clips do UR Fall Detection e Le2i) foi reservado como held-out "
      "de generalizacao zero-shot — o modelo nao o viu durante o treino."),
    sp(8),
    make_table(
        ["Conjunto", "Clips", "Descricao"],
        [
            ["FallVision — ADL",    "2.486", "Atividades cotidianas (caminhar, sentar, levantar)"],
            ["FallVision — Fall",   "2.611", "Sequencias de queda com camera fixa"],
            ["Total FallVision",    "5.097", "~492.000 frames  |  30fps  |  720p-1080p"],
            ["Held-out (UR Fall + Le2i)", "98", "Zero-shot: nao usado no treino nem na validacao"],
        ],
        col_widths=[5.2 * cm, 2.2 * cm, PAGE_W - 7.4 * cm],
    ),
    sp(6),
]

# ---------- 2. TRATAMENTO DOS DADOS ----------
story += section("2. Tratamento dos Dados")

story += subsection("2.1 Extracao de Keypoints")
story += [
    p("O <b>YOLOv8n-pose</b> extrai 17 joints por frame seguindo o esquema COCO, "
      "armazenados como arrays <b>(T, 17, 2)</b> com coordenadas ja normalizadas "
      "(hip-centered, escala shoulder-hip). Frames onde o YOLO nao detecta os "
      "joints do quadril ou ombro com confianca suficiente geram valores NaN — "
      "tratados na etapa de preparacao."),
    sp(4),
]

story += subsection("2.2 Re-labelagem Pose-Based  (v4b)")
story += [
    p("A labelagem original era puramente temporal: 'ultimos 45% do clip = FALLEN, "
      "10% anteriores = PREFALL'. Isso ensinava o modelo a reconhecer <i>timing "
      "dentro do clip</i>, nao <i>sinais biomecanicos de instabilidade</i>. "
      "A nova abordagem detecta o onset da queda pela postura do tronco:"),
    sp(6),
    Paragraph(
        "onset_fallen  = 1 frame com angulo do tronco > 60 graus por 2+ frames consecutivos\n"
        "onset_prefall = onset_fallen - 30 frames  (janela fixa de 1s @ 30fps)\n\n"
        "frames[: onset_prefall]             -> ADL     (0)\n"
        "frames[onset_prefall : onset_fallen] -> PREFALL (1)\n"
        "frames[onset_fallen :]              -> FALLEN  (2)",
        code_style,
    ),
    sp(4),
    p("<b>Resultado da re-labelagem nos 2.611 clips Fall:</b>"),
    sp(4),
    make_table(
        ["Status", "Clips", "%", "Descricao"],
        [
            ["pose_ok",             "1.849", "70.8%", "Angulo detectado com sucesso"],
            ["fallback_no_fallen",  "579",   "22.2%", "Queda rapida ou camera em angulo"],
            ["fallback_invalid",    "183",   "7.0%",  "YOLO falhou em > 50% dos frames"],
        ],
        col_widths=[4.5 * cm, 2 * cm, 2 * cm, PAGE_W - 8.5 * cm],
    ),
    sp(8),
]

story += [
    *embed_image(
        IMG_LABEL, PAGE_W * 0.95,
        "Figura 1 — Esquerda: distribuicao de labels antes (heuristico 55%) vs. depois "
        "(pose-based).  Centro: histograma da posicao relativa do onset_fallen.  "
        "Direita: contagem de clips por status de re-labelagem."
    ),
    sp(8),
]

story += [
    p("<b>Distribuicao de frames nos clips Fall antes e apos a re-labelagem:</b>"),
    sp(4),
    make_table(
        ["Classe", "Antes (heuristico 55%)", "Depois (pose-based)"],
        [
            ["ADL",     "38.7%", "16.6%"],
            ["PREFALL", " 4.8%", "26.9%  (+562%)"],
            ["FALLEN",  "56.5%", "56.4%"],
        ],
        col_widths=[3.5 * cm, 5.5 * cm, 5.5 * cm],
    ),
    sp(6),
]

story += subsection("2.3 Resampling e Janelas Deslizantes  (v5)")
story += [
    p("FallVision e gravado a 30fps; o deploy na Pi 5 opera a 10fps. Para que o modelo "
      "aprenda padroes temporais na mesma resolucao do deploy, as sequencias sao "
      "resampladas antes de extrair janelas: <b>seq[::3]</b> — 1 de cada 3 frames."),
    sp(4),
    make_table(
        ["Parametro", "Valor", "Equivalencia"],
        [
            ["WINDOW_SIZE", "20 frames", "2 segundos @ 10fps"],
            ["WINDOW_STEP", "3 frames",  "~0.33s de passo"],
            ["Label da janela", "ultimo frame", "predicao causal"],
            ["Split", "70% / 15% / 15%", "Train / Val / Test  (por clip_id)"],
        ],
        col_widths=[4.5 * cm, 3.5 * cm, PAGE_W - 8 * cm],
    ),
    sp(8),
]

story += [
    *embed_image(
        IMG_WINDOWS, PAGE_W * 0.85,
        "Figura 2 — Distribuicao de janelas por classe e split apos o resampling e extracao."
    ),
    sp(6),
]

story += [
    make_table(
        ["Split", "Clips", "Janelas", "ADL", "PREFALL", "FALLEN"],
        [
            ["Treino", "3.569", "25.633", "75.6%", "2.3%", "22.1%"],
            ["Val",    "  631", " 3.750", "64.5%", "4.2%", "31.3%"],
            ["Teste",  "  631", " 3.841", "62.7%", "3.3%", "34.1%"],
        ],
        col_widths=[2.5 * cm, 2 * cm, 2.5 * cm, 2.5 * cm, 3 * cm, 3 * cm],
    ),
    sp(4),
    pl("<i>Leakage prevention verificado: nenhum clip_id compartilhado entre splits.</i>"),
    PageBreak(),
]

# ---------- 3. NORMALIZACAO ----------
story += section("3. Normalizacao")
story += [
    p("Todas as coordenadas de keypoints passam por normalizacao <b>hip-centered + "
      "escala shoulder-hip</b> antes de qualquer processamento:"),
    sp(6),
    make_table(
        ["Etapa", "Operacao", "Efeito"],
        [
            ["Hip-centered",   "Subtrai centro do quadril de todos os joints",
             "Invariancia a posicao absoluta na cena"],
            ["Escala shoulder-hip", "Divide pela distancia ombro-quadril",
             "Invariancia a distancia da pessoa a camera"],
            ["NaN -> 0.0",     "nan_to_num nos keypoints invalidos",
             "Joint 'invisivel' mapeado ao centro do quadril"],
        ],
        col_widths=[3.5 * cm, 7 * cm, PAGE_W - 10.5 * cm],
    ),
    sp(6),
    p("<b>Volume de NaN no treino:</b> 4.055.284 valores (keypoints onde o YOLO "
      "nao localizou o joint com confianca suficiente). Substituidos por 0.0 via "
      "<code>np.nan_to_num</code> — equivale a posicionar o joint no centro do "
      "quadril, que e neutro para o modelo."),
    sp(6),
    p("Input final da GRU: <b>(20, 34)</b> = 20 frames x 17 joints x (x, y)."),
    sp(6),
]

# ---------- 4. TREINAMENTO ----------
story += section("4. Treinamento")

story += subsection("4.1 Arquitetura da GRU")
story += [
    Paragraph(
        "Input: (batch, 20, 34)\n"
        "  +-- GRU(input=34, hidden=64, layers=2, dropout=0.3)\n"
        "  +-- Dropout(0.3)\n"
        "  +-- Linear(64, 3)\n"
        "Output: logits -> 3 classes (ADL / PREFALL / FALLEN)\n"
        "Parametros treinaveis: 44.355",
        code_style,
    ),
    sp(4),
]

story += subsection("4.2 Hiperparametros")
story += [
    make_table(
        ["Hiperparametro", "Valor", "Motivo"],
        [
            ["Otimizador",      "Adam  lr=1e-3",        "Convergencia rapida em dados desbalanceados"],
            ["Loss",            "CrossEntropyLoss + pesos", "Compensar desbalanceamento de classes"],
            ["LR schedule",     "ReduceLROnPlateau (patience=5, fator=0.5)", "Evitar plateau em val_F1"],
            ["Early stopping",  "patience=10",          "Parar quando val_F1 nao melhora por 10 epocas"],
            ["Gradient clipping", "1.0",                "Prevenir explosao de gradiente c/ pesos altos"],
            ["Batch size",      "64",                   ""],
            ["Max. epocas",     "50",                   ""],
        ],
        col_widths=[4 * cm, 5.5 * cm, PAGE_W - 9.5 * cm],
    ),
    sp(8),
]

story += subsection("4.3 Balanceamento de Classes")
story += [
    p("A classe PREFALL representa apenas 2.3% das janelas de treino. "
      "Pesos calculados via <code>compute_class_weight('balanced')</code>, "
      "com cap de 5x para evitar falso positivos excessivos de PREFALL:"),
    sp(4),
    make_table(
        ["Classe", "Janelas treino", "%", "Peso"],
        [
            ["ADL",     "19.379", "75.6%", "0.44x"],
            ["PREFALL", "   585", " 2.3%", "5.00x  (cap — sem cap seria 14.6x)"],
            ["FALLEN",  " 5.669", "22.1%", "1.51x"],
        ],
        col_widths=[3 * cm, 3.5 * cm, 2.5 * cm, PAGE_W - 9 * cm],
    ),
    sp(8),
]

story += subsection("4.4 Data Augmentation — Time Warping")
story += [
    p("Para mitigar falsos positivos com movimentos rapidos do cotidiano "
      "(agachar, virar bruscamente), criamos <b>hard-negatives sinteticos</b> "
      "acelerando os clips ADL de treino:"),
    sp(4),
    make_table(
        ["Fator", "Operacao", "Efeito"],
        [
            ["1.5x", "Remove 1 de cada 3 frames",       "Movimentos 50% mais rapidos (ainda ADL)"],
            ["2.0x", "Mantem 1 de cada 2 frames",        "Movimentos 2x mais rapidos (ainda ADL)"],
        ],
        col_widths=[2 * cm, 6 * cm, PAGE_W - 8 * cm],
    ),
    sp(4),
    pl("<i>Aplicado apenas nos clips ADL do treino. Val e teste usam sequencias originais.</i>"),
    sp(6),
    PageBreak(),
]

# ---------- 5. DIFICULDADES ----------
story += section("5. Dificuldades Encontradas")
story += [
    make_table(
        ["#", "Problema", "Solucao Adotada"],
        [
            ["1", "PREFALL extremamente desbalanceada\n(2.3% das janelas de treino)",
             "Peso 5x na loss + augmentation de ADL"],
            ["2", "Deteccao de onset_prefall por velocidade angular falhou\n"
                  "(mediana de 1 frame, desaparecia apos resampling 30->10fps)",
             "Janela fixa de 1s (30 frames) antes do onset_fallen"],
            ["3", "29.2% dos clips Fall sem onset_fallen detectavel\n"
                  "(queda rapida, camera em angulo, YOLO falhou)",
             "Fallback: heuristico 55% para esses clips"],
            ["4", "4M+ NaN no dataset\n(joints sem confianca suficiente no YOLO)",
             "nan_to_num com valor 0.0 antes do treino"],
            ["5", "Time warping gerou ~1.72x de ADL extra\n"
                  "(esperado ~3x — clips curtos descartados apos warp 2x)",
             "Comportamento documentado; aceito como tradeoff"],
            ["6", "Gap de generalizacao cross-dataset\n"
                  "(val F1=0.73 vs. held-out F1=0.45)",
             "Ver discussao na secao 6 — held-out sem PREFALL"],
        ],
        col_widths=[0.7 * cm, 6.3 * cm, PAGE_W - 7 * cm],
    ),
    sp(6),
]

# ---------- 6. RESULTADOS ----------
story += section("6. Resultados")

story += subsection("6.1 Curvas de Treino")
story += [
    p("O treino convergiu em <b>19 epocas</b> (early stop, patience=10). "
      "O melhor val F1 macro foi atingido na epoca 9 — apos isso, o val_loss "
      "comecou a subir enquanto o val_F1 oscilou, indicando inicio de overfitting."),
    sp(6),
    make_table(
        ["Epoca", "train_loss", "val_loss", "val_F1", "LR"],
        [
            ["1",  "0.7573", "0.6031", "0.6450", "1e-3"],
            ["4",  "0.4902", "0.4771", "0.7265", "1e-3"],
            ["9",  "0.3281", "0.4890", "0.7331", "1e-3  <- melhor"],
            ["15", "0.2266", "0.6127", "0.7113", "1e-3"],
            ["16", "0.1932", "0.6599", "0.7210", "5e-4  (LR reduzido)"],
            ["19", "0.1775", "0.6886", "0.7212", "5e-4  (early stop)"],
        ],
        col_widths=[2 * cm, 2.8 * cm, 2.8 * cm, 3.5 * cm, PAGE_W - 11.1 * cm],
    ),
    sp(8),
    *embed_image(
        IMG_TRAINING, PAGE_W * 0.92,
        "Figura 3 — Loss por epoca (esquerda) e F1 macro na validacao (direita). "
        "Linha vermelha tracejada = meta F1 >= 0.70."
    ),
    sp(8),
]

story += subsection("6.2 Avaliacao — Test Set FallVision")
story += [
    p("O modelo foi avaliado no test set FallVision (3.841 janelas, clips nao vistos "
      "no treino). A meta de F1 macro >= 0.70 foi <b>atingida</b>:"),
    sp(6),
    make_table(
        ["Classe", "Precision", "Recall", "F1-score", "Support"],
        [
            ["ADL",      "0.877", "0.915", "0.896", "2.407"],
            ["PREFALL",  "0.401", "0.564", "0.469", "  126"],
            ["FALLEN",   "0.847", "0.746", "0.794", "1.308"],
            ["macro avg","0.708", "0.742", "0.719", "3.841"],
            ["weighted avg","0.851","0.846","0.847", "3.841"],
        ],
        col_widths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, PAGE_W - 12.5 * cm],
    ),
    sp(4),
    Paragraph("<b>F1 macro = 0.719  |  Accuracy = 84.6%  |  Meta atingida.</b>", ok_style),
    sp(8),
    *embed_image(
        IMG_CM, PAGE_W * 0.55,
        "Figura 4 — Matriz de confusao no test set FallVision."
    ),
    sp(8),
]

story += subsection("6.3 Avaliacao Zero-Shot — Held-out cv25_instability")
story += [
    p("O modelo foi aplicado diretamente nos 98 clips do <b>UR Fall + Le2i</b> "
      "sem qualquer fine-tuning. Este conjunto nao possui clips de PREFALL "
      "(apenas ADL e FALLEN), o que penaliza artificialmente o F1 macro:"),
    sp(6),
    make_table(
        ["Classe", "Precision", "Recall", "F1-score", "Support"],
        [
            ["ADL",      "0.608", "0.775", "0.681", "40"],
            ["PREFALL",  "—",     "—",     "—",     " 0  (sem amostras)"],
            ["FALLEN",   "0.861", "0.534", "0.660", "58"],
            ["macro avg","0.490", "0.437", "0.447", "98"],
            ["weighted avg","0.758","0.633","0.668", "98"],
        ],
        col_widths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, PAGE_W - 12.5 * cm],
    ),
    sp(4),
    Paragraph(
        "F1 macro held-out = 0.447  |  Gap em relacao ao FallVision: -0.272\n"
        "ATENCAO: F1 macro penalizado pelo suporte zero em PREFALL. "
        "Para ADL e FALLEN isoladamente, o desempenho e razoavel (F1 0.68 e 0.66).",
        warn_style,
    ),
    sp(6),
]

story += subsection("6.4 Latencia ONNX")
story += [
    make_table(
        ["Metrica", "Valor"],
        [
            ["Tamanho do modelo ONNX",  "181.3 KB"],
            ["Latencia por janela (CPU, batch=1)", "0.08 ms"],
            ["Inferencias por segundo", "~11.789"],
            ["Intervalo de deploy (GRU_INTERVAL)", "1.0 s"],
            ["Margem de segurança",     ">>12x abaixo do limite"],
        ],
        col_widths=[7 * cm, PAGE_W - 7 * cm],
    ),
    sp(6),
]

# ---------- 7. STATUS E PROXIMOS PASSOS ----------
story += section("7. Status e Proximos Passos")
story += [
    make_table(
        ["Tarefa", "Status"],
        [
            ["Re-labelagem pose-based (v4b)",           "Concluida"],
            ["Preparacao das janelas + augmentation (v5)", "Concluida"],
            ["Treino GRU + export ONNX (v3)",            "Concluido — F1 0.719"],
            ["Held-out cv25_instability (v5b)",          "Parcial — sem clips PREFALL"],
            ["Integracao com sistema do colega (fall_classifier.py)",
             "Pendente — GRUFallClassifier como drop-in do SVM"],
            ["Comparacao justa GRU vs. XGBoost",         "Pendente — retreino XGB no FallVision"],
        ],
        col_widths=[8 * cm, PAGE_W - 8 * cm],
    ),
    sp(16),
    HRFlowable(width="100%", thickness=1, color=BLUE, spaceAfter=6),
    Paragraph(
        "Projeto Final de Curso  |  Deteccao Dinamica de Quedas  |  2026",
        ParagraphStyle("footer", parent=styles["Normal"],
                       fontSize=8, textColor=colors.HexColor("#888888"),
                       alignment=TA_CENTER),
    ),
]

# ── Build ─────────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    str(OUT_PATH),
    pagesize=A4,
    leftMargin=2 * cm, rightMargin=2 * cm,
    topMargin=2 * cm,  bottomMargin=2 * cm,
    title="Checkpoint GRU v3 — Deteccao de Quedas",
    author="PFC 2026",
    subject="GRU Fall Detection Checkpoint",
)
doc.build(story)
print(f"PDF gerado: {OUT_PATH.resolve()}  ({OUT_PATH.stat().st_size / 1e3:.1f} KB)")
