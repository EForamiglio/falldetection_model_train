# -*- coding: utf-8 -*-
"""
Gera o PDF "GRU — Fundamentos e Estado Atual" (fundamentos teoricos + estado do
modelo ativo gru_2classes + diagnostico de campo). Segue o mesmo estilo visual de
generate_checkpoint_pdf.py. Nao interfere em nenhum artefato de treino existente —
so le imagens ja geradas em cv25_fallvision/meta/ e escreve um PDF novo.
"""

from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path("cv25_fallvision")
META_DIR = BASE_DIR / "meta"
OUT_PATH = Path("relatorio_gru_fundamentos_e_estado_atual.pdf")

IMG_TRAINING = META_DIR / "gru_2classes_training_curves.png"
IMG_CM       = META_DIR / "gru_2classes_confusion_matrix.png"
IMG_WINDOWS  = META_DIR / "v5_window_distribution.png"

# ── Estilos (mesma paleta do checkpoint v3) ────────────────────────────────────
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
    fontSize=22, leading=28, textColor=BLUE, spaceAfter=4,
)
subtitle_style = ParagraphStyle(
    "Subtitle", parent=styles["Normal"],
    fontSize=11, leading=14, textColor=colors.HexColor("#444444"), spaceAfter=10,
)
h1_style = ParagraphStyle(
    "H1", parent=styles["Heading1"],
    fontSize=14, leading=18, textColor=BLUE, spaceBefore=18, spaceAfter=6, borderPad=4,
)
h2_style = ParagraphStyle(
    "H2", parent=styles["Heading2"],
    fontSize=11, leading=14, textColor=ORANGE, spaceBefore=12, spaceAfter=4,
)
body_style = ParagraphStyle(
    "Body", parent=styles["Normal"],
    fontSize=9.5, leading=14, textColor=colors.black, spaceAfter=6, alignment=TA_JUSTIFY,
)
body_left = ParagraphStyle("BodyLeft", parent=body_style, alignment=TA_LEFT)
code_style = ParagraphStyle(
    "Code", parent=styles["Code"],
    fontSize=8, leading=11, backColor=GRAY_BG, leftIndent=12, rightIndent=12, spaceAfter=6,
)
caption_style = ParagraphStyle(
    "Caption", parent=styles["Normal"],
    fontSize=8, leading=10, textColor=colors.HexColor("#555555"),
    alignment=TA_CENTER, spaceAfter=8,
)
warn_style = ParagraphStyle("Warn", parent=body_style, textColor=RED_DARK, leftIndent=10)
ok_style   = ParagraphStyle("OK",   parent=body_style, textColor=GREEN,    leftIndent=10)

PAGE_W = A4[0] - 4 * cm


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
    return Table(data, colWidths=col_widths, style=style, hAlign="LEFT")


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
    Paragraph("GRU — Fundamentos e Estado Atual", title_style),
    Paragraph("Sistema de Deteccao Dinamica de Quedas", subtitle_style),
    hr(),
    sp(4),
    Paragraph("Projeto Final de Curso (PFC)  |  2026", subtitle_style),
    sp(60),
    make_table(
        ["Item", "Detalhe"],
        [
            ["Modelo ativo",       "gru_2classes  (ADL vs FALL)"],
            ["Arquitetura",        "GRU 2 camadas, hidden=64, dropout=0.4 — 44.290 parametros"],
            ["Val F1 macro",       "0.8306"],
            ["Test F1 macro (FallVision)", "0.8363"],
            ["Held-out F1 macro (UR Fall + Le2i, zero-shot)", "0.7137"],
            ["Deploy alvo",        "Raspberry Pi 5  |  YOLO pose + GRU ONNX  |  camera lateral"],
        ],
        col_widths=[5.5 * cm, PAGE_W - 5.5 * cm],
    ),
    PageBreak(),
]

# ================================================================================
# PARTE 1 — FUNDAMENTOS DO GRU
# ================================================================================
story += section("1. O que e um GRU")

story += [
    p("O <b>GRU</b> (Gated Recurrent Unit, Cho et al., 2014) e uma variante de rede "
      "neural recorrente (RNN) desenhada para resolver o problema de "
      "<b>vanishing gradient</b> das RNNs tradicionais: em sequencias longas, o "
      "gradiente do erro precisa se propagar por muitos passos de tempo durante o "
      "backpropagation, e a cada passo ele e multiplicado por derivadas geralmente "
      "menores que 1 — apos varios passos, o gradiente tende a zero e o modelo "
      "'esquece' dependencias de longo prazo, aprendendo mal."),
    sp(4),
    p("O GRU resolve isso com <b>portas multiplicativas</b> que controlam "
      "explicitamente o fluxo de informacao entre passos de tempo, permitindo que "
      "o gradiente flua sem ser sistematicamente atenuado."),
    sp(6),
]

story += subsection("1.1 Mecanismo interno")
story += [
    p("A cada passo de tempo t, com entrada x_t e estado oculto anterior h_(t-1), "
      "o GRU calcula:"),
    sp(4),
    Paragraph(
        "Reset gate:      r_t = sigma( W_r x_t + U_r h_(t-1) + b_r )\n"
        "Update gate:     z_t = sigma( W_z x_t + U_z h_(t-1) + b_z )\n"
        "Estado candidato: h~_t = tanh( W_h x_t + U_h (r_t * h_(t-1)) + b_h )\n"
        "Estado final:    h_t = (1 - z_t) * h_(t-1) + z_t * h~_t",
        code_style,
    ),
    sp(4),
    make_table(
        ["Componente", "Papel"],
        [
            ["Reset gate (r_t)",
             "Decide quanto do estado anterior 'esquecer' ao calcular o candidato a novo estado."],
            ["Update gate (z_t)",
             "Decide a mistura entre memoria antiga (h_(t-1)) e informacao nova (h~_t) — "
             "e o mecanismo que evita a atenuacao sistematica do gradiente."],
            ["Estado oculto unico (h_t)",
             "Ao contrario do LSTM, nao ha 'cell state' separado — toda a memoria "
             "passa por h_t, o que simplifica a arquitetura e reduz parametros."],
        ],
        col_widths=[3.8 * cm, PAGE_W - 3.8 * cm],
    ),
    sp(8),
]

story += subsection("1.2 GRU vs. LSTM")
story += [
    p("O LSTM (Hochreiter & Schmidhuber, 1997) usa 3 portas (forget, input, output) "
      "mais um cell state separado do hidden state — mais expressivo, porem com "
      "~33% mais parametros para a mesma dimensao de estado. O GRU consolida as "
      "portas e elimina o cell state separado. Chung et al. (2014) compararam "
      "GRU e LSTM em varias tarefas de sequencia e nao encontraram vantagem "
      "consistente de um sobre o outro em qualidade final — mas o GRU treina mais "
      "rapido e generaliza melhor em datasets pequenos/medios, exatamente o "
      "regime deste projeto (~59 mil janelas de treino, nao milhoes)."),
    sp(6),
]

story += subsection("1.3 Pontos fortes relevantes para este projeto")
story += [
    make_table(
        ["Ponto forte", "Por que importa aqui"],
        [
            ["Poucos parametros",
             "44.290 parametros treinaveis -> ONNX de 181 KB, inferencia de ~0.1 ms/janela "
             "na CPU. Irrelevante perto do gargalo real (YOLO pose, ~350-460 ms na Pi 5)."],
            ["Adequado a sequencias curtas e fixas",
             "A janela de deploy tem exatamente 20 frames (2s @ 10fps) — nao ha necessidade "
             "de lidar com sequencias muito longas, onde RNNs sofrem mais."],
            ["Bom em datasets pequenos/medios",
             "~59 mil janelas de treino e um regime onde GRU tende a generalizar melhor "
             "que arquiteturas com mais parametros (LSTM, Transformer)."],
        ],
        col_widths=[4.5 * cm, PAGE_W - 4.5 * cm],
    ),
    sp(8),
]

story += subsection("1.4 Pontos fracos relevantes para este projeto")
story += [
    make_table(
        ["Ponto fraco", "Implicacao pratica"],
        [
            ["Processamento sequencial",
             "Nao paraleliza no tempo como um Transformer — irrelevante aqui pela janela curta, "
             "mas limitaria escalar para janelas muito maiores."],
            ["Sem mecanismo de atencao",
             "A classificacao usa so o ultimo hidden state (out[:, -1, :]) — toda a informacao "
             "da janela passa por um gargalo unico, sem poder 'revisitar' frames especificos."],
            ["Sem nocao explicita de velocidade/dinamica",
             "Recebe so posicao normalizada por frame. A distincao entre 'chegou a uma pose "
             "baixa rapidamente (impacto)' vs. 'chegou la devagar (controlado)' depende "
             "inteiramente de o modelo inferir isso implicitamente da sequencia de posicoes. "
             "Ver Secao 3 — esse e provavelmente o principal fator por tras do falso-alarme "
             "observado em campo."],
        ],
        col_widths=[4.7 * cm, PAGE_W - 4.7 * cm],
    ),
    sp(4),
    p("<b>Nota tecnica:</b> o dropout do <code>nn.GRU</code> do PyTorch "
      "(<code>dropout=0.4, num_layers=2</code>) e aplicado <b>apenas entre camadas</b> "
      "(na saida da camada 1 antes de entrar na camada 2) — nao ha dropout dentro da "
      "recorrencia temporal. A regularizacao efetiva e mais fraca do que os 0.4 sugerem "
      "a primeira vista."),
    sp(6),
    pl("<i>Referencias: Cho, K. et al. (2014). Learning Phrase Representations using RNN "
       "Encoder-Decoder for Statistical Machine Translation. Chung, J. et al. (2014). "
       "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.</i>"),
    PageBreak(),
]

# ================================================================================
# PARTE 2 — ESTADO ATUAL DO GRU DO PROJETO
# ================================================================================
story += section("2. Estado Atual — gru_2classes (modelo ativo)")

story += subsection("2.1 Arquitetura e hiperparametros")
story += [
    Paragraph(
        "Input: (batch, 20, 34)  -  20 frames x 17 joints x (x, y) normalizados\n"
        "  +-- GRU(input=34, hidden=64, layers=2, dropout=0.4)\n"
        "  +-- Dropout(0.4)\n"
        "  +-- Linear(64, 2)\n"
        "Output: logits -> 2 classes (ADL / FALL)\n"
        "Parametros treinaveis: 44.290",
        code_style,
    ),
    sp(4),
    make_table(
        ["Hiperparametro", "Valor", "Motivo / observacao"],
        [
            ["Otimizador", "Adam  lr=1e-3, weight_decay=1e-4", "weight_decay complementa o dropout (L2)"],
            ["Loss", "CrossEntropyLoss(weight=class_weights)", "ADL~1.05x, FALL~0.96x — quase balanceado"],
            ["Balanceamento", "So class_weights, sem WeightedRandomSampler",
             "Removido na migracao p/ 2 classes — batches refletem distribuicao real, "
             "val_loss estabiliza melhor (ver 2.2)"],
            ["LR schedule", "ReduceLROnPlateau (patience=5, fator=0.5)", ""],
            ["Early stopping", "patience=10", "Parou na epoca 23"],
            ["Gradient clipping", "1.0", "Previne explosao de gradiente"],
            ["Batch size", "256", "4x maior que a v3 (3 classes) — gradientes mais estaveis"],
        ],
        col_widths=[3.5 * cm, 5.5 * cm, PAGE_W - 9 * cm],
    ),
    sp(8),
]

story += subsection("2.2 Migracao de 3 para 2 classes")
story += [
    p("A versao anterior (gru_3classes) classificava ADL / PREFALL / FALLEN, com "
      "F1 macro = 0.6037 — limitada pela fronteira ambigua PREFALL<->ADL "
      "(um agachamento rapido e visualmente parecido com o inicio de uma queda). "
      "Na versao atual, PREFALL e FALLEN foram unificados em FALL: "
      "<b>justificativa clinica</b> — para um sistema de alerta, a resposta correta "
      "e identica nos dois momentos de uma queda (disparar o alarme), entao "
      "unificar elimina a fronteira mais ambigua do problema sem perda clinica."),
    sp(6),
]

story += subsection("2.3 Dados de treino")
story += [
    make_table(
        ["Fonte", "Janelas de treino", "%", "Papel"],
        [
            ["FallVision",    "43.119", "73,2%", "Base — camera lateral, pose-based labeled"],
            ["MCFD",          "12.372", "21,0%", "Multiplos angulos simultaneos"],
            ["NTU RGB+D",     "   963", " 1,6%", "Variacao de sujeitos, camera frontal"],
            ["instability",   "    71", " 0,1%", "UR Fall + Le2i (tambem usado como held-out)"],
            ["PREFALL sintetico", " 2.400", " 4,1%", "Interpolacao linear ADL->FALLEN"],
        ],
        col_widths=[4 * cm, 3.5 * cm, 2 * cm, PAGE_W - 9.5 * cm],
    ),
    sp(4),
    p("<b>Gap identificado nesta sessao:</b> a preparacao de dados "
      "(<code>gru_data_prep.ipynb</code>) calcula um <code>source_weights</code> "
      "(peso inversamente proporcional ao volume de cada fonte, para o FallVision "
      "nao dominar o treino) e salva no <code>.npz</code> — mas o notebook de treino "
      "atual (<code>gru_2classes.ipynb</code>) <b>nunca usa esse array</b>. O FallVision "
      "domina o treino (73,2%) sem correcao, apesar do mecanismo ja existir pronto para uso."),
    sp(6),
    *embed_image(
        IMG_WINDOWS, PAGE_W * 0.85,
        "Figura 1 — Distribuicao de janelas por classe e split (pipeline v5, antes do "
        "remap 3->2 classes feito no carregamento do treino)."
    ),
]

story += subsection("2.4 Curva de treino")
story += [
    p("Early stop na epoca 23 (patience=10). Melhor val F1 macro = <b>0.8306</b>, "
      "atingido na epoca 13."),
    sp(4),
    *embed_image(
        IMG_TRAINING, PAGE_W * 0.92,
        "Figura 2 — Loss por epoca (esquerda) e F1 macro na validacao (direita). "
        "Linha vermelha = meta 0.75; linha cinza pontilhada = baseline 3-classes (0.6037)."
    ),
    PageBreak(),
]

story += subsection("2.5 Avaliacao — Test set FallVision")
story += [
    make_table(
        ["Classe", "Precision", "Recall", "F1-score", "Support"],
        [
            ["ADL",         "0.8579", "0.8764", "0.8670", "2.686"],
            ["FALL",        "0.8184", "0.7932", "0.8056", "1.886"],
            ["accuracy",    "",       "",       "0.8421", "4.572"],
            ["macro avg",   "0.8381", "0.8348", "0.8363", "4.572"],
            ["weighted avg","0.8416", "0.8421", "0.8417", "4.572"],
        ],
        col_widths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, PAGE_W - 12.5 * cm],
    ),
    sp(4),
    Paragraph("F1 macro = 0.8363  (meta >= 0.75)  |  Meta atingida.", ok_style),
    sp(6),
    *embed_image(IMG_CM, PAGE_W * 0.5, "Figura 3 — Matriz de confusao no test set FallVision."),
    sp(6),
]

story += subsection("2.6 Avaliacao zero-shot — Held-out cv25_instability (UR Fall + Le2i)")
story += [
    make_table(
        ["Classe", "Precision", "Recall", "F1-score", "Support"],
        [
            ["ADL",         "0.6667", "0.6500", "0.6582", "40"],
            ["FALL",        "0.7627", "0.7759", "0.7692", "58"],
            ["accuracy",    "",       "",       "0.7245", "98"],
            ["macro avg",   "0.7147", "0.7129", "0.7137", "98"],
            ["weighted avg","0.7235", "0.7245", "0.7239", "98"],
        ],
        col_widths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, PAGE_W - 12.5 * cm],
    ),
    sp(4),
    Paragraph(
        "F1 macro held-out = 0.7137  (baseline 3-classes: 0.4404, melhoria de +0.2733)\n"
        "FALL recall held-out = 0.7759  (meta > 0.50 — atingida)",
        ok_style,
    ),
    sp(6),
]

story += subsection("2.7 Latencia ONNX")
story += [
    make_table(
        ["Metrica", "Valor"],
        [
            ["Tamanho do modelo ONNX", "181,0 KB"],
            ["Latencia por janela (CPU, batch=1)", "~0,10 ms"],
            ["Inferencias por segundo (max teorico)", "~9.574"],
            ["Gargalo real de FPS na Pi 5", "YOLO pose (~350-460 ms/frame) — nao a GRU"],
        ],
        col_widths=[8 * cm, PAGE_W - 8 * cm],
    ),
    sp(8),
]

story += subsection("2.8 Sintese — pontos fortes e fracos do estado atual")
story += [
    make_table(
        ["Pontos fortes", "Pontos fracos"],
        [
            ["Metas offline batidas: test F1=0.836, held-out F1=0.714, FALL recall=0.776",
             "source_weights calculado mas nao usado — FallVision domina o treino sem correcao"],
            ["Latencia irrelevante perto do gargalo real (YOLO)",
             "Sem features de dinamica/velocidade explicitas — modelo so ve posicao por frame"],
            ["Justificativa clinica solida para a unificacao 2-classes",
             "Datasets publicos de queda sub-representam ADL 'parado no chao' por segundos"],
            ["Pipeline de dados sem leakage (split por clip_id/group_id)",
             "analysis.ipynb do bench de campo estava desatualizado (ver Secao 3)"],
        ],
        col_widths=[PAGE_W / 2, PAGE_W / 2],
    ),
    PageBreak(),
]

# ================================================================================
# PARTE 3 — DIAGNOSTICO DE CAMPO
# ================================================================================
story += section("3. Diagnostico de Campo — fall-classifier-bench")

story += [
    p("O <code>fall-classifier-bench</code> roda o pipeline completo "
      "(captura -> YOLO pose -> GRU) fora da arquitetura multi-processo do "
      "<code>vigia/fall-detection</code>, isolando o classificador para validacao. "
      "Uma campanha de <b>49 testes encenados</b> (<code>teste_11_07_02..50</code>, "
      "gravados em 2026-07-11 e 2026-07-18) cobriu 15 cenarios de queda (todos os "
      "angulos de camera) e 34 cenarios de ADL controlados. O ground truth por "
      "cenario foi levantado nesta sessao e cruzado com os CSVs de predicao ja "
      "gravados (script <code>eval_scenarios.py</code>, leitura offline, sem nova captura)."),
    sp(6),
]

story += subsection("3.1 Resultado agregado (confirmacao atual: 2 predicoes FALL consecutivas)")
story += [
    make_table(
        ["Metrica", "Valor"],
        [
            ["Recall de queda (15 cenarios de queda encenada, todos os angulos)", "15/15 = 100%"],
            ["Falso alarme em ADL (34 cenarios controlados)", "26/34 = 76%"],
        ],
        col_widths=[PAGE_W - 3.5 * cm, 3.5 * cm],
    ),
    sp(6),
]

story += subsection("3.2 Falso alarme por cenario de ADL")
story += [
    make_table(
        ["Cenario", "Alertou / Total"],
        [
            ["Deitando",                       "3/3"],
            ["Sentando",                       "3/3"],
            ["Agachando (pegando do chao)",     "3/3"],
            ["Agachando (pegando do banco)",    "3/3"],
            ["Duas pessoas andando",            "3/3"],
            ["Andando",                         "3/4"],
            ["Tomando banho",                   "2/3"],
            ["Vestindo",                        "2/3"],
            ["Varrer",                          "2/3"],
            ["Abracar",                         "1/3"],
            ["Tropeco",                         "1/3"],
        ],
        col_widths=[PAGE_W - 3.5 * cm, 3.5 * cm],
    ),
    sp(4),
    Paragraph(
        "Padrao claro: atividades que terminam com o corpo baixo/no chao disparam "
        "alerta quase sempre, mesmo controladas — enquanto cenarios mais 'em pe' tem "
        "falso alarme bem menor.",
        warn_style,
    ),
    sp(6),
]

story += subsection("3.3 Hipotese principal")
story += [
    p("<code>ALERT_PREDS_FALL=2</code> x <code>GRU_INTERVAL=0.5s</code> confirma um "
      "alerta com ~1s de classificacao sustentada como FALL. Assim que a pessoa fica "
      "parada numa pose baixa, a janela de 2s fica dominada por frames geometricamente "
      "parecidos com a classe FALLEN aprendida — e como FALLEN/PREFALL foram unificados "
      "em FALL (Secao 2.2), o modelo nao teve estimulo de treino para separar 'postura "
      "baixa alcancada com controle' de 'queda'. Datasets publicos de queda "
      "sub-representam ADL parado no chao por segundos (ver gap de dados, Secao 2.3)."),
    sp(6),
]

story += subsection("3.4 Mitigacao testada — ajuste do limiar de confirmacao")
story += [
    p("Recalculando <code>alert</code> offline a partir de <code>label</code>/"
      "<code>prob_fall</code> ja gravados (sem rodar o modelo de novo), variando "
      "quantas predicoes FALL consecutivas sao exigidas para confirmar (<code>confirm_n</code>):"),
    sp(4),
    make_table(
        ["confirm_n", "Recall FALL", "Falso alarme ADL"],
        [
            ["2 (atual)", "100%", "76%"],
            ["6",         "100%", "53%"],
            ["9",         "100%", "26%"],
            ["10",        "100%", "26%"],
            ["11",        "93%",  "21%"],
            ["15",        "60%",  "9%"],
            ["20",        "47%",  "3%"],
        ],
        col_widths=[3.5 * cm, 3.5 * cm, PAGE_W - 7 * cm],
    ),
    sp(4),
    Paragraph(
        "confirm_n=9 (~4,5s de confirmacao a GRU_INTERVAL=0,5s, vs. ~1s hoje) mantem "
        "recall de queda em 100% e derruba o falso-alarme de 76% para 26% — ganho "
        "expressivo so ajustando pos-processamento, sem retreinar. O trade-off "
        "(atraso adicional de ~3,5s na confirmacao) precisa ser validado como "
        "clinicamente aceitavel antes de adotar.",
        ok_style,
    ),
    sp(8),
]

story += subsection("3.5 Limitacoes do diagnostico")
story += [
    p("Os CSVs da campanha guardam so as predicoes agregadas por janela — nao os "
      "keypoints brutos nem video. Isso permite testar mudancas de pos-processamento "
      "(Secao 3.4) inteiramente offline, mas <b>nao</b> permite testar um modelo "
      "retreinado contra essas mesmas 49 gravacoes — um retreino precisa rodar sobre "
      "keypoints brutos das cenas, e esses nao foram salvos nesta campanha."),
    sp(6),
]

# ---------- 4. PLANO DE MELHORIA (resumo) ----------
story += section("4. Plano de Melhoria — resumo")
story += [
    make_table(
        ["Fase", "Descricao", "Status"],
        [
            ["1 - Avaliacao",  "scenario_labels.csv + eval_scenarios.py — formaliza o loop de avaliacao de campo", "Concluida"],
            ["2 - Pos-processamento", "Sweep de confirm_n sobre os 49 testes (Secao 3.4)", "Concluida"],
            ["3 - Dados",      "Auditar cobertura de ADL-baixa; ativar source_weights no treino", "Planejada"],
            ["4 - Features de dinamica", "Adicionar velocidade/aceleracao ao vetor de entrada", "Planejada"],
            ["5 - Protocolo YOLO", "Comparar v8n / v8s / yolo26s / v8n@320 (drift de pose estimator)", "Planejada"],
        ],
        col_widths=[3.5 * cm, PAGE_W - 6.5 * cm, 3 * cm],
    ),
    sp(4),
    pl("<i>Todas as fases de alteracao/retreino usam arquivos novos, sem editar os "
       "notebooks/scripts ativos (gru_2classes.ipynb, classifier.py, main.py, "
       "gru_data_prep.ipynb) — mantidos como referencia/baseline.</i>"),
    sp(16),
    HRFlowable(width="100%", thickness=1, color=BLUE, spaceAfter=6),
    Paragraph(
        "Projeto Final de Curso  |  Deteccao Dinamica de Quedas  |  2026",
        ParagraphStyle("footer", parent=styles["Normal"],
                       fontSize=8, textColor=colors.HexColor("#888888"), alignment=TA_CENTER),
    ),
]

# ── Build ─────────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    str(OUT_PATH),
    pagesize=A4,
    leftMargin=2 * cm, rightMargin=2 * cm,
    topMargin=2 * cm, bottomMargin=2 * cm,
    title="GRU - Fundamentos e Estado Atual",
    author="PFC 2026",
    subject="GRU Fall Detection - Fundamentos, Estado Atual e Diagnostico de Campo",
)
doc.build(story)
print(f"PDF gerado: {OUT_PATH.resolve()}  ({OUT_PATH.stat().st_size / 1e3:.1f} KB)")
