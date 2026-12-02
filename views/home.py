"""Landing page: what the project is, how it works and how to use the app."""

import streamlit as st

from fraud_detection.dashboard import summarize_threshold
from fraud_detection.reasons import fmt_number
from views.common import DISCLAIMER, REPO_URL, TOTAL_PAYSIM_TRANSACTIONS, load_data

scores, queue, meta = load_data()
summary = summarize_threshold(
    scores["score"].to_numpy(), scores["isFraud"].to_numpy(), meta["threshold"],
    meta["test_days"], meta["cost_review"], meta["cost_missed_fraud"],
)
saving = 1 - summary.cost_per_day / summary.cost_no_model_per_day
lift = meta["test_pr_auc"] / scores["isFraud"].mean()

# --- Hero ---------------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">Projeto de Machine Learning · Portfolio</div>
  <div class="hero-title">Deteção de fraude explicável</div>
  <div class="lead">
    Um sistema que atribui a cada transação uma <b>pontuação de risco</b>, decide quantos
    alertas gerar com base em <b>custos</b> e explica cada alerta em <b>linguagem simples</b>,
    para que o analista saiba não só <i>o quê</i>, mas também <i>porquê</i>.
  </div>
  <span class="pill">{DISCLAIMER} Não representa clientes nem transações reais.</span>
</div>
""",
    unsafe_allow_html=True,
)
st.write("")
c1, c2, _ = st.columns([1.2, 1.1, 2.7])
with c1.container(key="cta"):
    st.page_link("views/queue.py", label="Abrir a fila de alertas",
                 icon=":material/arrow_forward:")
with c2.container(key="cta2"):
    st.page_link("views/config.py", label="Configurar o sistema", icon=":material/tune:")

# --- Key numbers --------------------------------------------------------------------------
st.markdown('<div class="section-title">Resultados em números</div>'
            '<div class="section-sub">No período de teste (3 dias que o modelo nunca viu), '
            'com o número de alertas que minimiza o custo total.</div>',
            unsafe_allow_html=True)
stats = [
    (f"{summary.recall:.0%}".replace("%", " %"), "das fraudes detetadas"),
    (f"−{saving:.0%}".replace("%", " %"), "de custo face a não ter sistema"),
    (f"{lift:.0f}×", f"melhor do que o acaso a ordenar o risco (PR-AUC {meta['test_pr_auc']:.2f})"),
    (f"{TOTAL_PAYSIM_TRANSACTIONS / 1e6:.1f} M".replace(".", ","),
     "transações analisadas no total"),
]
for col, (num, label) in zip(st.columns(4), stats, strict=True):
    col.markdown(f'<div class="stat"><div class="num">{num}</div>'
                 f'<div class="lbl">{label}</div></div>', unsafe_allow_html=True)

# --- How it works -------------------------------------------------------------------------
st.markdown('<div class="section-title">Como funciona</div>'
            '<div class="section-sub">Da transação ao alerta explicado, em quatro passos.</div>',
            unsafe_allow_html=True)
steps = [
    ("Os dados",
     "30 dias simulados de pagamentos móveis (PaySim). Antes de treinar, removi colunas que "
     "revelavam a resposta: um erro comum que dá resultados falsamente perfeitos."),
    ("A pontuação",
     "Um modelo LightGBM avalia cada transferência e levantamento: montante, hora, tipo e o "
     "comportamento da conta que recebe o dinheiro. O resultado é uma probabilidade de fraude."),
    ("O número de alertas",
     "Rever um alerta custa tempo; deixar escapar uma fraude custa dinheiro. O sistema escolhe "
     "quantos alertas gerar para minimizar o custo total, e a equipa pode ajustar."),
    ("A explicação",
     "Cada alerta vem com as razões principais, por exemplo “feita de madrugada” ou “montante "
     "21× acima do habitual para este destino”, calculadas com valores SHAP."),
]
for i, (col, (title, text)) in enumerate(zip(st.columns(4), steps, strict=True), 1):
    col.markdown(f'<div class="step"><div class="n">{i}</div><div class="t">{title}</div>'
                 f'<div class="d">{text}</div></div>', unsafe_allow_html=True)

# --- How to use the app -------------------------------------------------------------------
st.markdown('<div class="section-title">Como usar a aplicação</div>'
            '<div class="section-sub">Duas páginas, uma para cada papel na equipa.</div>',
            unsafe_allow_html=True)
a, b = st.columns(2, gap="medium")
with a.container(border=True):
    st.markdown(
        '<div class="card-t">Fila de alertas · para o analista</div>'
        '<div class="card-d">Vê os alertas de cada dia, ordenados do mais para o menos '
        'arriscado. Abre um alerta para ler porque foi assinalado e decide se é fraude. '
        'A resposta real é revelada a seguir, para veres quantas acertas.</div>',
        unsafe_allow_html=True)
    st.page_link("views/queue.py", label="Abrir a fila de alertas",
                 icon=":material/arrow_forward:")
with b.container(border=True):
    st.markdown(
        '<div class="card-t">Configuração · para quem gere a equipa</div>'
        '<div class="card-d">Escolhe quantos alertas a equipa consegue rever por dia e vê, '
        'em tempo real, quantas fraudes são apanhadas, quantos alertas são falsos e quanto '
        'custa cada opção.</div>',
        unsafe_allow_html=True)
    st.page_link("views/config.py", label="Configurar o sistema",
                 icon=":material/arrow_forward:")

# --- Rigour and limitations ---------------------------------------------------------------
st.markdown('<div class="section-title">Rigor e limitações</div>', unsafe_allow_html=True)
r1, r2, r3 = st.columns(3, gap="medium")
r1.markdown(
    '<div class="note"><b>Avaliação honesta.</b> Treino no passado, teste no futuro: os dados '
    'foram divididos por tempo e o teste foi usado uma única vez, no fim.</div>',
    unsafe_allow_html=True)
r2.markdown(
    '<div class="note"><b>Sem atalhos.</b> No PaySim, quase todas as fraudes esvaziam a '
    'conta de origem. Uma regra simples apanharia 98 %, por isso o modelo foi treinado '
    'sem essa informação, para aprender padrões mais realistas.</div>',
    unsafe_allow_html=True)
r3.markdown(
    '<div class="note"><b>Dados sintéticos.</b> As fraudes do simulador são muito regulares. '
    'Os números mostram que o método funciona, não o desempenho esperado com dados '
    'reais.</div>',
    unsafe_allow_html=True)
st.write("")
st.caption(f"Código, análise e resultados completos: [{REPO_URL}]({REPO_URL}) · "
           f"{fmt_number(len(scores))} transações no período de teste.")
