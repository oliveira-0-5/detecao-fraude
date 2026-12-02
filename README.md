# Deteção de fraude explicável em pagamentos móveis

Modelo que atribui a cada transação uma **pontuação de risco de fraude** e **explica cada alerta** em linguagem simples ("Feita de madrugada", "Montante 21× acima do que esta conta de destino costuma receber"). É acompanhado de um dashboard para analistas de fraude, com uma fila de alertas e um limiar ajustável que mostra, em tempo real, o custo operacional de cada escolha.

**Demo:** [detecao-fraude.streamlit.app](https://detecao-fraude.streamlit.app/)

> ⚠️ **Dados sintéticos (PaySim). Demonstração técnica.** Não representa clientes nem transações reais.

![Dashboard](reports/figures/12_dashboard.png)

## Em resumo

- **Leakage encontrado e removido.** Os saldos da conta de destino e `isFlaggedFraud` revelam a resposta. Sem esta limpeza, qualquer modelo teria métricas quase perfeitas.
- **O dataset é "fácil demais".** Uma regra de uma linha ("a transação esvazia a conta") apanha 97,7 % das fraudes com 100 % de precisão. Por isso, o modelo principal é treinado **sem as features de saldo da origem**, para aprender padrões que não dependem deste atalho do simulador.
- **Resultado (teste temporal, avaliado uma única vez):** o LightGBM tem PR-AUC **0,46** (IC 95 %: 0,43–0,50), contra 0,34 da regressão logística e 0,0016 do acaso. No limiar que minimiza o custo, apanha **80 % das fraudes** e reduz o custo estimado em **63 %** face a não ter modelo.
- **O limiar é uma decisão de negócio, não 0,5.** É escolhido para minimizar o custo de rever alertas mais o custo das fraudes não detetadas. O dashboard deixa explorar este compromisso.

## 1. Problema

Uma equipa de fraude não consegue rever todas as transações. Precisa de:
1. uma **pontuação** que ordene as transações por risco;
2. um **limiar** que decida quantos alertas gerar, equilibrando o custo de rever alertas com o custo das fraudes que escapam;
3. uma **explicação** de cada alerta, para o analista decidir depressa e para o sistema ser auditável.

## 2. Dados

O [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) simula 30 dias de pagamentos móveis: 6,36 M de transações, das quais 0,13 % são fraude. Cada `step` corresponde a 1 hora. A análise completa está no notebook [01_eda.ipynb](notebooks/01_eda.ipynb).

**O que encontrei:**
- **Só há fraude em `TRANSFER` e `CASH_OUT`.** O modelo trabalha só com estes dois tipos (2,8 M de transações).
- **Não há histórico das contas de origem:** 99,9 % aparecem uma única vez. Já as contas de destino repetem-se, e é daí que saem as features de comportamento.
- **Drift temporal forte.** As fraudes são constantes (cerca de 270 por dia), mas o volume de transações legítimas cai quase a zero a partir do dia 17. A taxa de fraude salta de 0,07 % para 1–3 %.

### Leakage encontrado e o que decidi

| Coluna / sinal | Problema | Decisão |
|---|---|---|
| `isFlaggedFraud` | Resultado de uma regra existente. Só marca 16 transações, todas fraude: é uma segunda versão do rótulo. | Excluída |
| `oldbalanceDest`, `newbalanceDest` | Em ~50 % das fraudes o destino fica com saldo 0 antes *e* depois de receber dinheiro (0,06 % nas legítimas). É um bug do simulador, e o banco de origem nem conhece este saldo. | Excluídas |
| `newbalanceOrig` e o erro de saldo da origem | Só existem *depois* da transação. O seu poder vem de incoerências do simulador. | Excluídos |
| Par TRANSFER → CASH_OUT no mesmo step | Usaria transações posteriores dentro da mesma hora. | Não usado |
| `step` absoluto | O modelo aprenderia que "fim do mês = fraude". | Usado só para dividir os dados |

![Padrões de saldo](reports/figures/03_padroes_saldo.png)

## 3. Abordagem

**Divisão temporal, não aleatória.** O modelo é usado em transações futuras: aprende com o passado e é avaliado no futuro. Uma divisão aleatória deixaria passar informação do futuro para o treino através das features de histórico e esconderia o drift. Usei só os dias com volume estável:

| Conjunto | Dias | Transações | Fraudes |
|---|---|---|---|
| Treino | 0–10 | 1,58 M | 2 981 |
| Validação | 11–13 | 0,51 M | 786 |
| Teste | 14–16 | 0,52 M | 822 |
| Teste de stress ao drift | 17–30 | 0,15 M | 3 624 |

**Features ([features.py](src/fraud_detection/features.py)):** todas usam só informação disponível no momento da transação.
- **Da própria transação:** tipo, hora do dia, montante (em log).
- **Do saldo da origem antes da transação:** rácio montante/saldo, "esvazia a conta". Estas ficam de fora no modelo principal (ver abaixo).
- **Histórico da conta de destino, só com steps anteriores:** número de transações recebidas (no total e nas últimas 24h), horas desde a última receção, e quanto o montante se afasta da média que esse destino costuma receber.
- **Verificação contra o futuro:** há testes que removem ou adulteram todos os dados posteriores a um momento e confirmam que nenhuma feature anterior muda. O mesmo teste foi corrido sobre os 2,1 M de transações reais.

**Modelos ([models.py](src/fraud_detection/models.py), [train.py](src/fraud_detection/train.py)):**
- **Baseline de regra:** "esvazia a conta".
- **Regressão logística:** hora em one-hot, imputação com indicador de valor em falta, normalização.
- **LightGBM:** número de árvores escolhido por *early stopping*, e pesquisa aleatória de 15 configurações na validação.
- **Desequilíbrio de classes:** comparei não fazer nada, `class_weight="balanced"` e undersampling de 1:10.
  - Na regressão logística ganhou `balanced`.
  - No LightGBM ganhou **não fazer nada**: o undersampling deita fora 99 % das transações legítimas.
  - Não usei SMOTE, porque interpolar fraudes cria transações impossíveis, como contas "meio esvaziadas" ou horas fracionárias.
- **Dois conjuntos de features:**
  - **`full`:** todas as features.
  - **`no_balance`:** sem as features de saldo da origem. É o **modelo principal**. Com as features de saldo, o problema é resolvido pela regra e o modelo não aprende nada que sirva fora do PaySim.

**Avaliação ([evaluate.py](src/fraud_detection/evaluate.py)):**
- **Métricas:**
  - PR-AUC com intervalo de confiança por bootstrap;
  - recall com precisão fixa de 90 % e de 50 %;
  - precisão, recall, alertas por dia e custo por dia no limiar escolhido.
- **Calibração:** Platt scaling, ajustado na validação.
- **Escolha do limiar com base em custos:**
  - rever um alerta custa **5 €** (10 minutos de um analista a cerca de 30 €/h);
  - uma fraude não detetada custa **500 €**.
  - O limiar escolhido é o que minimiza `5 € × alertas + 500 € × fraudes não detetadas` na **validação**.
- **Avaliação final única:** o teste só foi usado no fim, uma vez. O script recusa-se a correr uma segunda vez.

## 4. Resultados

Os resultados completos estão em [reports/resultados.md](reports/resultados.md). Tabela do conjunto de teste:

| Modelo | PR-AUC [IC 95 %] | Recall @ precisão 90 % | Precisão | Recall | Alertas/dia | Custo/dia |
|---|---|---|---|---|---|---|
| **LightGBM (sem saldo)** — principal | **0,461** [0,428–0,495] | 30,9 % | 4,7 % | **80,3 %** | 4 652 | **50 262 €** |
| Regressão logística (sem saldo) | 0,337 [0,302–0,369] | 22,0 % | 3,0 % | 64,5 % | 5 955 | 78 440 € |
| *Regra: esvazia a conta* | *0,977* | *97,7 %* | *100 %* | *97,7 %* | *268* | *4 505 €* |
| *LightGBM (todas as features)* | *1,000* | *100 %* | *100 %* | *99,8 %* | *273* | *1 700 €* |
| Sem modelo (nunca alertar) | — | — | — | 0 % | 0 | 137 000 € |

*As linhas em itálico são o **limite superior** que o simulador permite. Não representam o desempenho esperado em dados reais.*

![Curvas PR](reports/figures/06_curvas_pr_teste.png)

### Escolha do limiar

![Custo vs limiar](reports/figures/07_custo_vs_limiar.png)

- **Limiar ótimo:** com custos de 100:1, o custo mínimo está num limiar de probabilidade de **0,32 %**. Dá um sistema de "rede larga": 80 % das fraudes apanhadas, mas só 5 % dos alertas são fraude.
- **Se a equipa não conseguir rever cerca de 4 650 alertas por dia:** com um rácio de 20:1, o limiar sobe para 14 %. Ficam cerca de 130 alertas por dia, com 82 % de precisão e 39 % de recall.
- **O limiar transferiu bem** da validação para o teste: a precisão e o recall ficaram quase iguais.

### Calibração

O Platt scaling corrigiu a sobrestimação na zona de risco baixo, onde estão 99 % das transações. No topo da escala, porém, é conservador: prevê cerca de 0,73 em casos que são fraude 98 % das vezes. Por isso o Brier global não melhorou. Não troquei de método depois de ver o teste, porque isso seria usar o teste para escolher. Fica como próximo passo.

![Calibração](reports/figures/08_calibracao.png)

### Drift (dias 17–30)

Com a prevalência 15 vezes maior, o **recall manteve-se** (81 % no mesmo limiar): o modelo continua a reconhecer as fraudes. As probabilidades, porém, deixam de estar calibradas. Em produção, isto pede monitorização da prevalência e recalibração periódica.

## 5. Explicabilidade

Os detalhes estão em [reports/explicabilidade.md](reports/explicabilidade.md).
- **Valores SHAP:** são calculados com o `TreeExplainer` sobre a pontuação do LightGBM, em log-odds. A soma das contribuições reproduz exatamente a pontuação do modelo, e há um teste que o verifica.
- **Razões em português:** cada frase ([reasons.py](src/fraud_detection/reasons.py)) é construída a partir do **valor** da feature (o que é verdade na transação) e do **sinal** do SHAP (se isso subiu ou desceu o risco). Assim, o texto nunca contradiz o modelo.

![Importância global](reports/figures/09_shap_importancia_global.png)

**Exemplo:** um alerta com probabilidade de 96,7 %, que era de facto fraude.
1. Feita de madrugada (4h), quando há pouca atividade legítima
2. Montante elevado (4 896 179,38)
3. Levantamento de dinheiro (CASH_OUT)
4. Montante 21,2× acima da média que esta conta de destino costuma receber
5. A conta de destino recebeu dinheiro pela última vez há 32 horas

**Uma nota honesta:** a feature "Atividade do destino (24h)" tem importância SHAP zero. Não é por falta de informação, é por ser redundante com "Horas desde a última receção". A importância SHAP mede o que o modelo *usa*, não o valor de cada feature isolada.

## 6. Dashboard

O ponto de entrada é [app.py](app.py) e as páginas estão em [views/](views/). Corre sobre os 3 dias de teste e tem três páginas:
- **Início:** explica o projeto e a aplicação a quem chega sem contexto. Tem os resultados principais, "como funciona" em 4 passos, como usar cada página e as limitações.
- **Fila de alertas** (o trabalho do analista):
  - os alertas do dia, ordenados por risco (alto, médio ou baixo);
  - ao clicar num alerta, aparecem as razões em linguagem simples, com a força de cada uma ("forte", "moderado", "ligeiro"), e o que baixa o risco;
  - o analista confirma "fraude" ou "falso alerta", e só então a resposta do dataset é revelada.
- **Configuração** (a decisão de gestão):
  - a pergunta é *"quantos alertas consegue a equipa rever por dia?"*, e não uma probabilidade abstrata;
  - mostra em tempo real as fraudes apanhadas, quantos alertas são mesmo fraude e o custo estimado;
  - o ★ marca o ponto de custo mínimo, escolhido na validação, e os custos são editáveis.

| Início | Configuração |
|---|---|
| ![Início](reports/figures/12_dashboard_inicio.png) | ![Configuração](reports/figures/13_dashboard_configuracao.png) |

- **Leve por construção:** os valores SHAP são pré-calculados ([export_app_data.py](src/fraud_detection/export_app_data.py)). A app só lê 3,8 MB de ficheiros Parquet, sem carregar o modelo nem o SHAP, por isso cabe facilmente no limite de cerca de 1 GB do Streamlit Community Cloud.

## 7. Limitações

- **Dados sintéticos.** O gerador do PaySim cria fraudes com padrões muito regulares: esvaziam a conta, são fatias de 10 M, ocorrem a ritmo constante a qualquer hora. Mesmo sem as features de saldo, a hora do dia é um sinal mais forte do que seria na realidade. **Nenhum número deste projeto deve ser lido como desempenho esperado em produção.**
- **Pouco histórico.** Não há histórico das contas de origem, por isso não é possível modelar "comportamento habitual do cliente", que em fraude real é central.
- **Período curto.** O treino cobre só 11 dias e a validação e o teste 3 dias cada. Os intervalos de confiança são largos (PR-AUC entre 0,43 e 0,50).
- **Drift.** A prevalência muda 15 vezes dentro do mês e a calibração não acompanha.
- **Custos simplificados.** Usei valores fixos de 5 € e 500 €, em vez de custos dependentes do montante ou da capacidade da equipa. A tabela de sensibilidade em [resultados.md](reports/resultados.md) mostra o efeito de outros valores.
- **Calibração imperfeita no topo da escala:** ver a secção 4.

## 8. Próximos passos

- Comparar Platt, isotónica e *beta calibration* num conjunto de calibração separado.
- Usar custos dependentes do montante e um limite de capacidade de revisão (alertas por dia).
- Validação temporal com várias janelas (*rolling origin*), para estimar melhor a variância.
- Remover features redundantes (`dest_count_24h`) e testar features de rede, como contas de destino ligadas a várias origens.
- Monitorização em produção: prevalência, taxa de alertas, drift das features e recalibração periódica.
- Validar a abordagem num dataset real (por exemplo, IEEE-CIS Fraud Detection).

## 9. Model card

| | |
|---|---|
| **Modelo** | LightGBM (classificação binária) com calibração de Platt. 7 features, sem features de saldo da origem. |
| **Versão / data** | v0.1, dezembro de 2026. Seed 42, dependências fixadas em `uv.lock`. |
| **Uso previsto** | Ordenar transações TRANSFER/CASH_OUT por risco e **priorizar** a revisão por analistas humanos, com uma explicação por alerta. Demonstração técnica e de portfolio. |
| **Fora de âmbito** | Bloquear transações ou tomar decisões automáticas sobre clientes; qualquer uso com dados reais sem retreino, validação e revisão de risco; outros tipos de transação (PAYMENT, CASH_IN, DEBIT). |
| **Dados de treino** | PaySim (sintético), dias 0–10, 1,58 M de transações, 0,19 % de fraude. |
| **Avaliação** | Teste temporal (dias 14–16), avaliado uma vez: PR-AUC 0,46, recall de 80 % com 4,7 % de precisão no limiar de custo mínimo. Teste de stress ao drift: recall de 81 %. |
| **Riscos** | **Falsos negativos:** fraudes com padrões novos escapam, e o modelo só conhece os padrões do simulador. **Falsos positivos:** clientes legítimos com transações grandes de madrugada ou para destinos novos são assinalados mais vezes. Num sistema real seria preciso verificar se isto afeta desproporcionalmente algum grupo de clientes. **Excesso de confiança:** métricas em dados sintéticos podem dar uma falsa sensação de robustez. |
| **Mitigações** | Decisão final sempre de um humano. Explicação de cada alerta. Limiar baseado em custos explícitos e ajustável. Monitorizar prevalência e calibração, e recalibrar periodicamente. |

## Como correr localmente

São precisos o [uv](https://docs.astral.sh/uv/) e o CSV do PaySim descarregado do [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), colocado em `data/raw/PS_20174392719_1491204439457_log.csv`.

**Só o dashboard:** os dados da app já estão no repositório.
```bash
uv sync
uv run streamlit run app.py
```

**Pipeline completo, de ponta a ponta** (cerca de 10 minutos):
```bash
uv sync
uv run python -m fraud_detection.build_features   # features + divisão temporal
uv run python -m fraud_detection.train            # seleção de modelos (só validação)
uv run python -m fraud_detection.evaluate         # calibração + limiar (só validação)
uv run python -m fraud_detection.evaluate --final # teste, UMA vez (apagar reports/test_metrics.json para repetir o estudo)
uv run python -m fraud_detection.explain_report   # SHAP global e local
uv run python -m fraud_detection.export_app_data  # ficheiros do dashboard
uv run pytest                                     # 50 testes
```

**Reprodutibilidade:** a seed é fixa (42), o LightGBM corre em modo determinístico e as versões estão fixadas em `uv.lock`. Duas corridas completas da seleção de modelos deram exatamente os mesmos números.

## Estrutura

```
app.py                    dashboard Streamlit (navegação)
views/                    páginas: início, fila de alertas, configuração
.streamlit/config.toml    tema do dashboard
app_data/                 dados pré-calculados do dashboard (3,8 MB)
notebooks/01_eda.ipynb    análise exploratória e auditoria de leakage
src/fraud_detection/
  config.py               caminhos, seed, divisão temporal, custos
  data.py                 leitura do CSV com tipos de dados ajustados
  features.py             features sem informação do futuro
  split.py                divisão temporal
  models.py               regra, regressão logística, LightGBM, calibração
  train.py                seleção de modelos na validação
  evaluation.py           métricas, curva de custo, bootstrap
  evaluate.py             limiar, calibração, avaliação final única
  explain.py / reasons.py SHAP e razões em português
  dashboard.py            lógica do slider (testada contra evaluation.py)
reports/                  resultados.md, explicabilidade.md, figuras
tests/                    testes de features, divisão, custos, SHAP, app
```
