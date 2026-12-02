# Resultados

> Dados sintéticos (PaySim). Demonstração técnica. Gerado por
> `python -m fraud_detection.evaluate --final` — o conjunto de teste foi avaliado **uma única vez**.

## Pressupostos de custo

- **Rever um alerta:** 5 € (≈ 10 minutos de um analista a ≈ 30 €/hora). Todos os alertas são revistos, verdadeiros ou falsos.
- **Fraude não detetada:** 500 € (valor fixo; os montantes do PaySim são sintéticos e inflacionados, por isso não uso o montante da transação).
- **Custo total** = 5 € × alertas + 500 € × fraudes não detetadas. O limiar de cada modelo é o que **minimiza este custo na validação**; é depois aplicado sem alterações ao teste.
- Com probabilidades calibradas, a teoria dá o limiar ótimo diretamente: alertar quando *p* × 500 > 5, ou seja, *p* > 0.010. O limiar empírico do modelo principal na validação foi **0.003**.

## Teste (dias 14–16, 524,875 transações, 822 fraudes)

| Modelo | PR-AUC [IC 95 %] | ROC-AUC | Recall @ P90 | Recall @ P50 | Limiar | Precisão | Recall | Alertas/dia | Custo/dia | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (sem saldo) | 0.461 [0.428–0.495] | 0.931 | 30.9% | 41.2% | 0.003 | 4.7% | 80.3% | 4,652 | 50,262 € | 0.00109 |
| Regressão logística (sem saldo) | 0.337 [0.302–0.369] | 0.888 | 22.0% | 30.5% | 0.006 | 3.0% | 64.5% | 5,955 | 78,440 € | 0.00119 |
| LightGBM (todas as features) | 1.000 [1.000–1.000] | 1.000 | 100.0% | 100.0% | 0.641 | 100.0% | 99.8% | 273 | 1,700 € | 0.00001 |
| Regressão logística (todas as features) | 0.999 [0.996–1.000] | 0.999 | 99.9% | 99.9% | 0.139 | 100.0% | 99.9% | 274 | 1,535 € | 0.00000 |
| Regra: esvazia a conta | 0.977 [0.965–0.987] | 0.988 | 97.7% | 97.7% | 1.000 | 100.0% | 97.7% | 268 | 4,505 € | — |

*Recall @ P90*: fração das fraudes apanhadas mantendo pelo menos 90 % de precisão (idem P50). *Brier*: erro quadrático médio das probabilidades calibradas (menor é melhor). Sem modelo (nunca alertar), o custo seria **137,000 €/dia**.

**Modelo principal: LightGBM (sem saldo).** Apanha **80%** das fraudes com **5%** de precisão, com ~4,652 alertas por dia, e reduz o custo para **50,262 €/dia** (63% menos do que não fazer nada).

![Curvas PR](figures/06_curvas_pr_teste.png)

### Leitura dos resultados

- **Com todas as features o problema é trivial**: a regra de uma linha "esvazia a conta" já tem 97,7 % de recall com 100 % de precisão. Os modelos `full` só acrescentam as fatias de 10 M do simulador. Estes números são um **limite superior** e refletem o gerador do PaySim, não um desempenho esperado em produção.
- **Sem as features de saldo** (o cenário realista, em que o fraudador não esvazia a conta), o LightGBM supera claramente a regressão logística (PR-AUC 0,46 vs 0,34, intervalos de confiança sem sobreposição) e é ~290× melhor do que o acaso.
- A PR-AUC no teste (0,46) é ligeiramente **superior** à da validação (0,40). Não é sinal de leakage: os intervalos de confiança sobrepõem-se ligeiramente e o teste tem outro conjunto de dias e de fraudes. Precisão e recall no limiar escolhido são praticamente iguais nos dois conjuntos, o que indica que o **limiar escolhido na validação transferiu bem**.
- **Trade-off operacional:** a 100:1, o custo ótimo é um sistema de "rede larga" (80 % de recall, ~4 650 alertas/dia, 5 % de precisão). Se a equipa não conseguir rever tantos alertas, a tabela de sensibilidade mostra a alternativa: a 20:1, ~130 alertas/dia com 82 % de precisão e 39 % de recall. É esta escolha que o slider do dashboard vai tornar visível.

## Validação (referência — usada para escolher limiar e calibração)

| Modelo | PR-AUC [IC 95 %] | ROC-AUC | Recall @ P90 | Recall @ P50 | Limiar | Precisão | Recall | Alertas/dia | Custo/dia | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (sem saldo) | 0.397 [0.363–0.429] | 0.938 | 24.0% | 37.9% | 0.003 | 4.4% | 79.8% | 4,723 | 50,113 € | 0.00116 |
| Regressão logística (sem saldo) | 0.285 [0.253–0.322] | 0.895 | 15.0% | 27.1% | 0.006 | 2.8% | 63.7% | 5,900 | 77,002 € | 0.00125 |
| LightGBM (todas as features) | 1.000 [1.000–1.000] | 1.000 | 100.0% | 100.0% | 0.641 | 100.0% | 100.0% | 262 | 1,310 € | 0.00000 |
| Regressão logística (todas as features) | 0.999 [0.996–1.000] | 0.999 | 99.9% | 99.9% | 0.139 | 100.0% | 99.9% | 262 | 1,475 € | 0.00001 |
| Regra: esvazia a conta | 0.983 [0.977–0.991] | 0.992 | 98.3% | 98.3% | 1.000 | 100.0% | 98.3% | 258 | 3,455 € | — |

![Custo vs limiar](figures/07_custo_vs_limiar.png)

## Sensibilidade aos pressupostos de custo (modelo principal, teste)

O limiar é re-escolhido na validação para cada custo de fraude não detetada; o custo de revisão fica em 5 €.

| Custo fraude não detetada | Rácio vs revisão | Limiar (validação) | Precisão | Recall | Alertas/dia | Custo/dia |
|---|---|---|---|---|---|---|
| 100 € | 20:1 | 0.1385 | 81.7% | 39.1% | 131 | 17,355 € |
| 250 € | 50:1 | 0.0107 | 9.7% | 68.7% | 1,947 | 31,152 € |
| 500 € | 100:1 | 0.0032 | 4.7% | 80.3% | 4,652 | 50,262 € |
| 1,000 € | 200:1 | 0.0023 | 4.4% | 80.7% | 5,005 | 78,027 € |
| 2,500 € | 500:1 | 0.0017 | 3.7% | 81.5% | 5,996 | 156,648 € |

## Calibração

![Calibração](figures/08_calibracao.png)

Brier do modelo principal no teste, antes → depois da calibração: 0.00105 → 0.00109.

- O LightGBM **sobrestimava** o risco (treinado com 0,19 % de fraude, avaliado com ~0,15 %). O Platt scaling (uma sigmoide sobre a pontuação, ajustada na validação) corrige a zona de risco baixo, onde estão 99 % das transações: aí a probabilidade média passa a coincidir com a taxa observada.
- No **topo** da escala, a sigmoide comprime demais: transações com probabilidade calibrada > 0,5 são fraude em ~98 % dos casos, mas o modelo diz ~0,73. Como o Brier é dominado por esses poucos casos, **no global não melhora**.
- O Platt é monótono: **não altera a ordenação**, por isso PR-AUC, ROC-AUC e o limiar escolhido por custo não são afetados. A probabilidade mostrada no dashboard deve ler-se como "pelo menos X %" no topo da fila.
- **Não troquei o método depois de ver o teste** (isso seria usar o teste para escolher). Próximo passo: comparar Platt, isotónica e *beta calibration* num conjunto de calibração separado.

## Teste de stress ao drift (dias 17–30, nunca usados para treino nem afinação)

O volume de transações legítimas cai quase a zero e a taxa de fraude sobe para 2.3%. Mesmos modelos e limiares:

| Modelo | PR-AUC [IC 95 %] | ROC-AUC | Recall @ P90 | Recall @ P50 | Limiar | Precisão | Recall | Alertas/dia | Custo/dia | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM (sem saldo) | 0.477 [0.460–0.495] | 0.929 | 15.4% | 32.8% | 0.003 | 28.6% | 81.2% | 737 | 28,081 € | 0.01774 |
| LightGBM (todas as features) | 1.000 [1.000–1.000] | 1.000 | 100.0% | 100.0% | 0.641 | 100.0% | 99.7% | 259 | 1,688 € | 0.00003 |
| Regra: esvazia a conta | 0.973 [0.968–0.978] | 0.986 | 97.2% | 97.2% | 1.000 | 100.0% | 97.2% | 252 | 4,844 € | — |

A PR-AUC depende da prevalência: com mais fraude, a precisão sobe para qualquer modelo, por isso estes números **não são comparáveis** diretamente com os do teste. O mais relevante é o **recall** no mesmo limiar, que mede se o modelo continua a reconhecer as fraudes quando a distribuição muda.

**Resultado:** o recall do modelo principal mantém-se (81 % vs 80 % no teste) com o mesmo limiar, por isso o modelo continua a reconhecer as fraudes. O que muda é a **calibração** (Brier 0,018 contra 0,001 no teste): com uma prevalência 15× maior, as probabilidades deixam de corresponder às taxas observadas. Em produção, isto pede monitorização da taxa de alertas e da prevalência, e recalibração periódica.
