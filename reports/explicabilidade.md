# Explicabilidade (SHAP)

> Dados sintéticos (PaySim). Demonstração técnica. Gerado por `python -m fraud_detection.explain_report`.

Modelo: LightGBM sem features de saldo. Limiar de alerta: 0.0032 (probabilidade calibrada).

## Importância global

Média do valor absoluto do SHAP em 20 000 transações aleatórias do teste (log-odds):

| Feature | Média de \|SHAP\| |
|---|---|
| Montante vs. média do destino | 0.362 |
| Horas desde a última receção do destino | 0.306 |
| Tipo de transação | 0.263 |
| Montante | 0.207 |
| Hora do dia | 0.168 |
| Histórico do destino | 0.153 |
| Atividade do destino (24h) | 0.000 |

**Como ler:** o modelo baseia-se sobretudo no comportamento da conta de destino (quão invulgar é o montante para esse destino e há quanto tempo recebeu dinheiro), no tipo de transação, no montante e na hora. Nota: *Atividade do destino (24h)* tem importância 0 não por falta de informação, mas por ser **redundante** — "0 receções em 24h" equivale a "última receção há mais de 24h", e o LightGBM escolheu sempre *Horas desde a última receção*. Importância SHAP mede o que o modelo **usa**, não o valor de cada feature isolada. Candidata a remoção numa próxima iteração.

![Importância global](figures/09_shap_importancia_global.png)

![Beeswarm](figures/10_shap_beeswarm.png)

## Explicações locais: três alertas do teste

### Fraude com a pontuação mais alta

CASH_OUT de 4 896 179,38 às 4h (step 340) · **probabilidade de fraude: 96,7 %** · na realidade: fraude

**Porque foi assinalada:**

1. Feita de madrugada (4h), quando há pouca atividade legítima (+4.09)
2. Montante elevado (4 896 179,38) (+2.94)
3. Levantamento de dinheiro (CASH_OUT) (+2.85)
4. Montante 21,2× acima da média que esta conta de destino costuma receber (+1.09)
5. A conta de destino recebeu dinheiro pela última vez há 32 horas (+1.08)

### Fraude apanhada perto do limiar

CASH_OUT de 429 257,45 às 0h (step 408) · **probabilidade de fraude: 0,3 %** · na realidade: fraude

**Porque foi assinalada:**

1. Feita de madrugada (0h), quando há pouca atividade legítima (+2.12)
2. Levantamento de dinheiro (CASH_OUT) (+0.42)
3. A conta de destino recebeu dinheiro pela última vez há 86 horas (+0.21)
4. Montante elevado (429 257,45) (+0.05)
5. Conta de destino com pouco histórico (5 transações anteriores) (+0.03)

**O que reduziu o risco:**

- Montante 2,8× acima da média que esta conta de destino costuma receber (-0.25)

### Falso alerta com a pontuação mais alta

CASH_OUT de 2 623 051,23 às 19h (step 379) · **probabilidade de fraude: 83,5 %** · na realidade: legítima

**Porque foi assinalada:**

1. Montante elevado (2 623 051,23) (+4.81)
2. Levantamento de dinheiro (CASH_OUT) (+3.41)
3. Montante 21,0× acima da média que esta conta de destino costuma receber (+1.70)
4. A conta de destino recebeu dinheiro pela última vez há 72 horas (+0.60)

**O que reduziu o risco:**

- Conta de destino com histórico estabelecido (13 transações anteriores) (-0.28)
- Feita às 19h, em horário de atividade normal (-0.03)

![Exemplo local](figures/11_shap_exemplo_local.png)
