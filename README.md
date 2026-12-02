# Deteção de fraude em transações financeiras

> 🚧 Projeto em construção. Este README será completado na etapa final.

Modelo que atribui a cada transação uma **pontuação de risco de fraude** e **explica cada alerta**: indica as razões pelas quais a transação foi assinalada. O modelo é complementado por um dashboard Streamlit para analistas de fraude, com uma fila de alertas e um limiar de decisão ajustável.

**Dados sintéticos (PaySim). Demonstração técnica.**

## Dados

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), um dataset sintético de pagamentos móveis com cerca de 6,3 milhões de transações e uma percentagem muito baixa de fraudes. Por questões de tamanho e de licença, os dados **não estão no repositório**. Descarrega o CSV do Kaggle e coloca-o em:

```
data/raw/PS_20174392719_1491204439457_log.csv
```

## Estrutura

```
data/raw/            dados originais (fora do Git)
data/processed/      dados intermédios (fora do Git)
notebooks/           análise exploratória
src/fraud_detection/ código do projeto (features, modelos, avaliação)
models/              modelos treinados
reports/             resultados e figuras
tests/               testes automáticos (pytest)
app.py               dashboard Streamlit
```

## Como correr localmente

Requer o [uv](https://docs.astral.sh/uv/).

```bash
uv sync                          # cria o ambiente e instala as versões fixadas em uv.lock
uv run pytest                    # corre os testes
uv run streamlit run app.py      # abre o dashboard
```
