# Seleção de modelos (conjunto de validação)

Gerado por `python -m fraud_detection.train`. Melhor resultado por combinação; todas as corridas estão em `model_selection.csv`. O conjunto de teste não é usado aqui.

| Features | Modelo | Desequilíbrio | PR-AUC val | ROC-AUC val | Parâmetros |
|---|---|---|---|---|---|
| full | lgbm | balanced | 1.0000 | 1.0000 | `{"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_lambda": 1.0, "n_estimators": 13}` |
| full | lgbm | none | 0.9996 | 1.0000 | `{"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_lambda": 1.0, "n_estimators": 100}` |
| full | lgbm | undersample | 0.9995 | 1.0000 | `{"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_lambda": 1.0, "n_estimators": 784}` |
| full | logreg | undersample | 0.9987 | 0.9990 | `{"C": 1.0}` |
| full | logreg | balanced | 0.9987 | 0.9993 | `{"C": 0.01}` |
| full | logreg | none | 0.9983 | 0.9987 | `{"C": 0.01}` |
| full | rule | - | 0.9835 | 0.9917 | `{}` |
| no_balance | lgbm | none | 0.3969 | 0.9378 | `{"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100, "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 1.0, "reg_lambda": 5.0, "n_estimators": 74}` |
| no_balance | lgbm | balanced | 0.3533 | 0.9375 | `{"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_lambda": 1.0, "n_estimators": 205}` |
| no_balance | lgbm | undersample | 0.2993 | 0.9361 | `{"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_lambda": 1.0, "n_estimators": 66}` |
| no_balance | logreg | balanced | 0.2855 | 0.8946 | `{"C": 1.0}` |
| no_balance | logreg | undersample | 0.2734 | 0.8908 | `{"C": 1.0}` |
| no_balance | logreg | none | 0.1901 | 0.8785 | `{"C": 1.0}` |
