"""Model selection on the validation set. The test set is never loaded here.

Steps, for each feature set ("full" and "no_balance"):
1. Rule baseline ("drains the account") - only meaningful for "full".
2. Logistic regression: 3 imbalance strategies x 2 values of C.
3. LightGBM with default parameters: 3 imbalance strategies.
4. LightGBM random search (N configs) with the best imbalance strategy.
The best logistic regression and the best LightGBM per feature set (by
validation PR-AUC) are saved to models/ for stage 5.

Selection metric: PR-AUC (average precision). It summarises precision vs recall
over all thresholds and, unlike ROC-AUC, is not inflated by the huge number of
easy legit rows. Caveat: early stopping and model selection both use the
validation set, so validation scores are slightly optimistic; the test set,
untouched until stage 5, gives the unbiased estimate.

Usage:
    uv run python -m fraud_detection.train
"""

import json
import time
from typing import Any

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection.config import FEATURES_FILE, MODELS_DIR, REPORTS_DIR, TARGET_COL
from fraud_detection.models import (
    FEATURE_SETS,
    LGBM_DEFAULTS,
    ImbalanceStrategy,
    lgbm_search_space,
    make_lgbm,
    make_logreg,
    rule_score,
    undersample,
)

N_SEARCH_CONFIGS: int = 15
EARLY_STOPPING_ROUNDS: int = 100
STRATEGIES: tuple[ImbalanceStrategy, ...] = ("none", "balanced", "undersample")
LOGREG_C: tuple[float, ...] = (0.01, 1.0)


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_FILE, filters=[("split", "==", name)])
    assert name != "test", "The test set must not be used for model selection."
    return df


def prepare_train(
    X: pd.DataFrame, y: pd.Series, strategy: ImbalanceStrategy
) -> tuple[pd.DataFrame, pd.Series, str | None]:
    """Apply the imbalance strategy: returns (X, y, class_weight)."""
    if strategy == "undersample":
        X, y = undersample(X, y)
        return X, y, None
    return X, y, ("balanced" if strategy == "balanced" else None)


def score(y_true: pd.Series, y_score: Any) -> dict[str, float]:
    return {
        "val_pr_auc": average_precision_score(y_true, y_score),
        "val_roc_auc": roc_auc_score(y_true, y_score),
    }


def fit_logreg(
    features: list[str], strategy: ImbalanceStrategy, C: float,
    train: pd.DataFrame, val: pd.DataFrame,
) -> tuple[Any, dict[str, Any]]:
    X, y, cw = prepare_train(train[features], train[TARGET_COL], strategy)
    model = make_logreg(features, C=C, class_weight=cw)
    start = time.perf_counter()
    model.fit(X, y)
    info = {"params": {"C": C}, "fit_seconds": time.perf_counter() - start}
    info |= score(val[TARGET_COL], model.predict_proba(val[features])[:, 1])
    return model, info


def fit_lgbm(
    features: list[str], strategy: ImbalanceStrategy, params: dict,
    train: pd.DataFrame, val: pd.DataFrame,
) -> tuple[Any, dict[str, Any]]:
    X, y, cw = prepare_train(train[features], train[TARGET_COL], strategy)
    model = make_lgbm(params, class_weight=cw)
    start = time.perf_counter()
    # Early stopping on validation PR-AUC picks the number of trees.
    model.fit(
        X, y,
        eval_X=(val[features],),
        eval_y=(val[TARGET_COL],),
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    info = {
        "params": {**LGBM_DEFAULTS, **params, "n_estimators": model.best_iteration_},
        "fit_seconds": time.perf_counter() - start,
    }
    info |= score(val[TARGET_COL], model.predict_proba(val[features])[:, 1])
    return model, info


def write_summary(table: pd.DataFrame) -> None:
    """Markdown summary: best validation PR-AUC per feature set / model / strategy."""
    best = (
        table.sort_values("val_pr_auc", ascending=False)
        .groupby(["feature_set", "model", "imbalance"], sort=False)
        .head(1)
        .sort_values(["feature_set", "model", "val_pr_auc"], ascending=[True, True, False])
    )
    lines = [
        "# Seleção de modelos (conjunto de validação)",
        "",
        "Gerado por `python -m fraud_detection.train`. Melhor resultado por combinação; "
        "todas as corridas estão em `model_selection.csv`. O conjunto de teste não é usado aqui.",
        "",
        "| Features | Modelo | Desequilíbrio | PR-AUC val | ROC-AUC val | Parâmetros |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in best.iterrows():
        lines.append(
            f"| {r.feature_set} | {r.model} | {r.imbalance} | {r.val_pr_auc:.4f} "
            f"| {r.val_roc_auc:.4f} | `{r.params}` |"
        )
    (REPORTS_DIR / "model_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    train, val = load_split("train"), load_split("val")
    print(f"train: {len(train):,} rows, {train[TARGET_COL].sum()} frauds | "
          f"val: {len(val):,} rows, {val[TARGET_COL].sum()} frauds")

    results: list[dict[str, Any]] = []
    best: dict[tuple[str, str], tuple[float, Any, dict]] = {}

    def record(model: Any, feature_set: str, kind: str, strategy: str, stage: str,
               info: dict) -> None:
        row = {"feature_set": feature_set, "model": kind, "imbalance": strategy,
               "stage": stage, **info}
        results.append(row)
        print(f"  {feature_set:<10} {kind:<8} {strategy:<11} {stage:<8} "
              f"PR-AUC={info['val_pr_auc']:.4f} ROC-AUC={info['val_roc_auc']:.4f} "
              f"({info['fit_seconds']:.0f}s)")
        key = (feature_set, kind)
        if model is not None and (key not in best or info["val_pr_auc"] > best[key][0]):
            best[key] = (info["val_pr_auc"], model, row)

    rule = score(val[TARGET_COL], rule_score(val))
    record(None, "full", "rule", "-", "baseline", {"params": {}, "fit_seconds": 0.0, **rule})

    for feature_set, features in FEATURE_SETS.items():
        print(f"\n=== Feature set: {feature_set} ({len(features)} features) ===")
        for strategy in STRATEGIES:
            for C in LOGREG_C:
                model, info = fit_logreg(features, strategy, C, train, val)
                record(model, feature_set, "logreg", strategy, "grid", info)

        lgbm_by_strategy: dict[str, float] = {}
        for strategy in STRATEGIES:
            model, info = fit_lgbm(features, strategy, {}, train, val)
            record(model, feature_set, "lgbm", strategy, "default", info)
            lgbm_by_strategy[strategy] = info["val_pr_auc"]

        best_strategy = max(lgbm_by_strategy, key=lgbm_by_strategy.__getitem__)
        print(f"  -> tuning LightGBM with imbalance strategy '{best_strategy}'")
        for params in lgbm_search_space(N_SEARCH_CONFIGS):
            model, info = fit_lgbm(features, best_strategy, params, train, val)
            record(model, feature_set, "lgbm", best_strategy, "search", info)

    MODELS_DIR.mkdir(exist_ok=True)
    selection = {}
    for (feature_set, kind), (_, model, row) in best.items():
        name = f"{kind}_{feature_set}"
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        selection[name] = {
            "feature_set": feature_set,
            "features": FEATURE_SETS[feature_set],
            "imbalance": row["imbalance"],
            "params": row["params"],
            "val_pr_auc": row["val_pr_auc"],
        }
    (MODELS_DIR / "selection.json").write_text(json.dumps(selection, indent=2, default=float))

    table = pd.DataFrame(results)
    table["params"] = table["params"].map(lambda p: json.dumps(p, default=float))
    table.to_csv(REPORTS_DIR / "model_selection.csv", index=False, float_format="%.5f")
    write_summary(table)
    print("\nBest per (feature set, model):")
    print(json.dumps(selection, indent=2, default=float))


if __name__ == "__main__":
    main()
