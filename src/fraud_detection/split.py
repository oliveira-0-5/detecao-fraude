"""Temporal train/validation/test split by ``step``.

Why temporal and not random: the model will be used on *future* transactions.
A random split mixes hours, so the model is trained on transactions that happen
after some of the ones it is evaluated on. With account-history features this
leaks the future (the history of a test transaction would include training rows
from later hours), and it hides drift. Splitting by time reproduces how the model
is actually deployed: learn from the past, predict the future.
"""

import pandas as pd

from fraud_detection.config import SPLIT_STEPS, TIME_COL


def assign_split(
    steps: pd.Series, split_steps: dict[str, tuple[int, int]] = SPLIT_STEPS
) -> pd.Series:
    """Map each step to the name of its split.

    Args:
        steps: Series of ``step`` values.
        split_steps: Inclusive ``(first_step, last_step)`` per split. Ranges must
            not overlap and must be listed in chronological order.

    Returns:
        Categorical Series with the split name, aligned with ``steps``.

    Raises:
        ValueError: If ranges overlap/are unordered or a step falls outside them.
    """
    _validate_ranges(split_steps)

    labels = pd.Series(pd.NA, index=steps.index, dtype="object")
    for name, (first, last) in split_steps.items():
        labels[steps.between(first, last)] = name

    if labels.isna().any():
        missing = steps[labels.isna()].unique()[:5]
        raise ValueError(f"Steps not covered by any split, e.g. {missing.tolist()}")

    return labels.astype(pd.CategoricalDtype(categories=list(split_steps), ordered=True))


def split_frame(df: pd.DataFrame, split_col: str = "split") -> dict[str, pd.DataFrame]:
    """Return one DataFrame per split, keeping chronological order of splits."""
    return {
        name: df[df[split_col] == name]
        for name in df[split_col].cat.categories
    }


def _validate_ranges(split_steps: dict[str, tuple[int, int]]) -> None:
    previous_last = None
    for name, (first, last) in split_steps.items():
        if first > last:
            raise ValueError(f"Split '{name}' has first step {first} > last step {last}")
        if previous_last is not None and first <= previous_last:
            raise ValueError(f"Split '{name}' overlaps or precedes the previous split")
        previous_last = last


def check_no_time_overlap(df: pd.DataFrame, split_col: str = "split") -> None:
    """Assert every split ends strictly before the next one starts."""
    bounds = df.groupby(split_col, observed=True)[TIME_COL].agg(["min", "max"])
    for earlier, later in zip(bounds.index[:-1], bounds.index[1:], strict=True):
        if bounds.loc[earlier, "max"] >= bounds.loc[later, "min"]:
            raise AssertionError(f"Split '{earlier}' overlaps in time with '{later}'")
