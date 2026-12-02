"""Tests for the temporal split."""

import pandas as pd
import pytest

from fraud_detection.config import SPLIT_STEPS
from fraud_detection.split import assign_split, check_no_time_overlap

RANGES = {"train": (1, 10), "val": (11, 15), "test": (16, 20)}


def test_assigns_each_step_to_its_range_inclusive() -> None:
    steps = pd.Series([1, 10, 11, 15, 16, 20])
    assert assign_split(steps, RANGES).tolist() == ["train", "train", "val", "val", "test", "test"]


def test_splits_are_chronological_and_disjoint() -> None:
    df = pd.DataFrame({"step": range(1, 21)})
    df["split"] = assign_split(df["step"], RANGES)
    check_no_time_overlap(df)  # does not raise
    bounds = df.groupby("split", observed=True)["step"].agg(["min", "max"])
    assert bounds.loc["train", "max"] < bounds.loc["val", "min"]
    assert bounds.loc["val", "max"] < bounds.loc["test", "min"]


def test_rejects_overlapping_ranges() -> None:
    with pytest.raises(ValueError, match="overlaps"):
        assign_split(pd.Series([1]), {"train": (1, 10), "val": (10, 15)})


def test_rejects_steps_outside_all_ranges() -> None:
    with pytest.raises(ValueError, match="not covered"):
        assign_split(pd.Series([21]), RANGES)


def test_project_split_covers_whole_paysim_range_in_order() -> None:
    ranges = list(SPLIT_STEPS.values())
    assert ranges[0][0] == 1 and ranges[-1][1] == 743
    for (_, last), (first, _) in zip(ranges[:-1], ranges[1:], strict=True):
        assert first == last + 1  # contiguous, no gaps, no overlap
    assert list(SPLIT_STEPS) == ["train", "val", "test", "drift"]
