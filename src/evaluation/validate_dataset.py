"""Validate the published chronological split and its audit records."""
import pandas as pd

FEATURES = ["requested_cpu", "requested_ram", "priority", "scheduling_class"]
TARGET = "failed_within_60m"
EXPECTED = {"train": (3340, 126), "validation": (682, 20), "test": (717, 16)}
HOUR_US = 3_600_000_000


def validate(splits, audit, manifest):
    if set(audit["split"]) != set(EXPECTED):
        raise ValueError("Unexpected audit split names")
    if audit["row_id"].isna().any() or not audit["row_id"].is_unique:
        raise ValueError("Missing or duplicate audit row ID")
    if audit[["collection_id", "scheduled_at_us", "outcome_at_us"]].isna().any().any():
        raise ValueError("Missing audit collection or timing")
    if audit.groupby("collection_id")["split"].nunique().gt(1).any():
        raise ValueError("Collection crosses split boundaries")
    counts = {}
    previous_end = None
    cut1, cut2 = manifest["split_cutoffs_us"]
    starts = {"train": None, "validation": cut1, "test": cut2}
    stops = {"train": cut1, "validation": cut2, "test": None}
    audited_rows = 0
    for name, (expected_rows, expected_failures) in EXPECTED.items():
        frame = splits[name]
        if set(frame) != {"row_id", *FEATURES, TARGET}:
            raise ValueError(f"{name}: unexpected columns")
        if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
            raise ValueError(f"{name}: missing or duplicate row ID")
        if not frame[TARGET].isin([0, 1]).all():
            raise ValueError(f"{name}: invalid target")
        if (len(frame), int(frame[TARGET].sum())) != (expected_rows, expected_failures):
            raise ValueError(f"{name}: unexpected class counts")
        for feature in FEATURES:
            numeric = pd.to_numeric(frame[feature], errors="raise")
            if numeric.isin([float("inf"), -float("inf")]).any():
                raise ValueError(f"{name}: infinite {feature}")
        meta = audit[audit["split"].eq(name)].set_index("row_id")
        if set(meta.index) != set(frame["row_id"]):
            raise ValueError(f"{name}: split and audit keys differ")
        joined = meta.loc[frame["row_id"]]
        scheduled, outcome = joined["scheduled_at_us"], joined["outcome_at_us"]
        if not (outcome - scheduled).between(1, HOUR_US).all():
            raise ValueError(f"{name}: invalid outcome timing")
        expected_event = frame[TARGET].map({0: "FINISH", 1: "FAIL"})
        if joined["outcome_event"].tolist() != expected_event.tolist():
            raise ValueError(f"{name}: outcomes disagree with labels")
        if starts[name] is not None and scheduled.min() < starts[name]:
            raise ValueError(f"{name}: schedule starts before cutoff")
        if stops[name] is not None and outcome.max() >= stops[name]:
            raise ValueError(f"{name}: labels cross the next cutoff")
        if previous_end is not None and scheduled.min() <= previous_end:
            raise ValueError(f"{name}: schedules overlap the previous split")
        previous_end = scheduled.max()
        audited_rows += len(frame)
        counts[name] = {"rows": len(frame), "failures": expected_failures}
    if audited_rows != len(audit):
        raise ValueError("Audit contains extra rows")
    return counts
