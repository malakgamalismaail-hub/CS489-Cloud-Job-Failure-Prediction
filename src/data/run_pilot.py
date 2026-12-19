"""Run the CS489 trace pilot on EC2 using the assigned instance role."""
import hashlib
import io
import json
import os
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import boto3
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BUCKET = "cs489project"
RAW = "raw/job_jyXkkf_MrdG81Vsle2jwMXMzeJYF.csv"
SHA = "46fde37ed85973b25fb93c1c5a710bb82ba706272d2973847c8665db60f4d0f8"
HOUR = 3_600_000_000
FEATURES = ["requested_cpu", "requested_ram", "priority", "scheduling_class"]
TARGET = "failed_within_60m"
SPLITS = ("train", "validation", "test")


def label(raw, extract_hours=6):
    keys = ["collection_id", "instance_index"]
    clean = raw.drop_duplicates()
    if clean[keys + ["event_time_us", "event_code"]].isna().any().any():
        raise ValueError("Missing event identity, timestamp, or code")
    if not clean.event_code.isin(range(11)).all() or not clean.collection_type.eq(0).all():
        raise ValueError("Expected v3 job task events")
    if not clean.event_time_us.between(0, extract_hours * HOUR - 1).all():
        raise ValueError("Timestamp outside the declared extract window")
    records, exclusions = [], Counter()
    ordered = clean.sort_values("event_time_us", kind="stable")
    for (collection, instance), events in ordered.groupby(keys, sort=False):
        first = events.iloc[0]
        schedules = events[events.event_code.eq(3)]
        terminals = events[events.event_code.isin([4, 5, 6, 7, 8])]
        if first.event_code != 0:
            exclusions["missing_submission"] += 1
            continue
        if schedules.empty:
            exclusions["no_schedule"] += 1
            continue
        schedule = schedules.iloc[0]
        start = int(schedule.event_time_us)
        if not HOUR <= start < (extract_hours - 1) * HOUR:
            exclusions["outside_prediction_window"] += 1
            continue
        if terminals.empty or int(terminals.iloc[0].event_time_us) > start + HOUR:
            exclusions["deferred_without_explicit_terminal_in_hour"] += 1
            continue
        terminal = terminals.iloc[0]
        end = int(terminal.event_time_us)
        relevant = events[events.event_time_us.le(end)]
        identity = ["event_time_us", "event_code"]
        if (
            int(first.event_time_us) >= start or end <= start
            or relevant.duplicated(identity).any()
            or relevant.event_code.eq(0).sum() != 1
            or relevant.event_code.eq(3).sum() != 1
            or relevant.event_code.isin([4, 5, 6, 7, 8]).sum() != 1
            or not relevant.missing_type.fillna(0).eq(0).all()
        ):
            exclusions["ambiguous_history"] += 1
            continue
        if terminal.event_code not in (5, 6):
            exclusions[f"competing_event_{int(terminal.event_code)}"] += 1
            continue
        records.append({
            "row_id": f"a:{collection}:{instance}",
            "cell": "a",
            "collection_id": collection,
            "instance_index": int(instance),
            "scheduled_at_us": start,
            "outcome_at_us": end,
            "outcome_event": "FAIL" if terminal.event_code == 5 else "FINISH",
            **{name: schedule[name] for name in FEATURES},
            TARGET: int(terminal.event_code == 5),
        })
    if not records:
        raise ValueError("No tasks meet the labeling rules")
    rows = pd.DataFrame(records).sort_values(["scheduled_at_us", "row_id"])
    for name in FEATURES:
        values = pd.to_numeric(rows[name], errors="coerce")
        invalid = values.isin([float("inf"), -float("inf")])
        if name in {"requested_cpu", "requested_ram"}:
            invalid |= values.lt(0)
        if name == "priority":
            invalid |= values.mod(1).ne(0) & values.notna()
        if name == "scheduling_class":
            invalid |= ~values.isin(range(4)) & values.notna()
        rows[name] = values.mask(invalid)
    expected = {"a:374932149530:574": 1, "a:375024334199:0": 0}
    if rows.set_index("row_id")[TARGET].reindex(expected).to_dict() != expected:
        raise ValueError("Manual label checks did not match")
    if len(rows) + sum(exclusions.values()) != clean.groupby(keys).ngroups:
        raise ValueError("Task accounting mismatch")
    return rows, exclusions, len(raw) - len(clean)


def split(rows):
    # Freeze cuts from timestamp rank alone, then purge unknown labels and shared jobs.
    cut1, cut2 = (int(rows.iloc[int(len(rows) * q)].scheduled_at_us) for q in (.70, .85))
    times = rows.scheduled_at_us
    first_split = rows.assign(
        split_index=times.ge(cut1).astype(int) + times.ge(cut2).astype(int)
    ).groupby("collection_id").split_index.min()
    candidate = [
        rows[times.lt(cut1) & rows.outcome_at_us.lt(cut1)],
        rows[times.ge(cut1) & times.lt(cut2) & rows.outcome_at_us.lt(cut2)],
        rows[times.ge(cut2)],
    ]
    parts = {
        name: frame[frame.collection_id.map(first_split).eq(index)].copy()
        for index, (name, frame) in enumerate(zip(SPLITS, candidate))
    }
    if not rows.row_id.is_unique:
        raise ValueError("Duplicate model row IDs")
    groups = [set(frame.collection_id) for frame in parts.values()]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("Collections overlap between splits")
    return parts, [cut1, cut2]


def experiment(parts, put):
    train, validation, test = (parts[name] for name in SPLITS)
    if train[TARGET].nunique() < 2 or test.empty:
        return {"status": "skipped", "reason": "Training needs both classes and testing needs rows"}
    val_has_both = validation[TARGET].nunique() == 2
    test_has_both = test[TARGET].nunique() == 2
    positive_groups = train.loc[train[TARGET].eq(1), "collection_id"].nunique()
    diagnostic = []
    if not val_has_both and positive_groups >= 2:
        cv = StratifiedGroupKFold(n_splits=min(3, positive_groups), shuffle=True, random_state=489)
        diagnostic = [
            (train.iloc[fit], train.iloc[hold])
            for fit, hold in cv.split(train, train[TARGET], train.collection_id)
            if train.iloc[fit][TARGET].nunique() == train.iloc[hold][TARGET].nunique() == 2
        ]
    results = {}
    predictions = test[["row_id", TARGET]].copy()
    for name, estimator in {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, class_weight="balanced",
            random_state=489, n_jobs=1,
        ),
    }.items():
        def pipeline():
            transform = ColumnTransformer([
                ("number", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), FEATURES[:3]),
                ("class", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                        OneHotEncoder(handle_unknown="ignore")), FEATURES[3:]),
            ])
            return make_pipeline(transform, estimator)

        fold_scores = []
        for fit, hold in diagnostic:
            probe = pipeline().fit(fit[FEATURES], fit[TARGET])
            fold_scores.append(float(average_precision_score(
                hold[TARGET], probe.predict_proba(hold[FEATURES])[:, 1]
            )))
        model = pipeline()
        start = perf_counter()
        model.fit(train[FEATURES], train[TARGET])
        seconds = perf_counter() - start
        threshold = 0.5
        if val_has_both:
            val_scores = model.predict_proba(validation[FEATURES])[:, 1]
            threshold = max(
                set(val_scores),
                key=lambda t: (f1_score(validation[TARGET], val_scores >= t), t),
            )
        scores = model.predict_proba(test[FEATURES])[:, 1]
        alerts = scores >= threshold
        tn, fp, fn, tp = map(int, confusion_matrix(test[TARGET], alerts, labels=[0, 1]).ravel())
        hits = test.loc[alerts & test[TARGET].eq(1)]
        results[name] = {
            "fit_seconds": seconds,
            "threshold": float(threshold),
            "threshold_source": "validation" if val_has_both else "fixed",
            "train_positive_collections": int(positive_groups),
            "train_grouped_cv_fold_average_precision": fold_scores,
            "test_average_precision": float(average_precision_score(test[TARGET], scores)) if test_has_both else None,
            "test_roc_auc": float(roc_auc_score(test[TARGET], scores)) if test_has_both else None,
            "test_f1": float(f1_score(test[TARGET], alerts)) if test_has_both else None,
            "test_recall": tp / (tp + fn) if tp + fn else None,
            "test_false_alarm_rate": fp / (fp + tn) if fp + tn else None,
            "median_warning_seconds": (
                float((hits.outcome_at_us - hits.scheduled_at_us).median() / 1_000_000)
                if tp else None
            ),
            "confusion_matrix": dict(tn=tn, fp=fp, fn=fn, tp=tp),
        }
        predictions[name + "_score"] = scores
        predictions[name + "_alert"] = alerts.astype(int)
        artifact = io.BytesIO()
        joblib.dump(model, artifact)
        put("results", name + ".joblib", artifact.getvalue())
        print(f"fit {name}: {json.dumps(results[name])}", flush=True)
    put("results", "test_predictions.csv", predictions.to_csv(index=False))
    return results


def main():
    started = datetime.now(timezone.utc)
    run = os.environ.get("CS489_RUN_ID", started.strftime("ec2-pilot-%Y%m%dT%H%M%SZ"))
    if not re.fullmatch(r"[a-zA-Z0-9-]+", run):
        raise ValueError("Invalid run ID")
    session = boto3.Session(region_name="eu-north-1")
    credentials = session.get_credentials()
    if credentials is None or credentials.method != "iam-role":
        raise RuntimeError("Run using the EC2 instance profile")
    s3 = session.client("s3")

    def put(prefix, name, body):
        payload = body.encode() if isinstance(body, str) else body
        key = f"{prefix}/{run}/{name}"
        s3.put_object(Bucket=BUCKET, Key=key, Body=payload)
        print(f"wrote s3://{BUCKET}/{key} ({len(payload)} bytes)", flush=True)
        return f"s3://{BUCKET}/{key}"

    print(f"started {started.isoformat()} on {platform.node()} ({platform.python_version()})")
    raw_key = os.environ.get("CS489_RAW_KEY", RAW)
    extract_hours = int(os.environ.get("CS489_EXTRACT_HOURS", "6"))
    if extract_hours < 3 or not raw_key.startswith("raw/"):
        raise ValueError("Specify a valid trace duration and raw S3 key")
    expected_sha = SHA if raw_key == RAW else os.environ["CS489_RAW_SHA256"].lower()
    obj = s3.get_object(Bucket=BUCKET, Key=raw_key)
    payload = obj["Body"].read()
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("Raw S3 payload differs from the verified extract")
    raw = pd.read_csv(io.BytesIO(payload), dtype={"collection_id": "string"})
    rows, exclusions, duplicates = label(raw, extract_hours)
    parts, cuts = split(rows)
    if raw_key != RAW:
        counts = {
            name: {str(label): int(count) for label, count in frame[TARGET].value_counts().items()}
            for name, frame in parts.items()
        }
        print(f"Expanded extract class counts: {json.dumps(counts)}", flush=True)
        if any(set(split_counts) != {"0", "1"} for split_counts in counts.values()):
            raise ValueError("Expanded dataset withheld: at least one chronological split lacks a class")
    manifest = {
        "run_id": run, "source": f"s3://{BUCKET}/{raw_key}", "sha256": expected_sha,
        "raw_version_id": obj.get("VersionId"),
        "upstream": "google.com:google-cluster-data.clusterdata_2019_a.instance_events",
        "extract": f"trace hours [0,{extract_hours}), collection_type=0, task fingerprint modulo 200 = 0",
        "label_policy": "Pilot with explicit FAIL or FINISH within 60 minutes",
        "raw_rows": len(raw), "exact_duplicates": duplicates,
        "task_exclusions": dict(exclusions), "labeled_before_split": len(rows),
        "labeled_class_counts": {
            str(k): int(v) for k, v in rows[TARGET].value_counts().items()
        },
        "split_cutoffs_us": cuts, "split_policy": "chronological; resolved before next cut; first split per collection",
        "split_purged": len(rows) - sum(map(len, parts.values())),
        "features": FEATURES, "feature_missing": {k: int(rows[k].isna().sum()) for k in FEATURES},
        "python": platform.python_version(), "host": platform.node(),
        "packages": {name: version(name) for name in ("pandas", "boto3", "scikit-learn", "joblib")},
        "started_utc": started.isoformat(), "splits": {},
    }
    audit = []
    for name, frame in parts.items():
        manifest["splits"][name] = {
            "rows": len(frame), "failures": int(frame[TARGET].sum()),
            "normal_finishes": int(frame[TARGET].eq(0).sum()),
            "uri": put("processed", f"{name}.csv",
                       frame[["row_id", *FEATURES, TARGET]].to_csv(index=False)),
        }
        audit.append(frame.drop(columns=FEATURES).assign(split=name))
    manifest["audit"] = put("processed", "audit.csv", pd.concat(audit).to_csv(index=False))
    put("processed", "feature_schema.json", json.dumps({
        "row_id": "string", "model_inputs": FEATURES, "categorical": ["scheduling_class"],
        "target": TARGET, "target_values": {"0": "FINISH", "1": "FAIL"},
        "normalized_resources": ["requested_cpu", "requested_ram"],
    }, indent=2))
    metrics = experiment(parts, put)
    put("results", "metrics.json", json.dumps(metrics, indent=2))
    put("processed", "dataset_manifest.json", json.dumps(manifest, indent=2))
    print("split counts:", json.dumps(manifest["splits"]), flush=True)


if __name__ == "__main__":
    main()
