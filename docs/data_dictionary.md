# CS489 Phase 2 Dataset Contract

**Status.** Provisional Google Cluster Trace 2019 v3 contract. The upstream schema and event definitions were reviewed. The team's extract, coverage, and class counts still require inspection. The contract is ready for loader development.

## Source and subset

Use the team's existing genuine extract first. For a v3 extract, record the upstream table and cell, license (CC BY), acquisition method, exact query or export filters, source event coverage, file size, and SHA-256 or S3 object version. Compare the extract's header and event codes to the official schema before using it. A derived CSV also needs its transformation history and enough lifecycle evidence to audit the labels. Start with one cell and a short continuous window that includes prior history and follow-up, then expand the window if a split lacks either class. Confirm any alternative dataset with the team and re-map its schema before using it.

Sources: [Google Cluster Trace 2019](https://github.com/google/cluster-data/blob/master/ClusterData2019.md) · [Google's event schema](https://github.com/google/cluster-data/blob/master/clusterdata_trace_format_v3.proto)

## Unit and labels

Each row represents the first execution of a task instance within a job collection. Select the first valid `SCHEDULE` after observed creation, using `(cell, collection_id, instance_index)` to track events. Require sufficient prehistory to establish that an instance was not already running or retried before the slice began. Exclude allocation-set instances. Predict at the `SCHEDULE` timestamp. This is task-instance prediction. Any job-level aggregation would require its own labeling rule and evaluation.

| Case | Decision |
|---|---|
| The first execution ends in a verified `FAIL` within 3,600 seconds of scheduling | Label 1 |
| The first execution ends in a verified `FINISH` within 3,600 seconds, or is reliably observed through the hour without a terminating event | Label 0 |
| `EVICT`, `KILL`, or `LOST` ends the execution before or at the horizon | Exclude and count by outcome |
| Incomplete observation, ambiguous event ordering, missing creation or scheduling, or evidence of a missing transition affecting the outcome | Exclude and count by reason |

Use the first descheduling or termination event for that execution. Do not attach outcomes from a later retry. A zero means no failure during the defined hour, including a normal finish during the hour. Keep the explicit endpoint inclusive. If a terminal event and the scheduling event share a timestamp and their ordering cannot be verified, exclude the row. An absent event only supports label 0 when source coverage and the task's lifecycle support continued observation through the horizon.

## Columns

| Field | Type | Use and source |
|---|---|---|
| `requested_cpu` | Nullable float | Model input from `resource_request.cpus`, in trace-normalized units |
| `requested_ram` | Nullable float | Model input from `resource_request.memory`, in trace-normalized units |
| `priority` | Nullable integer | Model input from the cluster scheduling priority |
| `scheduling_class` | Nullable category | Model input from Google's latency sensitivity categories 0–3 |
| `failed_within_60m` | Binary integer | Target |
| `row_id` | String | Join key linking each split row to the audit record |

Take feature values from the scheduling snapshot or the latest verifiable state as of scheduling. If a value cannot be established by that time, keep it missing. Check all raw fields against the upstream schema and record the reason for retaining or excluding each. Keep identifiers, raw timestamps, event and outcome codes, runtime, future measurements, and post-scheduling updates out of model inputs. Track timing and event provenance in the proposed separate audit artifact. Use raw trace microseconds for audit timestamps. For detected failures, lead time is `(outcome_at_us - scheduled_at_us) / 1_000_000` seconds.

## Splits and validation

1. Validate schema, event codes, identifier precision, and trace timestamp units. Remove exact duplicate events. Quarantine conflicts that change features or labels. Count invalid feature values and keep unusable values missing.
2. Choose chronological time cutoffs near 70/15/15 before model evaluation. Keep equal prediction timestamps together and remove rows whose full one-hour label window reaches the next split's start. Check for collections spanning splits. For the primary comparison, retain each collection only in its earliest eligible split and log subsequent exclusions. Publish actual split boundaries and counts after these exclusions.
3. Verify unique row IDs, disjoint collections and split order, correct labels, both classes in each split, feature availability at prediction time, and finite numeric inputs. Record class totals, missingness, exclusion counts, and sample provenance.
4. Malak should select exactly the four model columns from the schema. Fit imputation, scaling, encoding, class weights, and any resampling on training data only. Use validation for tuning and thresholds. Keep test for final evaluation.

## Handoff and report fields

Use `processed/train.csv`, `processed/validation.csv`, `processed/test.csv`, `processed/feature_schema.json`, and `processed/dataset_manifest.json` inside the shared bucket. Agree on the additional `processed/audit.csv` path with the team before publication. The manifest should identify the raw object or extract, source query, cell, time and label cutoffs, software revision, exact processed object paths, and measured row and class counts. Provide a genuine training-only preview to Malak after validation. Rawan can use the audit join to check matching, time order, and lead time.

For Section III Table I, fill the source and license, actual extract and processed sizes, features, class definitions, realized split counts and percentages, and the assigned S3 path. Leave quantities and paths pending until observed.
