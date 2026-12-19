# Expanded Cell A Dataset

The expanded extract covers the first 48 hours of the 2019 Google Cluster Trace for cell A. It keeps the same one-in-200 deterministic task-key sampling rule as the six-hour pilot. Each sampled task retains all its events in the extraction window. No rows were oversampled by outcome.

| Source detail | Value |
|---|---|
| Source table | `google.com:google-cluster-data.clusterdata_2019_a.instance_events` |
| BigQuery job | `route-498418:US.job_67Lf0AK0MEqIrhMeCB-lRv-6HspS` |
| Extracted records | 352,996 raw events |
| CSV size | 27,562,716 bytes |
| Local SHA-256 | `cc21621a113dc76b2a2ac5ee12921913402d8943341c1e80a58e082c61bf8b59` |

See [extraction SQL](../src/data/extract_cell_a_48h.sql) and [EC2 pipeline](../src/data/run_pilot.py). Run the expanded pipeline from the existing Python 3.12 environment on the shared EC2 instance:

```bash
export CS489_RAW_KEY=raw/cell_a_first48h_events_sample200.csv
export CS489_EXTRACT_HOURS=48
export CS489_RAW_SHA256=cc21621a113dc76b2a2ac5ee12921913402d8943341c1e80a58e082c61bf8b59
export CS489_RUN_ID="ec2-expanded-48h-$(date -u +%Y%m%dT%H%M%SZ)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -u run_expanded_48h.py
```

The release gate requires both labels in each chronological split after removing crossing collections and rows with unresolved outcomes at the next boundary. The exact cutoffs, counts, checksums, and S3 paths are recorded by the run manifest. The target retains the pilot's explicit `FAIL` and `FINISH` labels within 60 minutes. The model features stay requested CPU, requested RAM, priority, and scheduling class.

## Verified EC2 output

Run `ec2-expanded-48h-20261218T234124Z` passed the release gate on `cs489-training-server` in `eu-north-1`.

| Split | Normal finishes | Failures | Total |
|---|---:|---:|---:|
| Train | 3,214 | 126 | 3,340 |
| Validation | 662 | 20 | 682 |
| Test | 701 | 16 | 717 |

- Dataset and manifest: `s3://cs489project/processed/ec2-expanded-48h-20261218T234124Z/`
- Run log, code, predictions, and experiment artifacts: `s3://cs489project/results/ec2-expanded-48h-20261218T234124Z/`
- Evidence: EC2 class counts (team evidence folder) and S3 split listing (team evidence folder)
