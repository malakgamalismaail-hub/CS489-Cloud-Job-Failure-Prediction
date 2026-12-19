# CS489 Independent Evaluation Protocol

**Owner** Rawan Mohamed Elnaggar (243299), MSA University

**Status** Independent EC2 evaluation complete. Run `rawan-independent-20261219T111113Z`.

## Locked inputs

| Item | Frozen selection |
|---|---|
| Dataset | `s3://cs489project/processed/ec2-expanded-48h-20261218T234124Z/` |
| Model artifacts | `s3://cs489project/artifacts/ml/ec2-expanded-48h-20261218T234124Z/` |
| Baseline | Saved Logistic Regression pipeline, `baseline.joblib` |
| Proposed | Saved XGBoost pipeline, `proposed.joblib` |
| Decision rule | Flag when positive-class probability is at least the saved threshold |
| Logistic Regression threshold | `0.7999999999999999`, shown as 0.80 in the report |
| XGBoost threshold | `0.2` |
| Expected counts | Train 3,340 rows and 126 failures. Validation 682 rows and 20 failures. Test 717 rows and 16 failures. |
| Compute | Shared `cs489-training-server`, Stockholm `eu-north-1`, Python 3.12.16, EC2 instance profile |

The unit is the first verified scheduled task execution. A failure is an explicit FAIL within 60 minutes and the negative class consists of explicit normal finishes within that interval. The model inputs are requested CPU, requested RAM, scheduling priority, and scheduling class. Malak’s metadata and log identify the training and validation inputs and frozen thresholds. Fit preprocessing and estimators on training only, choose thresholds on validation only, and load the existing fitted pipelines for independent evaluation. The evaluator will use the published test rows exactly once for scoring without selection, reweighting, resampling, or threshold changes.

The expanded test split already appeared in an earlier Logistic Regression versus random forest diagnostic. Its data objects are still the frozen release. Describe this analysis as an independent evaluation of Malak’s frozen pair, and disclose prior diagnostic exposure if claiming a pristine holdout.

## Validation and metrics

Verify expected per-split counts and binary labels, unique row IDs, exact matching audit membership, disjoint collections, label/event agreement, and outcomes resolved before each applicable chronological cutoff. Inspect Mostafa’s source and Malak’s training code and dependency lock before claiming train-only feature transformations and source-level feature availability. The CSV checks establish release integrity and column segregation, while source lineage and training code support the stronger leakage claim.

Report failure precision, recall and F1, accuracy, ROC-AUC, trapezoidal precision–recall AUC, and average precision as distinct metrics. Report TN, FP, FN and TP, and calculate false-positive rate as FP divided by all negatives. Show the test prevalence of 16/717 (2.23%) beside the precision–recall curve. Include raw counts because a single failure changes recall by 6.25 percentage points. Avoid claiming statistical significance from this small set without a prespecified uncertainty analysis.

Time both fitted pipelines on the same EC2 instance and in one process. Measure warm batch inference over 20 repeats for all 717 rows, excluding reads, model deserialization and network. Report median and p95 as batch milliseconds. This timing does not measure ALB or user request latency. Training seconds come from Malak’s metadata and are corroborated against the original training log. For true positives only, lead time is outcome minus scheduling timestamp. It describes the trace interval from the scheduling-time decision to failure, with no model serving or operator delay included. Report the number of failures detected with every lead-time statistic.

## First execution and expected outputs

Stage `evaluate.py` and `validate_dataset.py` together in Rawan’s EC2 work directory using the shared repo. Use a Python 3.12 virtual environment with Malak’s S3 dependency lock. Confirm AWS identity and use a new run prefix. In Session Manager, from a checkout with both scripts:

```bash
aws sts get-caller-identity --query Arn --output text
aws s3 cp s3://cs489project/artifacts/ml/ec2-expanded-48h-20261218T234124Z/requirements-ml-ec2-lock.txt /tmp/cs489-rawan-requirements.txt
python3.12 -m venv .venv-evaluation
.venv-evaluation/bin/python -m pip install -r /tmp/cs489-rawan-requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN_ID="rawan-independent-$(date -u +%Y%m%dT%H%M%SZ)"
set -o pipefail
.venv-evaluation/bin/python src/evaluation/evaluate.py \
  --output-prefix "results/$RUN_ID" --local-output "evidence/rawan/$RUN_ID" \
  2>&1 | tee "$RUN_ID.log"
```

Run in Bash. Expected exports are `model_comparison.csv`, `test_predictions.csv`, and `metrics.json` in the run-specific local and S3 locations. The metrics file is written last and identifies hashes of each input. Archive the genuine run log after successful execution. Capture the CPU/memory and active workload context before latency collection.

After scoring, build ROC and precision–recall curves from the saved probabilities, confusion matrices from the frozen decisions, and timing and lead-time charts from recorded measurements. Put definitive metrics in the report’s Results section. Section V describes the method and validation-only selection, not the independent test outcome. Describe validation recall as 19/20 versus 3/20 and avoid the word “significantly” unless backed by a statistical test.

## Independent test results

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Fixed threshold | 0.80 | 0.20 |
| Accuracy | 96.79% | 95.12% |
| Failure precision | 33.33% | 28.89% |
| Failure recall | 43.75% | 81.25% |
| Failure F1 | 37.84% | 42.62% |
| ROC-AUC | 0.833 | 0.953 |
| Trapezoidal PR-AUC | 0.175 | 0.621 |
| Average precision | 0.228 | 0.645 |
| TN / FP / FN / TP | 687 / 14 / 9 / 7 | 669 / 32 / 3 / 13 |
| False-positive rate | 2.00% | 4.56% |
| Training seconds | 0.0662 | 0.0828 |
| Warm inference median / p95 batch ms | 4.68 / 4.95 | 6.59 / 6.95 |
| Median warning lead time among true positives | 79.56 s (7 detected) | 107.40 s (13 detected) |

XGBoost detected six additional failures and produced 18 additional false alarms. Its ranking and failure F1 were higher on this release. Logistic Regression had higher precision and accuracy. The always-normal accuracy on this release is 701/717, or 97.77%, which explains why accuracy alone is inadequate. These results describe one 48-hour sample from a single cell, with only 16 failures in the final period. They do not establish how either model will perform in other cells or periods.

- [Confusion matrices](../results/figures/confusion_matrices.png)
- [ROC curve](../results/figures/roc.png) and [precision–recall curve](../results/figures/precision_recall.png)
- [Threshold metrics](../results/figures/threshold_performance.png)
- [Training and batch inference](../results/figures/training_inference_time.png) and [warning lead time](../results/figures/warning_lead_time.png)
- [Run log in S3](https://s3.console.aws.amazon.com/s3/object/cs489project?region=eu-north-1&prefix=results%2Frawan-independent-20261219T111113Z%2Frun.log) and [metric data](../results/metrics.json)

Rebuild the figures with the same Python environment using:

```bash
aws s3 cp s3://cs489project/results/rawan-independent-20261219T111113Z/test_predictions.csv results/test_predictions.csv
.venv-evaluation/bin/python src/evaluation/plot_results.py results results/figures
```

The files and figures were produced on EC2 and archived under `s3://cs489project/results/rawan-independent-20261219T111113Z/`. The downloaded byte copies are in `results/`. See EC2 test screenshot (team evidence folder) and S3 publication screenshot (team evidence folder).

## Deployment handoff

The Stockholm console inventory showed zero load balancers, no Auto Scaling groups, zero custom CloudWatch dashboards and zero alarms. The shared training instance showed only an SSH listener during the check. Application log delivery was not verified. These observations apply to the inspected account and region.

Youssef supplies the deployed endpoint, ALB and target-group dimension values, ASG name, application log group, and agreed test bounds. Substitute the four placeholder dimensions or names in the monitoring JSON. Enable application log delivery in the deployed service and ASG group metric collection. Run the following only in the verified project account with the populated files:

```bash
aws cloudwatch put-dashboard --region eu-north-1 --dashboard-name cs489-prediction --dashboard-body file://monitoring/dashboard.json
aws cloudwatch put-metric-alarm --region eu-north-1 --cli-input-json file://monitoring/alarms.json
CS489_APP_URL="$TEAM_APPROVED_APP_URL" python tests/test_integration.py
python tests/load_test.py "$TEAM_APPROVED_PREDICT_URL" \
  --workers "$AGREED_WORKERS" --seconds "$AGREED_SECONDS" \
  --requests-per-second "$AGREED_RPS"
```

The HTTP scripts require `requests`. Confirm the health and predict paths with Youssef and override the defaults using `CS489_HEALTH_PATH` and `CS489_PREDICT_PATH` if needed. Record the initial ASG desired and healthy counts, compare the run window to ALB metrics, capture scale-out and new target health if observed, and record scale-in when appropriate. Missing or corrupt artifacts should be tested with an isolated application process using the deployed artifact loader. Do not remove the shared S3 models.

References: [CloudWatch dashboard body syntax](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch-Dashboard-Body-Structure.html) and [CloudWatch metric alarm API](https://docs.aws.amazon.com/AmazonCloudWatch/latest/APIReference/API_PutMetricAlarm.html).
