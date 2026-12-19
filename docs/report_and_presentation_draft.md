# CS489 IEEE Report and Presentation Draft

Project: Early Prediction of Job Failures in Large-Scale Cloud Clusters

Evaluation and integration: Rawan Mohamed Elnaggar (243299), MSA University

Use the official IEEE template for final typesetting. Team name, project number, verified deployment topology, cloud cost, CloudWatch evidence, and live scaling evidence are pending.

## Abstract

Early warnings of task failures can give cloud operators time to investigate workloads and protect resources. We developed a binary classifier for predicting whether the first verified execution of a task instance would fail within 60 minutes after scheduling. Four features available at scheduling time were drawn from the 2019 Google Cluster Trace. The data pipeline ran on Amazon Elastic Compute Cloud and read and wrote artifacts in Amazon Simple Storage Service. Logistic Regression was compared with XGBoost using thresholds selected on a chronological validation split and fixed for an independent test evaluation. The test set contained 717 tasks, including 16 failures. XGBoost detected 13 failures, compared with seven for Logistic Regression, and produced 32 false alarms compared with 14. Its average precision was 0.645 versus 0.228 for Logistic Regression. The results show a trade-off between higher failure detection and a greater alert burden on this trace subset. The small number of test failures and the single-cell scope limit generalization.

## I. Introduction

Unexpected task failures interrupt cloud workloads and can waste allocated resources. An alert at scheduling time can support investigation and help a team decide whether to intervene. This project investigates whether resource requests, scheduling priority, and scheduling class can provide such a warning without information from later in the execution.

## II. Related Work

The Phase 1 review compared early instance prediction using boosted trees, neural classifiers with resource recommendations, stacking, and prediction-informed fault tolerance. The approaches differ in target definitions, workloads, and operating thresholds. This study focuses on a reproducible comparison with a single prediction point and chronological evaluation. Reference Google’s v3 trace documentation and use the complete IEEE references from the Phase 1 report for the studies retained in this section.

## III–V. Integration

- **III Dataset and preprocessing:** Insert Mostafa’s validated data section and Table I. Link the expanded manifest and explain the explicit failure/normal-finish cohort, omitted competing outcomes, chronological splits, and collection isolation.
- **IV Cloud architecture:** S3 and EC2 data processing and evaluation have direct evidence. Insert Youssef’s actual deployed diagram and configuration when provided. The observed Stockholm inventory showed no ALB or ASG, no custom dashboard, and no alarms at assessment.
- **V Methodology:** Use Malak’s training summary and the [original SHAP graph](../results/figures/shap_importance.png). Describe train-only imputation and encoding, class weighting, and the validation-only F1 threshold selection. Validation recall was 19/20 for XGBoost and 3/20 for Logistic Regression. Requested RAM, requested CPU, and priority had the highest mean absolute SHAP values in the archived graph. The chart shows individual one-hot scheduling-class columns.

## VI. Experimental Setup

The frozen EC2 evaluation used the stored Logistic Regression and XGBoost pipelines, an unchanged 717-row chronological test split, binary failure labels, and one compute environment. The alert thresholds were 0.80 and 0.20, respectively. The two models consumed the same four features. Failure classification metrics were calculated at the saved thresholds, and ranking metrics used predicted probabilities across thresholds. Batch inference measurements covered 20 warmed predictions of all 717 rows and excluded model loading and network delays. Link the S3 dependency lock, run log, and pipeline revisions.

## VII. Results and Discussion

Insert the [independent model comparison](../results/model_comparison.csv), [confusion matrices](../results/figures/confusion_matrices.png), and [precision–recall curve](../results/figures/precision_recall.png). XGBoost improved failure recall from 43.75% to 81.25% and failure F1 from 37.84% to 42.62%. It raised 32 false alerts versus 14, lowering failure precision from 33.33% to 28.89%. The operational choice therefore depends on how missing a failure is valued relative to investigating a false alert. Add [training and inference times](../results/figures/training_inference_time.png) and measured CloudWatch/service results when available. Do not present batch inference time as HTTP request latency.

## VIII. Limitations and Future Work

The test has only 16 failures, and one additional detected failure changes recall by 6.25 percentage points. This run is limited to one cell, one 48-hour trace window and task histories with unambiguous explicit outcomes. Lead time measures the trace interval to failure among detected tasks and does not measure the delay of a deployed intervention. The expanded split was previously used in a different model diagnostic. No observed automatic scaling or application availability result is available from this check. Future work should add independent trace windows or cells, collect deployment measurements, and evaluate alert policies using an explicit operational cost model.

## IX. Conclusion

Both classifiers ran on the same AWS EC2 environment using a common held-out trace extract. XGBoost caught more failures and generated more false alerts at the validation-selected thresholds. Independent results and reproducible plots are available for the project report. A broader trace sample and deployed service measurements are needed before generalizing the result.

## Presentation and demo outline

1. **Problem and research gap** — explain the impact of failures and the scheduling-time prediction point.
2. **Dataset and leakage** — show the Google trace, the four permitted features and chronological class counts.
3. **AWS and reproducibility** — show the deployed architecture once confirmed, then the S3 data and EC2 evidence.
4. **Models and explanation** — describe the two fitted pipelines, frozen validation thresholds and Malak’s SHAP figure.
5. **Independent results** — show confusion matrices and the precision–recall curve. Explain six more detections versus 18 more false alerts.
6. **Observability and scalability** — include measured dashboard, logs, and scaling events if deployed and verified. Otherwise disclose the observed status.
7. **Live demo and roles** — Mostafa explains the data, Malak the model, Youssef the deployment, and Rawan the independent validation. Rehearse access before the presentation.

## Grading-sheet details to verify

| Student | ID |
|---|---:|
| Mostafa Nader Eid | 247607 |
| Youssef Khaled | 247637 |
| Malak Gamal | 247419 |
| Rawan Mohamed Elnaggar | 243299 |

Fill the confirmed team name and project number on the official rubric. Leave instructor-assigned marks blank.
