# CS489 Phase 2 Rubric Audit

Owner: Rawan Mohamed Elnaggar (243299). PASS means there is evidence for the criterion, FAIL means the verified state falls short, and PENDING means evidence is missing or verification remains. These are QA statuses. Instructor marks remain blank.

| Criterion | Status | Evidence or completion check |
|---|---|---|
| A1 Problem and proposed idea | PENDING | Integrate Phase 1 literature, explicitly state the 60-minute objective, and describe the rationale for XGBoost versus Logistic Regression. |
| A2 Working prototype | PENDING | EC2 pilot model execution is evidenced. Verify the deployed application answers real prediction requests end to end with Malak’s final artifacts. |
| A3 Results vs baseline | PASS | [Independent EC2 results](experiment_report.md#independent-test-results), [metrics](../results/metrics.json), [run log](../results/run.log), [confusion matrices](../results/figures/confusion_matrices.png), and [precision–recall curve](../results/figures/precision_recall.png). |
| A4 Reproducibility | PENDING | Verify shared repo commit, README, exact dependency lock, source SQL, artifact versions or hashes, and a second-person rerun. |
| B1 Architecture and diagram | PENDING | Obtain Youssef’s deployed topology with Region, AZs, VPC, subnets, routes, ALB and ASG, where deployed, plus EC2, S3, and monitoring paths. The doctor’s diagram is a reference for detail. |
| B2 EC2 compute gate | PASS | The expanded run contains direct EC2 processing/training evidence. EC2 split evidence (team evidence folder). Collect AMI, instance type, key-pair status, setup script, EBS size, and idle shutdown procedure for the full criterion. |
| B3 S3 and EBS | PENDING | S3 split evidence (team evidence folder) confirms raw-to-processed artifact organization with the EC2 log. Verify Block Public Access, encryption, versioning or storage-class rationale, and EBS settings. |
| B4 IAM and security | PENDING | Verify least privilege on the instance role, individual IAM user evidence or instructor-approved equivalent, and scan tracked code and relevant history for credentials without exposing matches. |
| B5 VPC networking | PENDING | Verify subnet placement, routing, and narrowly scoped security group rules from deployed resources. |
| B6 Scalability and availability | FAIL | No ALB and no ASG were visible in the inspected project in Stockholm. Load balancer inventory (team evidence folder) and ASG inventory (team evidence folder). The bounded load harness is ready. A live test awaits the deployment and agreed run bounds. |
| B7 CloudWatch monitoring | FAIL | Stockholm showed zero custom dashboards (team evidence folder) and zero alarms (team evidence folder). Application log delivery is unverified. The dashboard and alarm templates need deployed dimension values. |
| C1 ECS/EKS/Fargate bonus | PENDING | Claim only with ECR image and genuine execution evidence. |
| C2 Lambda bonus | PENDING | Claim only for real pipeline work with role and CloudWatch evidence. |
| C3 CloudFormation bonus | PENDING | Claim only for a deployed stack and committed template. |
| D1 IEEE report submission | PENDING | Obtain dataset, architecture and model sections; integrate test graphs, cloud evidence and limitations; verify template and submission. |
| D2 Presentation and live demo | PENDING | Rehearse with all four members. Confirm deployed endpoint, valid and invalid request examples, timing and evidence. |

## QA acceptance checks

Record the command, environment, timestamp, expected outcome, observed outcome, and evidence for each test. Check application health, valid prediction, invalid input, trusted model loading, missing artifact handling in an isolated configuration, direct S3 reads and writes, actual EC2 execution, independent setup and rerun, and credential hygiene. Use disposable test configuration for failure injection so the shared deployment continues to serve traffic.

## Evidence to request

- **Mostafa** — Dataset section, raw checksum, manifest, collection and time split checks, and preprocessing commands.
- **Malak** — Frozen model artifact prefix, training code revision, dependency lock, metadata, training log, and SHAP graph. The S3 artifacts were located. Record provenance in the final report.
- **Youssef** — Deployment endpoint, region and resource names, architecture section, IAM/network/EBS settings, alarm and log identifiers, and the agreed load window and limits.
- **Whole team** — Confirm team name and project number for the printed grading sheet. Leave instructor-assigned marks blank.
