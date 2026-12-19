# CS489-Cloud-Job-Failure-Prediction

## Application

CloudGuard is the CS489 FastAPI dashboard for scheduling-time failure prediction. It serves both frozen model pipelines, optional local SHAP explanations and independent experimental results. See [deployment](docs/deployment.md) and [API contract](docs/integration_contract.md).

Existing project documentation:

- [Expanded dataset](docs/expanded_dataset_run.md)
- [Dataset contract](docs/data_dictionary.md)
- [Independent evaluation](docs/experiment_report.md)
- [Report draft](docs/report_and_presentation_draft.md)
- [Rubric audit](docs/rubric_audit.md)

Run the isolated API tests with `python -m pytest -q` after installing the isolated dependencies from requirements-test.txt. Genuine inference requires the trusted frozen model release. No models are bundled with the application.
