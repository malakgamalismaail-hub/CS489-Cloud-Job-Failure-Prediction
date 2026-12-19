# Deployment guide

## Local Windows PowerShell

From the repository root, use Python 3.12 where available, preferably the training version 3.12.16. Python 3.11 is suitable for isolated API development using the CPU-only packages in requirements-test.txt. The training environment uses its own frozen dependency lock.

```powershell
py -0p
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-test.txt
.\.venv\Scripts\python -m pytest -q
$env:CS489_ARTIFACT_DIR = Join-Path $PWD 'artifacts'
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Without verified artifacts the dashboard and liveness work, while health and inference return 503. To enable genuine local inference, obtain the three inference files and the training dependency lock through authorized S3 access or copy them from EC2. Verify the lock hash against results/metrics.json before installing it in a fresh compatible Python environment, then install requirements-app.txt using the lock as constraints. Remove CS489_ARTIFACT_DIR to load from S3 with the default AWS credential chain. Never enter access keys into project files.

## Existing Amazon Linux 2023 EC2

Stage the working tree at /opt/cs489 on the existing instance using an approved SSH/SCP or SSM transfer. Include app, src, infra, results, requirements-app.txt, requirements-ml.txt, requirements-test.txt and tests. Exclude .venv, credentials and local model copies. For an SSH-based transfer, run these PowerShell commands with the approved EC2 login and hostname:

```powershell
$target = 'ec2-user@YOUR_APPROVED_EC2_HOST'
tar --exclude=__pycache__ -czf "$env:TEMP/cs489-app.tar.gz" app src infra results tests requirements-app.txt requirements-ml.txt requirements-test.txt
scp "$env:TEMP/cs489-app.tar.gz" "${target}:~/cs489-app.tar.gz"
ssh $target 'sudo mkdir -p /opt/cs489 && sudo tar -xzf ~/cs489-app.tar.gz -C /opt/cs489 && sudo chmod -R a+rX /opt/cs489'
```

The following commands run on the instance after staging. Adjust CS489_PYTHON_BIN to the absolute path of the existing Python 3.12.16 interpreter if necessary.

```bash
cd /opt/cs489
python3.12 --version
sudo env CS489_PYTHON_BIN="$(command -v python3.12)" bash infra/bootstrap.sh
sudo systemctl status cs489-app --no-pager
sudo journalctl -u cs489-app -n 100 --no-pager
curl -fsS http://127.0.0.1:8000/live
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' -d '{"requested_cpu":0.04132080078125,"requested_ram":0.0102081298828125,"priority":105,"scheduling_class":1}' http://127.0.0.1:8000/predict
```

Bootstrap checks Python, installs native runtime support and AWS CLI, downloads and verifies the frozen ML dependency lock, installs it into a dedicated virtual environment and constrains application dependencies to that lock. It installs and starts the non-root systemd service. Ensure the staged files and interpreter are readable/executable by cs489-app. The role needs s3:GetObject on the release objects in cs489project (and kms:Decrypt if applicable). No write permission is required. S3 reads use the configured region and default credential provider chain. Environment configuration is in /etc/cs489-app.env. Restart after correcting an artifact or dependency failure.

```bash
sudo systemctl restart cs489-app
sudo journalctl -u cs489-app -f
```

Use SSH forwarding for a private demo (replace HOST with the approved existing hostname and USER with the configured login).

```powershell
ssh -L 8000:127.0.0.1:8000 USER@HOST
```

For future Auto Scaling, use a launch template with Amazon Linux 2023, the staged release and exact Python interpreter, instance role, access to S3 and package dependencies, and bootstrap execution. Configure target port 8000 and /health for ALB readiness. Restrict ingress to the ALB security group, enable TLS at the ALB, and use the existing VPC with suitable subnets and routing. The application uses a single worker per instance; size instance capacity and scale horizontally based on measured load. The service logs to journald, including Uvicorn request logs and initialization errors. Configure CloudWatch log collection and populate the existing monitoring templates with actual ALB, target group, ASG and log group identifiers only after deployment. No ALB, ASG, or CloudWatch deployment is claimed here.

Run Rawan's smoke and bounded load checks only against the approved endpoint. On EC2, for example:
```bash
sudo .venv/bin/python -m pip install requests -c artifacts/requirements-ml-ec2-lock.txt
CS489_APP_URL=http://127.0.0.1:8000 .venv/bin/python tests/test_integration.py
.venv/bin/python tests/load_test.py http://127.0.0.1:8000/predict --workers 2 --seconds 10 --requests-per-second 2
```

Startup logs explain missing or corrupted artifacts, credential errors and dependency failures. The process remains live but unready after model loading errors. The service requires a restart to retry initialization. A failed inference or explanation is logged and returns HTTP 500; detailed stack traces stay server-side. Test missing artifacts with a separate local process or automated tests. Protect the shared S3 release.
