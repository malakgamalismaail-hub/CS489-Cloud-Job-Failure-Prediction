#!/usr/bin/env bash
set -euo pipefail

# Run as root from a staged repository at /opt/cs489.
cd /opt/cs489
PYTHON_BIN="${CS489_PYTHON_BIN:-python3.12}"
export AWS_REGION="${AWS_REGION:-eu-north-1}"
export CS489_S3_BUCKET="${CS489_S3_BUCKET:-cs489project}"
export CS489_MODEL_PREFIX="${CS489_MODEL_PREFIX:-artifacts/ml/ec2-expanded-48h-20261218T234124Z}"
CS489_MODEL_PREFIX="${CS489_MODEL_PREFIX%/}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:3] == (3, 12, 16), sys.version'
dnf install -y libgomp awscli-2
id cs489-app >/dev/null 2>&1 || useradd --system --user-group --no-create-home --home-dir /opt/cs489 --shell /sbin/nologin cs489-app
install -d -m 0755 /opt/cs489/artifacts
lock=/opt/cs489/artifacts/requirements-ml-ec2-lock.txt
aws s3 cp "s3://$CS489_S3_BUCKET/$CS489_MODEL_PREFIX/requirements-ml-ec2-lock.txt" "$lock" --region "$AWS_REGION"
"$PYTHON_BIN" - "$lock" <<'PY'
import hashlib, json, os, pathlib, sys
hashes = json.loads(pathlib.Path("results/metrics.json").read_text())["input_sha256"]
key = os.environ["CS489_MODEL_PREFIX"].strip("/") + "/requirements-ml-ec2-lock.txt"
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != hashes[key]:
    raise SystemExit("Dependency lock SHA-256 mismatch")
PY
"$PYTHON_BIN" -m venv /opt/cs489/.venv
.venv/bin/python -m pip install -r "$lock"
.venv/bin/python -m pip install -r requirements-app.txt -c "$lock"
.venv/bin/python -m pip check
install -m 0644 infra/cs489-app.service /etc/systemd/system/cs489-app.service
printf 'AWS_REGION=%s\nCS489_S3_BUCKET=%s\nCS489_MODEL_PREFIX=%s\n' "$AWS_REGION" "$CS489_S3_BUCKET" "$CS489_MODEL_PREFIX" > /etc/cs489-app.env
chmod 0644 /etc/cs489-app.env
systemctl daemon-reload
systemctl enable cs489-app
systemctl restart cs489-app
