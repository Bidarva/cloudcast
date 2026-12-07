# CloudCast: Cost-Aware Cloud Workload Forecasting

[![ci-cd](https://github.com/Bidarva/cloudcast/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Bidarva/cloudcast/actions/workflows/ci-cd.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

CloudCast forecasts the **next hour of server CPU demand** from the last 24 hours, adds a
**conformal 90% uncertainty range**, and turns the upper bound into a **VM count and a cost
saving**. It is served as a FastAPI container on **AWS Lambda**, tested and deployed with
**GitHub Actions**, and comes with a **Streamlit** dashboard.

It is a small, public version of the idea behind my Master's research at Multimedia University:
forecasting cloud workloads with a reliable uncertainty range so that resources can be planned
for less money.

![Next-hour forecast with its 90% range](docs/example_forecast.png)

## Results

Data: 14 days of real AWS EC2 CPU utilisation in 5-minute steps (4,032 points), split by time
into 70% train, 15% calibration and 15% test. The model never sees the calibration or test parts
during training. Halfway through, the server's load drops and settles at a lower level, so the two
held-out parts test different things:

![The CPU trace and how it is split](docs/data_overview.png)

**Point forecast, next 12 steps (1 hour), CPU %**

| Model | Calibration MAE | Calibration RMSE | Test MAE | Test RMSE |
|---|---|---|---|---|
| Naive (repeat last value) | 1.78 | 3.00 | 1.06 | 1.38 |
| Seasonal naive (same time yesterday) | 3.43 | 4.70 | **0.73** | **0.94** |
| **LSTM (this project)** | **1.33** | **2.28** | 0.75 | 1.03 |

- During the **level shift** (calibration days) the LSTM cuts the error by 25% against the best
  baseline, because "same time yesterday" is wrong once the load changes.
- On the **calm** test days, "same time yesterday" is slightly better (MAE 0.73 vs 0.75). I report
  this as it is: a seasonal baseline is hard to beat when nothing changes.

**90% range for the whole hour (test period)**

| Method | Average width | Hours fully inside the range |
|---|---|---|
| Static conformal (radius from the calibration set) | ±6.67 CPU % | 100% |
| **Rolling conformal (radius from the last 24 h of errors)** | **±2.96 CPU %** | **91.8%** (target 90%) |

![Width of the 90% range over the test period](docs/interval_width.png)

The static range is too wide because it remembers the level shift. The rolling range only uses
the errors of the last 24 hours whose outcome is already known, so it **halves the width** and
still meets the 90% target. A narrower range means fewer spare VMs.

## Architecture

```mermaid
flowchart LR
    A[AWS EC2 CPU trace] --> B[LSTM + conformal range<br/>src/train.py]
    B --> C[FastAPI<br/>api/main.py]
    C --> D[Docker image]
    D --> E[Amazon ECR]
    E --> F[AWS Lambda<br/>Function URL]
    F --> G[Streamlit dashboard<br/>VMs and cost]
    H[GitHub Actions] -- test, build, deploy --> E
```

## How it works

1. **Input:** the last 288 values (24 hours) of CPU %, oldest first.
2. **Level-free model:** each window has its last-hour level subtracted, so the LSTM (64 units,
   one dense layer of 12) learns the *shape* of the next hour, not the absolute level. This is what
   lets it cope when the server's load moves to a new level.
3. **Uncertainty:** for every past forecast, the largest error over its hour is a score. The 90%
   radius is the finite-sample conformal quantile of the most recent 24 hours of scores.
4. **Decision:** VMs needed = ⌈upper bound ÷ capacity per VM⌉, compared with planning for the
   peak of the last 7 days.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/predict` | Body `{"cpu": [288 numbers]}`, returns `forecast`, `lower`, `upper` (12 values each) |
| GET | `/docs` | Interactive test page |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"cpu\": $(python -c 'print([40.0]*288)')}"
```

## Run it locally

```bash
git clone https://github.com/Bidarva/cloudcast.git && cd cloudcast
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r api/requirements.txt -r dashboard/requirements.txt pytest httpx pandas matplotlib

python -m pytest                         # 14 tests
uvicorn api.main:app --reload            # API on http://127.0.0.1:8000/docs
streamlit run dashboard/app.py           # dashboard, in a second terminal
```

Retrain from scratch (about 1 minute on a laptop CPU):

```bash
python scripts/get_data.py        # downloads the trace to data/cpu_5min.csv
python src/train.py               # trains, prints the tables above, saves models/
python scripts/make_figures.py    # redraws docs/*.png
```

With Docker:

```bash
docker build --platform linux/amd64 --provenance=false -t cloudcast-api .
docker run -p 8000:8000 cloudcast-api
```

## Deploy to AWS Lambda

The same image runs on Lambda through the
[AWS Lambda Web Adapter](https://github.com/aws/aws-lambda-web-adapter). Lambda only runs when
someone calls it, so a demo like this stays inside the free monthly allowance.

1. Create an IAM user with `AmazonEC2ContainerRegistryFullAccess` and `AWSLambda_FullAccess`,
   run `aws configure`, and use region `ap-southeast-1`. Set a small monthly budget alert.
2. Push the image to ECR:
   ```bash
   aws ecr create-repository --repository-name cloudcast-api --region ap-southeast-1
   ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
   REGISTRY=$ACCOUNT.dkr.ecr.ap-southeast-1.amazonaws.com
   aws ecr get-login-password --region ap-southeast-1 | docker login --username AWS --password-stdin $REGISTRY
   docker tag cloudcast-api $REGISTRY/cloudcast-api:v1 && docker push $REGISTRY/cloudcast-api:v1
   ```
3. In the Lambda console: **Create function → Container image**, name `cloudcast-api`, image
   `cloudcast-api:v1`, x86_64. Set memory to **2048 MB** and timeout to **1 min**. Add a
   **Function URL** with auth type **NONE**.
4. Open `<function-url>/docs`. The first call after a quiet spell takes a few seconds while
   TensorFlow loads; later calls are fast.
5. **Automatic deploys:** in the repo settings add the secrets `AWS_ACCESS_KEY_ID` and
   `AWS_SECRET_ACCESS_KEY`, and the variable `AWS_DEPLOY = true`. Every push to `main` then
   tests, builds, pushes and updates the function.

**Dashboard:** on [share.streamlit.io](https://share.streamlit.io), deploy `dashboard/app.py` from
this repo and add the secret `API_URL = "https://<function-url>"`.

## Project layout

```
cloudcast/            shared code: windows, baselines, conformal range, model loader
src/train.py          training and evaluation
api/main.py           FastAPI service
dashboard/app.py      Streamlit dashboard
models/               trained model (232 KB) and metrics.json
scripts/              data download and figures
tests/                unit and API tests
Dockerfile            API image, ready for Lambda
.github/workflows/    CI/CD
```

## What I learned

- A model can lose to "same time yesterday" on calm days and still be the better choice, because
  it holds up when the workload changes. Reporting both periods tells the real story.
- A conformal range calibrated once can be far too wide after a change in the workload. Using only
  recent errors keeps the range honest and useful.
- Subtracting each window's recent level was the single change that made the LSTM work across the
  level shift.
- Packaging the model once in Docker made it run the same on my laptop, in CI and on Lambda.

## Data and credits

CPU trace: `realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv` from the
[Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (AWS CloudWatch metrics). The data is
downloaded at run time and not stored in this repository.

Built by [Bidarva Mondal](https://www.linkedin.com/in/bidarva-mondal/), Master of Computing (by
Research) student at Multimedia University, Malaysia. MIT licensed.
