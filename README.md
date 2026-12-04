# AI-Powered Customer Support Ticket Classification and Routing

A self-contained ML solutions engineering prototype that classifies incoming support requests into billing, technical, account and service categories, exposes a FastAPI prediction endpoint, and suggests a support queue or manual review. No paid API or cloud account is required.

## Architecture

```mermaid
flowchart LR
  A[Browser or API client] --> B[FastAPI validation]
  B --> C[TF-IDF features]
  C --> D[Logistic regression]
  D --> E{Confidence meets threshold and known vocabulary?}
  E -->|Yes| F[Category support queue]
  E -->|No| G[Manual review]
```

## Reproduce locally

Python 3.10–3.12 is recommended. On Windows, open PowerShell in the repository and run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

This installs dependencies into a local virtual environment, trains the classifier, runs tests and starts the API. Open **http://127.0.0.1:8000** for the review UI or **http://127.0.0.1:8000/docs** for Swagger.

Alternatively, on macOS/Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m app.train
python -m pytest -q
python -m uvicorn app.main:app
```

Optional Docker: `docker build -t support-ticket-router .` then `docker run --rm -p 127.0.0.1:8000:8000 support-ticket-router`. Docker configuration is supplied but not validated in the original build environment.

## Data and evaluation

The included dataset has 260 hand-authored **synthetic** English tickets. There are 160 training, 40 validation and 60 held-out test examples, balanced across the four classes. No real customer data is included. The partitions are authored separately and checked for exact normalized text duplicates. Similar real-world intents can appear in all splits; this is not a guarantee against semantic overlap.

Pandas loads and validates the data. A scikit-learn Pipeline fits TF-IDF (unigrams and bigrams) and logistic regression on training text only. The routing cutoff is selected using the validation split, choosing the lowest candidate threshold with at least 10 routed examples and at least 90% routed validation accuracy; if none qualifies, the cutoff is 1.0. Test data is evaluated separately. Confidence is the maximum model probability, not a calibrated guarantee. Unrecognized vocabulary is always sent to manual review.

Results from the initial run (scikit-learn 1.8.0):

| Metric | Result |
|---|---:|
| Test accuracy | 85.00% |
| Weighted F1 | 84.95% |
| Routing threshold | 0.40 |
| Automatically routed | 46 / 60 |
| Manual review | 14 / 60 |
| Accuracy among automatically routed | 89.13% |

See [`reports/metrics.json`](reports/metrics.json) for per-class precision/recall/F1, confusion matrix and validation threshold trials, and [`reports/test_predictions.csv`](reports/test_predictions.csv) for individual test results. The 87% resume target is **not** demonstrated by this run. Do not present synthetic-demo results as real-customer or production performance. Small-sample results are uncertain and may vary with dependency versions. A real deployment requires representative labeled tickets, calibration, drift monitoring, privacy/security controls and validation of the desired routing accuracy on fresh data.

## API contract

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Browser review interface |
| GET | `/health` | Readiness (503 if model missing) |
| POST | `/predict` | Predict category and suggested queue |
| GET | `/docs` | Interactive API documentation |

Request body:

```json
{"text":"I was charged twice for my subscription."}
```

The response includes `category`, `confidence`, `threshold`, `route`, `needs_review`, `reason` and all four `probabilities`. Invalid or empty requests return HTTP 422. The browser interface includes example tickets, probability bars and a temporary prediction history; it does not store ticket text in history. Routing is a recommendation returned by the API, not a connection to a live ticketing system.

Try in PowerShell after launching the server:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '{"text":"The application crashes whenever I upload a file."}'
```

## Repository layout

```text
app/                  Training pipeline, API, configuration, HTML UI
 data/                Train, validation and test CSV files
 reports/             Initial evaluation metrics and predictions
 tests/               Automated classifier, validation and API tests
 .github/workflows/   CI configuration
 run.ps1              Local Windows setup, test and run
 publish.ps1          Publish a new private GitHub repository
```

The trained joblib file is generated locally and excluded from Git; only load trusted locally generated model files. To evaluate your own data, provide a directory containing `train.csv`, `validation.csv`, `test.csv` with columns `ticket_id,text,category`, then run `python -m app.train --data-dir PATH`. Use distinct examples and IDs across partitions, and choose the split strategy appropriate to your real data.

## Publish to GitHub

From the project folder run `powershell -NoProfile -ExecutionPolicy Bypass -File .\publish.ps1`. The script uses your GitHub CLI login, installs GitHub CLI via winget if needed, creates a new **private** repository named `ai-support-ticket-routing`, and pushes the project. It does not overwrite an existing repo. Git must already be installed. Authentication or installation may require browser approval. Review the code before publishing, and change repository visibility later if you want a public portfolio.
