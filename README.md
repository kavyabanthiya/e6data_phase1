# SQL Query Investigation & Optimisation Agent

## Quick start

This guide is for the project folder you already have open. You do not need Git or GitHub to run it locally.

### 1. Check `.env`

Open `.env` in this folder and make sure these settings are filled in:

```dotenv
POSTGRES_PASSWORD=<your local database password>
READONLY_DB_PASSWORD=<a different local database password>
GROQ_API_KEY=<your Groq key>
LLM_PROVIDER=groq
```

Keep `.env` private. Never paste the key into chat or commit this file.

### 2. Start the app

Open PowerShell in this project folder and run:

```powershell
docker compose up -d --build
```

The first startup creates the database schema and synthetic sample data. This can take a few minutes. Check that the API is ready:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

You should see `status: ready` and `database: ready`.

### 3. Send a sample query

Paste this into PowerShell. It asks the agent to inspect a date filter that can prevent PostgreSQL from using the `order_date` index directly:

```powershell
$body = @{ sql = "SELECT order_id FROM orders WHERE DATE(order_date) = DATE '2024-03-15'" } | ConvertTo-Json -Compress
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/analyse' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120
$result | ConvertTo-Json -Depth 12
```

Read `report.status`, `report.diagnosis`, and `report.candidates` in the response. `NO_CHANGE` is a valid result: the agent only recommends a rewrite if it can prove equivalent results and measure an improvement. The run ID can be used to find the matching entry in `logs/runs.jsonl`.

### 4. Browse and run the curated query suite

The suite is in `data/query_suite.json`, separately from the application code. It contains curated query text, IDs, categories, difficulty labels, and descriptions. It intentionally contains no expected timings or speedup claims.

List the queries:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/query-suite | ConvertTo-Json -Depth 6
```

Execute one query against PostgreSQL (read-only, with at most 100 result rows):

```powershell
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/query-suite/Q003/execute' -Method Post
$result | ConvertTo-Json -Depth 8
```

Ask the agent to analyze a suite query and include its ID in the run trace:

```powershell
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/query-suite/Q003/analyse' -Method Post -TimeoutSec 120
$result | ConvertTo-Json -Depth 12
```

You can still submit arbitrary supported SQL to `POST /analyse` as described above. Suite execution returns bounded rows in the API response; run traces store only the result columns, types, row count, and truncation flag, not the result rows.

To stop the local services later, run `docker compose down`. Your database data persists in its Docker volume.

### Git can wait

First get the local health check and sample query working. Git is useful afterward to track code changes or connect to GitHub for backup/sharing, but it is not needed to run the project. Keep `.env` and API keys out of Git.

## Database environment

Docker Compose starts PostgreSQL 16 and the FastAPI service. On first startup, the app waits for PostgreSQL, creates the schema, seeds deterministic synthetic data, analyzes the tables, and provisions a separate read-only API role before serving requests. The seed is versioned and repeat startup does not reseed the database. PostgreSQL data persists in a Docker named volume and application logs use `./logs`.

The generated dataset contains 10,000 customers, 100,000 orders, 500,044 order items, 5,000 products, and 20 categories. It is synthetic and is not representative of production workloads. The API and database ports bind to localhost by default.

## Deterministic tools

SQLGlot parses the PostgreSQL dialect and rejects unsupported or potentially volatile statements. The tools use the configured sample database to retrieve schema/index metadata and `EXPLAIN` plans. Query execution uses the read-only role, read-only transactions, statement timeouts, and bounded fetches. Equivalence checks use a repeatable-read snapshot and preserve duplicate rows and `NULL`s. Benchmarks require an equivalent result first, warm both queries, run bounded repetitions, and report medians with local-environment caveats.

Run the test suite in the API container with `docker compose exec -T api pytest -q`. Database integration tests run when the container's sample database environment is present; outside Compose they are skipped.

## Trace logs

Each analysis or suite execution appends one JSON object to `logs/runs.jsonl`. Records include the run and optional suite query IDs, original SQL, retrieved metadata, baseline and candidate plans, diagnosis, candidate SQL and safety/equivalence/benchmark results, final status, errors, and token usage when available. Suite execution traces exclude result rows; analysis tools do not log raw result rows. API keys and credentials are not written to traces.

Every meaningful operation also appends a correlated event record to `logs/events.jsonl`. Events have IDs and sequence numbers and cover query receipt, safety/parsing, metadata, plans, LLM requests/responses, candidates, equivalence checks, benchmarks, final decisions and errors. Evaluation-scoped copies are stored beside their run traces under `logs/evaluations/<evaluation_id>/`.

The records serve different purposes:

- **Run-level logs** (`runs.jsonl`) summarize one complete agent run.
- **Event-level logs** (`events.jsonl`) show the chronological operations within that run.
- **Diagnostic findings** flag potential issues deterministically from the logs. They are evidence for investigation, not an LLM judgment.
- A **confirmed bug** requires a finding to be reproduced and verified manually; a diagnostic finding alone does not establish one.

## Evaluation infrastructure

The 25-query catalog lives in `data/query_suite.json`. Validate that every entry resolves against the running PostgreSQL schema using metadata retrieval and `EXPLAIN` only:

```powershell
docker compose exec -T api python -m database.query_suite --validate-schema
```

Prepare and run the formal evaluation later, only when you are ready. The runner snapshots the exact suite, creates a unique evaluation ID, and analyzes queries sequentially through the same agent pipeline as the API. It performs one LLM analysis per query, uses one warm-up per query version and five measured benchmark repetitions. The existing agent schema supports at most two candidates per query.

```powershell
docker compose exec -T api python -m evaluation.run_evaluation
```

To resume an interrupted evaluation, use its printed evaluation ID. Successful terminal outcomes are skipped; failed or deferred queries are retried, while the snapshot and resume history are retained:

```powershell
docker compose exec -T api python -m evaluation.run_evaluation --evaluation-id <evaluation-id> --resume
```

Groq requests use the SDK with `max_retries=0` and one application-level retry loop of at most three total attempts. HTTP 429 responses preserve their status, provider request ID, safe error details, rate-limit headers and reset information. `Retry-After` is the minimum wait; token reset windows can extend it. Permanent authentication, billing and malformed-request errors are not retried, and daily quota exhaustion is deferred with its reset evidence when available.

The command-line runner is sequential (concurrency 1), processes batches of three by default, waits 25 seconds between requests and 60 seconds between batches, and persists progress after every query. Provider reset headers can impose longer waits. Override these values for a controlled small run:

```powershell
docker compose exec -T api python -m evaluation.run_evaluation --limit 3 --batch-size 3 --llm-pacing-seconds 25 --batch-pause-seconds 60
```

Run selected queries with repeated `--query-id` options. Resume retries only failed, deferred or pending IDs and never reruns successful terminal outcomes:

```powershell
docker compose exec -T api python -m evaluation.run_evaluation --evaluation-id <evaluation-id> --resume --query-id Q008 --query-id Q010
```

To skip a specific query ID in a new evaluation, add `--skip-query-id Q007`. You can limit a deliberate smoke run with `--limit 1`; the default limit is 25. The evaluation runner does not run when the API starts.

Analyze an evaluation and regenerate its reports with:

```powershell
docker compose exec -T api python -m evaluation.analyse_logs --evaluation-id <evaluation-id>
```

For one flagged case, use its query ID and run ID to find records in `logs/evaluations/<evaluation-id>/runs.jsonl` and `events.jsonl`; the diagnostic JSON also lists event IDs, evidence, and suggested investigation. The per-evaluation suite snapshot, run/event traces, `evaluation_summary.json`, diagnostic findings and Markdown report are kept in that same evaluation directory. The latest readable report is `reports/evaluation_report.md`; earlier reports are archived under `reports/evaluations/<evaluation-id>/`.

The formal 25-query evaluation is a separate Phase 2 activity and has not been run as part of this infrastructure work.

The API allows at most two simultaneous analyses and uses a four-connection PostgreSQL pool. Model requests have a 20-second timeout; Groq transient failures use the bounded rate-limit retry policy above.

## Configuration

`.env.example` lists the required settings for creating `.env`. Keep the owner and read-only database passwords distinct. The LLM is not called during Gate 1 database initialization.

The default Groq model is `openai/gpt-oss-120b`. See Groq's [supported models](https://console.groq.com/docs/models) and [tool use documentation](https://console.groq.com/docs/tool-use/overview) for current model capabilities.
