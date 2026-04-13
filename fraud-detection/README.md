# Realtime Graph-based AML Detection Demo

This repository implements a thesis-oriented product demo for:

`Research and implementation of a graph-based fraud detection model for near real-time online banking transfers.`

The implementation follows the architecture blocks in the supplied diagram:

1. Data source
2. Ingest and stream
3. Stream processing
4. Graph database
5. Feature engineering and offline training
6. Alert engine
7. Block engine
8. Online scoring

## Project layout

- `producer/app.py`: publish historical transactions into the history topic.
- `stream_processing/stream_to_neo4j.py`: consume the history topic and write transfers to the graph store.
- `training/feature_extraction.py`: build chronological graph features without leakage.
- `training/train_baseline.py`: logistic regression and baseline random forest.
- `training/train_random_forest.py`: final random forest, threshold search, metrics and feature importance.
- `scoring/alert_engine.py`: offline scoring and alert generation.
- `decision/block_engine.py`: ALLOW, ALERT_ONLY, REVIEW, BLOCK decisions.
- `online/send_live_from_dataset.py`: publish the live slice of the dataset.
- `online/online_scoring_consumer.py`: online scoring from the live topic.
- `app.py`: Streamlit dashboard for KPI, alerts, decisions and graph tracing.
- `src/fraud_detection`: shared domain logic, graph store, dataset, feature engineering, scoring and orchestration.

## Demo mode

The default mode uses:

- a local NDJSON topic instead of Kafka
- a local JSON graph store instead of Neo4j

This keeps the exact architecture flow while allowing the product to run end-to-end on a local machine without external infrastructure.

Artifacts are written to:

- `artifacts/features`
- `artifacts/models`
- `artifacts/scoring`
- `artifacts/decision`
- `artifacts/graph`
- `artifacts/reports`

## Run the full pipeline

```bash
python run_demo.py
```

## Run each block manually

```bash
python data_generator.py
python producer/app.py
python stream_processing/stream_to_neo4j.py
python training/feature_extraction.py
python training/train_baseline.py
python training/train_random_forest.py
python scoring/alert_engine.py
python decision/block_engine.py
python online/send_live_from_dataset.py
python online/online_scoring_consumer.py
```

## Launch the dashboard

```bash
streamlit run app.py
```

## Docker deployment skeleton

The repository also includes `docker/docker-compose.yml` with Kafka in KRaft mode, Neo4j and Spark containers so the demo can be upgraded from local mode to infrastructure-backed mode.

## Model tuning

A small tuning helper is provided to run a quick GridSearchCV over a compact grid and save a tuned model and metrics:

```bash
python training/tune_random_forest.py
```

The script writes a tuned model to `artifacts/models/random_forest_tuned.joblib` and updates `artifacts/models/metrics_predictions.json` with the tuned metrics.

## Docker: build and run

You can build a container image for the Streamlit dashboard and run the full stack (Kafka, Neo4j, Spark) with the included compose file.

Build the image (from the `fraud-detection` folder):

```bash
docker build -t aml-demo:latest .
```

Start the infrastructure and the app:

```bash
docker compose -f docker/docker-compose.yml up --build
```

The dashboard will be available at `http://localhost:8501` once the container is up.

## Recommended local Docker workflow (quick)

1. Build the Streamlit app image (run from `fraud-detection`):

```bash
docker build -t aml-demo:latest .
```

2. Start the full stack (Zookeeper, Kafka, Neo4j, app):

```bash
docker compose -f docker/docker-compose.yml up --build -d
```

3. Check service status (example):

```bash
docker ps --filter name=aml- -a
docker logs aml-app --tail 200
```

4. Run the end-to-end demo (inside container or locally):

```bash
# locally (recommended during development)
python run_demo.py

# inside the container (if you prefer):
docker exec -it aml-app bash -c "python run_demo.py"
```

## Running tuning experiments

Use the experiments runner to execute several randomized tuning runs and append results to `artifacts/models/tuning_history.jsonl`:

```bash
python training/experiments_runner.py
```

The output file `artifacts/models/tuning_history.jsonl` contains one JSON result per line.

## Notes
- `.gitignore` excludes `fraud-detection/artifacts/` so model artifacts and large outputs are not committed by default.
- If you already committed large artifact files, remove them from the index before committing new changes:

```bash
git rm -r --cached fraud-detection/artifacts || true
git add .gitignore docker/docker-compose.yml README.md
git commit -m "chore: update README; add .gitignore; fix docker-compose"
```

