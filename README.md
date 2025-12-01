# Simple MLOps Lab: Hello World

This lab provides a minimal, self-contained environment to understand the basics of MLOps using MLflow.

## What is this?
It's a "Hello World" example showing:
1.  **Infrastructure**: A local MLflow server with a real Database (Postgres) and Object Storage (MinIO).
2.  **Manual Logging**: How to explicitly log parameters, metrics, and models in your code.
3.  **Auto Logging**: How to use MLflow's "AutoML" features to automatically capture everything with one line of code.

## Architecture
```mermaid
graph LR
    Script[Python Script] -->|Logs| MLflow[MLflow Server]
    MLflow -->|Metadata| DB[(Postgres)]
    MLflow -->|Artifacts| S3[(MinIO)]
```

## Quick Start

### 1. Start the Environment
Run the following command to spin up the infrastructure (MLflow, Postgres, MinIO) and the Lab Runner container.

```bash
cd lab
docker compose up --build -d
```

Access the **MLflow UI** at [http://localhost:5000](http://localhost:5000).

### 2. Run the Manual Training Example
This script explicitly logs every parameter and metric. Read `src/train_manual.py` to see how it works.

```bash
# Run inside the lab-runner container
docker compose run --rm lab-runner python train_manual.py 0.5 0.5
```

Go to the MLflow UI. You will see a run named **Manual_ElasticNet**. Click it to see the manually logged "rmse", "alpha", and the "model" artifact.

### 3. Run the "AutoML" Example
This script uses `mlflow.sklearn.autolog()`. Read `src/train_automl.py` to see how much simpler it is.

```bash
# Run inside the lab-runner container
docker compose run --rm lab-runner python train_automl.py 0.2 0.2
```

Go to the MLflow UI. You will see a run named **AutoML_ElasticNet**. Notice it captured even *more* information (like `training_score`, `estimator_class`, etc.) without you writing extra code.

### 4. Cleanup
To stop everything:
```bash
docker compose down
```
