# MLOps Lab: Class Plan

## Overview
This lab introduces the fundamental concepts of MLOps using **MLflow**, a platform for the machine learning lifecycle. You will learn how to track experiments, manage model parameters, and log metrics.

## Objectives
1.  **Understand Experiment Tracking:** Learn why tracking parameters and metrics is crucial for reproducibility.
2.  **Manual Logging:** Gain hands-on experience explicitly logging artifacts using the MLflow API.
3.  **Autologging:** Discover how MLflow can automatically capture relevant information with minimal code changes.
4.  **Infrastructure as Code:** Interact with a Docker-based environment containing MLflow, Postgres (metadata), and MinIO (artifact storage).

## Lab Agenda

### Part 1: Environment Setup
- Explore the `infra/` folder.
- Understand the `docker-compose.yml` services:
    - **MLflow Server:** The UI and API handler.
    - **Postgres:** Database for storing run metadata (parameters, metrics).
    - **MinIO:** S3-compatible object storage for heavy artifacts (model files, plots).
- Build and start the infrastructure.

### Part 2: Manual Logging (`train_manual.py`)
- Run a training script that uses `mlflow.log_param()`, `mlflow.log_metric()`, and `mlflow.sklearn.log_model()`.
- Observe how data appears in the MLflow UI.
- Change hyperparameters (alpha, l1_ratio) and run again to compare results.

### Part 3: Autologging (`train_automl.py`)
- Run a simplified script using `mlflow.sklearn.autolog()`.
- Compare the code complexity with the manual version.
- Verify that metrics, parameters, and models are still captured automatically.

### Part 4: Analysis
- Use the MLflow UI (http://localhost:5000) to compare runs.
- Discuss the trade-offs between manual control and automatic convenience.
