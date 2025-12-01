# Code Explanation: Manual vs. AutoML

This document explains the two Python scripts provided in the `src/` folder. Both scripts train an **ElasticNet** regression model to predict wine quality, but they interact with MLflow differently.

## 1. `train_manual.py` (Explicit Logging)

This script demonstrates the "under the hood" mechanics of MLflow. You explicitly tell MLflow what to save.

### Key Sections:

1.  **Metric Calculation:**
    ```python
    def eval_metrics(actual, pred):
        # ... calculates RMSE, MAE, R2
    ```
    We manually define how to evaluate the model's performance.

2.  **Starting a Run:**
    ```python
    with mlflow.start_run(run_name="Manual_ElasticNet"):
    ```
    This context manager tells MLflow to begin a new tracking session.

3.  **Manual Logging:**
    - **Parameters:** Configuration variables that control the training.
      ```python
      mlflow.log_param("alpha", alpha)
      mlflow.log_param("l1_ratio", l1_ratio)
      ```
    - **Metrics:** Quantitative results of the training.
      ```python
      mlflow.log_metric("rmse", rmse)
      # ...
      ```
    - **Model Artifacts:** The actual serialized model file (e.g., `model.pkl`).
      ```python
      mlflow.sklearn.log_model(lr, "model")
      ```

**Why use this?** It gives you 100% control. You decide exactly which metrics are important and when to log them.

---

## 2. `train_automl.py` (Autologging)

This script demonstrates the convenience of MLflow's framework integrations.

### Key Differences:

1.  **Autologging Command:**
    ```python
    mlflow.sklearn.autolog()
    ```
    This single line patches the `sklearn` library. When you call `.fit()`, MLflow automatically captures:
    - All constructor parameters of the model (alpha, l1_ratio, etc.).
    - Common metrics (R2, MSE) on the training set.
    - The model artifact itself.
    - Technical tags (library version, user, source file).

2.  **Simplified Code:**
    Notice that the explicit calls to `log_param`, `log_metric`, and `log_model` are gone. The script focuses purely on data preparation and model training.

**Why use this?** It saves time and ensures consistent logging across different experiments without writing boilerplate code.
