import os
import warnings
import sys

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
import mlflow

# Setup logging
import logging
logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # 1. Prepare Data
    csv_url = (
        "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    )
    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception(
            "Unable to download training & test CSV. Error: %s", e
        )
        sys.exit(1)

    train, test = train_test_split(data)
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    # 2. Define Hyperparameters
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # 3. Enable Autologging
    # This single line replaces all the manual log_param, log_metric, and log_model calls!
    mlflow.sklearn.autolog()

    print(f"Starting AutoML Training Run (alpha={alpha}, l1_ratio={l1_ratio})...")

    with mlflow.start_run(run_name="AutoML_ElasticNet"):
        # Train Model
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)
        
        # Note: We don't even need to explicitly calculate metrics or predict here for logging purposes.
        # Autologging captures metrics on the training set (and validation set if provided).
        # But to be safe and verify, let's just let it run.
        
        print(f"Model trained. Check MLflow UI for parameters, metrics, and the saved model.")
        print(f"Run ID: {mlflow.active_run().info.run_id} completed.")
