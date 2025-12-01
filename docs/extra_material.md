# Extra Material

Here are resources to deepen your understanding of MLOps and MLflow.

## Official Documentation
- **MLflow Tracking:** [https://mlflow.org/docs/latest/tracking.html](https://mlflow.org/docs/latest/tracking.html)
  - Learn about Runs, Experiments, and Artifacts.
- **MLflow Model Registry:** [https://mlflow.org/docs/latest/model-registry.html](https://mlflow.org/docs/latest/model-registry.html)
  - How to manage model lifecycles (Staging, Production, Archived).
- **Scikit-Learn Autologging:** [https://mlflow.org/docs/latest/python_api/mlflow.sklearn.html](https://mlflow.org/docs/latest/python_api/mlflow.sklearn.html)

## Concepts
- **The MLOps Lifecycle:**
  1.  **Experimentation:** Data analysis, feature engineering, model selection. (Focus of this lab)
  2.  **Reproducibility:** Ensuring the same code + data yields the same result.
  3.  **Deployment:** Serving the model via API or batch process.
  4.  **Monitoring:** Tracking model performance in the real world.

## Further Reading
- **"Machine Learning Engineering" by Andriy Burkov**
- **Google's "Hidden Technical Debt in Machine Learning Systems" Paper**
- **The Twelve-Factor App methodology applied to ML**

## Docker Tips
- **Inspect the Database:**
  You can connect to the Postgres container to see the raw MLflow tables:
  ```bash
  docker exec -it <project_name>_postgres_1 psql -U mlflow
  ```
- **Inspect MinIO:**
  Access the MinIO console at [http://localhost:9001](http://localhost:9001) (User: `minio`, Pass: `minio123`) to browse the saved artifacts manually.
