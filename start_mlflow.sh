#!/bin/bash
source ~/ml_project/venv/bin/activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
