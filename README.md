# Smart Industrial Predictive Maintenance System

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python run_pipeline.py          # ETL -> EDA -> baseline -> Optuna -> final -> test -> report
    python -m pytest tests.py -q    # testing
    python demo.py                  # batch shapes + live prediction from MLflow
    streamlit run app.py            # dashboard
    mlflow ui --backend-store-uri sqlite:///mlflow.db

| File | Contents |
|---|---|
| core.py | config, theme colours, risk bands, MLflow helpers, metrics and plots |
| data.py | validation, ETL, preprocessing, EDA |
| model.py | Dataset/DataLoader, network, training loop, predictor, sklearn baseline |
| experiment.py | Optuna tuning, final training, MLflow logging |
| evaluate.py | test evaluation and reports |
| app.py | dashboard |
| tests.py | all tests |
| run_pipeline.py | runs the stages |
| config.yaml | paths, seed, search ranges |
