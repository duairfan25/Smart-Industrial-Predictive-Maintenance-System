"""Viva demo: tensor shapes of one batch, then live prediction with the model logged in MLflow."""
import json

import mlflow
import pandas as pd

from core import load_config

cfg = load_config()
info = json.loads(cfg.report_file("final_run.json").read_text())
trace = json.loads(cfg.report_file("batch_trace.json").read_text())

print("Input batch:", trace["input_shape"], " target:", trace["target_shape"])
for row in trace["layers"]:
    print(f"  {row['layer']:<22} {row['input_shape']} -> {row['output_shape']}")
print(f"Loss: {trace['loss_value']:.4f} ({trace['loss_function']})\n")

mlflow.set_tracking_uri(info["tracking_uri"])
model = mlflow.pyfunc.load_model(info["model_uri_pyfunc"])
machine = pd.DataFrame([{"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
                         "Rotational speed [rpm]": 1300, "Torque [Nm]": 65.0, "Tool wear [min]": 200}])
print(model.predict(machine))
