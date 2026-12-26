import os, joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = Flask(__name__, template_folder=os.path.join(ROOT, "templates"))

scaler = joblib.load(os.path.join(ROOT, "scaler.joblib"))
feature_cols = joblib.load(os.path.join(ROOT, "feature_cols.joblib"))
models = {
    "Ridge_alpha_0.1": joblib.load(os.path.join(ROOT, "Ridge_alpha_0.1.joblib")),
    "Lasso_alpha_1.0": joblib.load(os.path.join(ROOT, "Lasso_alpha_1.0.joblib")),
}
REPORT_HTML = os.path.join(ROOT, "rul_batch_report.html")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None, html_report=os.path.exists(REPORT_HTML))

@app.route("/predict_single", methods=["POST"])
def predict_single():
    m_name = request.form.get("model", "Ridge_alpha_0.1")
    raw = request.form.get("values", "").strip()
    if raw:
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
        arr = np.zeros((1, len(feature_cols)))
        arr[0, :min(len(vals), len(feature_cols))] = vals[:len(feature_cols)]
    else:
        arr = np.zeros((1, len(feature_cols)))
    pred = float(models[m_name].predict(scaler.transform(arr))[0])
    alert = "MAINTENANCE ALERT (RUL < 30)" if pred < 30 else "NORMAL"
    return render_template("index.html", result=f"{m_name} -> RUL: {pred:.2f} | {alert}", html_report=os.path.exists(REPORT_HTML))

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    f = request.files["csv_file"]
    df = pd.read_csv(f, sep=None, engine="python")
    X = df.reindex(columns=feature_cols, fill_value=0).apply(pd.to_numeric, errors="coerce").fillna(0)
    preds = models["Ridge_alpha_0.1"].predict(scaler.transform(X))
    df["Predicted_RUL"] = preds
    df["Alert"] = np.where(preds < 30, "MAINTENANCE ALERT", "NORMAL")
    df.head(100).to_html(REPORT_HTML, index=False)
    alerts = int((preds < 30).sum())
    return render_template("index.html", result=f"Rows: {len(df)} | Alerts (<30): {alerts} | Mean RUL: {preds.mean():.2f}", html_report=True)

@app.route("/download_report")
def download_report():
    return send_file(REPORT_HTML, as_attachment=True)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
