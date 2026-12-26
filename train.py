import glob, os, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS = os.path.join(ROOT, "Charts_for_Report")
os.makedirs(CHARTS, exist_ok=True)

cols = ["unit", "time", "op_setting_1", "op_setting_2", "op_setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
files = glob.glob(os.path.join(ROOT, "*FD004*.txt")) + glob.glob(os.path.join(ROOT, "*.csv"))
if not files:
    raise FileNotFoundError("FD004 dataset not found in AI_ML_045_Project.")

df = pd.read_csv(files[0], sep=r"\s+", header=None, engine="python")
if df.shape[1] >= 26:
    df = df.iloc[:, :26]
    df.columns = cols
else:
    df = pd.read_csv(files[0])

for c in df.select_dtypes(include=[np.number]).columns:
    df[c] = df[c].fillna(df[c].median())

max_t = df.groupby("unit")["time"].transform("max")
df["RUL"] = max_t - df["time"]

sensors = [f"sensor_{i}" for i in range(1, 22) if f"sensor_{i}" in df.columns]
for s in sensors:
    g = df.groupby("unit")[s]
    df[f"{s}_roll_mean"] = g.transform(lambda x: x.rolling(5, min_periods=1).mean())
    df[f"{s}_roll_std"] = g.transform(lambda x: x.rolling(5, min_periods=1).std().fillna(0))
    df[f"{s}_diff"] = g.transform(lambda x: x.diff().fillna(0))

for a, b in [(1, 2), (1, 3), (2, 3)]:
    ca, cb = f"op_setting_{a}", f"op_setting_{b}"
    if ca in df.columns and cb in df.columns:
        df[f"op_{a}xop_{b}"] = df[ca] * df[cb]

drop_cols = [c for c in ["unit", "time", "RUL"] if c in df.columns]
feature_cols = [c for c in df.columns if c not in drop_cols]
X = df[feature_cols]
y = df["RUL"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Lasso_alpha_1.0": Lasso(alpha=1.0, max_iter=10000, random_state=42),
    "Ridge_alpha_0.1": Ridge(alpha=0.1, max_iter=10000, random_state=42),
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
metrics = {}
preds = {}

for name, model in models.items():
    cv_r2 = []
    for tr_idx, va_idx in kf.split(X_train_s):
        model.fit(X_train_s[tr_idx], y_train.iloc[tr_idx])
        cv_r2.append(r2_score(y_train.iloc[va_idx], model.predict(X_train_s[va_idx])))
    model.fit(X_train_s, y_train)
    p = model.predict(X_test_s)
    preds[name] = p
    metrics[name] = {
        "cv_r2_mean": float(np.mean(cv_r2)),
        "cv_r2_std": float(np.std(cv_r2)),
        "test_r2": float(r2_score(y_test, p)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, p))),
        "mae": float(mean_absolute_error(y_test, p)),
    }
    joblib.dump(model, os.path.join(ROOT, f"{name}.joblib"))

joblib.dump(scaler, os.path.join(ROOT, "scaler.joblib"))
joblib.dump(feature_cols, os.path.join(ROOT, "feature_cols.joblib"))
joblib.dump(metrics, os.path.join(ROOT, "metrics.joblib"))

plt.figure(figsize=(7, 4))
plt.hist(y, bins=40, color="#2563eb", edgecolor="white")
plt.title("RUL Distribution (Right-Skewed)")
plt.xlabel("RUL (cycles)"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "eda_rul_hist.png"), dpi=150); plt.close()

final_rul = df.groupby("unit")["RUL"].min().head(40)
plt.figure(figsize=(10, 4))
plt.bar(range(len(final_rul)), final_rul.values, color="#0f766e")
plt.title("Sample Engines Final RUL")
plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "eda_final_rul_bar.png"), dpi=150); plt.close()

for name, p in preds.items():
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(y_test[:3000], p[:3000], alpha=0.35, s=10)
    plt.xlabel("Actual RUL"); plt.ylabel("Predicted RUL")
    plt.title(f"Prediction vs Actual - {name}")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, f"pred_vs_actual_{name}.png"), dpi=150); plt.close()

    res = y_test - p
    plt.figure(figsize=(6, 4))
    plt.hist(res, bins=40, color="#dc2626", alpha=0.8)
    plt.title(f"Residuals - {name}")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, f"residuals_{name}.png"), dpi=150); plt.close()

ridge_coef = np.abs(models["Ridge_alpha_0.1"].coef_)
top_idx = np.argsort(ridge_coef)[-15:][::-1]
plt.figure(figsize=(8, 5))
plt.barh([feature_cols[i] for i in top_idx][::-1], ridge_coef[top_idx][::-1], color="#7c3aed")
plt.title("Top 15 Features (Ridge |coef|)")
plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "top15_features.png"), dpi=150); plt.close()

names = list(metrics.keys())
plt.figure(figsize=(7, 4))
plt.bar(names, [metrics[n]["test_r2"] for n in names], color=["#3b82f6", "#10b981"])
plt.title("Test R2 Comparison"); plt.ylim(0, 1.05)
plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "r2_comparison.png"), dpi=150); plt.close()

print("TRAIN_DONE", metrics)
