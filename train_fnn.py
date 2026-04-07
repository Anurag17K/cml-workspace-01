"""
train_fnn.py
============
Feedforward Neural Network (FNN) for predicting:
  - rmax_tflops  : supercomputer performance (speed)
  - power_kw     : energy consumption (sustainability)

Data: Combined TOP500 + Green500 lists (green500_all.csv)

Usage:
    python train_fnn.py

Outputs:
    metrics.txt          - R², RMSE, MAE for both targets
    residuals_plot.png   - Predicted vs Actual scatter plots
    learning_curve.png   - Training loss curve (loss vs epochs)
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "Data", "combined_csv", "green500_all.csv")
METRICS    = os.path.join(BASE_DIR, "metrics.txt")
PLOT_RES   = os.path.join(BASE_DIR, "residuals_plot.png")
PLOT_LC    = os.path.join(BASE_DIR, "learning_curve.png")

# ── Config ─────────────────────────────────────────────────────────────────────
TARGETS   = ["rmax_tflops", "power_kw"]
FEATURES  = [
    "rpeak_tflops",
    "total_cores",
    "processor_speed_mhz",
    "acceleratorcoprocessor_cores",
    "cores_per_socket",
    "year",
    "processor_generation",   # categorical → encoded
    "interconnect_family",    # categorical → encoded
]
RANDOM_STATE = 42
TEST_SIZE    = 0.20

# FNN architecture (sklearn MLPRegressor)
FNN_PARAMS = dict(
    hidden_layer_sizes = (256, 128, 64),   # 3 hidden layers
    activation         = "relu",
    solver             = "adam",
    max_iter           = 500,
    early_stopping     = True,
    validation_fraction= 0.15,
    n_iter_no_change   = 20,
    random_state       = RANDOM_STATE,
    verbose            = False,
)

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("=" * 60)
print("  FNN Training — TOP500 / Green500 Supercomputer Data")
print("=" * 60)
print(f"\n[1/6] Loading data from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"      Raw shape: {df.shape}")

# Filter to 2013+ (matches notebook strategy)
df = df[df["year"] >= 2013].copy()
print(f"      After 2013 filter: {df.shape}")

# ── 2. Feature engineering ─────────────────────────────────────────────────────
print("\n[2/6] Engineering features & encoding categoricals...")

# Encode categorical columns
cat_cols = ["processor_generation", "interconnect_family"]
for col in cat_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# Keep only columns we need
available_features = [f for f in FEATURES if f in df.columns]
available_targets  = [t for t in TARGETS  if t in df.columns]

# Drop rows missing any feature or target
df_ml = df[available_features + available_targets].dropna()
print(f"      Features used  : {available_features}")
print(f"      Targets        : {available_targets}")
print(f"      Clean rows     : {len(df_ml)}")

X = df_ml[available_features].values
results = {}

# ── 3. Train one FNN per target ────────────────────────────────────────────────
print("\n[3/6] Training FNN models...")

trained_models = {}
for target in available_targets:
    y = df_ml[target].values
    print(f"\n  → Target: {target}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Pipeline: StandardScaler + FNN (critical — neural nets need scaled inputs)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("fnn",    MLPRegressor(**FNN_PARAMS)),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    r2   = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae  = mean_absolute_error(y_test, preds)

    results[target] = {
        "r2": r2, "rmse": rmse, "mae": mae,
        "y_test": y_test, "preds": preds,
        "loss_curve": pipe.named_steps["fnn"].loss_curve_,
    }
    trained_models[target] = pipe

    print(f"     R²   : {r2:.4f}")
    print(f"     RMSE : {rmse:,.2f}")
    print(f"     MAE  : {mae:,.2f}")

# ── 4. Save metrics ────────────────────────────────────────────────────────────
print(f"\n[4/6] Saving metrics → {METRICS}")

unit_map = {"rmax_tflops": "TFlops", "power_kw": "kW"}
lines = ["FNN Model Results\n", "=" * 40 + "\n"]
for target, m in results.items():
    unit = unit_map.get(target, "")
    lines += [
        f"\nTarget: {target}\n",
        f"  R²   = {m['r2']:.4f}\n",
        f"  RMSE = {m['rmse']:,.2f} {unit}\n",
        f"  MAE  = {m['mae']:,.2f} {unit}\n",
    ]

lines += [
    "\n" + "=" * 40 + "\n",
    "Architecture : 3 hidden layers (256 → 128 → 64)\n",
    "Activation   : ReLU\n",
    "Optimiser    : Adam\n",
    "Max epochs   : 500 (early stopping enabled)\n",
    f"Train/Test   : {int((1-TEST_SIZE)*100)}% / {int(TEST_SIZE*100)}%\n",
    f"Features     : {available_features}\n",
]

with open(METRICS, "w") as f:
    f.writelines(lines)
print("      Done.")

# ── 5. Predicted vs Actual plots ───────────────────────────────────────────────
print(f"\n[5/6] Saving residuals plot → {PLOT_RES}")

fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 6))
if len(results) == 1:
    axes = [axes]

colors = ["#2196F3", "#4CAF50"]
for ax, (target, m), color in zip(axes, results.items(), colors):
    y_test = m["y_test"]
    preds  = m["preds"]
    unit   = unit_map.get(target, "")

    ax.scatter(y_test, preds, alpha=0.4, s=18, color=color, edgecolors="none")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel(f"Actual {target} ({unit})", fontsize=11)
    ax.set_ylabel(f"Predicted {target} ({unit})", fontsize=11)
    ax.set_title(
        f"FNN — {target}\nR²={m['r2']:.4f}  RMSE={m['rmse']:,.0f} {unit}",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle("Feedforward Neural Network: Predicted vs Actual", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(PLOT_RES, dpi=150, bbox_inches="tight")
plt.close()
print("      Done.")

# ── 6. Learning curves (loss vs epoch) ────────────────────────────────────────
print(f"\n[6/6] Saving learning curve → {PLOT_LC}")

fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5))
if len(results) == 1:
    axes = [axes]

for ax, (target, m), color in zip(axes, results.items(), colors):
    loss = m["loss_curve"]
    ax.plot(range(1, len(loss) + 1), loss, color=color, linewidth=2)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Training Loss (MSE)", fontsize=11)
    ax.set_title(f"Learning Curve — {target}", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.annotate(
        f"Converged at epoch {len(loss)}",
        xy=(len(loss), loss[-1]),
        xytext=(len(loss) * 0.6, max(loss) * 0.7),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=9,
    )

plt.suptitle("FNN Training Loss Curves", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(PLOT_LC, dpi=150, bbox_inches="tight")
plt.close()
print("      Done.")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Training Complete!")
print("=" * 60)
print(f"  metrics.txt        → {METRICS}")
print(f"  residuals_plot.png → {PLOT_RES}")
print(f"  learning_curve.png → {PLOT_LC}")
print()
for target, m in results.items():
    unit = unit_map.get(target, "")
    print(f"  {target:<20}  R²={m['r2']:.4f}  RMSE={m['rmse']:>10,.2f} {unit}")
print()
