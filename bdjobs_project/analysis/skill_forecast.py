import json
import pandas as pd
import numpy as np
import warnings
import os
from datetime import datetime, timedelta
from collections import Counter

warnings.filterwarnings("ignore")

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

os.makedirs("output", exist_ok=True)
os.makedirs("output/charts", exist_ok=True)

# ════════════════════════════════════════════════════════════════
# STEP 1 — Load data
# ════════════════════════════════════════════════════════════════
with open("bdjobs_final_clean.json", "r", encoding="utf-8") as f:
    jobs = json.load(f)

print(f"Loaded {len(jobs)} jobs")

# ════════════════════════════════════════════════════════════════
# STEP 2 — Build skill timeline
# ════════════════════════════════════════════════════════════════
records = []

for job in jobs:
    deadline_str = job.get("deadline", "")
    skills       = job.get("skills", [])
    if not deadline_str or not skills:
        continue
    try:
        deadline     = datetime.strptime(deadline_str, "%d %b %Y")
        posting_date = deadline - timedelta(days=30)
        month        = posting_date.strftime("%Y-%m")
        for skill in skills:
            skill = skill.strip().lower()
            if skill:
                records.append({"month": month, "skill": skill})
    except Exception:
        continue

df = pd.DataFrame(records)
print(f"Total skill-month records: {len(df)}")
print(f"Months in data: {sorted(df['month'].unique())}")

# ════════════════════════════════════════════════════════════════
# STEP 3 — Select top N skills to forecast
# ════════════════════════════════════════════════════════════════
TOP_N         = 15
FORECAST_MONTHS = 3

top_skills = df["skill"].value_counts().head(TOP_N).index.tolist()
print(f"\nTop {TOP_N} skills: {top_skills}\n")

all_months     = sorted(df["month"].unique())
month_index    = pd.period_range(
    start=min(all_months), end=max(all_months), freq="M"
)

# ════════════════════════════════════════════════════════════════
# STEP 4 — ADF Stationarity test helper
# ════════════════════════════════════════════════════════════════
def check_stationarity(series):
    """Return True if series is stationary (no differencing needed)."""
    if len(series) < 4:
        return False
    try:
        result = adfuller(series.dropna())
        return result[1] < 0.05   # p-value < 0.05 = stationary
    except Exception:
        return False

# ════════════════════════════════════════════════════════════════
# STEP 5 — Auto-select ARIMA order
# ════════════════════════════════════════════════════════════════
def get_arima_order(series):
    """
    Auto-pick (p, d, q) based on series properties.
    - d=0 if already stationary, else d=1
    - p and q kept at 1 for small datasets
    """
    stationary = check_stationarity(series)
    d = 0 if stationary else 1
    return (1, d, 1)

# ════════════════════════════════════════════════════════════════
# STEP 6 — Fit ARIMA per skill and forecast
# ════════════════════════════════════════════════════════════════
results = []

for skill in top_skills:
    skill_df = (
        df[df["skill"] == skill]
        .groupby("month")
        .size()
        .reindex([str(m) for m in month_index], fill_value=0)
    )

    series = skill_df.values.astype(float)

    if len(series) < 3:
        print(f"  Skipping '{skill}' — not enough data points ({len(series)})")
        continue

    order = get_arima_order(pd.Series(series))

    try:
        model  = ARIMA(series, order=order)
        fitted = model.fit()

        forecast_obj = fitted.get_forecast(steps=FORECAST_MONTHS)
        forecast_mean = forecast_obj.predicted_mean
        conf_int      = forecast_obj.conf_int(alpha=0.2)   # 80% CI

        # ── Trend score from AR coefficient ─────────────────────────
        try:
            trend_score = round(float(fitted.arparams[0]), 4)
        except Exception:
            trend_score = 0.0

        # ── Save actual values ───────────────────────────────────────
        for i, month_str in enumerate(skill_df.index):
            results.append({
                "skill":       skill,
                "month":       month_str,
                "count":       float(series[i]),
                "forecast":    None,
                "ci_lower":    None,
                "ci_upper":    None,
                "type":        "actual",
                "arima_order": str(order),
                "trend_score": trend_score,
            })

        # ── Save forecasted values ───────────────────────────────────
        last_month = pd.Period(max(all_months), "M")
        for i in range(FORECAST_MONTHS):
            future_month = str(last_month + (i + 1))
            fc_val       = max(0.0, float(forecast_mean[i]))
            ci_lo        = max(0.0, float(conf_int[i][0]))
            ci_hi        = max(0.0, float(conf_int[i][1]))
            results.append({
                "skill":       skill,
                "month":       future_month,
                "count":       None,
                "forecast":    round(fc_val, 2),
                "ci_lower":    round(ci_lo, 2),
                "ci_upper":    round(ci_hi, 2),
                "type":        "forecast",
                "arima_order": str(order),
                "trend_score": trend_score,
            })

        print(f"  [{order}] {skill:<35} trend={trend_score:+.4f}  "
              f"next 3 months: {[round(v,1) for v in forecast_mean]}")

    except Exception as e:
        print(f"  ARIMA failed for '{skill}': {e}")
        continue

# ════════════════════════════════════════════════════════════════
# STEP 7 — Save forecast CSV
# ════════════════════════════════════════════════════════════════
forecast_df = pd.DataFrame(results)
forecast_df.to_csv("output/skill_forecast_arima.csv", index=False)
print(f"\nSaved: output/skill_forecast_arima.csv")

# ════════════════════════════════════════════════════════════════
# STEP 8 — Print trend ranking
# ════════════════════════════════════════════════════════════════
trend_df = (
    forecast_df[["skill", "trend_score"]]
    .drop_duplicates()
    .sort_values("trend_score", ascending=False)
)

print("\n" + "=" * 55)
print("  SKILL DEMAND TREND RANKING (ARIMA AR coefficient)")
print("=" * 55)
for _, row in trend_df.iterrows():
    arrow = "UP  " if row["trend_score"] > 0 else "DOWN"
    bar   = "#" * int(abs(row["trend_score"]) * 20)
    print(f"  {arrow}  {row['skill']:<32}  {row['trend_score']:+.4f}  {bar}")