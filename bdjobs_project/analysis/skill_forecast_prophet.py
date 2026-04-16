import json
import pandas as pd
import numpy as np
import warnings
import os
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
from prophet import Prophet

os.makedirs("output", exist_ok=True)

# ════════════════════════════════════════════════════════════════
# STEP 1 — Load data
# ════════════════════════════════════════════════════════════════
with open("April13_final_clean.json", "r", encoding="utf-8") as f:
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
# STEP 3 — Select top N skills
# ════════════════════════════════════════════════════════════════
TOP_N           = 15
FORECAST_MONTHS = 3

top_skills = df["skill"].value_counts().head(TOP_N).index.tolist()
print(f"\nTop {TOP_N} skills: {top_skills}\n")

all_months  = sorted(df["month"].unique())
month_index = pd.period_range(
    start=min(all_months), end=max(all_months), freq="M"
)

# ════════════════════════════════════════════════════════════════
# STEP 4 — Fit Prophet per skill and forecast
# ════════════════════════════════════════════════════════════════
results = []

for skill in top_skills:
    # Build monthly count series
    skill_df = (
        df[df["skill"] == skill]
        .groupby("month")
        .size()
        .reindex([str(m) for m in month_index], fill_value=0)
        .reset_index()
    )
    skill_df.columns = ["month", "count"]

    # Prophet requires columns: ds (datetime), y (value)
    skill_df["ds"] = pd.to_datetime(skill_df["month"] + "-01")
    skill_df["y"]  = skill_df["count"].astype(float)

    # ── Save actual values ───────────────────────────────────────
    for _, row in skill_df.iterrows():
        results.append({
            "skill":       skill,
            "month":       row["month"],
            "count":       row["y"],
            "forecast":    None,
            "ci_lower":    None,
            "ci_upper":    None,
            "type":        "actual",
            "trend_score": None,
        })

    # ── Fit Prophet ──────────────────────────────────────────────
    try:
        m = Prophet(
            yearly_seasonality=False,   # not enough data for yearly
            weekly_seasonality=False,   # monthly data, no weekly pattern
            daily_seasonality=False,
            seasonality_mode="additive",
            interval_width=0.80,        # 80% confidence interval
            changepoint_prior_scale=0.5 # more flexible trend for short data
        )

        m.fit(skill_df[["ds", "y"]])

        # Make future dataframe (monthly frequency)
        future = m.make_future_dataframe(periods=FORECAST_MONTHS, freq="MS")
        forecast = m.predict(future)

        # Extract only the forecasted future rows
        forecast_future = forecast[forecast["ds"] > skill_df["ds"].max()]

        # Trend score = average change per month in forecasted period
        trend_score = round(
            float(forecast["trend"].diff().mean()), 4
        )

        last_month = pd.Period(max(all_months), "M")
        for i, (_, row) in enumerate(forecast_future.iterrows()):
            future_month = str(last_month + (i + 1))
            results.append({
                "skill":       skill,
                "month":       future_month,
                "count":       None,
                "forecast":    round(max(0.0, row["yhat"]), 2),
                "ci_lower":    round(max(0.0, row["yhat_lower"]), 2),
                "ci_upper":    round(max(0.0, row["yhat_upper"]), 2),
                "type":        "forecast",
                "trend_score": trend_score,
            })

        fc_vals = [round(max(0.0, r["yhat"]), 1) for _, r in forecast_future.iterrows()]
        print(f"  [Prophet] {skill:<35} trend={trend_score:+.4f}  "
              f"next {FORECAST_MONTHS} months: {fc_vals}")

    except Exception as e:
        print(f"  Prophet failed for '{skill}': {e}")
        continue

# ════════════════════════════════════════════════════════════════
# STEP 5 — Save forecast CSV
# ════════════════════════════════════════════════════════════════
forecast_df = pd.DataFrame(results)
forecast_df.to_csv("output/skill_forecast_prophet13.csv", index=False)
print(f"\nSaved: output/skill_forecast_prophet13.csv")

# ════════════════════════════════════════════════════════════════
# STEP 6 — Print trend ranking
# ════════════════════════════════════════════════════════════════
if forecast_df.empty or "trend_score" not in forecast_df.columns:
    print("\nNo results to rank.")
else:
    trend_df = (
        forecast_df[["skill", "trend_score"]]
        .drop_duplicates()
        .dropna(subset=["trend_score"])
        .sort_values("trend_score", ascending=False)
    )

    print("\n" + "=" * 60)
    print("  SKILL DEMAND TREND RANKING (Prophet trend slope)")
    print("=" * 60)
    for _, row in trend_df.iterrows():
        arrow = "📈" if row["trend_score"] > 0 else "📉"
        bar   = "#" * int(abs(row["trend_score"]) * 10)
        print(f"  {arrow}  {row['skill']:<35}  {row['trend_score']:+.4f}  {bar}")