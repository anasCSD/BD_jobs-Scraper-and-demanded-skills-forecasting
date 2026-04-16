import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("output/charts", exist_ok=True)

df = pd.read_csv("output/skill_forecast_arima.csv")

# ════════════════════════════════════════════════════════════════
# CHART 1 — Forecast lines with confidence intervals (top 9)
# ════════════════════════════════════════════════════════════════
skills = df["skill"].unique()[:9]
fig, axes = plt.subplots(3, 3, figsize=(16, 11))
fig.suptitle("Skill demand forecast — ARIMA model (shaded = 80% confidence interval)",
             fontsize=13, fontweight="bold")

for ax, skill in zip(axes.flatten(), skills):
    actual   = df[(df["skill"] == skill) & (df["type"] == "actual")]
    forecast = df[(df["skill"] == skill) & (df["type"] == "forecast")]
    order    = actual["arima_order"].iloc[0] if not actual.empty else ""

    # Actual
    ax.plot(actual["month"], actual["count"],
            color="#185FA5", linewidth=2, marker="o", markersize=4, label="Actual")

    # Forecast line
    ax.plot(forecast["month"], forecast["forecast"],
            color="#D85A30", linewidth=2, marker="o", markersize=4,
            linestyle="--", label="Forecast")

    # Confidence interval shading
    ax.fill_between(
        forecast["month"],
        forecast["ci_lower"],
        forecast["ci_upper"],
        color="#D85A30", alpha=0.15, label="80% CI"
    )

    ax.set_title(f"{skill.title()}  {order}", fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig("output/charts/arima_forecast_grid.png", dpi=150)
plt.close()
print("Saved: arima_forecast_grid.png")

# ════════════════════════════════════════════════════════════════
# CHART 2 — Trend ranking bar chart
# ════════════════════════════════════════════════════════════════
trend_df = (
    df[["skill", "trend_score"]]
    .drop_duplicates()
    .sort_values("trend_score", ascending=True)
)

colors = ["#E24B4A" if t < 0 else "#1D9E75" for t in trend_df["trend_score"]]

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(trend_df["skill"], trend_df["trend_score"], color=colors, height=0.6)
ax.axvline(x=0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("ARIMA AR(1) coefficient  (positive = growing demand)", fontsize=11)
ax.set_title("Skill demand trend — growing vs declining (ARIMA)",
             fontsize=13, fontweight="bold")

growing  = mpatches.Patch(color="#1D9E75", label="Growing demand")
dropping = mpatches.Patch(color="#E24B4A", label="Declining demand")
ax.legend(handles=[growing, dropping], fontsize=10)
ax.grid(True, axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("output/charts/arima_trend_ranking.png", dpi=150)
plt.close()
print("Saved: arima_trend_ranking.png")

# ════════════════════════════════════════════════════════════════
# CHART 3 — Combined actual + 3-month forecast summary bar
# ════════════════════════════════════════════════════════════════
forecast_only = df[df["type"] == "forecast"].copy()
summary = (
    forecast_only.groupby("skill")["forecast"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(summary["skill"], summary["forecast"],
              color="#185FA5", alpha=0.85, width=0.6)
ax.set_ylabel("Avg forecasted monthly demand (next 3 months)", fontsize=11)
ax.set_title("Top 15 skills by forecasted demand — next 3 months",
             fontsize=13, fontweight="bold")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, axis="y", alpha=0.3)

for bar, val in zip(bars, summary["forecast"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{val:.1f}", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("output/charts/arima_next3months.png", dpi=150)
plt.close()
print("Saved: arima_next3months.png")

print("\nAll charts saved to output/charts/")