import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("output/charts", exist_ok=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────
forecast_df = pd.read_csv("output/skill_forecast_prophet13.csv")
counts_df   = pd.read_csv("output/skill_counts.csv")

# ════════════════════════════════════════════════════════════════
# CHART 1: Top 20 Most In-Demand Skills (Bar Chart)
# ════════════════════════════════════════════════════════════════
top20 = counts_df.nlargest(20, "count")

fig, ax = plt.subplots(figsize=(12, 7))
colors = plt.cm.RdYlGn(
    [i / len(top20) for i in range(len(top20))]
)[::-1]

bars = ax.barh(top20["skill"], top20["count"], color=colors)
ax.set_xlabel("Number of Job Postings", fontsize=12)
ax.set_title("Top 20 Most In-Demand Skills in Bangladesh IT Job Market",
             fontsize=14, fontweight="bold", pad=15)
ax.invert_yaxis()

for bar, count in zip(bars, top20["count"]):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            str(count), va="center", fontsize=9)

plt.tight_layout()
plt.savefig("output/charts/top20_skills13.png", dpi=150)
plt.close()
print("✅ Chart 1 saved: top20_skills13.png")

# ════════════════════════════════════════════════════════════════
# CHART 2: Prophet Forecast Grid (Actual + Forecast + CI Band)
# ════════════════════════════════════════════════════════════════
top_skills = forecast_df["skill"].unique()[:9]  # top 9 for 3x3 grid

fig, axes = plt.subplots(3, 3, figsize=(18, 12))
fig.suptitle("Skill Demand Forecast — Prophet (Actual vs Predicted with 80% CI)",
             fontsize=15, fontweight="bold")

for ax, skill in zip(axes.flatten(), top_skills):
    skill_data = forecast_df[forecast_df["skill"] == skill]
    actual     = skill_data[skill_data["type"] == "actual"].copy()
    forecast   = skill_data[skill_data["type"] == "forecast"].copy()

    # Use count for actual, forecast column for predicted
    ax.plot(actual["month"], actual["count"],
            "b-o", label="Actual", linewidth=2, markersize=5)

    ax.plot(forecast["month"], forecast["forecast"],
            "r--o", label="Forecast", linewidth=2, markersize=5)

    # ── Confidence interval band (only if ci columns exist) ──────
    if "ci_lower" in forecast.columns and "ci_upper" in forecast.columns:
        ci_lower = pd.to_numeric(forecast["ci_lower"], errors="coerce")
        ci_upper = pd.to_numeric(forecast["ci_upper"], errors="coerce")

        if ci_lower.notna().any() and ci_upper.notna().any():
            ax.fill_between(
                forecast["month"],
                ci_lower,
                ci_upper,
                alpha=0.25,
                color="red",
                label="80% CI"
            )

    # ── Vertical line separating actual vs forecast ───────────────
    if not actual.empty and not forecast.empty:
        last_actual_month = actual["month"].iloc[-1]
        ax.axvline(x=last_actual_month, color="gray",
                   linestyle=":", linewidth=1.2, alpha=0.7)

    ax.set_title(skill.title(), fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output/charts/skill_forecast_prophet_grid13.png", dpi=150)
plt.close()
print("✅ Chart 2 saved: skill_forecast_prophet_grid13.png")

# ════════════════════════════════════════════════════════════════
# CHART 3: Trend Score — Growing vs Declining (Prophet)
# ════════════════════════════════════════════════════════════════
trend_df = (
    forecast_df[["skill", "trend_score"]]
    .drop_duplicates()
    .dropna(subset=["trend_score"])
    .sort_values("trend_score", ascending=True)
)

colors = ["#e74c3c" if t < 0 else "#2ecc71" for t in trend_df["trend_score"]]

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(trend_df["skill"], trend_df["trend_score"], color=colors)
ax.axvline(x=0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Trend Score — Prophet (positive = growing demand)", fontsize=11)
ax.set_title("Skill Demand Trend: Growing vs Declining (Prophet Model)",
             fontsize=14, fontweight="bold", pad=15)

# Add value labels on bars
for bar, val in zip(bars, trend_df["trend_score"]):
    x_pos = bar.get_width() + 0.001 if val >= 0 else bar.get_width() - 0.001
    ha    = "left" if val >= 0 else "right"
    ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}", va="center", ha=ha, fontsize=8)

growing  = mpatches.Patch(color="#2ecc71", label="Growing Demand")
declining = mpatches.Patch(color="#e74c3c", label="Declining Demand")
ax.legend(handles=[growing, declining])

plt.tight_layout()
plt.savefig("output/charts/skill_trends_prophet13.png", dpi=150)
plt.close()
print("✅ Chart 3 saved: skill_trends_prophet13.png")

# ════════════════════════════════════════════════════════════════
# CHART 4 (NEW): Forecast Uncertainty — CI Width per Skill
# ════════════════════════════════════════════════════════════════
forecast_only = forecast_df[forecast_df["type"] == "forecast"].copy()

if "ci_upper" in forecast_only.columns and "ci_lower" in forecast_only.columns:
    forecast_only["ci_width"] = (
        pd.to_numeric(forecast_only["ci_upper"], errors="coerce") -
        pd.to_numeric(forecast_only["ci_lower"], errors="coerce")
    )

    ci_summary = (
        forecast_only.groupby("skill")["ci_width"]
        .mean()
        .dropna()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = plt.cm.YlOrRd(
        [i / len(ci_summary) for i in range(len(ci_summary))]
    )[::-1]

    ax.barh(ci_summary["skill"], ci_summary["ci_width"], color=bar_colors)
    ax.set_xlabel("Average CI Width (wider = more uncertain)", fontsize=11)
    ax.set_title("Forecast Uncertainty per Skill (Prophet 80% CI Width)",
                 fontsize=13, fontweight="bold", pad=15)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig("output/charts/skill_forecast_uncertainty13.png", dpi=150)
    plt.close()
    print("✅ Chart 4 saved: skill_forecast_uncertainty13.png")

print("\n🎉 All charts saved to output/charts/")