import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# pip install matplotlib

os.makedirs("output/charts", exist_ok=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────
forecast_df = pd.read_csv("output/skill_forecast.csv")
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

# Add count labels
for bar, count in zip(bars, top20["count"]):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            str(count), va="center", fontsize=9)

plt.tight_layout()
plt.savefig("output/charts/top20_skills.png", dpi=150)
plt.close()
print("✅ Chart 1 saved: top20_skills.png")

# ════════════════════════════════════════════════════════════════
# CHART 2: Skill Demand Forecast (Line Chart per skill)
# ════════════════════════════════════════════════════════════════
top_skills = forecast_df["skill"].unique()[:9]  # top 9 for 3x3 grid

fig, axes = plt.subplots(3, 3, figsize=(16, 10))
fig.suptitle("Skill Demand Forecast (Actual vs Predicted)",
             fontsize=15, fontweight="bold")

for ax, skill in zip(axes.flatten(), top_skills):
    skill_data = forecast_df[forecast_df["skill"] == skill]
    actual     = skill_data[skill_data["type"] == "actual"]
    forecast   = skill_data[skill_data["type"] == "forecast"]

    ax.plot(actual["month"],   actual["count"],
            "b-o", label="Actual",   linewidth=2, markersize=4)
    ax.plot(forecast["month"], forecast["count"],
            "r--o", label="Forecast", linewidth=2, markersize=4,
            linestyle="dashed")

    ax.set_title(skill.title(), fontsize=10, fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output/charts/skill_forecast_grid.png", dpi=150)
plt.close()
print("✅ Chart 2 saved: skill_forecast_grid.png")

# ════════════════════════════════════════════════════════════════
# CHART 3: Trend Score - Growing vs Declining Skills
# ════════════════════════════════════════════════════════════════
trend_df = forecast_df[["skill", "trend_score"]].drop_duplicates()
trend_df = trend_df.sort_values("trend_score", ascending=True)

colors = ["#e74c3c" if t < 0 else "#2ecc71" for t in trend_df["trend_score"]]

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(trend_df["skill"], trend_df["trend_score"], color=colors)
ax.axvline(x=0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Trend Score (positive = growing demand)", fontsize=11)
ax.set_title("Skill Demand Trend: Growing vs Declining",
             fontsize=14, fontweight="bold", pad=15)

growing  = mpatches.Patch(color="#2ecc71", label="Growing Demand")
declining = mpatches.Patch(color="#e74c3c", label="Declining Demand")
ax.legend(handles=[growing, declining])

plt.tight_layout()
plt.savefig("output/charts/skill_trends.png", dpi=150)
plt.close()
print("✅ Chart 3 saved: skill_trends.png")

print("\n🎉 All charts saved to output/charts/")