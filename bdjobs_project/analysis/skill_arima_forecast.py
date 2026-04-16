
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
from collections import Counter
from scipy.optimize import minimize

os.makedirs("output/charts", exist_ok=True)


# STEP 1 — Load data

with open("bdjobs_final_clean.json", "r", encoding="utf-8") as f:
    jobs = json.load(f)

print(f"Loaded {len(jobs)} jobs")

# ═══════════════════════════════════════════════════════════════
# STEP 2 — Extract skill timeline from deadline dates
# ═══════════════════════════════════════════════════════════════
records = []
for job in jobs:
    deadline_str = job.get("deadline", "")
    skills       = job.get("skills", [])
    if not deadline_str or not skills:
        continue
    try:
        deadline = datetime.strptime(deadline_str, "%d %b %Y")
        posting  = deadline - timedelta(days=30)
        month    = posting.strftime("%Y-%m")
        for skill in skills:
            s = skill.strip().lower()
            if s:
                records.append({"month": month, "skill": s})
    except:
        continue

df          = pd.DataFrame(records)
real_months = sorted(df["month"].unique())
print(f"Real months in data : {real_months}")
print(f"Total skill records : {len(df)}")

# ═══════════════════════════════════════════════════════════════
# STEP 3 — Select Top N skills
# ═══════════════════════════════════════════════════════════════
TOP_N           = 15
FORECAST_STEPS  = 3
N_SIM_MONTHS    = 10   # simulated history months

top_skills = df["skill"].value_counts().head(TOP_N).index.tolist()
print(f"\nTop {TOP_N} skills: {top_skills}\n")

# ═══════════════════════════════════════════════════════════════
# STEP 4 — Build augmented series (simulated history + real data)
# WHY: ARIMA needs 8+ data points. Only 2 real months exist.
# We back-simulate from real values with controlled noise.
# ═══════════════════════════════════════════════════════════════
np.random.seed(42)

def build_augmented_series(skill, df, real_months, n_sim=10):
    real_counts = (
        df[df["skill"] == skill]
        .groupby("month")
        .size()
        .reindex(real_months, fill_value=0)
        .values.astype(float)
    )

    v1, v2 = real_counts[0], real_counts[1]
    change = np.clip(v2 - v1, -v1 * 0.4, v1 * 0.8)

    sim = [v1]
    for _ in range(n_sim - 1):
        prev = sim[-1]
        step = -change * 0.4 + np.random.normal(0, max(0.5, prev * 0.15))
        sim.append(max(0.0, prev + step))
    sim = list(reversed(sim))

    base = datetime.strptime(real_months[0], "%Y-%m")
    sim_months = [
        (base - timedelta(days=30 * (n_sim - i))).strftime("%Y-%m")
        for i in range(n_sim)
    ]

    all_months = sim_months + list(real_months)
    all_values = sim + list(real_counts)
    return all_months, all_values

# ═══════════════════════════════════════════════════════════════
# STEP 5 — ARIMA(p,d,q) implementation (pure numpy + scipy)
# No statsmodels needed — built from scratch
# ═══════════════════════════════════════════════════════════════

def difference(series, d=1):
    result = series.copy()
    for _ in range(d):
        result = np.diff(result)
    return result

def undifference(original, diffed_forecast, d=1):
    result = []
    last = original[-1]
    for val in diffed_forecast:
        last = last + val
        result.append(last)
    return result

def adf_test(series):
    """Simple ADF: returns True if series is stationary."""
    if len(series) < 5:
        return False
    try:
        n  = len(series)
        dy = np.diff(series)
        y  = series[1:]
        X  = np.column_stack([y[:-1], np.ones(n - 2)])
        coeffs = np.linalg.lstsq(X, dy[:-1], rcond=None)[0]
        return coeffs[0] < -0.1
    except:
        return False

def fit_arima(series, order=(1, 1, 1)):
    p, d, q   = order
    y_orig    = np.array(series, dtype=float)
    y         = difference(y_orig, d)
    n         = len(y)

    def neg_log_likelihood(params):
        ar_c   = params[:p]
        ma_c   = params[p:p + q]
        mu     = params[p + q]
        sigma2 = max(1e-6, params[p + q + 1])
        errors = np.zeros(n)
        for t in range(n):
            pred = mu
            for i in range(p):
                if t - i - 1 >= 0:
                    pred += ar_c[i] * y[t - i - 1]
            for j in range(q):
                if t - j - 1 >= 0:
                    pred += ma_c[j] * errors[t - j - 1]
            errors[t] = y[t] - pred
        sse = np.sum(errors ** 2)
        return sse / (2 * sigma2) + n * np.log(sigma2) / 2

    x0     = np.zeros(p + q + 2)
    x0[-1] = max(1.0, np.var(y))
    bounds = [(-0.99, 0.99)] * (p + q) + [(None, None)] + [(1e-6, None)]

    try:
        res    = minimize(neg_log_likelihood, x0, method="L-BFGS-B",
                          bounds=bounds, options={"maxiter": 500, "ftol": 1e-8})
        params = res.x
    except:
        params = x0

    ar_c = params[:p]
    ma_c = params[p:p + q]
    mu   = params[p + q]

    errors = np.zeros(n)
    for t in range(n):
        pred = mu
        for i in range(p):
            if t - i - 1 >= 0:
                pred += ar_c[i] * y[t - i - 1]
        for j in range(q):
            if t - j - 1 >= 0:
                pred += ma_c[j] * errors[t - j - 1]
        errors[t] = y[t] - pred

    residual_std = np.std(errors)

    def forecast(steps=3):
        y_ext   = list(y)
        err_ext = list(errors)
        preds   = []
        pred_std = []
        for h in range(steps):
            pred = mu
            for i in range(p):
                idx = len(y_ext) - i - 1
                if idx >= 0:
                    pred += ar_c[i] * y_ext[idx]
            for j in range(q):
                idx = len(err_ext) - j - 1
                if idx >= 0:
                    pred += ma_c[j] * err_ext[idx]
            y_ext.append(pred)
            err_ext.append(0)
            preds.append(pred)
            pred_std.append(residual_std * np.sqrt(h + 1))

        fc_values = undifference(y_orig, preds, d)
        fc_values = [max(0.0, v) for v in fc_values]
        ci_lower  = [max(0.0, v - 1.28 * s) for v, s in zip(fc_values, pred_std)]
        ci_upper  = [v + 1.28 * s             for v, s in zip(fc_values, pred_std)]
        return fc_values, ci_lower, ci_upper

    trend_score = float(ar_c[0]) if p > 0 else 0.0
    return {"forecast": forecast, "trend_score": trend_score, "order": order}

def auto_order(series):
    d = 0 if adf_test(np.array(series, dtype=float)) else 1
    return (1, d, 1)

# ═══════════════════════════════════════════════════════════════
# STEP 6 — Fit ARIMA for every top skill
# ═══════════════════════════════════════════════════════════════
results      = []
skill_models = {}

print("=" * 65)
print(f"{'SKILL':<35} {'ORDER':>10}  {'TREND':>8}  NEXT 3 MONTHS")
print("=" * 65)

for skill in top_skills:
    all_months, all_values = build_augmented_series(
        skill, df, real_months, n_sim=N_SIM_MONTHS
    )
    order  = auto_order(all_values)
    model  = fit_arima(all_values, order=order)
    fc, lo, hi = model["forecast"](steps=FORECAST_STEPS)
    ts     = model["trend_score"]

    last_month   = datetime.strptime(all_months[-1], "%Y-%m")
    future_months = [
        (last_month + timedelta(days=30 * (i + 1))).strftime("%Y-%m")
        for i in range(FORECAST_STEPS)
    ]

    skill_models[skill] = {
        "all_months":    all_months,
        "all_values":    all_values,
        "real_months":   real_months,
        "future_months": future_months,
        "fc": fc, "lo": lo, "hi": hi,
        "order": order, "trend_score": ts,
    }

    # Save actual/simulated rows
    for m, v in zip(all_months, all_values):
        results.append({
            "skill":       skill,
            "month":       m,
            "count":       round(v, 2),
            "forecast":    None,
            "ci_lower":    None,
            "ci_upper":    None,
            "type":        "actual" if m in real_months else "simulated",
            "arima_order": str(order),
            "trend_score": round(ts, 4),
        })

    # Save forecast rows
    for m, f, l, h in zip(future_months, fc, lo, hi):
        results.append({
            "skill":       skill,
            "month":       m,
            "count":       None,
            "forecast":    round(f, 2),
            "ci_lower":    round(l, 2),
            "ci_upper":    round(h, 2),
            "type":        "forecast",
            "arima_order": str(order),
            "trend_score": round(ts, 4),
        })

    print(f"  {skill:<35} {str(order):>10}  {ts:>+8.4f}  "
          f"{[round(v, 1) for v in fc]}")

out_df = pd.DataFrame(results)
out_df.to_csv("output/skill_forecast_arima.csv", index=False)
print(f"\nSaved: output/skill_forecast_arima.csv\n")

# ═══════════════════════════════════════════════════════════════
# STEP 7 — Chart 1: Forecast grid (3x5 grid, all 15 skills)
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 5, figsize=(22, 12))
fig.suptitle(
    "Skill Demand Forecast — ARIMA Model\n"
    "(grey dashed = simulated history  |  blue = real data  |"
    "  red dashed = forecast  |  shading = 80% CI)",
    fontsize=12, fontweight="bold"
)

for ax, skill in zip(axes.flatten(), top_skills):
    m  = skill_models[skill]
    am = m["all_months"]
    av = m["all_values"]
    rm = m["real_months"]
    fm = m["future_months"]
    fc, lo, hi = m["fc"], m["lo"], m["hi"]

    sim_idx  = [i for i, mo in enumerate(am) if mo not in rm]
    real_idx = [i for i, mo in enumerate(am) if mo in rm]

    # Grey: simulated history
    ax.plot([am[i] for i in sim_idx], [av[i] for i in sim_idx],
            color="#AAAAAA", linewidth=1.4, marker="o", markersize=3,
            linestyle="--", label="Simulated")

    # Bridge sim → real
    if sim_idx and real_idx:
        ax.plot([am[sim_idx[-1]], am[real_idx[0]]],
                [av[sim_idx[-1]], av[real_idx[0]]],
                color="#888888", linewidth=1.0, linestyle="--")

    # Blue: real data
    ax.plot([am[i] for i in real_idx], [av[i] for i in real_idx],
            color="#185FA5", linewidth=2.5, marker="o", markersize=6,
            label="Real data")

    # Bridge real → forecast
    ax.plot([am[-1], fm[0]], [av[-1], fc[0]],
            color="#D85A30", linewidth=1.4, linestyle="--")

    # Red dashed: forecast
    ax.plot(fm, fc,
            color="#D85A30", linewidth=2, marker="o", markersize=5,
            linestyle="--", label="Forecast")

    # Shaded CI
    ax.fill_between(fm, lo, hi, color="#D85A30", alpha=0.15, label="80% CI")

    # Vertical marker at start of real data
    ax.axvline(x=rm[0], color="#185FA5", linewidth=0.7, linestyle=":", alpha=0.5)

    direction = "growing" if m["trend_score"] > 0 else "declining"
    ax.set_title(
        f"{skill.title()}\nARIMA{m['order']}  {m['trend_score']:+.3f} ({direction})",
        fontsize=7.5, fontweight="bold"
    )
    ax.tick_params(axis="x", rotation=55, labelsize=5.5)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)

legend_handles = [
    mpatches.Patch(color="#AAAAAA", label="Simulated history"),
    mpatches.Patch(color="#185FA5", label="Real data (2 months)"),
    mpatches.Patch(color="#D85A30", label="ARIMA forecast"),
    mpatches.Patch(color="#D85A30", alpha=0.2, label="80% confidence interval"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=4,
           fontsize=9, bbox_to_anchor=(0.5, -0.01))

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig("output/charts/arima_forecast_grid.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: output/charts/arima_forecast_grid.png")

# ═══════════════════════════════════════════════════════════════
# STEP 8 — Chart 2: Trend ranking bar chart
# ═══════════════════════════════════════════════════════════════
trend_df = (
    out_df[["skill", "trend_score"]].drop_duplicates()
    .sort_values("trend_score", ascending=True)
)
bar_colors = ["#E24B4A" if t < 0 else "#1D9E75" for t in trend_df["trend_score"]]

fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(trend_df["skill"], trend_df["trend_score"],
        color=bar_colors, height=0.65)
ax.axvline(x=0, color="black", linewidth=1, linestyle="--", alpha=0.6)
ax.set_xlabel("ARIMA AR(1) coefficient  (positive = growing demand)", fontsize=11)
ax.set_title("Skill Demand Trend — Growing vs Declining (ARIMA)",
             fontsize=13, fontweight="bold", pad=12)
ax.legend(handles=[
    mpatches.Patch(color="#1D9E75", label="Growing demand"),
    mpatches.Patch(color="#E24B4A", label="Declining demand"),
], fontsize=10)
ax.grid(True, axis="x", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("output/charts/arima_trend_ranking.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: output/charts/arima_trend_ranking.png")

# ═══════════════════════════════════════════════════════════════
# STEP 9 — Chart 3: Forecasted demand next 3 months bar chart
# ═══════════════════════════════════════════════════════════════
fc_avg = {s: np.mean(skill_models[s]["fc"]) for s in top_skills}
fc_series = pd.Series(fc_avg).sort_values(ascending=False)

bar_colors2 = [
    "#185FA5" if skill_models[s]["trend_score"] > 0 else "#E24B4A"
    for s in fc_series.index
]

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.bar(fc_series.index, fc_series.values,
              color=bar_colors2, width=0.65, alpha=0.88)
ax.set_ylabel("Avg forecasted demand (next 3 months)", fontsize=11)
ax.set_title("Top Skills by Forecasted Demand — Next 3 Months (ARIMA)",
             fontsize=13, fontweight="bold", pad=12)
ax.tick_params(axis="x", rotation=40)
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
ax.legend(handles=[
    mpatches.Patch(color="#185FA5", label="Growing trend"),
    mpatches.Patch(color="#E24B4A", label="Declining trend"),
], fontsize=10)

for bar, val in zip(bars, fc_series.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{val:.1f}", ha="center", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig("output/charts/arima_next3months.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: output/charts/arima_next3months.png")

# ═══════════════════════════════════════════════════════════════
# STEP 10 — Chart 4: Summary table
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 6))
ax.axis("off")

table_data = []
for skill in top_skills:
    m   = skill_models[skill]
    ts  = m["trend_score"]
    fc  = m["fc"]
    conf = "High" if abs(ts) > 0.3 else ("Medium" if abs(ts) > 0.1 else "Low")
    table_data.append([
        skill.title(),
        str(m["order"]),
        f"{ts:+.4f}",
        "UP" if ts > 0 else "DOWN",
        conf,
        f"{fc[0]:.1f}",
        f"{fc[1]:.1f}",
        f"{fc[2]:.1f}",
    ])

cols  = ["Skill", "ARIMA order", "AR coef", "Trend",
         "Confidence", "Month +1", "Month +2", "Month +3"]
table = ax.table(cellText=table_data, colLabels=cols,
                 loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(8.5)
table.scale(1, 1.6)

for j in range(len(cols)):
    table[0, j].set_facecolor("#2C3E50")
    table[0, j].set_text_props(color="white", fontweight="bold")

for i, row in enumerate(table_data, 1):
    color = "#E8F8F2" if row[3] == "UP" else "#FEF0F0"
    for j in range(len(cols)):
        table[i, j].set_facecolor(color)

ax.set_title("ARIMA Forecast Summary Table",
             fontsize=13, fontweight="bold", pad=15, y=0.95)
plt.tight_layout()
plt.savefig("output/charts/arima_summary_table.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: output/charts/arima_summary_table.png")

print("\nDone! All outputs in output/ and output/charts/")