import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from data_loader import load_arrivals
from regression_engine import poly_fit, poly_value, rmse, r_squared
from root_finder import bisection, newton

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
figures = Path(__file__).parent / "figures"
figures.mkdir(exist_ok=True)

# 1. Loadinh and checking the data
df, year, arrivals = load_arrivals()
print(df[["year", "arrivals", "by_air", "by_land", "avg_stay_days"]].head())
print(df.isna().sum())

# 2. Traininh and test years
t = year - 1964
train = year <= 2019
test = year >= 2023

# 3. Training the models
models = {d: poly_fit(t[train], arrivals[train], d) for d in (1, 2, 3)}
for d, c in models.items():
    p = poly_value(c, t)
    print("Degree", d, "| R2", round(r_squared(arrivals[train], p[train]), 3),
          "| train RMSE", round(rmse(arrivals[train], p[train])),
          "| test RMSE", round(rmse(arrivals[test], p[test])))
bad, best = models[1], models[2]
print("Model 1 coefficients:", bad.round(2))
print("Model 2 coefficients:", best.round(2))

# 4. Forecasting and root finding
print("2024 forecast:", round(poly_value(best, 60)), "| real:", int(arrivals[year == 2024][0]))
print("2030 forecast:", round(poly_value(best, 66)))
f = lambda x: poly_value(best, x) - 1500000
slope = lambda x: best[1] + 2 * best[2] * x
print("Bisection - year reaching 1.5 million:", round(1964 + bisection(f, 0, 100), 1))
print("Newton    - year reaching 1.5 million:", round(1964 + newton(f, slope, 60), 1))

# 5. Confidence intervals 
rng = np.random.default_rng(42)
results = {"line_test": [], "quad_test": [], "quad_2030": [], "quad_year": []}
band = []
future = np.arange(1964, 2037)
train_idx = np.where(train)[0]
for _ in range(1000):
    pick = rng.choice(train_idx, size=len(train_idx), replace=True)
    c1 = poly_fit(t[pick], arrivals[pick], 1)
    c2 = poly_fit(t[pick], arrivals[pick], 2)
    results["line_test"].append(rmse(arrivals[test], poly_value(c1, t[test])))
    results["quad_test"].append(rmse(arrivals[test], poly_value(c2, t[test])))
    results["quad_2030"].append(poly_value(c2, 66))
    g = lambda x: poly_value(c2, x) - 1500000
    if g(0) * g(100) < 0:
        results["quad_year"].append(1964 + bisection(g, 0, 100))
    band.append(poly_value(c2, future - 1964))
for name, values in results.items():
    low, high = np.percentile(values, [2.5, 97.5])
    print(name, "95% CI:", round(low, 2 if name == "quad_year" else 0), "to", round(high, 2 if name == "quad_year" else 0), "| n =", len(values))
wins = np.mean(np.array(results["quad_test"]) < np.array(results["line_test"]))
print("Quadratic beats line in", round(100 * wins), "% of resamples")
band = np.percentile(band, [2.5, 97.5], axis=0)

# 6. Figures
growth = 100 * np.diff(arrivals) / arrivals[:-1]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(year, arrivals / 1e6, "o-", color="#333333", markersize=4)
ax.axvspan(2019.5, 2022.5, color="lightgray")
ax.annotate("2015 earthquake", (2015, 0.539), (1990, 0.9), arrowprops={"arrowstyle": "->"})
ax.annotate("COVID-19", (2021, 0.151), (2002, 0.1), arrowprops={"arrowstyle": "->"})
ax.set_xlabel("Year")
ax.set_ylabel("Tourist arrivals (millions)")
fig.tight_layout()
fig.savefig(figures / "figure1_arrivals_over_time.png", dpi=200)

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
a.bar(df.columns, df.isna().sum().values, color="#4c78a8")
a.set_ylabel("Missing values")
plt.setp(a.get_xticklabels(), rotation=45, ha="right")
a.set_title("(a) Missing values per column", fontsize=12)
b.set_title("(b) Yearly growth of arrivals", fontsize=12)
b.bar(year[1:], growth, color=np.where(growth < 0, "#e45756", "#4c78a8"))
b.set_xlabel("Year")
b.set_ylabel("Yearly growth (%)")
fig.tight_layout()
fig.savefig(figures / "figure2_missing_and_growth.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, coef, title, color in [(axes[0], bad, "Model 1: straight line", "#e45756"), (axes[1], best, "Model 2: quadratic", "#4c78a8")]:
    ax.plot(year[train], arrivals[train] / 1e6, "o", color="#333333", markersize=4, label="Training years")
    ax.plot(year[test], arrivals[test] / 1e6, "s", color="#f58518", markersize=6, label="Test years")
    ax.plot(year[year <= 2024], poly_value(coef, t[year <= 2024]) / 1e6, "-", color=color, linewidth=2, label="Fitted curve")
    ax.set_title(title + "\ntest RMSE " + format(round(rmse(arrivals[test], poly_value(coef, t[test]))), ","))
    ax.set_xlabel("Year")
axes[0].set_ylabel("Tourist arrivals (millions)")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(figures / "figure3_two_models_training.png", dpi=200)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(year, arrivals / 1e6, "o", color="#333333", markersize=4, label="Real data")
ax.fill_between(future, band[0] / 1e6, band[1] / 1e6, color="#4c78a8", alpha=0.25, label="95% interval")
ax.plot(future, poly_value(best, future - 1964) / 1e6, "-", color="#4c78a8", linewidth=2, label="Quadratic model")
ax.axhline(1.5, color="gray", linestyle="--")
ax.axvspan(2019.5, 2022.5, color="lightgray")
ax.set_xlabel("Year")
ax.set_ylabel("Tourist arrivals (millions)")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(figures / "figure4_forecast_with_interval.png", dpi=200)
