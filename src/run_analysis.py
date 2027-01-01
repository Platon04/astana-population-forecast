"""Полный расчёт: модели, критерии, проверка на отложенных годах, прогноз."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import mann_kendall, ols, ols_slope_t, r_squared, theil_sen

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
BREAK = 20          # 1997-2016 и 2017-2025
HORIZON = 10        # 2026-2035


def fit_all(x, y):
    """Возвращает функции прогноза для трёх моделей."""
    a1, b1 = ols(x, y)
    a2, b2 = theil_sen(x, y)
    a3, b3 = theil_sen(x, np.log(y))
    params = {"OLS": (a1, b1), "Theil-Sen": (a2, b2), "Exponential Theil-Sen": (a3, b3)}
    predict = {
        "OLS": lambda t: a1 + b1 * t,
        "Theil-Sen": lambda t: a2 + b2 * t,
        "Exponential Theil-Sen": lambda t: np.exp(a3 + b3 * t),
    }
    return params, predict


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "astana_population.csv")
    year = data["year"].to_numpy()
    y = data["population"].to_numpy(float)
    x = np.arange(1, len(y) + 1, dtype=float)

    # 1. Модели на всём ряду
    params, predict = fit_all(x, y)
    comparison = pd.DataFrame(
        [
            {
                "model": name,
                "intercept": a,
                "slope": b,
                "r2": r_squared(y, predict[name](x)),
                "sse": np.sum((y - predict[name](x)) ** 2),
                "mape_pct": np.mean(np.abs(y - predict[name](x)) / y) * 100,
            }
            for name, (a, b) in params.items()
        ]
    )
    comparison.to_csv(TABLES / "model_comparison.csv", index=False)

    # 2. Значимость тренда
    s, z = mann_kendall(y)
    tests = [
        ("OLS slope t", ols_slope_t(x, y)),
        ("Mann-Kendall S, 1997-2025", s),
        ("Mann-Kendall Z, 1997-2025", z),
    ]

    # 3. Сравнение двух периодов
    _, b_early = theil_sen(x[:BREAK], y[:BREAK])
    _, b_late = theil_sen(x[BREAK:], y[BREAK:])
    tests += [
        ("Mann-Kendall Z, 1997-2016", mann_kendall(y[:BREAK])[1]),
        ("Mann-Kendall Z, 2017-2025", mann_kendall(y[BREAK:])[1]),
        ("Theil-Sen slope, 1997-2016", b_early),
        ("Theil-Sen slope, 2017-2025", b_late),
        ("Relative slope difference", abs(b_late - b_early) / ((b_late + b_early) / 2)),
    ]
    pd.DataFrame(tests, columns=["statistic", "value"]).to_csv(TABLES / "tests.csv", index=False)

    # 4. Проверка вне выборки: обучение 1997-2016, проверка 2017-2025
    _, predict_train = fit_all(x[:BREAK], y[:BREAK])
    backtest = pd.DataFrame({"year": year[BREAK:], "actual": y[BREAK:]})
    for name, f in predict_train.items():
        backtest[name] = f(x[BREAK:]).round()
    backtest.to_csv(TABLES / "backtest.csv", index=False)
    mape = {n: np.mean(np.abs(backtest[n] - backtest["actual"]) / backtest["actual"]) * 100 for n in predict_train}

    # 5. Прогноз
    t = np.arange(len(y) + 1, len(y) + HORIZON + 1, dtype=float)
    forecast = pd.DataFrame({"year": year[-1] + np.arange(1, HORIZON + 1)})
    for name, f in predict.items():
        forecast[name] = f(t).round().astype(int)
    forecast.to_csv(TABLES / "forecast_2026_2035.csv", index=False)

    # Графики
    colors = {"OLS": "#8a8f98", "Theil-Sen": "#d9822b", "Exponential Theil-Sen": "#1f5fa8"}
    labels = {"OLS": "МНК", "Theil-Sen": "Тейл\u2013Сен", "Exponential Theil-Sen": "Экспоненциальная (Тейл\u2013Сен по ln y)"}
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(year, y / 1e6, color="black", s=18, zorder=3, label="Факт")
    grid = np.concatenate([x, t])
    for name, f in predict.items():
        ax.plot(year[0] + grid - 1, f(grid) / 1e6, color=colors[name], label=labels[name])
    ax.axvline(year[-1] + 0.5, color="black", linestyle=":", linewidth=1)
    ax.set(title="Население Астаны: факт, модели и прогноз до 2035 года", ylabel="млн человек", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "forecast.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for name, f in predict.items():
        ax.plot(year, (y - f(x)) / 1e3, marker="o", markersize=3, color=colors[name], label=labels[name])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Остатки моделей", ylabel="тыс. человек")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "residuals.png", dpi=150)
    plt.close(fig)

    print(comparison.to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False, header=False))
    print("Backtest MAPE, %:", {k: round(float(v), 2) for k, v in mape.items()})
    print(backtest.to_string(index=False))
    print(forecast.to_string(index=False))


if __name__ == "__main__":
    main()
