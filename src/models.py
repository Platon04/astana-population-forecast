"""Оценки регрессии и статистические критерии, те же формулы, что в Excel-файле."""
from itertools import combinations
from math import sqrt

import numpy as np


def ols(x, y):
    """МНК: возвращает (свободный член, наклон)."""
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return y.mean() - slope * x.mean(), slope


def theil_sen(x, y):
    """Тейл-Сен: медиана попарных наклонов и медиана остатков y - b*x."""
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in combinations(range(len(x)), 2)]
    slope = np.median(slopes)
    return np.median(y - slope * x), slope


def r_squared(y, fitted):
    return 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)


def mann_kendall(y):
    """Статистика S и нормированное Z (без поправки на совпадения)."""
    n = len(y)
    s = sum(np.sign(y[j] - y[i]) for i, j in combinations(range(n), 2))
    z = (s - np.sign(s)) / sqrt(n * (n - 1) * (2 * n + 5) / 18)
    return int(s), float(z)


def ols_slope_t(x, y):
    """t-статистика наклона МНК при n - 2 степенях свободы."""
    a, b = ols(x, y)
    s2 = np.sum((y - a - b * x) ** 2) / (len(x) - 2)
    return b / sqrt(s2 / np.sum((x - x.mean()) ** 2))
