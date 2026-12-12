import numpy as np
from lu_solver import lu_solve


def poly_fit(t, y, degree):
    columns = [t ** p for p in range(degree + 1)]
    A = np.column_stack(columns)
    return lu_solve(A.T @ A, A.T @ y)


def poly_value(coef, t):
    return sum(coef[p] * t ** p for p in range(len(coef)))


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def r_squared(actual, predicted):
    return 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2)
