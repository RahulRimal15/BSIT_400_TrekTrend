import numpy as np


def lu_decompose(A):
    n = len(A)
    L = np.eye(n)
    U = A.astype(float).copy()
    for k in range(n - 1):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
    return L, U


def lu_solve(A, b):
    n = len(b)
    L, U = lu_decompose(A)
    z = np.zeros(n)
    for i in range(n):
        z[i] = b[i] - L[i, :i] @ z[:i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (z[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x
