def bisection(f, a, b, tol=0.01):
    while b - a > tol:
        m = (a + b) / 2
        if f(a) * f(m) <= 0:
            b = m
        else:
            a = m
    return (a + b) / 2


def newton(f, df, x0, tol=0.01):
    x = x0
    while abs(f(x)) > tol:
        x = x - f(x) / df(x)
    return x
