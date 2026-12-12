# TrekTrend: Forecasting Tourist Arrivals in Nepal

BSIT 400 Numerical Methods, Westcliff University (Team Peak Predictors)
Rahul Rimal and Bilakshana Neupane

| File | What it does | Written by |
|---|---|---|
| lu_solver.py | LU decomposition and solver | Rahul |
| regression_engine.py | Least-squares polynomial fit, RMSE, R2 | Rahul |
| root_finder.py | Bisection and Newton methods | Bilakshana |
| data_loader.py | Loads the dataset | Bilakshana |
| main.py | Trains both models, bootstrap intervals, makes all figures | Both |

Data: data/nepal_tourist_arrivals_1964_2024.csv (from Nepal Tourism Statistics 2024, Table 2.1)

Run: `python main.py` (needs pandas, numpy, matplotlib). Figures are saved in figures/.
The random seed is fixed (42), so the results repeat exactly.
