import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# reads the data
data = pd.read_csv("nepal_arrivals_clean.csv")
data["change"] = data["arrivals"].pct_change() * 100   # %age change 

# years that had the biggest fall?
worst = data.nsmallest(3, "change")
print("Biggest falls:")
print(worst[["year", "arrivals", "change"]])

x = data["year"] - 1995
slope, start = np.polyfit(x, data["arrivals"], 1)
line = slope * x + start
r2 = 1 - ((data["arrivals"] - line) ** 2).sum() / ((data["arrivals"] - data["arrivals"].mean()) ** 2).sum()
print("Tourists added each year:", round(slope), "| fit score (r2):", round(r2, 2))

plt.plot(data["year"], data["arrivals"], "o-", label="real data")
plt.plot(data["year"], line, "--", label="straight line")
plt.legend()
