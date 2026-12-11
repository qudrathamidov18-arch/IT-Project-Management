"""
IT Project Management - Mini Project 2 (Topic 3)
Team: Uncle&Aunt
Title: Tourism in Uzbekistan, 2012-2025: Growth, Purpose of Travel and Accommodation Capacity

Data: National Statistics Committee of Uzbekistan (SIAT, CC BY 4.0), values copied
from the portal pages (accessed December 2026):
  2.04.11.0001  inbound tourist trips by foreign citizens (thousand), 2012-2025
  2.04.11.0041  collective accommodation facilities (units), 2010-2025
  2.04.11.0046  visitors accommodated in hotels and similar facilities (thousand), 2010-2025
  2025 purpose-of-trip shares and Tashkent-city concentration: see notes in the report

Setup:  pip install pandas numpy matplotlib
Run:    python tourism_analysis.py
Output: folder 'tourism_output' (CSV tables + 3 PNG charts)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "tourism_output"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. DATA
years_all = list(range(2010, 2026))

arrivals = {  # thousand trips, 2012-2025
    2012: 1895.0, 2013: 1968.6, 2014: 1862.0, 2015: 1917.7, 2016: 2027.0,
    2017: 2690.0, 2018: 5346.3, 2019: 6748.5, 2020: 1504.1, 2021: 1881.3,
    2022: 5232.8, 2023: 6626.3, 2024: 7957.2, 2025: 11679.6,
}
facilities = dict(zip(years_all, [712, 823, 872, 914, 1000, 1053, 1184, 1307, 1400,
                                  1560, 1650, 1653, 1877, 2396, 3600, 3644]))
accommodated = dict(zip(years_all, [946.8, 1122.1, 1189.6, 1216.4, 1271.9, 1325.2,
                                    1513.1, 1714.2, 2125.9, 2193.4, 702.8, 1217.0,
                                    2250.3, 2524.3, 2864.3, 3383.7]))

df = pd.DataFrame({"arrivals_k": pd.Series(arrivals),
                   "facilities": pd.Series(facilities),
                   "accommodated_k": pd.Series(accommodated)})
df.index.name = "year"
df = df.loc[2012:2025].copy()  # common period
df.to_csv(f"{OUT}/merged_data_2012_2025.csv")

# 2025 purpose of trip (share of 11.68 million inbound trips)
purpose = pd.Series({"Visiting relatives": 67.3, "Leisure and recreation": 16.5,
                     "Business": 11.3, "Commercial": 3.8, "Other (study, medical, ...)": 1.1})
# Travel-agency services, Jan-Jul 2025, billion soums (by region)
agency = pd.Series({"Tashkent city": 1493.8, "Samarkand": 252.1, "Khorezm": 62.0,
                    "Tashkent region": 46.0, "Bukhara": 26.5, "Fergana": 15.4,
                    "Andijan": 8.0, "Namangan": 6.5, "Jizzakh": 6.0, "Surkhandarya": 5.6,
                    "Navoi": 5.3, "Karakalpakstan": 4.9, "Kashkadarya": 2.8, "Syrdarya": 0.1})

# ---------------------------------------------------------------- 2. INDICATORS
df["arrivals_yoy_%"] = df["arrivals_k"].pct_change() * 100
df["accommodated_yoy_%"] = df["accommodated_k"].pct_change() * 100
df["facilities_yoy_%"] = df["facilities"].pct_change() * 100
df["accommodated_per_100_arrivals"] = df["accommodated_k"] / df["arrivals_k"] * 100
df["arrivals_per_facility"] = df["arrivals_k"] * 1000 / df["facilities"]
df.round(2).to_csv(f"{OUT}/indicators.csv")


def cagr(s, a, b):
    return (s[b] / s[a]) ** (1 / (b - a)) - 1


res = {
    "Arrivals 2012": df.arrivals_k[2012], "Arrivals 2025": df.arrivals_k[2025],
    "Arrivals multiple 2025/2012": df.arrivals_k[2025] / df.arrivals_k[2012],
    "Arrivals CAGR 2012-2025 %": cagr(df.arrivals_k, 2012, 2025) * 100,
    "Arrivals CAGR 2012-2017 %": cagr(df.arrivals_k, 2012, 2017) * 100,
    "Arrivals CAGR 2017-2019 %": cagr(df.arrivals_k, 2017, 2019) * 100,
    "Arrivals change 2019->2020 %": (df.arrivals_k[2020] / df.arrivals_k[2019] - 1) * 100,
    "Arrivals change 2020->2021 %": (df.arrivals_k[2021] / df.arrivals_k[2020] - 1) * 100,
    "Arrivals 2022 vs 2019 %": (df.arrivals_k[2022] / df.arrivals_k[2019] - 1) * 100,
    "Arrivals change 2024->2025 %": df["arrivals_yoy_%"][2025],
    "Facilities CAGR 2012-2025 %": cagr(df.facilities, 2012, 2025) * 100,
    "Facilities multiple 2025/2012": df.facilities[2025] / df.facilities[2012],
    "Accommodated CAGR 2012-2025 %": cagr(df.accommodated_k, 2012, 2025) * 100,
    "Accommodated multiple 2025/2012": df.accommodated_k[2025] / df.accommodated_k[2012],
    "Accommodated per 100 arrivals 2012": df.accommodated_per_100_arrivals[2012],
    "Accommodated per 100 arrivals 2019": df.accommodated_per_100_arrivals[2019],
    "Accommodated per 100 arrivals 2025": df.accommodated_per_100_arrivals[2025],
    "Corr arrivals-accommodated (levels)": df.arrivals_k.corr(df.accommodated_k),
    "Corr arrivals-accommodated (YoY growth)": df["arrivals_yoy_%"].corr(df["accommodated_yoy_%"]),
    "Corr arrivals-facilities (levels)": df.arrivals_k.corr(df.facilities),
    "Arrivals per facility 2012": df.arrivals_per_facility[2012],
    "Arrivals per facility 2025": df.arrivals_per_facility[2025],
    "Tashkent city share of agency services %": agency["Tashkent city"] / agency.sum() * 100,
    "Top-2 (Tashkent city + Samarkand) share %": (agency["Tashkent city"] + agency["Samarkand"]) / agency.sum() * 100,
    "Leisure + relatives share 2025 %": purpose["Visiting relatives"] + purpose["Leisure and recreation"],
    "Relatives-to-leisure ratio 2025": purpose["Visiting relatives"] / purpose["Leisure and recreation"],
}
res = pd.Series(res).round(2)
res.to_csv(f"{OUT}/key_results.csv", header=["value"])
print(res.to_string())
print("\nYoY table:\n", df[["arrivals_k", "arrivals_yoy_%", "facilities", "accommodated_k",
                           "accommodated_per_100_arrivals"]].round(1).to_string())

# ---------------------------------------------------------------- 3. CHARTS
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
BLUE, ORANGE, TEAL, GREY = "#1F5FA8", "#E07B39", "#1B998B", "#8A8F98"

# Chart 1: arrivals 2012-2025
fig, ax = plt.subplots(figsize=(7.5, 3.6))
cols = [ORANGE if y in (2020, 2021) else BLUE for y in df.index]
ax.bar(df.index, df.arrivals_k / 1000, color=cols)
for y, v in zip(df.index, df.arrivals_k / 1000):
    ax.text(y, v + 0.15, f"{v:.1f}", ha="center", fontsize=8)
ax.set_ylabel("Million trips")
ax.set_title("Inbound tourist trips by foreign citizens, 2012-2025 (pandemic years in orange)", fontsize=10)
ax.set_xticks(df.index)
ax.tick_params(axis="x", labelrotation=45)
plt.tight_layout()
plt.savefig(f"{OUT}/chart1_arrivals.png")
plt.close()

# Chart 2: 2025 purpose of trip
fig, ax = plt.subplots(figsize=(7.5, 3.4))
p = purpose.sort_values()
ax.barh(p.index, p.values, color=[GREY, GREY, TEAL, ORANGE, BLUE])
for i, v in enumerate(p.values):
    ax.text(v + 0.8, i, f"{v:.1f}%", va="center")
ax.set_xlim(0, 80)
ax.set_xlabel("% of 11.68 million inbound trips")
ax.set_title("Inbound trips by purpose, 2025", fontsize=10)
ax.grid(axis="y", visible=False)
plt.tight_layout()
plt.savefig(f"{OUT}/chart2_purpose_2025.png")
plt.close()

# Chart 3: growth indexes (2012 = 100) + regional concentration
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
idx = df[["arrivals_k", "accommodated_k", "facilities"]] / df[["arrivals_k", "accommodated_k", "facilities"]].iloc[0] * 100
ax.plot(idx.index, idx.arrivals_k, color=BLUE, lw=2.2, label="Foreign arrivals")
ax.plot(idx.index, idx.accommodated_k, color=ORANGE, lw=2.2, label="Accommodated visitors")
ax.plot(idx.index, idx.facilities, color=TEAL, lw=2.2, label="Accommodation facilities")
ax.set_title("Growth index (2012 = 100)", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.tick_params(axis="x", labelrotation=45)
ax = axes[1]
top = agency.sort_values(ascending=False)
labels = list(top.index[:3]) + ["Other 11 regions"]
vals = list(top.values[:3]) + [top.values[3:].sum()]
ax.bar(labels, np.array(vals) / agency.sum() * 100, color=[BLUE, ORANGE, TEAL, GREY])
for i, v in enumerate(np.array(vals) / agency.sum() * 100):
    ax.text(i, v + 1, f"{v:.0f}%", ha="center")
ax.set_ylim(0, 90)
ax.set_title("Travel-agency services by region,\nJan-Jul 2025", fontsize=10)
ax.tick_params(axis="x", labelrotation=25, labelsize=8)
plt.tight_layout()
plt.savefig(f"{OUT}/chart3_capacity_and_regions.png")
plt.close()
print(f"\nSaved CSV tables and 3 charts to ./{OUT}/")
