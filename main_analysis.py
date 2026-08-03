import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats          
from itertools import combinations  

# Load BehaviorSpace output
df = pd.read_csv("revised_test/CSC133_source_code Main Scenario-table.csv", skiprows=6)
df.columns = [
    "run", 
    "obstacle_layout", 
    "obstacle_radius", 
    "number_of_agents", 
    "step",
    "agents_exited", 
    "ticks", 
    "flow_rate",
    "collision_count", 
    "collision_freq", 
    "tangential_momentum", 
    "current_density"
]

# Robust string cleaning: remove ANY hidden NetLogo quotes/punctuation and make lowercase
df["obstacle_layout"] = df["obstacle_layout"].fillna("none").astype(str).str.replace(r'[^a-zA-Z]', '', regex=True).str.lower()

# Keep final row per run
df = df.groupby("run").last().reset_index()
df["evac_time_s"] = df["ticks"] * 0.1

# Dynamically check which layouts actually exist in the data to prevent Seaborn crashes
valid_layouts = [L for L in ["none", "center", "side"] if L in df["obstacle_layout"].unique()]

GROUP = ["obstacle_layout", "obstacle_radius", "number_of_agents"]

# ── Table 1: Evacuation Time by layout and density ──
evac_table = df.groupby(GROUP)["evac_time_s"].agg(
    Mean="mean", SD="std", Min="min", Max="max"
).round(4)
evac_table.to_csv("results_evacuation_time.csv")
print("Evacuation Table Saved")

# ── Table 2: Collision Frequency ──
coll_table = df.groupby(GROUP)["collision_freq"].agg(
    Mean="mean", SD="std"
).round(4)
coll_table.to_csv("results_collision_freq.csv")

# ── Table 3: Tangential Momentum ──
tang_table = df.groupby(GROUP)["tangential_momentum"].agg(
    Mean="mean", SD="std"
).round(4)
tang_table.to_csv("results_tangential_momentum.csv")

def rank_biserial(a, b):
    n1, n2 = len(a), len(b)
    u_stat, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 1 - (2 * u_stat) / (n1 * n2)

metrics = {
    "evac_time_s":        "Evacuation Time (s)",
    "collision_freq":     "Collision Frequency",
    "tangential_momentum":"Tangential Momentum",
}
layouts = df["obstacle_layout"].unique()
pairs   = list(combinations(layouts, 2))

rows = []
for col, label in metrics.items():
    groups = [df[df["obstacle_layout"]==L][col].dropna() for L in layouts]
    h, p_kw = stats.kruskal(*groups)
    for (A, B) in pairs:
        a = df[df["obstacle_layout"]==A][col].dropna()
        b = df[df["obstacle_layout"]==B][col].dropna()
        _, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        p_adj   = min(p_mw * len(pairs), 1.0)   # Bonferroni
        r       = rank_biserial(a, b)
        rows.append(dict(metric=label, A=A, B=B,
                         KW_H=round(h,3), KW_p=round(p_kw,4),
                         MW_p_adj=round(p_adj,4), effect_r=round(r,3)))

pd.DataFrame(rows).to_csv("results_statistics.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))


# ── Figure 1: Evacuation Time Boxplot ──
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x="obstacle_layout", y="evac_time_s",
             ax=ax,
            order=valid_layouts)
ax.set_xlabel("Obstacle Layout", fontsize=12)
ax.set_ylabel("Evacuation Time (s)", fontsize=12)
ax.set_title("Evacuation Time by Obstacle Configuration", fontsize=13)

plt.tight_layout()
plt.savefig("fig_evacuation_boxplot.png", dpi=300)

# ── Figure 2: Tangential Momentum Bar Chart ──
tang_means = df.groupby("obstacle_layout")["tangential_momentum"].mean()
fig, ax = plt.subplots(figsize=(7, 5))
# Slicing the colors array so it doesn't crash if a layout is missing
colors = ["#4472C4", "#ED7D31", "#70AD47"][:len(valid_layouts)]
tang_means.reindex(valid_layouts).plot(
    kind="bar", ax=ax, color=colors, edgecolor="white"
)
ax.set_xlabel("Obstacle Layout", fontsize=12)
ax.set_ylabel("Tangential Momentum", fontsize=12)
ax.set_title("Mean Tangential Momentum by Obstacle Layout", fontsize=13)
ax.set_xticklabels([L.capitalize() for L in valid_layouts], rotation=0)
plt.tight_layout()
plt.savefig("fig_tangential_momentum.png", dpi=300)

# ── Figure 3: Collision Frequency by Density ──
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=df, x="obstacle_layout", y="collision_freq",
             ax=ax,
            order=valid_layouts)
ax.set_xlabel("Obstacle Layout", fontsize=12)
ax.set_ylabel("Collision Frequency (c/s)", fontsize=12)
ax.set_title("Collision Frequency by Obstacle Configuration", fontsize=13)
plt.tight_layout()
plt.savefig("fig_collision_freq.png", dpi=300)



# ── Figure 4: Evacuation Time by Density (line plot) ──
fig, ax = plt.subplots(figsize=(9, 5))
for layout, color in zip(['none','center','side'], ['#4472C4','#ED7D31','#70AD47']):
    subset = df[df['obstacle_layout'] == layout].groupby('number_of_agents')['evac_time_s'].mean()
    ax.plot(subset.index, subset.values, marker='o', label=layout.capitalize(), color=color, linewidth=2)
ax.set_xlabel("Number of Agents", fontsize=12)
ax.set_ylabel("Mean Evacuation Time (s)", fontsize=12)
ax.set_title("Evacuation Time by Crowd Density and Obstacle Layout", fontsize=13)
ax.legend()
ax.set_xticks([20, 40, 60, 80])
plt.tight_layout()
plt.savefig("fig_density_evac_time.png", dpi=300)

# ── Figure 5: Tangential Momentum by Density (line plot) ──
fig, ax = plt.subplots(figsize=(9, 5))
for layout, color in zip(['none','center','side'], ['#4472C4','#ED7D31','#70AD47']):
    subset = df[df['obstacle_layout'] == layout].groupby('number_of_agents')['tangential_momentum'].mean()
    ax.plot(subset.index, subset.values, marker='s', label=layout.capitalize(), color=color, linewidth=2)
ax.set_xlabel("Number of Agents", fontsize=12)
ax.set_ylabel("Mean Tangential Momentum", fontsize=12)
ax.set_title("Tangential Momentum by Crowd Density and Obstacle Layout", fontsize=13)
ax.legend()
ax.set_xticks([20, 40, 60, 80])
plt.tight_layout()
plt.savefig("fig_density_tang_momentum.png", dpi=300)

print("All outputs saved successfully.")