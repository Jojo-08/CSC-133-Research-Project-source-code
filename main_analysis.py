import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load BehaviorSpace output
df = pd.read_csv("main_scenarios.csv", skiprows=6)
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
df["obstacle_layout"] = df["obstacle_layout"].astype(str).str.replace(r'[^a-zA-Z]', '', regex=True).str.lower()

# Keep final row per run
df = df.groupby("run").last().reset_index()
df["evac_time_s"] = df["ticks"] * 0.1

# Dynamically check which layouts actually exist in the data to prevent Seaborn crashes
valid_layouts = [L for L in ["none", "center", "side"] if L in df["obstacle_layout"].unique()]

# ── Table 1: Evacuation Time by layout and density ──
evac_table = df.groupby(["obstacle_layout", "obstacle_radius"])["evac_time_s"].agg(
    Mean="mean", SD="std", Min="min", Max="max"
).round(4)
evac_table.to_csv("results_evacuation_time.csv")
print("Evacuation Table Saved")

# ── Table 2: Collision Frequency ──
coll_table = df.groupby(["obstacle_layout", "obstacle_radius"])["collision_freq"].agg(
    Mean="mean", SD="std"
).round(4)
coll_table.to_csv("results_collision_freq.csv")

# ── Table 3: Tangential Momentum ──
tang_table = df.groupby(["obstacle_layout", "obstacle_radius"])["tangential_momentum"].agg(
    Mean="mean", SD="std"
).round(4)
tang_table.to_csv("results_tangential_momentum.csv")

# ── Figure 1: Evacuation Time Boxplot ──
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x="obstacle_layout", y="evac_time_s",
            hue="obstacle_radius", ax=ax,
            order=valid_layouts)
ax.set_xlabel("Obstacle Layout", fontsize=12)
ax.set_ylabel("Evacuation Time (s)", fontsize=12)
ax.set_title("Evacuation Time by Obstacle Configuration", fontsize=13)
ax.legend(title="Obstacle Radius (m)")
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
            hue="obstacle_radius", ax=ax,
            order=valid_layouts)
ax.set_xlabel("Obstacle Layout", fontsize=12)
ax.set_ylabel("Collision Frequency (c/s)", fontsize=12)
ax.set_title("Collision Frequency by Obstacle Configuration", fontsize=13)
plt.tight_layout()
plt.savefig("fig_collision_freq.png", dpi=300)

print("All outputs saved successfully.")