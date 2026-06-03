import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── 1. Load BehaviorSpace output ──────────────────────────────────────────────
# BehaviorSpace CSV has header rows — skip the first 6 lines
df = pd.read_csv("imo4_behaviorspace.csv", skiprows=6)

# The metrics columns are named by what you typed in BehaviorSpace
# Rename for clarity
df.columns = ["run", "step", "agents_exited", "total_ticks", "flow_rate"]

# Keep only the final row per run (BehaviorSpace records every step)
df = df.groupby("run").last().reset_index()

# ── 2. Calculate statistics ───────────────────────────────────────────────────
mean_flow   = df["flow_rate"].mean()
std_flow    = df["flow_rate"].std()
min_flow    = df["flow_rate"].min()
max_flow    = df["flow_rate"].max()
n_runs      = len(df)
threshold   = 1.33
passed      = (df["flow_rate"] <= threshold).sum()

print("=" * 45)
print("IMO Test 4 Validation Results")
print("=" * 45)
print(f"Number of runs      : {n_runs}")
print(f"Mean flow rate      : {mean_flow:.4f} p/s")
print(f"Std deviation       : {std_flow:.4f} p/s")
print(f"Minimum             : {min_flow:.4f} p/s")
print(f"Maximum             : {max_flow:.4f} p/s")
print(f"Runs ≤ 1.33 p/s     : {passed} / {n_runs}")
print(f"Result              : {'PASS' if mean_flow <= threshold else 'FAIL'}")
print("=" * 45)

# ── 3. Save statistics table to CSV ──────────────────────────────────────────
stats = pd.DataFrame({
    "Metric":  ["Number of runs", "Mean flow rate (p/s)",
                "Std deviation",  "Minimum (p/s)",
                "Maximum (p/s)",  "IMO threshold (p/s)", "Result"],
    "Value":   [n_runs, round(mean_flow, 4), round(std_flow, 4),
                round(min_flow, 4), round(max_flow, 4),
                threshold, "PASS" if mean_flow <= threshold else "FAIL"]
})
stats.to_csv("imo4_stats_table.csv", index=False)
print("Stats table saved → imo4_stats_table.csv")

# ── 4. Generate histogram ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(df["flow_rate"], bins=20, color="#4472C4",
        edgecolor="white", alpha=0.85)

# IMO threshold line
ax.axvline(x=threshold, color="red", linestyle="--",
           linewidth=1.8, label="IMO threshold (1.33 p/s)")

# Mean line
ax.axvline(x=mean_flow, color="orange", linestyle="-",
           linewidth=1.8, label=f"Mean = {mean_flow:.3f} p/s")

ax.set_xlabel("Flow Rate (persons/second)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("IMO Test 4 — Exit Flow Rate Distribution (n=100)", fontsize=13)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("imo4_histogram.png", dpi=300)
plt.show()
print("Histogram saved → imo4_histogram.png")