from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def infer_config_name(csv_path: Path) -> str:
    stem = csv_path.stem.lower()
    if "center" in stem:
        return "Center"
    if "side" in stem:
        return "Side"
    return "None"


def load_behaviorspace_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skiprows=6)

    if df.shape[1] == 5:
        df.columns = ["run", "step", "agents_exited", "total_ticks", "flow_rate"]
        df["pillar_config"] = infer_config_name(csv_path)
        return df

    if df.shape[1] == 6:
        df.columns = [
            "run",
            "pillar_config",
            "step",
            "agents_exited",
            "total_ticks",
            "flow_rate",
        ]
        normalized_config = df["pillar_config"].fillna("None").astype(str).str.strip().str.lower()
        df["pillar_config"] = normalized_config.map({
            "none": "None",
            "center": "Center",
            "side": "Side",
        }).fillna(normalized_config.str.title())
        return df

    raise ValueError(
        f"Expected 5 or 6 columns in {csv_path.name}, found {df.shape[1]}. "
        "Update the column names to match your BehaviorSpace export."
    )


def summarize_results(df: pd.DataFrame, threshold=None) -> dict:
    mean_flow = df["flow_rate"].mean()
    std_flow = df["flow_rate"].std()
    min_flow = df["flow_rate"].min()
    max_flow = df["flow_rate"].max()
    n_runs = len(df)

    if threshold is not None:
        passed = (df["flow_rate"] <= threshold).sum()
        result = "PASS" if mean_flow <= threshold else "FAIL"
    else:
        passed = "N/A"
        result = "N/A"

    return {
        "Number of runs": n_runs,
        "Mean flow rate (p/s)": round(mean_flow, 4),
        "Std deviation": round(std_flow, 4),
        "Minimum (p/s)": round(min_flow, 4),
        "Maximum (p/s)": round(max_flow, 4),
        "Threshold (p/s)": threshold if threshold is not None else "N/A",
        "Runs <= threshold": passed,
        "Result": result,
        "mean_flow": mean_flow,
        "n_runs": n_runs,
    }


def save_stats_table(config_name: str, summary: dict) -> None:
    stats = pd.DataFrame(
        {
            "Metric": [
                "Number of runs",
                "Mean flow rate (p/s)",
                "Std deviation",
                "Minimum (p/s)",
                "Maximum (p/s)",
                "Threshold (p/s)",
                "Runs <= threshold",
                "Result",
            ],
            "Value": [
                summary["Number of runs"],
                summary["Mean flow rate (p/s)"],
                summary["Std deviation"],
                summary["Minimum (p/s)"],
                summary["Maximum (p/s)"],
                summary["Threshold (p/s)"],
                summary["Runs <= threshold"],
                summary["Result"],
            ],
        }
    )
    output_name = f"humans_{config_name.lower()}_stats_table.csv"
    stats.to_csv(output_name, index=False)
    print(f"Stats table saved → {output_name}")


def save_histogram(config_name: str, df: pd.DataFrame, summary: dict, threshold=None) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(df["flow_rate"], bins=20, color="#4472C4", edgecolor="white", alpha=0.85)

    if threshold is not None:
        ax.axvline(
            x=threshold,
            color="red",
            linestyle="--",
            linewidth=1.8,
            label=f"Threshold ({threshold} p/s)",
        )

    ax.axvline(
        x=summary["mean_flow"],
        color="orange",
        linestyle="-",
        linewidth=1.8,
        label=f"Mean = {summary['mean_flow']:.3f} p/s",
    )

    ax.set_xlabel("Flow Rate (persons/second)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(
        f"Humans Test - {config_name} Pillar Configuration (n={summary['n_runs']})",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_name = f"humans_{config_name.lower()}_histogram.png"
    plt.savefig(output_name, dpi=300)
    plt.close(fig)
    print(f"Histogram saved → {output_name}")


def main() -> None:
    csv_files = sorted(Path(".").glob("*behaviorspace*.csv"))
    csv_files = [path for path in csv_files if path.name != "imo4_behaviorspace.csv"]

    if not csv_files:
        raise FileNotFoundError(
            "No BehaviorSpace CSV files were found in the current folder."
        )

    threshold = None
    summaries = []

    print("=" * 45)
    print("Humans Pillar Configuration Validation Results")
    print("=" * 45)

    for csv_path in csv_files:
        raw_df = load_behaviorspace_results(csv_path)

        for config_name, config_df in raw_df.groupby("pillar_config", sort=True):
            final_runs = config_df.groupby("run").last().reset_index()
            summary = summarize_results(final_runs, threshold=threshold)
            summaries.append({"Config": config_name, **summary})

            print(f"Configuration    : {config_name}")
            print(f"Source file      : {csv_path.name}")
            print(f"Number of runs   : {summary['Number of runs']}")
            print(f"Mean flow rate   : {summary['Mean flow rate (p/s)']:.4f} p/s")
            print(f"Std deviation    : {summary['Std deviation']:.4f} p/s")
            print(f"Minimum          : {summary['Minimum (p/s)']:.4f} p/s")
            print(f"Maximum          : {summary['Maximum (p/s)']:.4f} p/s")
            print(f"Threshold        : {summary['Threshold (p/s)']}")
            print(f"Result           : {summary['Result']}")
            print("-" * 45)

            save_stats_table(config_name, summary)
            save_histogram(config_name, final_runs, summary, threshold=threshold)

    comparison = pd.DataFrame(summaries)[
        [
            "Config",
            "Number of runs",
            "Mean flow rate (p/s)",
            "Std deviation",
            "Minimum (p/s)",
            "Maximum (p/s)",
            "Result",
        ]
    ]
    comparison.to_csv("humans_pillar_config_summary.csv", index=False)
    print("Summary table saved → humans_pillar_config_summary.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(comparison["Config"], comparison["Mean flow rate (p/s)"], color="#4472C4")
    ax.set_xlabel("Pillar Configuration", fontsize=12)
    ax.set_ylabel("Mean Flow Rate (persons/second)", fontsize=12)
    ax.set_title("Humans Test - Mean Flow by Pillar Configuration", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("humans_pillar_config_comparison.png", dpi=300)
    plt.close(fig)
    print("Comparison chart saved → humans_pillar_config_comparison.png")

    print("=" * 45)


if __name__ == "__main__":
    main()
