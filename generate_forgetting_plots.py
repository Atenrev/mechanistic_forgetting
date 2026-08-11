import os
import pandas as pd
import numpy as np
from collections import defaultdict
from itertools import product
import numbers
from crosscoder_utilities.utils import plot_task_metrics  # Import the updated function
import argparse

# ---- CONFIG ----


replacements = {
    "F-capacity norm": "$\Delta$Overlap",
    "F-capacity_norm": "$\Delta$Overlap",
    "F-capacities norm": "$\Delta$Overlap",
    "F-capacities_norm": "$\Delta$Overlap",
    "capacities norm": "Norm. Capacity",
    "capacities_norm": "Norm. Capacity",
    "capacity norm": "Norm. Capacity",
    "capacity_norm": "Norm. Capacity",
    "F-gammas": "Misalignment",
    "F-gamma": "Misalignment",
    "gammas": "Alignment",
    "gamma": "Alignment",
    "F-norm": "Fading",
    "F-norms": "Fading",
    "accuracy": "MSE",
    "mse": "MSE",
    "F-mse": "MSE Forgetting",
    "F-accuracy": "MSE Forgetting",
    "F-capacity": "Cap. Degradation",
    "betas": "Contribution"
}


def get_final_metric_name(metric: str, forgetting: bool = False) -> str:
    """Return the user-facing metric name based on replacements mapping.
    If forgetting is True, prefer the 'F-' prefixed mapping when available.
    """
    metric = metric.lower()
    if forgetting:
        key = f"F-{metric}"
        return replacements.get(key, replacements.get(metric, key))
    return replacements.get(metric, metric)


def get_plot_save_dir(results_dir):
    """Helper function to determine the plot save directory."""
    return os.path.join(results_dir, "../comparison")

# ---- LOAD ALL EXPERIMENTS ----

def parse_exp_name(exp_name: str) -> dict:
    """Parse experiment folder name into a dict of variable=value pairs."""
    parts = exp_name.split("_")
    parsed = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            parsed[k] = v
    return parsed


def load_metrics(exp_dir: str):
    path = os.path.join(exp_dir, "metrics_all.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


# ---- CORE: compute cumulative metrics ----
def compute_cumulative_metric(df: pd.DataFrame):
    """
    Given metrics_all for one experiment, compute cumulative mean/std
    across tasks for each metric.
    """
    df = df.copy()
    metrics = df["metric_name"].unique()
    cumulative_data = {}

    for metric in metrics:
        subset = df[df["metric_name"] == metric]
        # Group by training_exp and eval_exp
        grouped = subset.groupby(["training_exp", "eval_exp"]).mean(
            numeric_only=True).reset_index()

        # Sort by eval_exp
        evals = sorted(grouped["eval_exp"].unique())
        cum_means, cum_stds = [], []

        for t in evals:
            if t == 0:
                continue

            upto = grouped[
                (grouped["eval_exp"] <= t)
                & (grouped["training_exp"] <= t)
                & (grouped["eval_exp"] >= t)
            ]
            cum_means.append(upto["mean_value"].mean())
            # pooled approx
            cum_stds.append(np.sqrt((upto["std_value"] ** 2).mean()))

        cumulative_data[metric] = {
            "mean": cum_means, "std": cum_stds, "tasks": evals}

    return cumulative_data


# ---- CORE: compute cumulative forgetting ----

def compute_forgetting(df: pd.DataFrame, higher_is_better: bool = True):
    """
    Compute average forgetting across previously learned tasks for each training step t:
      forgetting_{i→t} = 1 - M_{i,t} / M_{i,i}        if higher_is_better
                       = 1 - M_{i,i} / M_{i,t}        otherwise
    Returns per-metric dict: mean/std/task arrays.
    """
    df = df.copy()
    metrics = df["metric_name"].unique()
    forgetting_data = {}

    for metric in metrics:
        hib = higher_is_better
        if "mse" in metric.lower():
            hib = False
        subset = df[df["metric_name"] == metric]
        grouped = subset.groupby(["training_exp", "eval_exp"]).mean(
            numeric_only=True).reset_index()

        train_steps = sorted(grouped["training_exp"].unique())
        eval_tasks = sorted(grouped["eval_exp"].unique())

        means, stds = [], []

        for t in train_steps:
            prev_tasks = [i for i in train_steps if i < t]
            if not prev_tasks:
                means.append(np.nan)
                stds.append(np.nan)
                continue

            ratios, variances = [], []
            for i in prev_tasks:
                m_ii = grouped.loc[(grouped.training_exp == i) & (
                    grouped.eval_exp == i), "mean_value"]
                m_it = grouped.loc[(grouped.training_exp == i) & (
                    grouped.eval_exp == t), "mean_value"]
                s_ii = grouped.loc[(grouped.training_exp == i) & (
                    grouped.eval_exp == i), "std_value"]
                s_it = grouped.loc[(grouped.training_exp == i) & (
                    grouped.eval_exp == t), "std_value"]

                if not (len(m_ii) and len(m_it)):
                    continue
                a = float(m_it.values[0])
                b = float(m_ii.values[0])
                if a == 0 or b == 0:
                    continue

                r = (a / b) if hib else (b / a)  # retention ratio
                # error propagation for ratio
                if len(s_it) and len(s_ii):
                    sa = float(s_it.values[0])
                    sb = float(s_ii.values[0])
                    rel_var = (sa / a) ** 2 + (sb / b) ** 2
                    var_r = (r ** 2) * rel_var
                else:
                    var_r = 0.0

                ratios.append(1 - r)          # convert to forgetting
                variances.append(var_r)       # var(1 - r) == var(r)

            if ratios:
                means.append(float(np.mean(ratios)))
                n = len(variances) if variances else len(ratios)
                stds.append(float(np.sqrt(np.mean(variances) / max(n, 1))))
            else:
                means.append(np.nan)
                stds.append(np.nan)

        forgetting_data[metric] = {"mean": means,
                                   "std": stds, "tasks": train_steps}

    return forgetting_data


# ---- DIFFERING VAR EXTRACTION ----
def extract_diff_labels(exp_dicts):
    """Return dict mapping exp_name -> short label with only differing params."""
    # Collect all keys and values
    keys = sorted({k for d in exp_dicts.values() for k in d})
    diffs = []
    for k in keys:
        vals = {d.get(k, None) for d in exp_dicts.values()}
        if len(vals) > 1:
            diffs.append(k)
    labels = {}
    for exp_name, d in exp_dicts.items():
        try: 
            labels[exp_name] = ",".join([f"{k}={d[k]}" for k in diffs])
        except KeyError:
            print(f"Warning: Missing key in exp_dict for {exp_name}. Available keys: {list(d.keys())}. Skipping label generation for this experiment.")
            labels[exp_name] = exp_name  # Fallback to full name if key is missing
    return labels


# ---- MAIN ----
def main(results_dir, plot_save_dir, fig_format, fig_size):
    import matplotlib.pyplot as plt
    
    # Options
    params = {
        'text.usetex': True,
        'font.size': 8,
    }
    plt.rcParams.update(params)

    exp_folders = [f for f in os.listdir(results_dir)
                   if os.path.isdir(os.path.join(results_dir, f))]
    exp_dicts = {e: parse_exp_name(e) for e in exp_folders}
    labels = extract_diff_labels(exp_dicts)

    all_metrics = defaultdict(lambda: {"mean": {}, "std": {}})
    # Separate container for forgetting curves
    all_forgetting = defaultdict(lambda: {"mean": {}, "std": {}})

    for exp in exp_folders:
        df = load_metrics(os.path.join(results_dir, exp))
        if df is None:
            continue

        # Filter loss metrics
        df = df[~df["metric_name"].str.lower().str.contains("loss")]

        cum_data = compute_cumulative_metric(df)
        # Compute cumulative forgetting curves
        forget_data = compute_forgetting(df)

        label = labels[exp] or exp
        for metric, vals in cum_data.items():
            all_metrics[metric]["mean"][label] = vals["mean"]
            all_metrics[metric]["std"][label] = vals["std"]

        # Store forgetting curves separately (different plots)
        for metric, vals in forget_data.items():
            all_forgetting[metric]["mean"][label] = vals["mean"]
            all_forgetting[metric]["std"][label] = vals["std"]

    for i, (metric, vals) in enumerate(all_metrics.items()):
        # Map metric to final display name for cumulative plots
        display_name = get_final_metric_name(metric, forgetting=False)

        if i == 0:
            # Save legend only once
            plot_task_metrics(
                vals["mean"], vals["std"], metric=metric,
                title="",
                ylabel=f"Cumulative {display_name}",
                xlabel="Task",
                save_dir=plot_save_dir, show_stage_vlines=False,
                figsize=fig_size,
                output_format=fig_format,
                show_legend=True,
                legend_only=True,
            )
            plot_task_metrics(
                vals["mean"], vals["std"], metric=metric,
                title="",
                ylabel=f"Cumulative {display_name}",
                xlabel="Task",
                save_dir=plot_save_dir, show_stage_vlines=False,
                figsize=fig_size,
                output_format=fig_format,
                show_legend=True,
                legend_only=True,
                palette="plasma"
            )
            print(f"Saved: legend_only")
            
        plot_task_metrics(
            vals["mean"], vals["std"], metric=metric,
            title="",
            ylabel=f"Avg. {display_name}",
            xlabel="Task",
            save_dir=plot_save_dir, show_stage_vlines=False,
            figsize=fig_size,
            output_format=fig_format,
            show_legend=False,
        )
        plot_task_metrics(
            vals["mean"], vals["std"], metric=metric,
            title="",
            ylabel=f"Avg. {display_name}",
            xlabel="Task",
            save_dir=plot_save_dir, show_stage_vlines=False,
            figsize=fig_size,
            output_format=fig_format,
            show_legend=False,
            palette="plasma"
        )
        print(f"Saved: {metric}_comparison")

    # Plot forgetting in separate figures with distinct filenames
    for metric, vals in all_forgetting.items():
        # Map metric to final display name for forgetting plots (prefer F- mapping)
        display_name = get_final_metric_name(metric, forgetting=True)
        ylabel = display_name if any([display_name.startswith("Δ"), display_name == "Fading"]) else f"{display_name}"

        plot_task_metrics(
            vals["mean"], vals["std"], metric=f"{metric}_forgetting",
            title="",
            ylabel=ylabel,
            xlabel="Task",
            save_dir=plot_save_dir,
            show_stage_vlines=False,
            figsize=fig_size,
            output_format=fig_format,
            show_legend=False,
        )
        plot_task_metrics(
            vals["mean"], vals["std"], metric=f"{metric}_forgetting",
            title="",
            ylabel=ylabel,
            xlabel="Task",
            save_dir=plot_save_dir,
            show_stage_vlines=False,
            figsize=fig_size,
            output_format=fig_format,
            show_legend=False,
            palette="plasma"
        )
        print(f"Saved: {metric}_forgetting_comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Toy model analysis script.")
    parser.add_argument('--results_dir', type=str, default="results_debug/toy_model_grid_smoke_uv_fixnan/mode=sequential_ovals=linspace2_ivals=linspace2_m_dims=6_n_tasks=2_total_features=10_n_epochs=2_n_samples=120_n_heads=1_phi_depth=1_phi_nonlinear=False_study_layer=1_seeds=1-2",
                        help="Directory containing experiment results.")
    parser.add_argument('--plot_save_dir', type=str,
                        default="results_comparison", help="Directory to save plots.")
    parser.add_argument('--output_format', type=str, default="png",
                        help="Format to save plots (e.g., png, pdf, svg).")
    parser.add_argument('--fig_size', type=float, nargs=2, default=[1.3, 1.1],
                        help="Figure size as two floats: width height.")
    args = parser.parse_args()
    results_dir = args.results_dir
    plot_save_dir = args.plot_save_dir or get_plot_save_dir(results_dir)
    os.makedirs(plot_save_dir, exist_ok=True)
    # Pass output_format and fig_size to main
    main(results_dir, plot_save_dir, args.output_format, tuple(args.fig_size))
