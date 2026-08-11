import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from collections import defaultdict
from crosscoder_utilities.utils import plot_task_metrics

# ---- REUSE LOGIC FROM generate_forgetting_plots.py ----

replacements = {
    "F-capacity norm": r"$\Delta$Overlap",
    "F-capacity_norm": r"$\Delta$Overlap",
    "F-capacities norm": r"$\Delta$Overlap",
    "F-capacities_norm": r"$\Delta$Overlap",
    "capacities norm": "Overlap",
    "capacities_norm": "Overlap",
    "capacity norm": "Overlap",
    "capacity_norm": "Overlap",
    "F-gammas": "Misalignment",
    "F-gamma": "Misalignment",
    "gammas": "Alignment",
    "gamma": "Alignment",
    "F-norm": "Fading",
    "F-norms": "Fading",
    "mse": "MSE",
    "accuracy": "Accuracy",
    "F-mse": "MSE Forgetting",
    "F-accuracy": "Acc. Forgetting",
    "F-capacity": "Cap. Degradation",
    "betas": "Contribution"
}

def get_final_metric_name(metric: str, forgetting: bool = False) -> str:
    """Return the user-facing metric name based on replacements mapping."""
    metric = metric.lower()
    if forgetting:
        key = f"F-{metric}"
        return replacements.get(key, replacements.get(metric, key))
    return replacements.get(metric, replacements.get(metric, metric))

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

def compute_cumulative_metric(df: pd.DataFrame):
    """
    Given metrics_all for one experiment, compute cumulative mean/std
    across tasks for each metric.
    Logic copied from generate_forgetting_plots.py
    """
    df = df.copy()
    metrics = df["metric_name"].unique()
    cumulative_data = {}

    for metric in metrics:
        subset = df[df["metric_name"] == metric]
        grouped = subset.groupby(["training_exp", "eval_exp"]).mean(
            numeric_only=True).reset_index()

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
            if not upto.empty:
                cum_means.append(upto["mean_value"].mean())
                # Pooled std approx
                cum_stds.append(np.sqrt((upto["std_value"] ** 2).mean()))
                if metric == "accuracy" or metric == "mse":
                    print(metric,"\n",upto["mean_value"])

        cumulative_data[metric] = {
            "mean": cum_means, "std": cum_stds, "tasks": evals}

    return cumulative_data

def compute_forgetting(df: pd.DataFrame, higher_is_better: bool = True):
    """
    Compute average forgetting across previously learned tasks for each training step t:
      forgetting_{i→t} = 1 - M_{i,t} / M_{i,i}        if higher_is_better
                       = 1 - M_{i,i} / M_{i,t}        otherwise
    Returns per-metric dict: mean/std/task arrays.
    Logic copied from generate_forgetting_plots.py
    """
    df = df.copy()
    metrics = df["metric_name"].unique()
    forgetting_data = {}

    for metric in metrics:
        subset = df[df["metric_name"] == metric]
        grouped = subset.groupby(["training_exp", "eval_exp"]).mean(
            numeric_only=True).reset_index()

        train_steps = sorted(grouped["training_exp"].unique())
        means, stds = [], []

        for t in train_steps:
            prev_tasks = [i for i in train_steps if i < t]
            if not prev_tasks:
                means.append(np.nan)
                stds.append(np.nan)
                continue

            ratios, variances = [], []
            for i in prev_tasks:
                m_ii = grouped.loc[(grouped.training_exp == i) & (grouped.eval_exp == i), "mean_value"]
                m_it = grouped.loc[(grouped.training_exp == i) & (grouped.eval_exp == t), "mean_value"]
                s_ii = grouped.loc[(grouped.training_exp == i) & (grouped.eval_exp == i), "std_value"]
                s_it = grouped.loc[(grouped.training_exp == i) & (grouped.eval_exp == t), "std_value"]

                if not (len(m_ii) and len(m_it)):
                    continue
                a = float(m_it.values[0])
                b = float(m_ii.values[0])
                if a == 0 or b == 0:
                    continue

                r = (a / b) if higher_is_better else (b / a)
                if len(s_it) and len(s_ii):
                    sa = float(s_it.values[0])
                    sb = float(s_ii.values[0])
                    rel_var = (sa / a) ** 2 + (sb / b) ** 2
                    var_r = (r ** 2) * rel_var
                else:
                    var_r = 0.0

                ratios.append(1 - r)
                variances.append(var_r)

            if ratios:
                means.append(float(np.mean(ratios)))
                n = len(variances) if variances else len(ratios)
                stds.append(float(np.sqrt(np.mean(variances) / max(n, 1))))
            else:
                means.append(np.nan)
                stds.append(np.nan)

        forgetting_data[metric] = {"mean": [m for m in means if not np.isnan(m)], 
                                   "std": [s for s in stds if not np.isnan(s)]}

    return forgetting_data

# ---- NEW LOGIC FOR COMPARISON ----

def find_varying_params(exp_dicts):
    """Find which keys vary across experiment dictionaries."""
    if not exp_dicts:
        return []
    keys = sorted({k for d in exp_dicts for k in d})
    varying = []
    for k in keys:
        vals = {d.get(k, None) for d in exp_dicts}
        if len(vals) > 1:
            varying.append(k)
    return varying

def get_numeric_value(val_str):
    """Try to convert a string value to a float."""
    try:
        if val_str.lower() == "true": return 1.0
        if val_str.lower() == "false": return 0.0
        return float(val_str)
    except ValueError:
        return val_str

def main():
    parser = argparse.ArgumentParser(description="Compare two sets of experiments over a varying variable.")
    parser.add_argument("dir1", type=str, help="First results directory")
    parser.add_argument("dir2", type=str, help="Second results directory")
    parser.add_argument("--label1", type=str, default="Set 1", help="Label for the first set")
    parser.add_argument("--label2", type=str, default="Set 2", help="Label for the second set")
    parser.add_argument("--var", type=str, help="Variable to plot on x-axis (auto-detected if not provided)")
    parser.add_argument("--output_dir", type=str, default="comparison_results", help="Directory to save plots")
    parser.add_argument("--fig_format", type=str, default="png", help="Output format (png, pdf, svg)")
    parser.add_argument("--fig_size", type=float, nargs=2, default=[1.3, 1.1], help="Figure size (width height)")
    
    args = parser.parse_args()

    # Apply same plt params as generate_forgetting_plots.py
    plt.rcParams.update({
        'text.usetex': True,
        'font.size': 8,
    })

    # Load experiments
    def get_exps(results_dir):
        if not os.path.exists(results_dir):
            print(f"Warning: Directory {results_dir} does not exist.")
            return [], {}
        folders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))]
        dicts = {f: parse_exp_name(f) for f in folders}
        return folders, dicts

    folders1, dicts1 = get_exps(args.dir1)
    folders2, dicts2 = get_exps(args.dir2)

    if not folders1 or not folders2:
        print("Error: One or both directories have no experiment folders.")
        return

    # Identify varying variable
    v1 = find_varying_params(dicts1.values())
    v2 = find_varying_params(dicts2.values())
    common_varying = [v for v in v1 if v in v2 and v not in ["seed", "seeds"]]
    
    if args.var:
        var = args.var
    elif common_varying:
        var = common_varying[0]
    else:
        all_common = [v for v in v1 if v in v2]
        if all_common: var = all_common[0]
        else:
            print("Error: No common varying variable found.")
            return

    print(f"Plotting comparison over variable: {var}")

    # Data collection: {metric_type: {metric_name: {label: {x_val: [(mean, std)]}}}}
    plot_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))

    def collect_data(folders, dicts, base_dir, label):
        for f in folders:
            d = dicts[f]
            if var not in d: continue
            
            x_val = get_numeric_value(d[var])
            df = load_metrics(os.path.join(base_dir, f))
            if df is None: continue
            
            df = df[~df["metric_name"].str.lower().str.contains("loss")]

            # Cumulative
            cum_data = compute_cumulative_metric(df)
            for metric, vals in cum_data.items():
                if vals["mean"]:
                    # Store (mean, std) at the last task
                    plot_data["cumulative"][metric][label][x_val].append((vals["mean"][-1], vals["std"][-1]))
            
            # Forgetting
            forget_data = compute_forgetting(df)
            for metric, vals in forget_data.items():
                if vals["mean"]:
                    # Store (mean, std) at the last task
                    plot_data["forgetting"][metric][label][x_val].append((vals["mean"][-1], vals["std"][-1]))

    collect_data(folders1, dicts1, args.dir1, args.label1)
    collect_data(folders2, dicts2, args.dir2, args.label2)

    os.makedirs(args.output_dir, exist_ok=True)

    # Plotting loop
    for m_type, metrics_dict in plot_data.items():
        for metric, labels_data in metrics_dict.items():
            is_forgetting = (m_type == "forgetting")
            display_name = get_final_metric_name(metric, forgetting=is_forgetting)
            
            labels = sorted(labels_data.keys())
            all_x_vals = sorted({x for lbl in labels for x in labels_data[lbl].keys()})
            
            mean_dict = {}
            std_dict = {}
            for label in labels:
                x_dict = labels_data[label]
                y_means = []
                y_stds = []
                for x in all_x_vals:
                    if x in x_dict:
                        points = x_dict[x] # list of (m, s)
                        ms = np.array([p[0] for p in points])
                        ss = np.array([p[1] for p in points])
                        y_means.append(np.mean(ms))
                        if len(ms) > 1:
                            # Propagate error: combined std = sqrt(mean(std^2) + var(mean))
                            combined_std = np.sqrt(np.mean(ss**2) + np.var(ms))
                            y_stds.append(combined_std)
                        else:
                            y_stds.append(ss[0])
                    else:
                        y_means.append(np.nan)
                        y_stds.append(np.nan)
                
                mean_dict[label] = y_means
                std_dict[label] = y_stds

            ylabel = f"Avg. {display_name}" if not is_forgetting else display_name
            
            for palette in [None, "plasma"]:
                ax = plot_task_metrics(
                    mean_dict, std_dict, metric=metric,
                    title="",
                    ylabel=ylabel,
                    xlabel=var.replace('_', ' ').title(),
                    save_dir=None,
                    show_stage_vlines=False,
                    figsize=tuple(args.fig_size),
                    output_format=args.fig_format,
                    show_legend=False,
                    palette=palette
                )
                
                # Fix xticks and labels (format integers correctly)
                ax.set_xticks(np.arange(len(all_x_vals)) + 1)
                labels_str = [f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in all_x_vals]
                ax.set_xticklabels(labels_str)
                
                suffix = "_forgetting" if is_forgetting else "_cumulative"
                safe_metric = metric.replace('/', '_').replace(' ', '_')
                filename = f"compare_{safe_metric}{suffix}_vs_{var}_{palette}.{args.fig_format}"
                save_path = os.path.join(args.output_dir, filename)
                ax.figure.savefig(save_path, dpi=300, bbox_inches="tight")
                plt.close(ax.figure)
                
                if metric == list(metrics_dict.keys())[0]:
                    plot_task_metrics(
                        mean_dict, std_dict, metric="legend",
                        title="", ylabel="", xlabel="",
                        save_dir=args.output_dir,
                        show_stage_vlines=False,
                        figsize=tuple(args.fig_size),
                        output_format=args.fig_format,
                        show_legend=True,
                        legend_only=True,
                        palette=palette
                    )

            print(f"Saved plots for metric: {metric} ({m_type})")

if __name__ == "__main__":
    main()
