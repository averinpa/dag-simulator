import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import ScalarFormatter, NullFormatter
from experiment_configs import TESTS_TO_RUN, GRAPH_TYPES_TO_RUN, NODES_TO_RUN

# --- Configuration ---
RESULTS_DIR = 'results'
PLOTS_DIR = 'plots'
def plot_line_with_error_bars(df, x_col, y_col, hue_col, title, output_filename, x_log_scale=False):
    """Generates and saves a line plot with error bars, with baseline in red."""
    fig, ax = plt.subplots(figsize=(12, 8))

    # Sort hues alphabetically for consistent color/dodge assignment, with baseline last.
    hue_values = sorted(df[hue_col].unique(), key=lambda x: ('baseline' in str(x).lower(), str(x)))
    n_hues = len(hue_values)

    # --- Color mapping: baseline is red, others from a palette ---
    palette = sns.color_palette("viridis", n_hues if 'baseline' not in ''.join(map(str,hue_values)) else n_hues - 1)
    color_map = {}
    color_idx = 0
    for hue in hue_values:
        if 'baseline' in str(hue).lower():
            color_map[hue] = 'red'
        else:
            color_map[hue] = palette[color_idx]
            color_idx += 1

    # Define dodge width based on scale type
    if n_hues > 1:
        if x_log_scale:
            dodge_width = 0.2
            offsets = np.linspace(-dodge_width / 2, dodge_width / 2, n_hues)
        else:
            x_ticks = np.sort(df[x_col].unique())
            min_spacing = np.min(np.diff(x_ticks)) if len(x_ticks) > 1 else 0
            dodge_width = min_spacing * 0.6
            offsets = np.linspace(-dodge_width / 2, dodge_width / 2, n_hues)
    else:
        offsets = [0]

    for i, hue_value in enumerate(hue_values):
        subset = df[df[hue_col] == hue_value]
        grouped = subset.groupby(x_col)[y_col].agg(['mean', 'std']).reset_index().sort_values(by=x_col)
        
        if x_log_scale and n_hues > 1:
            x_values = grouped[x_col] * (1 + offsets[i])
        else:
            x_values = grouped[x_col] + offsets[i]

        # Calculate capped error bars
        if y_col == 'f1_score':
            lower_error = np.minimum(grouped['mean'], grouped['std'])
            upper_error = np.minimum(1 - grouped['mean'], grouped['std'])
            asymmetric_error = [lower_error, upper_error]
        elif y_col == 'shd':
            lower_error = np.minimum(grouped['mean'], grouped['std'])
            upper_error = grouped['std']
            asymmetric_error = [lower_error, upper_error]
        else:
            asymmetric_error = grouped['std']

        container = ax.errorbar(x=x_values, y=grouped['mean'], yerr=asymmetric_error,
                     label=str(hue_value), marker='o', capsize=3, linestyle='-',
                     linewidth=2.5, elinewidth=1.5, alpha=0.9, color=color_map[hue_value])
        
        # Set the style of the error bar lines to dashed
        if len(container.lines) > 2:
            for bar_collection in container.lines[2]:
                bar_collection.set_linestyle('--')

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col.replace('_', ' ').title())
    ax.legend(title=hue_col)
    ax.grid(True, axis='y', which='both', linestyle='--', linewidth=0.5) # Only horizontal grid lines

    # Consistent y-axis granularity for bounded metrics
    if y_col in ['f1_score', 'precision', 'recall']:
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0.0, 1.01, 0.1))

    if x_log_scale:
        ax.set_xscale('log')
        ticks = df[x_col].unique()
        ax.set_xticks(ticks) # Keep labels at the correct positions
        ax.get_xaxis().set_major_formatter(ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(NullFormatter())
        ax.tick_params(axis='x', which='both', length=0) # Hide the actual tick marks

    plt.savefig(os.path.join(PLOTS_DIR, output_filename))
    plt.close(fig)
    print(f"Saved plot: {output_filename}")


def generate_f1_plots_for_exp_set(test_name, graph_id, graph_title):
    """
    Generates all F1 line plots for experiments 1-5 for a given
    test and graph configuration (e.g., 'v_structure' or '4_nodes').
    """
    print(f"\n{'='*20} Test: {test_name.upper()} | Graph: {graph_title} {'='*20}")

    # --- Load Data ---
    dataframes = {}
    exp_names = [
        'experiment_1_baseline', 'experiment_2_non_linear', 'experiment_3_non_gaussian',
        'experiment_4_complex_noise', 'experiment_5_mixed_data'
    ]
    for exp_name in exp_names:
        filepath = os.path.join(RESULTS_DIR, f"{exp_name}_{test_name}_{graph_id}.csv")
        if os.path.exists(filepath):
            dataframes[exp_name] = pd.read_csv(filepath)
        else:
            print(f"Info: Results file not found, skipping: {os.path.basename(filepath)}")

    if not dataframes:
        print("No data found for this combination. Skipping.")
        return

    # --- Experiment 1: Baseline ---
    if 'experiment_1_baseline' in dataframes:
        print("\n--- Generating plot for Experiment 1: Baseline ---")
        df1 = dataframes['experiment_1_baseline']
        plot_line_with_error_bars(df1, 'n_samples', 'f1_score', 'effect_strength', f'F1-Score vs. Sample Size ({graph_title}, {test_name})', f'exp1_f1_lineplot_{test_name}_{graph_id}.png', x_log_scale=True)

    # --- Experiment 2: Non-Linear (Compare with Baseline) ---
    if 'experiment_2_non_linear' in dataframes and 'experiment_1_baseline' in dataframes:
        print("\n--- Generating plot for Experiment 2: Non-Linear ---")
        df1 = dataframes['experiment_1_baseline']
        df2 = dataframes['experiment_2_non_linear']
        df1_linear_baseline = df1[df1['effect_strength'] == 'medium'].copy()
        df1_linear_baseline['polynomial_degree'] = '1 (Linear Baseline)'
        df2['polynomial_degree'] = df2['polynomial_degree'].astype(str)
        df2_combined = pd.concat([df2, df1_linear_baseline])
        plot_line_with_error_bars(df2_combined, 'n_samples', 'f1_score', 'polynomial_degree', f'F1 Score vs. Sample Size - Non-Linear ({graph_title}, {test_name})', f'exp2_f1_lineplot_{test_name}_{graph_id}.png', x_log_scale=True)

    # --- Experiment 3: Non-Gaussian (Compare with Baseline) ---
    if 'experiment_3_non_gaussian' in dataframes and 'experiment_1_baseline' in dataframes:
        print("\n--- Generating plot for Experiment 3: Non-Gaussian ---")
        df1 = dataframes['experiment_1_baseline']
        df3 = dataframes['experiment_3_non_gaussian']
        df1_gaussian_baseline = df1[df1['effect_strength'] == 'medium'].copy()
        df1_gaussian_baseline['distribution_name'] = 'gaussian (baseline)'
        df3_combined = pd.concat([df3, df1_gaussian_baseline])
        plot_line_with_error_bars(df3_combined, 'n_samples', 'f1_score', 'distribution_name', f'F1-Score vs. Sample Size - Non-Gaussian ({graph_title}, {test_name})', f'exp3_f1_lineplot_{test_name}_{graph_id}.png', x_log_scale=True)

    # --- Experiment 4: Complex Noise (Compare with Baseline) ---
    if 'experiment_4_complex_noise' in dataframes and 'experiment_1_baseline' in dataframes:
        print("\n--- Generating plot for Experiment 4: Complex Noise ---")
        df1 = dataframes['experiment_1_baseline']
        df4 = dataframes['experiment_4_complex_noise']
        df1_additive_baseline = df1[df1['effect_strength'] == 'medium'].copy()
        df1_additive_baseline['noise_model_name'] = 'additive (baseline)'
        df4_combined = pd.concat([df4, df1_additive_baseline])
        plot_line_with_error_bars(df4_combined, 'n_samples', 'f1_score', 'noise_model_name', f'F1 Score vs. Sample Size - Complex Noise ({graph_title}, {test_name})', f'exp4_f1_lineplot_{test_name}_{graph_id}.png', x_log_scale=True)

    # --- Experiment 5: Mixed Data (Compare with Baseline) ---
    if 'experiment_5_mixed_data' in dataframes and 'experiment_1_baseline' in dataframes:
        print("\n--- Generating plot for Experiment 5: Mixed Data ---")
        df1 = dataframes['experiment_1_baseline']
        df5 = dataframes['experiment_5_mixed_data']
        df1_continuous_baseline = df1[df1['effect_strength'] == 'medium'].copy()
        df1_continuous_baseline['data_type'] = 'Continuous (Baseline)'
        df5['data_type'] = 'Binary'
        df5_combined = pd.concat([df5, df1_continuous_baseline])
        plot_line_with_error_bars(df5_combined, 'n_samples', 'f1_score', 'data_type', f'F1-Score vs. Sample Size - Mixed Data ({graph_title}, {test_name})', f'exp5_f1_lineplot_{test_name}_{graph_id}.png', x_log_scale=True)


def generate_time_plots_for_exp_set(test_name, graph_id, graph_title):
    """
    Generates all execution time line plots for experiments 1-5 for a given
    test and graph configuration.
    """
    print(f"\n{'='*20} Test: {test_name.upper()} | Graph: {graph_title} (Time) {'='*20}")

    # --- Load Data ---
    dataframes = {}
    exp_names = [
        'experiment_1_baseline', 'experiment_2_non_linear', 'experiment_3_non_gaussian',
        'experiment_4_complex_noise', 'experiment_5_mixed_data'
    ]
    for exp_name in exp_names:
        filepath = os.path.join(RESULTS_DIR, f"{exp_name}_{test_name}_{graph_id}.csv")
        if os.path.exists(filepath):
            dataframes[exp_name] = pd.read_csv(filepath)
        else:
            print(f"Info: Results file not found, skipping: {os.path.basename(filepath)}")
    
    if not dataframes:
        print("No data found for this combination. Skipping.")
        return

    # --- Plotting Execution Time ---
    if 'experiment_1_baseline' in dataframes:
        print("\n--- Generating time plot for Experiment 1: Baseline ---")
        df1 = dataframes['experiment_1_baseline']
        plot_line_with_error_bars(df1, 'n_samples', 'execution_time', 'effect_strength', f'Execution Time vs. Sample Size ({graph_title}, {test_name})', f'exp1_time_lineplot_{test_name}_{graph_id}.png', x_log_scale=True)


def main():
    """Main function to generate all plots for all tests."""
    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)
    
    # --- Clean up old plot files before generating new ones ---
    for item in os.listdir(PLOTS_DIR):
        if item.endswith(".png"):
            os.remove(os.path.join(PLOTS_DIR, item))
            print(f"Removed old plot: {item}")

    # Generate plots for specific named graphs
    print(f"\n{'#'*20} Generating plots for SPECIFIC graphs {'#'*20}")
    for graph_type in GRAPH_TYPES_TO_RUN:
        for test_name in TESTS_TO_RUN:
            generate_f1_plots_for_exp_set(test_name, graph_type, graph_type.replace('_', ' ').title())
            generate_time_plots_for_exp_set(test_name, graph_type, graph_type.replace('_', ' ').title())

    # Generate plots for random graphs of different node counts
    print(f"\n{'#'*20} Generating plots for RANDOM graphs {'#'*20}")
    for n_nodes in NODES_TO_RUN:
        graph_id = f"{n_nodes}_nodes"
        graph_title = f"{n_nodes} Random Nodes"
        for test_name in TESTS_TO_RUN:
            generate_f1_plots_for_exp_set(test_name, graph_id, graph_title)
            generate_time_plots_for_exp_set(test_name, graph_id, graph_title)

    # --- Experiment 6: Fully Random ---
    print(f"\n{'#'*20} Generating plots for Experiment 6: Fully Random {'#'*20}")
    for test_name in TESTS_TO_RUN:
        # Generate per-node plots for experiment 6
        for n_nodes in NODES_TO_RUN:
            graph_id = f"{n_nodes}_nodes"
            try:
                filepath = os.path.join(RESULTS_DIR, f"experiment_6_fully_random_{test_name}_{graph_id}.csv")
                df6 = pd.read_csv(filepath)
                print(f"\n--- Generating plot for Experiment 6 (Test: {test_name}, Graph: {graph_id}) ---")
                plot_line_with_error_bars(
                    df6, 'n_samples', 'f1_score', 'edge_prob',
                    f'F1-Score vs. Sample Size - Fully Random ({test_name}, {graph_id})',
                    f'exp6_f1_lineplot_{test_name}_{graph_id}.png',
                    x_log_scale=True
                )
                plot_line_with_error_bars(
                    df6, 'n_samples', 'execution_time', 'edge_prob',
                    f'Execution Time vs. Sample Size - Fully Random ({test_name}, {graph_id})',
                    f'exp6_time_lineplot_{test_name}_{graph_id}.png',
                    x_log_scale=True
                )
            except FileNotFoundError:
                print(f"Info: Results file not found for Experiment 6, test '{test_name}', graph '{graph_id}'. Skipping.")
                continue

if __name__ == '__main__':
    main() 