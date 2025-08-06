import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import ScalarFormatter, NullFormatter
from experiment_configs import TESTS_TO_RUN, GRAPH_TYPES_TO_RUN

# --- Configuration ---
RESULTS_DIR = 'results'
PLOTS_DIR = 'plots'
EXPERIMENT_CONFIG = [
    {'name': 'experiment_1_baseline'},
    {'name': 'experiment_2_non_linear'},
    {'name': 'experiment_3_non_gaussian'},
    {'name': 'experiment_4_complex_noise'},
    {'name': 'experiment_5_mixed_data'},
]

# --- Plotting Functions ---

def plot_pivot_summary_table(df, index_col, columns_col, title, output_filename, fmt=".2f"):
    """Generates and saves a pivot table with both F1 and SHD metrics."""
    # Ensure the index column is treated as a category for correct sorting
    df[index_col] = df[index_col].astype('category')
    
    df_melted = df.melt(
        id_vars=[index_col, columns_col],
        value_vars=['f1_score', 'shd'],
        var_name='metric',
        value_name='value'
    )
    
    mean_pivot = df_melted.pivot_table(index=['metric', index_col], columns=columns_col, values='value', aggfunc='mean', observed=False)
    std_pivot = df_melted.pivot_table(index=['metric', index_col], columns=columns_col, values='value', aggfunc='std', observed=False)
    
    # Handle potential NaNs from combinations with no data
    mean_pivot = mean_pivot.fillna(0)
    std_pivot = std_pivot.fillna(0)

    cell_text = mean_pivot.map(lambda x: f'{x:{fmt}}') + ' ± ' + std_pivot.map(lambda x: f'{x:{fmt}}')
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')
    
    the_table = ax.table(cellText=cell_text.values,
                         rowLabels=[f'{idx[0]} ({idx[1]})' for idx in cell_text.index],
                         colLabels=cell_text.columns,
                         cellLoc='center',
                         loc='center')

    the_table.auto_set_font_size(False)
    the_table.set_fontsize(10)
    the_table.scale(1.2, 1.8)
    
    ax.set_title(title, fontsize=14, pad=20)
    plt.savefig(os.path.join(PLOTS_DIR, output_filename), bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"Saved plot: {output_filename}")


def plot_simple_summary_table(df, index_col, title, output_filename, fmt=".2f"):
    """Generates and saves a simple summary table for experiments with one varying parameter."""
    summary_df = df.groupby(index_col)[['f1_score', 'shd']].agg(['mean', 'std'])
    
    f1_text = summary_df[('f1_score', 'mean')].map(lambda x: f'{x:{fmt}}') + ' ± ' + summary_df[('f1_score', 'std')].map(lambda x: f'{x:{fmt}}')
    shd_text = summary_df[('shd', 'mean')].map(lambda x: f'{x:{fmt}}') + ' ± ' + summary_df[('shd', 'std')].map(lambda x: f'{x:{fmt}}')
    
    cell_text_df = pd.DataFrame({'F1 Score': f1_text, 'SHD': shd_text})
    
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis('tight')
    ax.axis('off')
    
    the_table = ax.table(cellText=cell_text_df.values,
                         rowLabels=cell_text_df.index,
                         colLabels=cell_text_df.columns,
                         cellLoc='center',
                         loc='center')
    
    the_table.auto_set_font_size(False)
    the_table.set_fontsize(10)
    the_table.scale(1.2, 1.5)
    
    ax.set_title(title, fontsize=14, pad=20)
    plt.savefig(os.path.join(PLOTS_DIR, output_filename), bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"Saved plot: {output_filename}")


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
    ax.set_ylabel(y_col)
    ax.legend(title=hue_col)
    ax.grid(True, axis='y', which='both', linestyle='--', linewidth=0.5) # Only horizontal grid lines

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


# --- Main Logic ---

def main():
    """Main function to generate all plots for all tests."""
    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)
    
    # --- Clean up old plot files before generating new ones ---
    for item in os.listdir(PLOTS_DIR):
        if item.endswith(".png"):
            os.remove(os.path.join(PLOTS_DIR, item))
            print(f"Removed old plot: {item}")

    for graph_type in GRAPH_TYPES_TO_RUN:
        print(f"\n{'#'*20} Generating plots for Graph Type: {graph_type.upper()} {'#'*20}")
        for test_name in TESTS_TO_RUN:
            print(f"\n{'='*20} Generating plots for Test: {test_name.upper()} {'='*20}")
            
            # --- Load Data ---
            try:
                df1 = pd.read_csv(os.path.join(RESULTS_DIR, f"experiment_1_baseline_{graph_type}_{test_name}.csv"))
                df2 = pd.read_csv(os.path.join(RESULTS_DIR, f"experiment_2_non_linear_{graph_type}_{test_name}.csv"))
                df3 = pd.read_csv(os.path.join(RESULTS_DIR, f"experiment_3_non_gaussian_{graph_type}_{test_name}.csv"))
                df4 = pd.read_csv(os.path.join(RESULTS_DIR, f"experiment_4_complex_noise_{graph_type}_{test_name}.csv"))
                df5 = pd.read_csv(os.path.join(RESULTS_DIR, f"experiment_5_mixed_data_{graph_type}_{test_name}.csv"))
            except FileNotFoundError as e:
                print(f"Error: Missing results file for test '{test_name}' and graph '{graph_type}'. {e}. Skipping this combination.")
                continue

            # --- Experiment 1: Baseline ---
            print("\n--- Generating plots for Experiment 1: Baseline ---")
            plot_pivot_summary_table(df1, 'effect_strength', 'n_samples', f'F1 & SHD Summary (Test: {test_name}, Graph: {graph_type})', f'exp1_summary_table_{graph_type}_{test_name}.png')
            plot_line_with_error_bars(df1, 'n_samples', 'f1_score', 'effect_strength', f'F1-Score vs. Sample Size (Test: {test_name}, Graph: {graph_type})', f'exp1_f1_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            plot_line_with_error_bars(df1, 'n_samples', 'shd', 'effect_strength', f'SHD vs. Sample Size (Test: {test_name}, Graph: {graph_type})', f'exp1_shd_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)

            # --- Experiment 2: Non-Linear (Compare with Baseline) ---
            print("\n--- Generating plots for Experiment 2: Non-Linear ---")
            df1_linear_baseline = df1[df1['effect_strength'] == 'medium'].copy()
            df1_linear_baseline['polynomial_degree'] = '1 (Linear Baseline)'
            df2['polynomial_degree'] = df2['polynomial_degree'].astype(str)
            df2_combined = pd.concat([df2, df1_linear_baseline])
            plot_pivot_summary_table(df2_combined, 'polynomial_degree', 'n_samples', f'F1 & SHD Summary - Non-Linear (Test: {test_name}, Graph: {graph_type})', f'exp2_summary_table_{graph_type}_{test_name}.png')
            plot_line_with_error_bars(df2_combined, 'n_samples', 'f1_score', 'polynomial_degree', f'F1 Score vs. Sample Size - Non-Linear (Test: {test_name}, Graph: {graph_type})', f'exp2_f1_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            plot_line_with_error_bars(df2_combined, 'n_samples', 'shd', 'polynomial_degree', f'SHD vs. Sample Size - Non-Linear (Test: {test_name}, Graph: {graph_type})', f'exp2_shd_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)

            # --- Experiment 3: Non-Gaussian (Compare with Baseline) ---
            print("\n--- Generating plots for Experiment 3: Non-Gaussian ---")
            df1_gaussian_baseline = df1[df1['effect_strength'] == 'medium'].copy()
            df1_gaussian_baseline['distribution_name'] = 'gaussian (baseline)'
            df3_combined = pd.concat([df3, df1_gaussian_baseline])
            plot_pivot_summary_table(df3_combined, 'distribution_name', 'n_samples', f'F1 & SHD Summary - Non-Gaussian (Test: {test_name}, Graph: {graph_type})', f'exp3_summary_table_{graph_type}_{test_name}.png')
            plot_line_with_error_bars(df3_combined, 'n_samples', 'f1_score', 'distribution_name', f'F1-Score vs. Sample Size - Non-Gaussian (Test: {test_name}, Graph: {graph_type})', f'exp3_f1_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            plot_line_with_error_bars(df3_combined, 'n_samples', 'shd', 'distribution_name', f'SHD vs. Sample Size - Non-Gaussian (Test: {test_name}, Graph: {graph_type})', f'exp3_shd_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            
            # --- Experiment 4: Complex Noise (Compare with Baseline) ---
            print("\n--- Generating plots for Experiment 4: Complex Noise ---")
            df1_additive_baseline = df1[df1['effect_strength'] == 'medium'].copy()
            df1_additive_baseline['noise_model_name'] = 'additive (baseline)'
            df4_combined = pd.concat([df4, df1_additive_baseline])
            plot_pivot_summary_table(df4_combined, 'noise_model_name', 'n_samples', f'F1 & SHD Summary - Complex Noise (Test: {test_name}, Graph: {graph_type})', f'exp4_summary_table_{graph_type}_{test_name}.png')
            plot_line_with_error_bars(df4_combined, 'n_samples', 'f1_score', 'noise_model_name', f'F1 Score vs. Sample Size - Complex Noise (Test: {test_name}, Graph: {graph_type})', f'exp4_f1_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            plot_line_with_error_bars(df4_combined, 'n_samples', 'shd', 'noise_model_name', f'SHD vs. Sample Size - Complex Noise (Test: {test_name}, Graph: {graph_type})', f'exp4_shd_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            
            # --- Experiment 5: Mixed Data (Compare with Baseline) ---
            print("\n--- Generating plots for Experiment 5: Mixed Data ---")
            df1_continuous_baseline = df1[df1['effect_strength'] == 'medium'].copy()
            df1_continuous_baseline['data_type'] = 'Continuous (Baseline)'
            df5['data_type'] = 'Binary'
            df5_combined = pd.concat([df5, df1_continuous_baseline])
            # Note: Experiment 5 only varies one parameter (n_samples), so we use the simple table.
            plot_simple_summary_table(df5_combined, 'data_type', f'F1 & SHD Summary - Mixed Data (Test: {test_name}, Graph: {graph_type})', f'exp5_summary_table_{graph_type}_{test_name}.png')
            plot_line_with_error_bars(df5_combined, 'n_samples', 'f1_score', 'data_type', f'F1-Score vs. Sample Size - Mixed Data (Test: {test_name}, Graph: {graph_type})', f'exp5_f1_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)
            plot_line_with_error_bars(df5_combined, 'n_samples', 'shd', 'data_type', f'SHD vs. Sample Size - Mixed Data (Test: {test_name}, Graph: {graph_type})', f'exp5_shd_lineplot_{graph_type}_{test_name}.png', x_log_scale=True)

if __name__ == '__main__':
    main() 