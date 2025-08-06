# This is instruction for AI  

## Background  
In the section **Description** below I will describe what is my goal here. In the section **Methodology** I will layout step by step plan of what to do. In the **Question** section I will ask AI a specific question and under **AI reply** section AI should provide a reply.


## Description  
I need a design of benchmarking exersize of fisherz conditional independence test. I want to simulate different data to address all the possibilities where the test can brake.  
My approach is:  
- Simulate many datasets with different set ups, 100 rounds for each to see where fisherz breaks. I will start from a simple collider structure. I will use causal_sim.py code.
- I will apply pc algorithm to learn the strucutre from the dataset - you do not do it  
- I will compare true dag simulated dag using SHD, HD, precision, recall and F1 score - you do not do it  
    
## Methodology:  

### Core Visualization Strategy

For each experiment where you vary `n_samples` and a second parameter (e.g., effect strength, non-linearity), you will have a 2D grid of results. For each cell in this grid (e.g., `n_samples=500`, `polynomial_degree=3`), you have 100 values for SHD, HD, and F1.

The best way to visualize this is with a combination of **heatmaps for the overview** and **line plots for detailed analysis**.

**1. Heatmaps (The "Big Picture")**

A heatmap is ideal for showing performance across the 2D parameter space. For each experiment, you should generate a set of heatmaps:

*   **X-axis:** Number of Samples (`n_samples`), likely on a log scale.
*   **Y-axis:** The other parameter you are varying (e.g., `Effect Strength`, `Polynomial Degree`).
*   **Color of each cell:** The **mean** of the metric (F1, SHD, HD) across the 100 runs.
    *   For **F1 score**, you want to see colors close to 1 (perfect score).
    *   For **SHD/HD**, you want to see colors close to 0 (no errors).
*   **Text in each cell (optional but recommended):** Display the mean value and the standard deviation (e.g., `0.95 ± 0.04`). The standard deviation is crucial as it shows the stability of the results. A high standard deviation means the test's performance is erratic under those conditions.

**Example: Conceptual plot for the Non-Linearity experiment**

*   **Metric:** Mean F1 Score (Stdev)
*   **Y-axis (Polynomial Degree):** 4, 3, 2, 1 (Linear)
*   **X-axis (n_samples):** 50, 100, 500, 1000

| Degree / Samples | 50             | 100            | 500            | 1000           |
| ---------------- | -------------- | -------------- | -------------- | -------------- |
| **4**            | 0.1 (±0.2)     | 0.2 (±0.3)     | 0.4 (±0.2)     | 0.5 (±0.1)     |
| **3**            | 0.3 (±0.2)     | 0.5 (±0.2)     | 0.7 (±0.1)     | 0.8 (±0.05)    |
| **2**            | 0.6 (±0.1)     | 0.8 (±0.1)     | 0.95 (±0.05)   | 0.98 (±0.02)   |
| **1 (Linear)**   | 0.9 (±0.05)    | 0.98 (±0.02)   | 1.0 (±0.0)     | 1.0 (±0.0)     |

*(This table would be rendered as a heatmap where, for example, high F1 scores are bright green and low scores are red.)*

**2. Line Plots (Detailed View)**

Heatmaps are good for an overview, but line plots are better for seeing the trend along one parameter axis.

*   **X-axis:** The parameter you want to focus on (e.g., `n_samples`).
*   **Y-axis:** The metric (e.g., F1 Score).
*   **Lines:** Each line represents a specific value of the *other* parameter (e.g., one line for `Polynomial Degree = 2`, another for `Degree = 3`).
*   **Shaded Error Bands:** This is critical. Around each line, you should plot a shaded area representing a confidence interval (e.g., mean ± 1 standard deviation). This visually represents the distribution of your 100 runs. A narrow band means the results are consistent; a wide band means they are not.

### Specific Plots For Each Experiment

Here’s how this strategy applies to your experimental plan:

*   **Experiment 1 (Baseline):**
    *   **Heatmaps:** `n_samples` vs. `Effect Strength`. One heatmap each for mean F1, mean SHD, and their standard deviations.
    *   **Line Plot:** Plot `F1 Score` vs. `n_samples`. Each line will represent a different `Effect Strength`. Include shaded error bands.

*   **Experiment 2 (Non-Linear):**
    *   **Heatmaps:** `n_samples` vs. `Polynomial Degree`. One heatmap each for mean F1, mean SHD, and their standard deviations.
    *   **Line Plot:** Plot `SHD` vs. `Polynomial Degree`. Each line will represent a different `n_samples`. This will clearly show how increasing non-linearity hurts performance at different sample sizes.

*   **Experiment 3 (Non-Gaussian):**
    *   Since the distribution type is categorical, a heatmap is less ideal.
    *   **Line Plot:** Plot `F1 Score` vs. `n_samples`. Have separate lines for `Gaussian`, `Student-t (df=3)`, `Gamma`, etc. This will directly compare how the different distributions affect performance as sample size increases.
    *   **Bar Chart:** For a fixed `n_samples` (e.g., 1000), a bar chart showing the mean F1 score for each distribution type, with error bars representing the standard deviation.

*   **Experiment 4 (Complex Noise):**
    *   **Line Plot:** Plot `SHD` vs. `n_samples`. Have separate lines for `Additive`, `Multiplicative`, and `Heteroskedastic` noise models. This will be the clearest way to compare their impact.
    *   **Bar Chart:** Similar to the Non-Gaussian experiment, a bar chart comparing the noise models at a fixed, high sample size.

*   **Experiment 5 (Mixed Data):**
    *   **Line Plot:** Plot `F1 Score` (or `SHD`) vs. `n_samples`. Create two lines: one for the baseline "Ideal" case (continuous data from Experiment 1) and one for the "Binary Data" case. This will powerfully illustrate that even with more data, the test's performance does not improve when fundamentally misapplied. Include shaded error bands.

By using this combination of heatmaps, line plots with error bands, and bar charts, you will be able to tell a complete and robust story about your benchmarking results.  

For each experiment, you will loop through the values of the parameters you are varying, generating 100 datasets for each combination.

### Experiment 1: Baseline Performance on a Collider (Ideal Conditions)

*   **Objective:** Establish the test's baseline performance on a collider under ideal conditions (linear relationships, Gaussian variables, additive Gaussian noise).
*   **Parameters to Vary:**
    *   `n_samples`: `[50, 100, 500, 1000, 5000]`
    *   `effect_strength`: This is a combination of `weights` and noise `std`. Let's define three levels:
        *   `'weak'`: `weights = 0.5`, `std = 1.5`
        *   `'medium'`: `weights = 1.0`, `std = 1.0`
        *   `'strong'`: `weights = 2.0`, `std = 0.5`

**Configuration Template:**

```python
config = {
    'simulation_params': {
        'n_samples': <n_samples_value>,
        'binary_proportion': 0.0, # All continuous
        'seed': <your_seed_for_the_run>
    },
    'graph_params': {
        'type': 'v_structure',
        'z_size': 1 
    },
    'node_params': {
        # X and Y are exogenous, default to N(0,1) which is perfect.
        'Z1': { 
            'functional_form': {
                'name': 'linear',
                'weights': {'X': <weight_value>, 'Y': <weight_value>}
            },
            'noise_model': {
                'name': 'additive',
                'dist': 'gaussian',
                'std': <std_value>
            }
        }
    }
}
```

### Experiment 2: Non-Linear Relationships in a Collider

*   **Objective:** Test how non-linear relationships from the parents (`X`, `Y`) to the collider (`Z`) affect the test.
*   **Parameters to Vary:**
    *   `n_samples`: `[50, 100, 500, 1000, 5000]`
    *   `polynomial_degree`: `[2, 3, 4]` (We will compare against the linear case from Experiment 1).

**Configuration Template:**

```python
config = {
    'simulation_params': {
        'n_samples': <n_samples_value>,
        'binary_proportion': 0.0,
        'seed': <your_seed_for_the_run>
    },
    'graph_params': { 'type': 'v_structure' },
    'node_params': {
        'Z1': {
            'functional_form': {
                'name': 'polynomial',
                # Keep weights constant to isolate the effect of the degree
                'weights': {'X': 1.0, 'Y': 1.0}, 
                'degrees': {'X': <degree_value>, 'Y': <degree_value>}
            },
            'noise_model': {
                # Keep noise ideal
                'name': 'additive',
                'std': 1.0 
            }
        }
    }
}
```

### Experiment 3: Non-Gaussian Data in a Collider

*   **Objective:** Test the test's robustness when the parent nodes (`X`, `Y`) are not Gaussian.
*   **Parameters to Vary:**
    *   `n_samples`: `[50, 100, 500, 1000, 5000]`
    *   `distribution_name`: `['student_t', 'gamma', 'exponential']`

**Configuration Template:**

```python
config = {
    'simulation_params': {
        'n_samples': <n_samples_value>,
        'binary_proportion': 0.0,
        'seed': <your_seed_for_the_run>
    },
    'graph_params': { 'type': 'v_structure' },
    'node_params': {
        # For student_t
        'X': {'distribution': {'name': 'student_t', 'df': 3}},
        'Y': {'distribution': {'name': 'student_t', 'df': 3}},
        # For gamma
        # 'X': {'distribution': {'name': 'gamma', 'shape': 2, 'scale': 1}},
        # 'Y': {'distribution': {'name': 'gamma', 'shape': 2, 'scale': 1}},
        # ... etc. for other distributions
        'Z1': {
            # Keep Z's mechanism linear and noise ideal
            'functional_form': {'name': 'linear', 'weights': {'X': 1.0, 'Y': 1.0}},
            'noise_model': {'name': 'additive', 'std': 1.0}
        }
    }
}
```

### Experiment 4: Complex Noise Models in a Collider

*   **Objective:** Investigate the effect of non-additive and heteroskedastic noise models for the collider variable `Z`.
*   **Parameters to Vary:**
    *   `n_samples`: `[50, 100, 500, 1000, 5000]`
    *   `noise_model_name`: `['multiplicative', 'heteroskedastic']`

**Configuration Template:**

```python
config = {
    'simulation_params': {
        'n_samples': <n_samples_value>,
        'binary_proportion': 0.0,
        'seed': <your_seed_for_the_run>
    },
    'graph_params': { 'type': 'v_structure' },
    'node_params': {
        'Z1': {
            'functional_form': {'name': 'linear', 'weights': {'X': 1.0, 'Y': 1.0}},
            'noise_model': {
                'name': <noise_model_name>,
                # Example for heteroskedastic
                'func': 'lambda p: 0.5 * np.abs(p["X"]) + 0.1', 
                # For multiplicative, you might set the std, e.g. 'std': 0.4
                'std': 0.4 
            }
        }
    }
}
```
*Note: For the `'heteroskedastic'` case, the `std` parameter will be ignored. For the `'multiplicative'` case, the `func` parameter will be ignored.*

### Experiment 5: Misapplication with Mixed Data Types

*   **Objective:** Demonstrate the unreliability of the Fisher-Z test when applied to binary data.
*   **Parameters to Vary:**
    *   `n_samples`: `[50, 100, 500, 1000, 5000]`

**Configuration Template:**

```python
config = {
    'simulation_params': {
        'n_samples': <n_samples_value>,
        'binary_proportion': 1.0, # Force all nodes to be binary
        'seed': <your_seed_for_the_run>
    },
    'graph_params': {
        'type': 'v_structure',
    },
    'node_params': {
        # No specific params needed, the simulator will use defaults for binary
        # It will create a logistic regression for Z: P(Z=1) = sigmoid(w_x*X + w_y*Y + noise)
    }
}
```

### Recommended Storage Strategy

The best approach is to create a main `results/` directory in your project root. Inside this directory, you should save the results of each of the five experiments into its own single, structured data file. **A CSV file is an excellent choice** because it's human-readable and can be loaded directly into a pandas DataFrame for easy analysis and plotting.

Here is the proposed structure:

```
simulation/
├── results/
│   ├── experiment_1_baseline.csv
│   ├── experiment_2_non_linear.csv
│   ├── experiment_3_non_gaussian.csv
│   ├── experiment_4_complex_noise.csv
│   └── experiment_5_mixed_data.csv
├── causal_simulator/
├── notebooks/
└── ...
```

### Format of the CSV Files

Each row in the CSV file will represent a **single run** (out of the 100 you perform for each parameter combination). The columns should contain all the information needed to identify the run and its outcome.

Here is a template for the columns. Each experiment's CSV will have a slightly different set of parameter columns.

**Columns for `experiment_1_baseline.csv`:**

*   `run_id`: An integer from 1 to 100.
*   `n_samples`: The number of samples used (e.g., 50, 100, 500...).
*   `effect_strength`: The category of the effect (e.g., 'weak', 'medium', 'strong').
*   `weight`: The actual weight parameter used.
*   `noise_std`: The actual noise standard deviation used.
*   `shd`: The calculated Structural Hamming Distance.
*   `hd`: The calculated Hamming Distance.
*   `f1_score`: The F1 score.
*   `precision`: The precision score.
*   `recall`: The recall score.
*   `config_json`: (Optional, but highly recommended) The full JSON configuration string for the `CausalDataGenerator` for that specific run. This ensures perfect reproducibility.

**Columns for `experiment_2_non_linear.csv`:**

The parameter columns would change to:
*   `run_id`
*   `n_samples`
*   `polynomial_degree`: The degree used (e.g., 2, 3, 4).
*   ... (metric columns `shd`, `hd`, `f1_score`, etc.)

You would adapt the parameter columns similarly for the other experiments.

### Why this approach is effective:

1.  **Analysis-Ready:** You can load an entire experiment's results with a single command: `df = pd.read_csv('results/experiment_1_baseline.csv')`.
2.  **Efficient Grouping:** It makes it trivial to group the results for plotting. For example, to get the mean and standard deviation for the heatmap, you would run: `df.groupby(['n_samples', 'effect_strength'])['f1_score'].agg(['mean', 'std'])`.
3.  **Scalable:** This approach handles millions of rows efficiently, whereas having one file per run would clog the filesystem and be slow to process.

Here is a small Python code snippet illustrating how you might save results in a loop:

```python
import pandas as pd
import json

results_list = []
# --- Your main experiment loop ---
for params in your_parameter_combinations:
    for i in range(100): # 100 runs
        # ... run your simulation and get metrics ...
        
        result = {
            'run_id': i + 1,
            'n_samples': params['n_samples'],
            'effect_strength': params['effect_strength'],
            # ... other parameters ...
            'shd': shd_metric,
            'f1_score': f1_metric,
            # ... other metrics ...
            'config_json': json.dumps(config_for_this_run)
        }
        results_list.append(result)

# After the loop, create a DataFrame and save it
results_df = pd.DataFrame(results_list)
results_df.to_csv('results/experiment_1_baseline.csv', index=False)

```
This method provides a robust and efficient foundation for the analysis and visualization steps you've already designed.



While it might seem simpler at first, it will lead to a lot of code duplication and make the project difficult to maintain. A much better, more maintainable approach is to create a **single, master script** that can run any or all of the experiments based on configuration.

Here is my recommended approach.

### Recommended Approach: A Single, Config-Driven Script

The core idea is to separate your *logic* from your *configuration*.

1.  **The Logic (`run_experiments.py`):** A single script that contains the core machinery for running a simulation. It knows how to:
    *   Take an experiment configuration as input.
    *   Loop through all parameter combinations for that experiment.
    *   Run the 100 trials for each combination.
    *   Instantiate the `CausalDataGenerator`.
    *   Run the Fisher-Z test and structure learning.
    *   Calculate the metrics (SHD, F1, etc.).
    *   Append the results to a list.
    *   Save the final list to the correct CSV file.

2.  **The Configuration (`experiment_configs.py`):** A separate file that defines the parameters for all five of your experiments. This makes it easy to see all your experiment designs in one place and to add new ones later.

3.  **The Controller (`main` block in `run_experiments.py`):** The entry point that parses command-line arguments to decide which experiments to run, then passes the correct configuration to the main logic loop.

### Proposed File Structure

I suggest creating a new `runner/` directory to hold this logic:

```
simulation/
├── runner/
│   ├── __init__.py
│   ├── run_experiments.py   # The main script with the core logic
│   └── experiment_configs.py  # All experiment parameters defined here
├── results/
├── causal_simulator/
└── ...
```

### Example Implementation

**`runner/experiment_configs.py`:**

This file would just contain a dictionary holding the configurations we've already designed.

```python
# A list of all experiment configurations
EXPERIMENTS = [
    {
        'name': 'experiment_1_baseline',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
            'effect_strength': ['weak', 'medium', 'strong']
        },
        'base_config': {
            # ... The base config for experiment 1 ...
        }
    },
    {
        'name': 'experiment_2_non_linear',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
            'polynomial_degree': [2, 3, 4]
        },
        'base_config': {
            # ... The base config for experiment 2 ...
        }
    },
    # ... and so on for all 5 experiments
]
```

**`runner/run_experiments.py`:**

This would be the main script you execute.

```python
import argparse
import itertools
import pandas as pd
from experiment_configs import EXPERIMENTS
# from your_simulator import CausalDataGenerator
# from your_metrics_calculator import calculate_all_metrics

def run_single_experiment(exp_config):
    """Runs all trials for one full experiment."""
    results_list = []
    
    # Create all combinations of parameters to test
    param_names = exp_config['params_to_vary'].keys()
    param_values = exp_config['params_to_vary'].values()
    param_combinations = list(itertools.product(*param_values))

    print(f"Starting {exp_config['name']} with {len(param_combinations)} parameter combinations...")

    for combo in param_combinations:
        # Create the specific config for this combination
        # ... logic to merge base_config with the current combo ...
        
        for i in range(100): # 100 runs
            # 1. Run the simulation
            # simulator = CausalDataGenerator(specific_config)
            # sim_data = simulator.simulate()

            # 2. Run the test and get the learned DAG
            # learned_dag = run_pc_with_fisherz(sim_data['data'])

            # 3. Calculate metrics
            # metrics = calculate_all_metrics(true_dag, learned_dag)
            
            # 4. Store result
            # result = {'run_id': i + 1, **metrics}
            # results_list.append(result)
            pass # Placeholder for your logic

    # Save results to CSV
    # results_df = pd.DataFrame(results_list)
    # results_df.to_csv(f"results/{exp_config['name']}.csv", index=False)
    print(f"Finished {exp_config['name']}.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run causal discovery benchmarking experiments.")
    parser.add_argument(
        '--experiments', 
        type=int, 
        nargs='+', 
        help="The numbers of the experiments to run (e.g., 1 3 5)."
    )
    args = parser.parse_args()

    # Decide which experiments to run
    if args.experiments:
        exps_to_run = [EXPERIMENTS[i-1] for i in args.experiments]
    else: # If no argument, run all
        exps_to_run = EXPERIMENTS

    for exp_config in exps_to_run:
        run_single_experiment(exp_config)

```

### Advantages of this approach:

*   **DRY (Don't Repeat Yourself):** The core simulation and analysis logic is in one place.
*   **Maintainable:** To fix a bug or change a metric, you only edit one file.
*   **Flexible:** You can easily run specific experiments from the command line (e.g., `python runner/run_experiments.py --experiments 1 4`) or run all of them by default.
*   **Scalable:** Adding `experiment_6` is as simple as adding its configuration to the `experiment_configs.py` file.

This structure requires a little more thought upfront but will save you a massive amount of time and prevent errors in the long run.

## Question:  
Please generate simulation based on this strategy in python
## AI reply
