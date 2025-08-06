# -*- coding: utf-8 -*-
import argparse
import itertools
import pandas as pd
import json
import os
import sys 
import networkx as nx
from tqdm import tqdm
import copy
import numpy as np
from bnm import BNMetrics, dag_to_cpdag
from causallearn.search.ConstraintBased.PC import pc
from citk.tests import FisherZ, Spearman


# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

from causal_simulator.causal_simulator.causal_sim import CausalDataGenerator
from runner.experiment_configs import EXPERIMENTS, EFFECT_STRENGTH_CONFIG, DISTRIBUTION_CONFIG, NOISE_CONFIG, TESTS_TO_RUN, GRAPH_TYPES_TO_RUN

# --- Placeholder Functions ---
# You should replace these with your actual implementations.

def run_pc(data, **kwargs):
    """
    Runs the PC algorithm with a specified conditional independence test.
    
    Args:
        data (pd.DataFrame): The dataset to run the algorithm on.
        **kwargs: Additional parameters for the PC algorithm. Expects 'alpha'
                  and 'indep_test' (e.g., 'fisherz_citk').

    Returns:
        nx.DiGraph: The learned causal graph with named nodes.
    """
    alpha = kwargs.get('alpha', 0.05)
    indep_test = kwargs.get('indep_test', 'fisherz_citk') # Default to fisherz
    
    # Run PC algorithm using the data values.
    cg = pc(data.values, alpha=alpha, indep_test=indep_test)

    # The resulting graph has integer nodes. We need to map them back to column names.
    cg.to_nx_graph()
    
    # Create a mapping from integer index to the corresponding column name
    node_mapping = {i: name for i, name in enumerate(data.columns)}
    
    # Relabel the nodes of the graph to get the final named DAG
    learned_dag = nx.relabel_nodes(cg.nx_graph, node_mapping, copy=True)
    
    return learned_dag

def calculate_all_metrics(true_dag, learned_dag):
    """
    Calculates SHD, HD, F1-score, Precision, and Recall using the BNMetrics library.

    Args:
        true_dag (nx.DiGraph): The ground truth causal graph.
        learned_dag (nx.DiGraph): The graph learned by the algorithm.

    Returns:
        dict: A dictionary containing all metric scores.
    """
    # BNMetrics requires the learned graph as an adjacency matrix.
    # It's crucial to use the node order from the true_dag to ensure alignment.
    node_order = list(true_dag.nodes())
    adj_matrix = nx.to_numpy_array(learned_dag, nodelist=node_order)

    # Initialize BNMetrics with the true DAG and the learned adjacency matrix
    bnm_obj = BNMetrics(dag_to_cpdag(true_dag), adj_matrix)

    # Calculate all relevant metrics
    metrics_df = bnm_obj.compare_df(
        descriptive_metrics=None,
        comparison_metrics=['shd', 'hd', 'f1_score', 'precision', 'recall']
    )
    
    # Extract the metrics for the whole graph ('All' nodes)
    all_metrics = metrics_df.query("node_name == 'All'").iloc[0]

    # Return the metrics as a dictionary, selecting only the required columns
    return all_metrics[['shd', 'hd', 'f1_score', 'precision', 'recall']].to_dict()


# --- Core Experiment Logic ---

def deep_merge(source, destination):
    """
    Deeply merges dictionary `source` into `destination`.
    """
    for key, value in source.items():
        if isinstance(value, dict):
            # get node or create one
            node = destination.setdefault(key, {})
            deep_merge(value, node)
        else:
            destination[key] = value
    return destination

def create_specific_config(base_config, param_combo_dict, graph_type):
    """
    Creates a specific configuration for a single run by merging the
    base experiment config with the current parameter combination.
    """
    specific_config = copy.deepcopy(base_config)
    specific_config['graph_params']['type'] = graph_type
    
    # Handle special parameter mappings first
    if 'effect_strength' in param_combo_dict:
        strength = param_combo_dict['effect_strength']
        effect_params = EFFECT_STRENGTH_CONFIG[strength]
        specific_config['node_params']['Z1']['functional_form']['weights'] = {
            'X': effect_params['weights'], 'Y': effect_params['weights']
        }
        specific_config['node_params']['Z1']['noise_model']['std'] = effect_params['std']

    if 'polynomial_degree' in param_combo_dict:
        degree = param_combo_dict['polynomial_degree']
        specific_config['node_params']['Z1']['functional_form']['degrees'] = {'X': degree, 'Y': degree}

    if 'distribution_name' in param_combo_dict:
        dist_name = param_combo_dict['distribution_name']
        dist_params = DISTRIBUTION_CONFIG[dist_name]
        specific_config['node_params']['X'] = dist_params
        specific_config['node_params']['Y'] = dist_params
        
    if 'noise_model_name' in param_combo_dict:
        noise_name = param_combo_dict['noise_model_name']
        noise_params = NOISE_CONFIG[noise_name]
        specific_config['node_params']['Z1'] = deep_merge(noise_params, specific_config['node_params']['Z1'])

    # Add general parameters
    for key, value in param_combo_dict.items():
         if key not in ['effect_strength', 'polynomial_degree', 'distribution_name', 'noise_model_name']:
            # This is likely n_samples
            specific_config['simulation_params'][key] = value

    return specific_config

def run_single_experiment(exp_config, test_name, graph_type):
    """Runs all trials for one full experiment for a single test and saves the results."""
    results_list = []
    
    param_names = list(exp_config['params_to_vary'].keys())
    param_values = exp_config['params_to_vary'].values()
    param_combinations = list(itertools.product(*param_values))

    total_runs = len(param_combinations) * 100
    
    print(f"\n--- Starting Experiment: {exp_config['name']} for Test: {test_name}, Graph: {graph_type} ---")
    print(f"{len(param_combinations)} parameter combinations, 100 runs each. Total: {total_runs} runs.")

    with tqdm(total=total_runs) as pbar:
        for combo in param_combinations:
            param_combo_dict = dict(zip(param_names, combo))
            
            # Create the specific config for this combination
            base_config = exp_config['base_config']
            run_config = create_specific_config(base_config, param_combo_dict, graph_type)

            for i in range(100): # 100 runs per combination
                # Ensure reproducibility for each specific run
                run_config['simulation_params']['seed'] = i 
                
                # 1. Run the simulation
                generator = CausalDataGenerator(run_config)
                simulation_output = generator.simulate()
                true_dag = simulation_output['dag']
                
                # 2. Run the test and get the learned DAG
                learned_dag = run_pc(simulation_output['data'], indep_test=test_name)
                
                # 3. Calculate metrics
                metrics = calculate_all_metrics(true_dag, learned_dag)
                
                # 4. Store result
                result_row = {
                    'run_id': i + 1,
                    'test_name': test_name,
                    'graph_type': graph_type,
                    **param_combo_dict,
                    **metrics,
                    'final_parametrization': json.dumps(simulation_output['parametrization'])
                }
                results_list.append(result_row)
                pbar.update(1)

    # Save results to CSV
    results_df = pd.DataFrame(results_list)
    output_filename = f"{exp_config['name']}_{graph_type}_{test_name}.csv"
    output_path = os.path.join(project_root, 'results', output_filename)
    results_df.to_csv(output_path, index=False)
    
    print(f"--- Finished Experiment: {exp_config['name']} for Test: {test_name}, Graph: {graph_type} ---")
    print(f"Results saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run causal discovery benchmarking experiments.")
    parser.add_argument(
        '--experiments', 
        type=int, 
        nargs='+', 
        help="The numbers of the experiments to run (1-5). E.g., --experiments 1 3 5. If not provided, all experiments are run."
    )
    args = parser.parse_args()

    # Decide which experiments to run
    if args.experiments:
        # Validate input
        if any(e < 1 or e > len(EXPERIMENTS) for e in args.experiments):
            print(f"Error: Experiment numbers must be between 1 and {len(EXPERIMENTS)}.")
            sys.exit(1)
        exps_to_run = [EXPERIMENTS[i-1] for i in args.experiments]
    else: # If no argument, run all
        exps_to_run = EXPERIMENTS

    for graph_type in GRAPH_TYPES_TO_RUN:
        for test_name in TESTS_TO_RUN:
            for exp_config in exps_to_run:
                run_single_experiment(exp_config, test_name, graph_type)

    print("\nAll selected experiments for all tests and graph types complete.") 