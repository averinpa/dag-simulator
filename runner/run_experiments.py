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
import time
from bnm import BNMetrics, dag_to_cpdag
from causallearn.search.ConstraintBased.PC import pc
from citk.tests import FisherZ, Spearman


# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

from causal_simulator.causal_simulator.causal_sim import CausalDataGenerator
from runner.experiment_configs import EXPERIMENTS, EFFECT_STRENGTH_CONFIG, DISTRIBUTION_CONFIG, NOISE_CONFIG, TESTS_TO_RUN, NODES_TO_RUN, GRAPH_TYPES_TO_RUN

# Optional imports for building DML models from CLI
try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
except Exception:
    RandomForestRegressor = None
    Ridge = None

class NumpyJSONEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types """
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, 
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

# --- Placeholder Functions ---
# You should replace these with your actual implementations.

def run_pc(data, **kwargs):
    """
    Runs the PC algorithm with a specified conditional independence test.
    
    Args:
        data (pd.DataFrame): The dataset to run the algorithm on.
        **kwargs: Additional parameters for the PC algorithm. Expects 'alpha'
                  and 'indep_test' (e.g., 'fisherz_citk'). Any remaining
                  kwargs will be forwarded to the CI test constructor.

    Returns:
        nx.DiGraph: The learned causal graph with named nodes.
    """
    alpha = kwargs.get('alpha', 0.05)
    indep_test = kwargs.get('indep_test', 'fisherz_citk') # Default to fisherz
    # Forward any extra kwargs to the CI test via pc(..., **ci_kwargs)
    ci_kwargs = {k: v for k, v in kwargs.items() if k not in ['alpha', 'indep_test']}
    
    # Run PC algorithm using the data values.
    cg = pc(data.values, alpha=alpha, indep_test=indep_test, **ci_kwargs)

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

def create_specific_config(base_config, param_combo_dict, graph_type=None):
    """
    Creates a specific configuration for a single run by merging the
    base experiment config with the current parameter combination. This function
    is now graph-agnostic and uses the generalized configs.
    """
    specific_config = copy.deepcopy(base_config)
    
    # Handle special parameter mappings first
    if 'effect_strength' in param_combo_dict:
        strength = param_combo_dict['effect_strength']
        effect_params = EFFECT_STRENGTH_CONFIG[strength]
        # These will be applied to all endogenous nodes as a default
        specific_config['node_params']['default_endogenous']['functional_form']['weights'] = effect_params['weights']
        specific_config['node_params']['default_endogenous']['noise_model']['std'] = effect_params['std']

        # For specific named graphs, we need to override the specific node's params
        # to ensure the weights are a dictionary, which the simulator expects for named parents.
        if graph_type and graph_type != 'random':
             specific_config['node_params']['Z1'] = {
                 'functional_form': {
                     'name': 'linear',
                     'weights': {'X': effect_params['weights'], 'Y': effect_params['weights']}
                 },
                 'noise_model': {
                     'name': 'additive',
                     'dist': 'gaussian',
                     'std': effect_params['std']
                 }
             }

    if 'polynomial_degree' in param_combo_dict:
        degree = param_combo_dict['polynomial_degree']
        specific_config['node_params']['default_endogenous']['functional_form']['degrees'] = degree
        # For specific named graphs, we need to override the specific node's params
        if graph_type and graph_type != 'random':
            specific_config['node_params']['Z1'] = {
                'functional_form': {
                    'name': 'polynomial',
                    'degrees': {'X': degree, 'Y': degree}
                },
                 'noise_model': {
                     'name': 'additive',
                     'dist': 'gaussian',
                     'std': 1.0
                 }
            }

    if 'distribution_name' in param_combo_dict:
        dist_name = param_combo_dict['distribution_name']
        dist_params = DISTRIBUTION_CONFIG[dist_name]
        specific_config['node_params']['default_exogenous'] = dist_params
        # For specific graphs, we must override the correct nodes
        if graph_type:
            specific_config['node_params']['X'] = dist_params
            specific_config['node_params']['Y'] = dist_params
        
    if 'noise_model_name' in param_combo_dict:
        noise_name = param_combo_dict['noise_model_name']
        noise_params = NOISE_CONFIG[noise_name]
        specific_config['node_params']['default_endogenous'] = deep_merge(
            noise_params, specific_config['node_params']['default_endogenous']
        )

    # Add general parameters from the cartesian product
    for key, value in param_combo_dict.items():
        # These keys have already been handled above in a special way
        if key in ['effect_strength', 'polynomial_degree', 'distribution_name', 'noise_model_name']:
            continue
        # n_nodes and edge_prob go into graph_params
        elif key in ['n_nodes', 'edge_prob']:
            specific_config['graph_params'][key] = value
        # n_samples goes into simulation_params
        else:
            specific_config['simulation_params'][key] = value

    return specific_config

def run_single_experiment(exp_config, test_name, n_nodes=None, graph_type=None, save_datasets_mode: str = 'none', randomize_params: bool = False, runs_per_combo: int = 100, ci_kwargs: dict | None = None):
    """
    Runs all trials for one full experiment for a single test.
    Exactly one of `n_nodes` or `graph_type` should be provided for most experiments.
    save_datasets_mode: 'none' (default), 'first', or 'all'
    randomize_params: if True, removes default endogenous functional form/noise model so simulator samples them randomly
    runs_per_combo: number of runs to execute per parameter combination (default 100)
    ci_kwargs: optional dict forwarded to the CI test constructor via pc(..., **ci_kwargs)
    """
    results_list = []
    
    param_names = list(exp_config['params_to_vary'].keys())
    param_values = list(exp_config['params_to_vary'].values())
    param_combinations = list(itertools.product(*param_values))

    total_runs = len(param_combinations) * runs_per_combo
    
    exp_name = exp_config['name']
    run_identifier = f"--- Starting Experiment: {exp_name} for Test: {test_name}"
    if n_nodes:
        run_identifier += f", Nodes: {n_nodes}"
    elif graph_type:
        run_identifier += f", Graph: {graph_type}"

    print(run_identifier)
    print(f"{len(param_combinations)} parameter combinations, {runs_per_combo} runs each. Total: {total_runs} runs.")

    with tqdm(total=total_runs) as pbar:
        for combo_idx, combo in enumerate(param_combinations):
            param_combo_dict = dict(zip(param_names, combo))

            # If using DML, restrict n_samples to the allowed set
            if test_name == 'dml':
                allowed = {100, 500, 1000, 5000}
                n_s = param_combo_dict.get('n_samples')
                if n_s is not None and n_s not in allowed:
                    continue
            
            run_config = create_specific_config(exp_config['base_config'], param_combo_dict, graph_type=graph_type)
            if n_nodes:
                run_config['graph_params']['n_nodes'] = n_nodes
            elif graph_type:
                run_config['graph_params']['type'] = graph_type

            # Optional randomization of functional forms/noise for endogenous nodes
            if randomize_params:
                default_end = run_config.get('node_params', {}).get('default_endogenous', {})
                if 'functional_form' in default_end:
                    # Remove to allow simulator to sample ('linear'|'polynomial'|'interaction')
                    default_end.pop('functional_form', None)
                if 'noise_model' in default_end:
                    # Remove to allow simulator to sample ('additive'|'multiplicative'|'heteroskedastic') and their params
                    default_end.pop('noise_model', None)

            for i in range(runs_per_combo): # runs per combination
                run_config['simulation_params']['seed'] = i 
                
                try:
                    start_time = time.time()
                    generator = CausalDataGenerator(run_config)
                    simulation_output = generator.simulate()
                    true_dag = simulation_output['dag']
                    
                    # Forward CI kwargs if provided for this test
                    ci_kwargs_effective = ci_kwargs or {}
                    learned_dag = run_pc(simulation_output['data'], indep_test=test_name, **ci_kwargs_effective)
                    end_time = time.time()
                    
                    metrics = calculate_all_metrics(true_dag, learned_dag)
                    
                    result_row = {
                        'run_id': i + 1,
                        'test_name': test_name,
                        'n_nodes': len(true_dag.nodes()),
                        'graph_type': graph_type or 'random',
                        'error': None, # Explicitly mark as no error
                        'execution_time': end_time - start_time,
                        **param_combo_dict,
                        **metrics,
                        'final_parametrization': json.dumps(simulation_output['parametrization'], cls=NumpyJSONEncoder)
                    }

                    # Optional dataset saving (no JSON parametrization saving)
                    if save_datasets_mode in ('first', 'all'):
                        save_this = save_datasets_mode == 'all' or 'verification_saved' not in globals()
                        if save_this:
                            verification_path = os.path.join(project_root, 'runner', 'verification')
                            os.makedirs(verification_path, exist_ok=True)
                            if save_datasets_mode == 'first':
                                data_file = os.path.join(verification_path, 'dataset.csv')
                            else:
                                data_file = os.path.join(verification_path, f"dataset_{exp_name}_{test_name}_{combo_idx}_{i+1}.csv")
                            simulation_output['data'].to_csv(data_file, index=False)
                            print(f"Saved dataset to {data_file}")
                            globals()['verification_saved'] = True

                except ValueError as e:
                    # This primarily catches the "Singular matrix" error from fisherz
                    msg = str(e)
                    if ("Singular matrix" in msg) or ("Cannot run fisherz test" in msg) or ("math domain error" in msg.lower()):
                        result_row = {
                            'run_id': i + 1,
                            'test_name': test_name,
                            'n_nodes': run_config['graph_params'].get('n_nodes', 0),
                            'graph_type': graph_type or 'random',
                            'error': 'SingularOrMathDomainError',
                            'execution_time': np.nan,
                            **param_combo_dict,
                            # Fill metric columns with NaN for failed runs
                            'shd': np.nan, 'hd': np.nan, 'f1_score': np.nan, 
                            'precision': np.nan, 'recall': np.nan,
                            'final_parametrization': json.dumps(run_config, cls=NumpyJSONEncoder)
                        }
                    else:
                        # If it's a different ValueError, we should still raise it to debug
                        print(f"Caught an unexpected ValueError: {e}")
                        raise e
                
                results_list.append(result_row)
                pbar.update(1)

    # Save results to CSV
    results_df = pd.DataFrame(results_list)
    filename = f"{exp_name}_{test_name}"
    if n_nodes:
        filename += f"_{n_nodes}_nodes"
    elif graph_type:
        filename += f"_{graph_type}"
    results_dir = os.path.join(project_root, 'results')
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, f"{filename}.csv")
    results_df.to_csv(output_path, index=False)
    
    print(f"--- Finished Experiment: {run_identifier} ---")
    print(f"Results saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run causal discovery benchmarking experiments.")
    parser.add_argument(
        '--experiments', 
        type=int, 
        nargs='+', 
        help="The numbers of the experiments to run (1-6). E.g., --experiments 1 3 6. If not provided, all experiments are run."
    )
    parser.add_argument(
        '--graph-mode',
        type=str,
        choices=['specific', 'random'],
        default='specific',
        help="Choose the graph generation mode: 'specific' for named graphs (e.g., v_structure) or 'random' for random graphs of varying node counts."
    )
    parser.add_argument(
        '--save-datasets',
        type=str,
        choices=['none', 'first', 'all'],
        default='none',
        help="If set to 'first', save the first successful run's dataset; 'all' saves every run's dataset; default 'none' saves nothing."
    )
    parser.add_argument(
        '--randomize-params',
        action='store_true',
        help="If set, randomize endogenous functional forms and noise models by letting the simulator sample them (ignores defaults in configs)."
    )
    parser.add_argument(
        '--runs-per-combo',
        type=int,
        default=100,
        help="Number of runs to execute per parameter combination (default 100)."
    )
    # New filters
    parser.add_argument(
        '--tests',
        type=str,
        nargs='+',
        help="Limit to these CI tests (e.g., --tests dml). Defaults to TESTS_TO_RUN in experiment_configs.py if not provided."
    )
    parser.add_argument(
        '--nodes',
        type=int,
        nargs='+',
        help="For random graphs, limit to these node counts (e.g., --nodes 4). Defaults to NODES_TO_RUN in experiment_configs.py if not provided."
    )
    # DML-specific options
    parser.add_argument(
        '--dml-model',
        type=str,
        choices=['lgbm', 'rf', 'ridge'],
        help="Base model for DML residualization (LightGBM, RandomForestRegressor, or Ridge). Defaults to LightGBM if available."
    )
    parser.add_argument(
        '--dml-model-params',
        type=str,
        help="JSON string of hyperparameters for the chosen DML model constructor. Example: '{\"n_estimators\": 200}'."
    )
    parser.add_argument(
        '--dml-n-perms',
        type=int,
        help="Override number of permutations for DML final test (default 199)."
    )
    parser.add_argument(
        '--dml-cv-folds',
        type=int,
        help="Override number of cross-fitting folds for DML residuals (default 5)."
    )
    args = parser.parse_args()

    # Build optional filters
    tests_to_run = args.tests if args.tests else TESTS_TO_RUN
    nodes_to_run = args.nodes if args.nodes else NODES_TO_RUN

    # Helper to build DML kwargs based on CLI
    def build_dml_kwargs():
        kwargs_ci = {}
        # Model selection
        if args.dml_model:
            model_params = {}
            if args.dml_model_params:
                try:
                    model_params = json.loads(args.dml_model_params)
                except Exception as e:
                    print(f"Warning: Failed to parse --dml-model-params JSON: {e}. Using defaults.")
                    model_params = {}
            if args.dml_model == 'lgbm':
                if lgb is None:
                    raise RuntimeError("LightGBM is not installed in the environment.")
                kwargs_ci['model'] = lgb.LGBMRegressor(**model_params)
            elif args.dml_model == 'rf':
                if RandomForestRegressor is None:
                    raise RuntimeError("scikit-learn is not installed in the environment.")
                kwargs_ci['model'] = RandomForestRegressor(**model_params)
            elif args.dml_model == 'ridge':
                if Ridge is None:
                    raise RuntimeError("scikit-learn is not installed in the environment.")
                kwargs_ci['model'] = Ridge(**model_params)
        # Other DML hyperparameters
        if args.dml_n_perms is not None:
            kwargs_ci['n_perms'] = args.dml_n_perms
        if args.dml_cv_folds is not None:
            kwargs_ci['cv_folds'] = args.dml_cv_folds
        return kwargs_ci

    dml_kwargs = build_dml_kwargs()

    # Main experiment loop
    for exp_config in ( [EXPERIMENTS[i-1] for i in args.experiments] if args.experiments else EXPERIMENTS ):
        exp_name = exp_config['name']
        
        # Remove special-casing for experiment 6; use graph_mode logic for all experiments
        if args.graph_mode == 'specific':
            for graph_type in GRAPH_TYPES_TO_RUN:
                for test_name in tests_to_run:
                    ci_kwargs = dml_kwargs if test_name == 'dml' else {}
                    run_single_experiment(exp_config, test_name, graph_type=graph_type, save_datasets_mode=args.save_datasets, randomize_params=args.randomize_params, runs_per_combo=args.runs_per_combo, ci_kwargs=ci_kwargs)
        elif args.graph_mode == 'random':
            for n_nodes in nodes_to_run:
                for test_name in tests_to_run:
                    ci_kwargs = dml_kwargs if test_name == 'dml' else {}
                    run_single_experiment(exp_config, test_name, n_nodes=n_nodes, save_datasets_mode=args.save_datasets, randomize_params=args.randomize_params, runs_per_combo=args.runs_per_combo, ci_kwargs=ci_kwargs)

    print("\nAll selected experiments complete.") 