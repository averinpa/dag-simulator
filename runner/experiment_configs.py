# -*- coding: utf-8 -*-
import numpy as np

# A list of all tests to be run across the experiments
TESTS_TO_RUN = [
    # 'fisherz_citk',
    # 'spearman',
    'dml'
]

# A list of specific, named graph structures to test
GRAPH_TYPES_TO_RUN = []

# A list of node counts to test for random graphs
NODES_TO_RUN = [
    4, 
    # 10
    ]

# A list of all experiment configurations
EXPERIMENTS = [
    {
        'name': 'experiment_1_baseline',
        'params_to_vary': {
            'n_samples': [10, 50, 100, 500, 1000, 5000],
            'effect_strength': ['weak', 'medium', 'strong']
        },
        'base_config': {
            'simulation_params': { 'binary_proportion': 0.0 },
            'graph_params': { 'type': 'random' },
            'node_params': {
                'default_endogenous': {
                    'functional_form': { 'name': 'linear' },
                    'noise_model': { 'name': 'additive', 'dist': 'gaussian' }
                }
            }
        }
    },
    {
        'name': 'experiment_2_non_linear',
        'params_to_vary': {
            'n_samples': [10, 50, 100, 500, 1000, 5000],
            'polynomial_degree': [3, 4, 5],
            'effect_strength': ['strong']
        },
        'base_config': {
            'simulation_params': { 'binary_proportion': 0.0 },
            'graph_params': { 'type': 'random' },
            'node_params': {
                'default_endogenous': {
                    'functional_form': { 'name': 'polynomial' },
                    'noise_model': { 'name': 'additive', 'std': 1.0 }
                }
            }
        }
    },
    {
        'name': 'experiment_3_non_gaussian',
        'params_to_vary': {
            'n_samples': [10, 50, 100, 500, 1000, 5000],
            'distribution_name': ['student_t', 'gamma', 'exponential']
        },
        'base_config': {
            'simulation_params': { 'binary_proportion': 0.0 },
            'graph_params': { 'type': 'random' },
            'node_params': {
                'default_endogenous': {
                    'functional_form': { 'name': 'linear' },
                    'noise_model': { 'name': 'additive', 'std': 1.0 }
                }
            }
        }
    },
    {
        'name': 'experiment_4_complex_noise',
        'params_to_vary': {
            'n_samples': [10, 50, 100, 500, 1000, 5000],
            'noise_model_name': ['multiplicative', 'heteroskedastic']
        },
        'base_config': {
            'simulation_params': { 'binary_proportion': 0.0 },
            'graph_params': { 'type': 'random' },
            'node_params': {
                'default_endogenous': { 'functional_form': { 'name': 'linear' } }
            }
        }
    },
    {
        'name': 'experiment_5_mixed_data',
        'params_to_vary': { 'n_samples': [10, 50, 100, 500, 1000, 5000] },
        'base_config': {
            'simulation_params': { 'binary_proportion': 0.5 },
            'graph_params': { 'type': 'random' },
            'node_params': {} # Rely on simulator defaults
        }
    },
    {
        'name': 'experiment_6_fully_random',
        'params_to_vary': {
            'n_samples': [10, 50, 100, 500, 1000, 5000],
            'edge_prob': [0.2, 0.4, 0.6],
            'n_nodes': [4, 10]
        },
        'base_config': {
            'simulation_params': { 'binary_proportion': 0.5 },
            'graph_params': { 'type': 'random' },
            'node_params': {} # Fully random, rely on simulator defaults
        }
    }
]

# This dictionary maps the effect strength category to specific parameters
EFFECT_STRENGTH_CONFIG = {
    'weak': {'weights': 0.5, 'std': 1.5},
    'medium': {'weights': 1.0, 'std': 1.0},
    'strong': {'weights': 2.0, 'std': 0.5}
}

# This dictionary maps the distribution name to a specific node_param config
DISTRIBUTION_CONFIG = {
    'student_t': {'distribution': {'name': 'student_t', 'df': 3}},
    'gamma': {'distribution': {'name': 'gamma', 'shape': 2, 'scale': 1}},
    'exponential': {'distribution': {'name': 'exponential', 'scale': 1}},
}

NOISE_CONFIG = {
    'multiplicative': {
        'noise_model': {
            'name': 'multiplicative',
            'std': 0.4
        }
    },
    'heteroskedastic': {
        'noise_model': {
            'name': 'heteroskedastic',
            'func': 'lambda p: 0.5 * np.mean(np.abs(p.values), axis=1) + 0.1'
        }
    }
} 