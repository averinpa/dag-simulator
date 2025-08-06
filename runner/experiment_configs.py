# -*- coding: utf-8 -*-
import numpy as np

# A list of all tests to be run across the experiments
TESTS_TO_RUN = [
    'fisherz_citk',
    'spearman'
]

# A list of all graph structures to test
GRAPH_TYPES_TO_RUN = [
    'v_structure',
    'fork'
]

# A list of all experiment configurations
EXPERIMENTS = [
    {
        'name': 'experiment_1_baseline',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
            'effect_strength': ['weak', 'medium', 'strong']
        },
        'base_config': {
            'simulation_params': {
                'binary_proportion': 0.0,
            },
            'graph_params': {
                'z_size': 1
            },
            'node_params': {
                'Z1': {
                    'functional_form': {
                        'name': 'linear',
                    },
                    'noise_model': {
                        'name': 'additive',
                        'dist': 'gaussian',
                    }
                }
            }
        }
    },
    {
        'name': 'experiment_2_non_linear',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
            'polynomial_degree': [2, 3, 4]
        },
        'base_config': {
            'simulation_params': {
                'binary_proportion': 0.0,
            },
            'graph_params': {},
            'node_params': {
                'Z1': {
                    'functional_form': {
                        'name': 'polynomial',
                        'weights': {'X': 1.0, 'Y': 1.0},
                    },
                    'noise_model': {
                        'name': 'additive',
                        'std': 1.0
                    }
                }
            }
        }
    },
    {
        'name': 'experiment_3_non_gaussian',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
            'distribution_name': ['student_t', 'gamma', 'exponential']
        },
        'base_config': {
            'simulation_params': {
                'binary_proportion': 0.0,
            },
            'graph_params': {},
            'node_params': {
                'Z1': {
                    'functional_form': {'name': 'linear', 'weights': {'X': 1.0, 'Y': 1.0}},
                    'noise_model': {'name': 'additive', 'std': 1.0}
                }
            }
        }
    },
    {
        'name': 'experiment_4_complex_noise',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
            'noise_model_name': ['multiplicative', 'heteroskedastic']
        },
        'base_config': {
            'simulation_params': {
                'binary_proportion': 0.0,
            },
            'graph_params': {},
            'node_params': {
                'Z1': {
                    'functional_form': {'name': 'linear', 'weights': {'X': 1.0, 'Y': 1.0}},
                }
            }
        }
    },
    {
        'name': 'experiment_5_mixed_data',
        'params_to_vary': {
            'n_samples': [50, 100, 500, 1000, 5000],
        },
        'base_config': {
            'simulation_params': {
                'binary_proportion': 1.0,
            },
            'graph_params': {},
            'node_params': {}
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
            'func': 'lambda p: 0.5 * np.abs(p["X"]) + 0.1'
        }
    }
} 