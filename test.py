import json
import pandas as pd
import networkx as nx
from causal_sim import CausalDataGenerator

def test_custom_v_structure():
    """
    Tests the CausalDataGenerator with a custom-defined V-structure
    and non-linear relationships.
    """
    print("--- Running Test: Custom V-Structure ---")
    # Define a JSON-style configuration as a Python dictionary
    config = {
        "simulation_params": {
            "n_samples": 500,
            "seed": 42
        },
        "graph_params": {
            "type": "custom",
            "nodes": ["X", "Z", "Y"],
            "edges": [
                ["X", "Y"],
                ["Z", "Y"]
            ]
        },
        "node_params": {
            "X": {
                "type": "continuous",
                "distribution": {
                    "name": "gaussian",
                    "mean": 0,
                    "std": 1
                }
            },
            "Z": {
                "type": "continuous",
                "distribution": {
                    "name": "student_t",
                    "df": 4
                }
            },
            "Y": {
                "type": "continuous",
                "functional_form": {
                    "name": "polynomial",
                    "degrees": {"X": 2, "Z": 1},
                    "weights": {"X": 0.8, "Z": -1.2}
                },
                "noise_model": {
                    "name": "additive",
                    "dist": "gaussian",
                    "std": 0.5
                }
            }
        }
    }

    print("Configuration used:")
    print(json.dumps(config, indent=2))
    print("-" * 30)

    # 1. Initialize the simulator
    simulator = CausalDataGenerator(config)

    # 2. Run the simulation
    results = simulator.simulate()

    # 3. Print outputs to verify
    print("Test Results:")
    print("-" * 30)

    # Check generated data
    print("Generated DataFrame (first 5 rows):")
    print(results["data"].head())
    print("-" * 30)

    # Check generated graph
    print(f"Generated DAG has nodes: {list(results['dag'].nodes())}")
    print(f"Generated DAG has edges: {list(results['dag'].edges())}")
    print("-" * 30)

    # Check final parametrization (shows what was actually used)
    print("Final Parametrization for node 'Y':")
    print(json.dumps(results["parametrization"]["node_params"]["Y"], indent=2))
    print("-" * 30)
    print("--- Custom V-Structure Test Complete ---")


def test_random_graph():
    """
    Tests the CausalDataGenerator with a randomly generated graph to
    check default parameter sampling.
    """
    print("\n\n--- Running Test: Random Graph ---")
    config = {
        "simulation_params": {
            "n_samples": 100,
            "seed": 123
        },
        "graph_params": {
            "type": "random",
            "n_nodes": 4,
            "edge_prob": 0.4
        },
        "node_params": {
            # This is intentionally left empty to test default random generation
        }
    }
    
    print("Configuration used:")
    print(json.dumps(config, indent=2))
    print("-" * 30)

    # 1. Initialize the simulator
    simulator = CausalDataGenerator(config)

    # 2. Run the simulation
    results = simulator.simulate()

    # 3. Print outputs to verify
    print("Test Results:")
    print("-" * 30)

    # Check generated data
    print("Generated DataFrame (first 5 rows):")
    print(results["data"].head())
    print("-" * 30)

    # Check generated graph
    print(f"Generated DAG has nodes: {list(results['dag'].nodes())}")
    print(f"Generated DAG has edges: {list(results['dag'].edges())}")
    print("-" * 30)

    # Check final parametrization (shows what was actually used)
    print("Final Parametrization (Full):")
    # We dump the whole parametrization since node names are random
    print(json.dumps(results["parametrization"]["node_params"], indent=2))
    print("-" * 30)
    print("--- Random Graph Test Complete ---")


def main():
    """Runs all tests."""
    test_custom_v_structure()
    test_random_graph()


if __name__ == "__main__":
    main()
