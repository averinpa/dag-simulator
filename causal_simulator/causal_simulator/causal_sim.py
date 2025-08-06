import numpy as np
import pandas as pd
import networkx as nx
from scipy.special import expit
import itertools

class CausalDataGenerator:
    """
    Generates data from a causal graph based on a detailed configuration.

    This class is designed to be flexible, allowing for the specification
    of graph structures, variable types, functional relationships, and noise
    distributions through a single configuration object. It supports both
    random parameter generation and hardcoded parameters for reproducible experiments.
    """

    def __init__(self, config: dict):
        """
        Initializes the simulator with a configuration object.

        Args:
            config (dict): A dictionary specifying the entire simulation setup.
        """
        self.config = config
        self.simulation_params = self.config.get('simulation_params', {})
        self.graph_params = self.config.get('graph_params', {})
        self.node_params = self.config.get('node_params', {})

        # Initialize a random number generator for reproducibility
        self.seed = self.simulation_params.get('seed')
        self.rng = np.random.default_rng(self.seed)

        self.graph = None
        self.data = None
        # This will store the exact parameters used, including sampled ones.
        self.final_parametrization = self.config.copy()
        if 'nodes' not in self.final_parametrization:
            self.final_parametrization['nodes'] = {}

    def _get_param(self, path: list, default_sampler: callable):
        """
        Gets a parameter from the config; if it's missing, samples it using the provided function.
        This is the core of the "random but can be hardcoded" logic. It also updates
        the final parametrization with the used value.
        """
        # Traverse config to find the parameter
        current_level = self.config
        for key in path:
            current_level = current_level.get(key, {})
        
        # If value is not found or is an empty dict, sample it
        if not current_level or current_level == {}:
            value = default_sampler()
        else:
            value = current_level

        # Store the used value back into the final parametrization for full reproducibility
        param_storage = self.final_parametrization
        for key in path[:-1]:
            param_storage = param_storage.setdefault(key, {})
        param_storage[path[-1]] = value
        
        return value

    # --- Graph Generation ---

    def _create_graph(self):
        """Creates the networkx.DiGraph based on 'graph_params' in the config."""
        graph_type = self.graph_params.get('type', 'random')
        self.graph = nx.DiGraph()

        if graph_type == 'fork':
            z_size = self.graph_params.get('z_size', 1)
            z_nodes = [f'Z{i+1}' for i in range(z_size)]
            self.graph.add_nodes_from(['X', 'Y'] + z_nodes)
            for z in z_nodes:
                self.graph.add_edge(z, 'X')
                self.graph.add_edge(z, 'Y')
        elif graph_type == 'chain':
            z_size = self.graph_params.get('z_size', 1)
            nodes = ['X'] + [f'Z{i+1}' for i in range(z_size)] + ['Y']
            nx.add_path(self.graph, nodes)
        elif graph_type == 'v_structure':
            z_size = self.graph_params.get('z_size', 1)
            z_nodes = [f'Z{i+1}' for i in range(z_size)]
            self.graph.add_nodes_from(['X', 'Y'] + z_nodes)
            for z in z_nodes:
                self.graph.add_edge('X', z)
                self.graph.add_edge('Y', z)
        elif graph_type == 'custom':
            nodes = self.graph_params.get('nodes', [])
            edges = self.graph_params.get('edges', [])
            self.graph = nx.DiGraph(edges)
            self.graph.add_nodes_from(nodes)
        else: # 'random'
            n_nodes = self.graph_params.get('n_nodes', 5)
            edge_prob = self.graph_params.get('edge_prob', 0.3)
            nodes = [f'N{i}' for i in range(n_nodes)]
            self.graph.add_nodes_from(nodes)
            for u, v in itertools.combinations(nodes, 2):
                if self.rng.random() < edge_prob:
                    # To ensure DAG, always add edges in one direction
                    self.graph.add_edge(u, v)

        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("The specified graph is not a DAG.")

    # --- Data Simulation Engine ---

    def simulate(self) -> dict:
        """Main public method to run the full simulation."""
        self._create_graph()

        n_samples = self.simulation_params.get('n_samples', 100)
        self.data = pd.DataFrame(index=range(n_samples))
        
        for node in nx.topological_sort(self.graph):
            self._generate_node_data(node)
        
        # Sort columns alphabetically to ensure a canonical order for downstream processing.
        # This prevents discrepancies between the data column order and the graph node order.
        sorted_nodes = sorted(self.data.columns)
        self.data = self.data[sorted_nodes]

        # Re-create graph to match the canonical node order of the dataframe.
        ordered_graph = nx.DiGraph()
        ordered_graph.add_nodes_from(sorted_nodes)
        ordered_graph.add_edges_from(self.graph.edges)
        self.graph = ordered_graph

        return {
            "data": self.data,
            "parametrization": self.final_parametrization,
            "dag": self.graph
        }

    def _generate_node_data(self, node: str):
        """
        Determines a node's type (binary or continuous) and dispatches to the
        appropriate generation function.
        """
        parents = list(self.graph.predecessors(node))

        # First, determine the node's data type (binary or continuous).
        # This can be hardcoded or will be randomly chosen based on binary_proportion.
        binary_proportion = self.simulation_params.get('binary_proportion', 0.4)
        node_type = self._get_param(
            ['node_params', node, 'type'],
            lambda: self.rng.choice(["binary", "continuous"], p=[binary_proportion, 1 - binary_proportion])
        )

        if not parents:  # Exogenous node
            if node_type == 'continuous':
                self._generate_exogenous_continuous(node)
            else:  # binary
                self._generate_exogenous_binary(node)
        else:  # Endogenous node
            if node_type == 'continuous':
                self._generate_endogenous_continuous(node, parents)
            else:  # binary
                self._generate_endogenous_binary(node, parents)

    def _generate_exogenous_continuous(self, node: str):
        """Generates data for a continuous node with no parents."""
        dist_name = self._get_param(
            ['node_params', node, 'distribution', 'name'], 
            lambda: self.rng.choice(['gaussian', 'student_t', 'gamma', 'exponential'])
        )
        n_samples = self.data.shape[0]

        if dist_name == 'gaussian':
            mean = self._get_param(['node_params', node, 'distribution', 'mean'], lambda: self.rng.normal(0, 1))
            std = self._get_param(['node_params', node, 'distribution', 'std'], lambda: self.rng.uniform(0.5, 1.5))
            self.data[node] = self.rng.normal(mean, std, size=n_samples)
        elif dist_name == 'student_t':
            df = self._get_param(['node_params', node, 'distribution', 'df'], lambda: self.rng.integers(3, 10))
            self.data[node] = self.rng.standard_t(df, size=n_samples)
        elif dist_name == 'gamma':
            shape = self._get_param(['node_params', node, 'distribution', 'shape'], lambda: self.rng.uniform(1, 5))
            scale = self._get_param(['node_params', node, 'distribution', 'scale'], lambda: self.rng.uniform(0.5, 2))
            self.data[node] = self.rng.gamma(shape, scale, size=n_samples)
        elif dist_name == 'exponential':
            scale = self._get_param(['node_params', node, 'distribution', 'scale'], lambda: self.rng.uniform(0.5, 2))
            self.data[node] = self.rng.exponential(scale, size=n_samples)
        else:
            raise ValueError(f"Unknown continuous distribution for exogenous node '{node}': {dist_name}")

    def _generate_exogenous_binary(self, node: str):
        """Generates data for a binary node with no parents."""
        dist_name = self._get_param(['node_params', node, 'distribution', 'name'], lambda: 'bernoulli')
        if dist_name != 'bernoulli':
            raise ValueError(f"Binary exogenous node '{node}' must use 'bernoulli' distribution.")
        
        p = self._get_param(['node_params', node, 'distribution', 'p'], lambda: self.rng.uniform(0.1, 0.9))
        self.data[node] = self.rng.binomial(1, p, size=self.data.shape[0])

    def _generate_endogenous_continuous(self, node: str, parents: list):
        """Generates data for a continuous node with parents."""
        base_value = self._apply_functional_form(node, parents)
        final_value = self._apply_noise_model(node, base_value, parents)
        self.data[node] = final_value

    def _generate_endogenous_binary(self, node: str, parents: list):
        """Generates data for a binary node with parents, using a sigmoid link."""
        base_value = self._apply_functional_form(node, parents)
        final_value = self._apply_noise_model(node, base_value, parents)
        
        prob = expit(final_value)
        self.data[node] = self.rng.binomial(1, p=prob)

    def _apply_functional_form(self, node: str, parents: list):
        """Computes a node's base value from its parents' data."""
        form_name = self._get_param(
            ['node_params', node, 'functional_form', 'name'], 
            lambda: self.rng.choice(['linear', 'polynomial', 'interaction'])
        )
        
        weights = self._get_param(['node_params', node, 'functional_form', 'weights'], 
                                   lambda: {p: self.rng.uniform(-2, 2) for p in parents})

        if form_name == 'linear':
            return sum(weights[p] * self.data[p] for p in parents)
        elif form_name == 'polynomial':
            degrees = self._get_param(['node_params', node, 'functional_form', 'degrees'], 
                                       lambda: {p: self.rng.integers(1, 4) for p in parents})
            return sum(weights[p] * (self.data[p] ** degrees[p]) for p in parents)
        elif form_name == 'interaction':
            # Assumes interaction between all parents, controlled by a single weight
            # More complex interactions could be specified via config if needed.
            interaction_term = pd.Series(1, index=self.data.index)
            for p in parents:
                interaction_term *= self.data[p]
            return weights.get('interaction', 1.0) * interaction_term
        else:
            raise ValueError(f"Unknown functional form for node '{node}': {form_name}")

    def _apply_noise_model(self, node: str, base_value, parents: list):
        """Adds noise to the base value computed from parents."""
        noise_name = self._get_param(
            ['node_params', node, 'noise_model', 'name'], 
            lambda: self.rng.choice(['additive', 'multiplicative', 'heteroskedastic'])
        )
        n_samples = self.data.shape[0]

        if noise_name == 'additive':
            dist = self._get_param(['node_params', node, 'noise_model', 'dist'], lambda: 'gaussian')
            if dist != 'gaussian':
                raise NotImplementedError("Only Gaussian additive noise is implemented.")
            std = self._get_param(['node_params', node, 'noise_model', 'std'], lambda: self.rng.uniform(0.5, 1.5))
            noise = self.rng.normal(0, std, size=n_samples)
            return base_value + noise
        elif noise_name == 'multiplicative':
            std = self._get_param(['node_params', node, 'noise_model', 'std'], lambda: self.rng.uniform(0.1, 0.5))
            noise = self.rng.normal(1, std, size=n_samples) # Centered at 1
            return base_value * noise
        elif noise_name == 'heteroskedastic':
            func_str = self._get_param(['node_params', node, 'noise_model', 'func'], 
                                        lambda: 'lambda p: 0.5 * np.abs(p.iloc[:, 0])')
            # Security warning: eval is used here. Only use with trusted configurations.
            noise_func = eval(func_str) 
            parent_data = self.data[parents]
            noise_std = noise_func(parent_data)
            noise = self.rng.normal(0, 1, size=n_samples) * noise_std
            return base_value + noise
        
        return base_value
