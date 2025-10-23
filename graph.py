import networkx as nx
import numpy as np
import pandas as pd
from statistics import mean, stdev
from itertools import product
from tqdm import tqdm
from joblib import Parallel, delayed

n = 2_000
num_networks = 100
initial_infected = 14
num_jobs = -1

beta_values = [0.02, 0.05, 0.1, 0.2]
gamma_values = [0.01, 0.03, 0.05, 0.1]
hyperparams = list(product(beta_values, gamma_values))


def sir_simulation(G, beta, gamma, initial_infected):
    states = {node: 0 for node in G.nodes()}
    initial_nodes = np.random.choice(list(G.nodes()), initial_infected, replace=False)
    for node in initial_nodes:
        states[node] = 1

    s_count, i_count, r_count = [n - initial_infected], [initial_infected], [0]
    t = 0
    while i_count[-1] > 0:
        new_states = states.copy()
        for node in G.nodes():
            if states[node] == 1:
                if np.random.random() < gamma:
                    new_states[node] = 2
                for neighbor in G.neighbors(node):
                    if states[neighbor] == 0 and np.random.random() < beta:
                        new_states[neighbor] = 1
        states = new_states
        s = sum(1 for node in states if states[node] == 0)
        i = sum(1 for node in states if states[node] == 1)
        r = sum(1 for node in states if states[node] == 2)
        s_count.append(s)
        i_count.append(i)
        r_count.append(r)
        t += 1

    peak_infection = max(i_count) / n
    total_infected = r_count[-1] / n
    duration = t
    return peak_infection, total_infected, duration


def analyze_network(G):
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
    clustering = nx.average_clustering(G)
    avg_shortest_path = nx.average_shortest_path_length(G)
    diameter = nx.diameter(G)
    return avg_degree, clustering, avg_shortest_path, diameter


def simulate_for_network(network_type, params, hyperparams):
    results = []
    if network_type == "ws":
        k, p = params
        G = nx.watts_strogatz_graph(n, k=int(k), p=p)
        param_dict = {"k": k, "p_ws": p}
    elif network_type == "ba":
        m, p, q = params
        G = nx.extended_barabasi_albert_graph(n, m=m, p=p, q=q)
        param_dict = {"m": m, "p_ba": p, "q_ba": q}
    elif network_type == "er":
        p = params
        G = nx.erdos_renyi_graph(n, p=p)
        param_dict = {"p_er": p}
    else:
        raise ValueError("Unknown network type")

    avg_degree, clustering, avg_shortest_path, diameter = analyze_network(G)

    for beta, gamma in hyperparams:
        peak_infection, total_infected, duration = sir_simulation(
            G, beta, gamma, initial_infected
        )
        result = {
            "network_type": network_type,
            "avg_degree": avg_degree,
            "clustering_coefficient": clustering,
            "avg_shortest_path": avg_shortest_path,
            "diameter": diameter,
            "beta": beta,
            "gamma": gamma,
            "peak_infection": peak_infection,
            "total_infected": total_infected,
            "duration": duration,
        }
        result.update(param_dict)
        results.append(result)
        print(
            f"generate_and_simulate {network_type} with {params} , {beta, gamma} finished"
        )

    return results


ws_params = [
    (k, p)
    for k in np.random.choice([4, 5, 6, 7, 8], num_networks)
    for p in np.linspace(0.01, 0.5, num_networks // 5 + 1)
][:num_networks]
ba_params = [
    (m, p, q)
    for m in [1, 2, 3, 4, 5]
    for p in np.linspace(0, 0.5, 8)
    for q in np.linspace(0, 0.5 - p, 4)
][:num_networks]
er_params = list(np.linspace(0.006, 0.012, num_networks))


def run_parallel_simulation(network_type, param_list):
    results = Parallel(n_jobs=num_jobs)(
        delayed(simulate_for_network)(network_type, param, hyperparams)
        for param in tqdm(param_list, desc=f"{network_type.upper()} simulations")
    )
    return [item for sublist in results for item in sublist]  # Flatten


ws_data = run_parallel_simulation("ws", ws_params)
ba_data = run_parallel_simulation("ba", ba_params)
er_data = run_parallel_simulation("er", er_params)

dataset = pd.DataFrame(ws_data + ba_data + er_data)
dataset.to_csv("sir_network_dataset_with_hyperparams_parallel.csv", index=False)
