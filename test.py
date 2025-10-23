import networkx as nx
import pandas as pd
import numpy as np
import scipy.io
import joblib

# gb_model = joblib.load("gradientboosting_infected_model.pkl")
# xgb_model = joblib.load("xgboost_infected_model.pkl")
# rf_model = joblib.load("randomforest_infected_model.pkl")
models = {
    "gradientboosting": joblib.load("gradientboosting_infected_model.pkl"),
    "xgboost": joblib.load("xgboost_infected_model.pkl"),
    "randomforest": joblib.load("randomforest_infected_model.pkl"),
}

A = scipy.io.mmread("power-eris1176.mtx")
G_eris = nx.from_scipy_sparse_array(A)
B = scipy.io.mmread("soc-dolphins.mtx")
G_dolphins = nx.from_scipy_sparse_array(B)
real_graphs = {"karate": nx.karate_club_graph(), "dolphins": G_dolphins, "eris": G_eris}


beta = 0.1
gamma = 0.05
initial_infected = 5


def sir_simulation(G, beta, gamma, initial_infected):
    states = {node: 0 for node in G.nodes()}
    initial_nodes = np.random.choice(list(G.nodes()), initial_infected, replace=False)
    for node in initial_nodes:
        states[node] = 1

    s, i, r = [len(G.nodes()) - initial_infected], [initial_infected], [0]
    while i[-1] > 0:
        new_states = states.copy()
        for node in G.nodes():
            if states[node] == 1:
                if np.random.rand() < gamma:
                    new_states[node] = 2
                for neighbor in G.neighbors(node):
                    if states[neighbor] == 0 and np.random.rand() < beta:
                        new_states[neighbor] = 1
        states = new_states
        s.append(sum(1 for v in states.values() if v == 0))
        i.append(sum(1 for v in states.values() if v == 1))
        r.append(sum(1 for v in states.values() if v == 2))
    return max(i) / len(G), r[-1] / len(G), len(s)


def extract_features_from_graph(G, beta, gamma, network_type="real"):
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

    avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
    clustering = nx.average_clustering(G)
    avg_shortest_path = nx.average_shortest_path_length(G)
    diameter = nx.diameter(G)

    return pd.DataFrame(
        [
            {
                "avg_degree": avg_degree,
                "clustering_coefficient": clustering,
                "avg_shortest_path": avg_shortest_path,
                "diameter": diameter,
                "beta": beta,
                "gamma": gamma,
                "network_type": network_type,
            }
        ]
    )


beta, gamma = 0.1, 0.05
import pandas as pd

all_results = []

for model_name, model in models.items():
    results = []
    print(model_name)
    for name, G in real_graphs.items():
        features_df = extract_features_from_graph(G, beta, gamma)
        predicted = model.predict(features_df)[0]
        _, true_total, _ = sir_simulation(G, beta, gamma, initial_infected)

        results.append(
            {
                "network": name,
                "predicted_total_infected": round(predicted, 4),
                "true_total_infected": round(true_total, 4),
                "absolute_error": round(abs(predicted - true_total), 4),
            }
        )
        print(f"Predicted total_infected on {name}: {predicted:.4f}")
        all_results.append(
            {
                "model": model_name,
                "network": name,
                "predicted_total_infected": predicted,
                "true_total_infected": true_total,
                "absolute_error": abs(predicted - true_total),
            }
        )
    df_results = pd.DataFrame(results)
    print(df_results)
    print("#" * 40)


df_results = pd.DataFrame(all_results)


import seaborn as sns
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

plt.figure(figsize=(10, 6))
df_melt = df_results.melt(
    id_vars=["model", "network"],
    value_vars=["predicted_total_infected", "true_total_infected"],
    var_name="type",
    value_name="value",
)
sns.barplot(data=df_melt, x="network", y="value", hue="type", ci=None)
plt.title("Predicted vs True Total Infected (All Models)")
plt.ylabel("Total Infected Ratio")
plt.xlabel("Network")
plt.legend(title="Value Type")
plt.tight_layout()
plt.savefig("plot_predicted_vs_true.png")
plt.close()

plt.figure(figsize=(10, 6))
sns.barplot(data=df_results, x="network", y="absolute_error", hue="model", ci=None)
plt.title("Absolute Error of Each Model per Network")
plt.ylabel("Absolute Error")
plt.xlabel("Network")
plt.legend(title="Model")
plt.tight_layout()
plt.savefig("plot_absolute_error.png")
plt.close()
