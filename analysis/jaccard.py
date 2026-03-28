import os
import os.path as osp
import pickle as p
import numpy as np
import matplotlib.pyplot as plt
import itertools

# Define the base directories
methods_printnames = [
    "RELAX",
    "ULTRA",
    "ConE",
    "QTO"
]
methods = [m.lower() for m in methods_printnames]

# Define query structures of interest
query_structures = ["1p", "2p", "3p", "2i", "3i", "ip", "pi"]

# Dictionary to store mappings
query_ranks = {m: {} for m in methods}

for method in methods:
    method_path = osp.join('answers', method)
    for dataset in os.listdir(method_path):
        dataset_path = os.path.join(method_path, dataset)
        query_ranks[method][dataset] = {}

        for query in query_structures:
            query_folder = os.path.join(dataset_path, query)
            query_file = os.path.join(query_folder, "query_answer_ranks.pkl")
            if os.path.exists(query_file):
                query_ranks[method][dataset][query] = query_file

# Print the mappings
for method, mapping in query_ranks.items():
    print(f"{method} mappings:")
    for dataset, structure_to_file in mapping.items():
        print(f"\t{dataset}")
        for structure, file in structure_to_file.items():
            with open(file, "rb") as f:
                data_size = len(p.load(f))
            print(f"\t\t{structure}: {file}, {data_size:,} queries")
        print()


def compute_jaccard_similarity(results_A, results_B, k):
    """
    Computes the average Jaccard similarity between the top-k results of two systems for a given query structure.

    Parameters:
    - results_A (dict): A dictionary mapping query structures to the rankings of hard answers for system A
    - results_B (dict): Same, for system B
    - k (int): The ranking threshold to consider.

    Returns:
    - float: The average Jaccard similarity over all query IDs.
    """
    jaccard_similarities = []
    for q in results_A:
        rankings_a = results_A[q]
        rankings_b = results_B[q]

        # Both keys (hard answers) should be identical
        assert rankings_a.keys() == rankings_b.keys()

        top_k_a, top_k_b = [set([e for e, r in rankings.items() if r <= k]) for rankings in (rankings_a, rankings_b)]

        len_intersection = len(top_k_a & top_k_b)
        len_union = len(top_k_a | top_k_b)

        if len_union > 0:
            similarity = len_intersection / len_union
            jaccard_similarities.append(similarity)

    return np.mean(jaccard_similarities)


# --- Begin new plotting section ---
num_methods = len(methods)
datasets = ["FB15k237+H", "NELL995+H", "ICEWS18+H"]

# Create a 3x3 grid of subplots
fig, axes = plt.subplots(3, num_methods-1, figsize=(10, 9))

k_values = range(1, 100, 5)
method_A = methods[0]  # RELAX is our base method

# Iterate over datasets (rows) and methods (columns)
for i, dataset in enumerate(datasets):
    for j, method_B in enumerate(methods[1:], start=1):
        ax = axes[i, j-1]
        all_sim_at_k = []
        
        for s in query_structures:
            file_A = query_ranks[method_A][dataset][s]
            file_B = query_ranks[method_B][dataset][s]
            with open(file_A, 'rb') as f:
                results_A = p.load(f)
            with open(file_B, 'rb') as f:
                results_B = p.load(f)
            sim_at_k = [compute_jaccard_similarity(results_A, results_B, k) for k in k_values]
            all_sim_at_k.append(sim_at_k)
            ax.plot(k_values, sim_at_k, label=s)

        mean_sim_at_k = np.mean(all_sim_at_k, axis=0)
        ax.plot(k_values, mean_sim_at_k, label='avg', color='black', linestyle='--', linewidth=3, alpha=0.5)
        
        # Only show title on the top row
        if i == 0:
            ax.set_title(f"{methods_printnames[j] if methods_printnames[j] != 'ULTRA' else 'ULTRAQ'}")
        
        # Only show x-label on the bottom row
        if i == len(datasets) - 1:
            ax.set_xlabel('k')
        
        # Show y-label only on the first column
        if j == 1:
            ax.set_ylabel(dataset)
        
        ax.set_ylim(0, 1)
        ax.grid(True)
        
        # Remove individual legends
        ax.get_legend().remove() if ax.get_legend() else None

# Create a single legend at the bottom
handles, labels = axes[0, 0].get_lines()[:8], query_structures + ['avg']  # First 7 are query structures, last is avg
fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.5, 0.075),
          ncol=len(labels), frameon=True)

# Adjust the layout to make room for the legend
plt.tight_layout()
plt.subplots_adjust(bottom=0.15)  # Make space for the legend
plt.savefig("plots/jaccard_similarity.pdf", bbox_inches='tight')
