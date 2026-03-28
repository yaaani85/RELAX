import os
import pickle as p
from tqdm import tqdm
import torch
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
import pandas as pd

parser = ArgumentParser()
parser.add_argument("--model", choices=["relax", "qto", "cone", "ultra"], required=True)
parser.add_argument("--input", choices=["scores", "unfiltered_ranks"], default="scores", type=str)
args = parser.parse_args()

query_structures = ["1p", "2p", "3p", "2i", "3i", "ip", "pi"]

model_name = args.model
print(f"Processing scores for {model_name}")

# Store all metrics in a nested dictionary: metric -> dataset -> structure
all_metrics = defaultdict(lambda: defaultdict(dict))

cr_path = os.path.join("answers", model_name)
for dataset in os.listdir(cr_path):
    dataset_path = os.path.join(cr_path, dataset)
    print(f"Loading {dataset}...")

    with open(os.path.join('data', dataset, 'test-easy-answers.pkl'), 'rb') as f:
        easy_answers = p.load(f)

    with open(os.path.join('data', dataset, 'test-hard-answers.pkl'), 'rb') as f:
        hard_answers = p.load(f)

    for structure in query_structures:
        query_file = os.path.join(dataset_path, structure, f"{model_name}_scores.pkl")

        with open(query_file, "rb") as f:
            query_scores = p.load(f)

        query_answer_ranks = dict()
        metrics = defaultdict(list)
        for query, scores in tqdm(query_scores.items(), desc=f"Processing {dataset}/{structure}", mininterval=1.0):
            if len(scores) == 1:
                scores = scores[0]
            easy = list(easy_answers[query])
            hard = list(hard_answers[query])
            num_easy = len(easy)
            num_hard = len(hard)

            if args.input == "scores":
                sorted_ids = torch.argsort(torch.tensor(scores), descending=True)
                rankings = torch.argsort(sorted_ids)
            elif args.input == "unfiltered_ranks":
                rankings = torch.tensor(scores, dtype=torch.long)

            # Note order: first easy answers, then hard
            answer_ranks = rankings[easy + hard]
            sorted_ranks, indices = torch.sort(answer_ranks)

            answer_list = torch.arange(num_easy + num_hard, dtype=torch.long)
            filtered_ranks = sorted_ranks - answer_list + 1
            # Recover original order
            filtered_ranks = filtered_ranks[indices.argsort()]

            # Based on the order above: [easy | hard], we get [hard] only
            filtered_ranks = filtered_ranks[num_easy:]
            query_answer_ranks[query] = {hard[i]: rank.item() for i, rank in enumerate(filtered_ranks)}

            # Compute metrics
            mrr = torch.mean(1. / filtered_ranks).item()
            hits_1 = torch.mean((filtered_ranks <= 1).to(torch.float)).item()
            hits_3 = torch.mean((filtered_ranks <= 3).to(torch.float)).item()
            hits_10 = torch.mean((filtered_ranks <= 10).to(torch.float)).item()

            metrics["mrr"].append(mrr)
            metrics["h@1"].append(hits_1)
            metrics["h@3"].append(hits_3)
            metrics["h@10"].append(hits_10)

        # Store averaged metrics for this dataset and structure
        for m in metrics:
            all_metrics[m][dataset][structure] = torch.mean(torch.tensor(metrics[m])).item()

        # with open(os.path.join(dataset_path, structure, "query_answer_ranks.pkl"), "wb") as f:
        #     p.dump(query_answer_ranks, f)

print("\n" + "="*80)
print("RESULTS")
print("="*80 + "\n")

# Create and print dataframes for each metric
for metric_name in ["mrr", "h@1", "h@3", "h@10"]:
    df = pd.DataFrame(all_metrics[metric_name]).T  # Transpose so datasets are rows
    df = df[query_structures]  # Ensure columns are in the right order
    print(f"\n{metric_name.upper()}:")
    print(df.to_latex(float_format="%.4f"))
    print()
