import os
import pickle as p
from tqdm import tqdm
import torch
from argparse import ArgumentParser
from collections import defaultdict
import pprint


def reciprocal_rank_fusion(ranks_1, ranks_2, k=60):
    """Combine two ranking lists using Reciprocal Rank Fusion.
    
    Args:
        ranks_1: Rankings from system 1 (0-indexed)
        ranks_2: Rankings from system 2 (0-indexed)
        k: Constant for RRF (default: 60)
    
    Returns:
        RRF scores for all items (higher is better)
    """
    rrf_scores = 1.0 / (k + ranks_1 + 1) + 1.0 / (k + ranks_2 + 1)
    return rrf_scores


def compute_metrics(scores, query, easy_answers, hard_answers, input_type="scores"):
    if input_type == "scores":
        sorted_ids = torch.argsort(scores, descending=True)
        rankings = torch.argsort(sorted_ids)
    elif input_type == "unfiltered_ranks":
        rankings = scores

    easy = list(easy_answers[query])
    hard = list(hard_answers[query])
    num_easy = len(easy)
    num_hard = len(hard)

    # Note order: first easy answers, then hard
    answer_ranks = rankings[easy + hard]
    sorted_ranks, indices = torch.sort(answer_ranks)

    answer_list = torch.arange(num_easy + num_hard, dtype=torch.long)
    filtered_ranks = sorted_ranks - answer_list + 1
    # Recover original order
    filtered_ranks = filtered_ranks[indices.argsort()]
    filtered_ranks = filtered_ranks[num_easy:]

    # Compute metrics
    mrr = torch.mean(1. / filtered_ranks).item()
    hits_1 = torch.mean((filtered_ranks <= 1).to(torch.float)).item()
    hits_3 = torch.mean((filtered_ranks <= 3).to(torch.float)).item()
    hits_10 = torch.mean((filtered_ranks <= 10).to(torch.float)).item()
    
    return mrr, hits_1, hits_3, hits_10


def main(args):
    query_structures = ["1p", "2p", "3p", "2i", "3i", "ip", "pi"]
    pprint.pprint(vars(args))

    model_name_1 = args.model_1
    model_name_2 = args.model_2
    dataset = args.dataset

    path_1 = os.path.join("answers", model_name_1)
    path_2 = os.path.join("answers", model_name_2)
    scores_path_1 = os.path.join(path_1, dataset)
    scores_path_2 = os.path.join(path_2, dataset)

    print(f"Loading {dataset}...")
    with open(os.path.join('data', dataset, 'test-easy-answers.pkl'), 'rb') as f:
        easy_answers = p.load(f)
    with open(os.path.join('data', dataset, 'test-hard-answers.pkl'), 'rb') as f:
        hard_answers = p.load(f)

    per_structure_mrr_1 = defaultdict(list)
    per_structure_mrr_2 = defaultdict(list)
    per_structure_mrr_combined = defaultdict(list)
    per_structure_mrr_rrf = defaultdict(list)
    
    per_structure_h1_1 = defaultdict(list)
    per_structure_h1_2 = defaultdict(list)
    per_structure_h1_combined = defaultdict(list)
    per_structure_h1_rrf = defaultdict(list)
    
    per_structure_h3_1 = defaultdict(list)
    per_structure_h3_2 = defaultdict(list)
    per_structure_h3_combined = defaultdict(list)
    per_structure_h3_rrf = defaultdict(list)
    
    per_structure_h10_1 = defaultdict(list)
    per_structure_h10_2 = defaultdict(list)
    per_structure_h10_combined = defaultdict(list)
    per_structure_h10_rrf = defaultdict(list)

    for structure in query_structures:
        scores_file_1 = os.path.join(scores_path_1, structure, f"{model_name_1}_scores.pkl")
        scores_file_2 = os.path.join(scores_path_2, structure, f"{model_name_2}_scores.pkl")

        with open(scores_file_1, "rb") as f_1, open(scores_file_2, "rb") as f_2:
            query_scores_1 = p.load(f_1)

            if args.test:
                query_scores_1_sample = {}
                for i, (k, v) in enumerate(query_scores_1.items()):
                    query_scores_1_sample[k] = v
                    if i == 100:
                        break
                query_scores_1 = query_scores_1_sample

            query_scores_2 = p.load(f_2)

            for query, scores_1 in tqdm(query_scores_1.items(), desc=f"Processing {structure}", mininterval=1.0):
                if len(scores_1) == 1:
                    scores_1 = scores_1[0]

                scores_1 = torch.tensor(scores_1)
                scores_2 = torch.tensor(query_scores_2[query])

                mrr_1, h1_1, h3_1, h10_1 = compute_metrics(scores_1, query, easy_answers, hard_answers, args.input_1)
                mrr_2, h1_2, h3_2, h10_2 = compute_metrics(scores_2, query, easy_answers, hard_answers, args.input_2)
                
                # Compute RRF-combined metrics
                # Convert to ranks based on input type
                if args.input_1 == "scores":
                    ranks_1 = torch.argsort(torch.argsort(scores_1, descending=True))
                else:  # unfiltered_ranks
                    ranks_1 = scores_1
                
                if args.input_2 == "scores":
                    ranks_2 = torch.argsort(torch.argsort(scores_2, descending=True))
                else:  # unfiltered_ranks
                    ranks_2 = scores_2
                
                rrf_scores = reciprocal_rank_fusion(ranks_1, ranks_2, k=60)
                mrr_rrf, h1_rrf, h3_rrf, h10_rrf = compute_metrics(rrf_scores, query, easy_answers, hard_answers, "scores")
                
                per_structure_mrr_1[structure].append(mrr_1)
                per_structure_mrr_2[structure].append(mrr_2)
                per_structure_mrr_combined[structure].append(max(mrr_1, mrr_2))
                per_structure_mrr_rrf[structure].append(mrr_rrf)
                
                per_structure_h1_1[structure].append(h1_1)
                per_structure_h1_2[structure].append(h1_2)
                per_structure_h1_combined[structure].append(max(h1_1, h1_2))
                per_structure_h1_rrf[structure].append(h1_rrf)
                
                per_structure_h3_1[structure].append(h3_1)
                per_structure_h3_2[structure].append(h3_2)
                per_structure_h3_combined[structure].append(max(h3_1, h3_2))
                per_structure_h3_rrf[structure].append(h3_rrf)
                
                per_structure_h10_1[structure].append(h10_1)
                per_structure_h10_2[structure].append(h10_2)
                per_structure_h10_combined[structure].append(max(h10_1, h10_2))
                per_structure_h10_rrf[structure].append(h10_rrf)

    print("\nMean metrics per structure (Oracle):")
    for structure in query_structures:
        mean_mrr = torch.tensor(per_structure_mrr_combined[structure]).mean().item()
        mean_h1 = torch.tensor(per_structure_h1_combined[structure]).mean().item()
        mean_h3 = torch.tensor(per_structure_h3_combined[structure]).mean().item()
        mean_h10 = torch.tensor(per_structure_h10_combined[structure]).mean().item()
        print(f"{structure}: MRR={mean_mrr:.4f}, H@1={mean_h1:.4f}, H@3={mean_h3:.4f}, H@10={mean_h10:.4f}")
    
    print("\nMean metrics per structure (RRF):")
    for structure in query_structures:
        mean_mrr = torch.tensor(per_structure_mrr_rrf[structure]).mean().item()
        mean_h1 = torch.tensor(per_structure_h1_rrf[structure]).mean().item()
        mean_h3 = torch.tensor(per_structure_h3_rrf[structure]).mean().item()
        mean_h10 = torch.tensor(per_structure_h10_rrf[structure]).mean().item()
        print(f"{structure}: MRR={mean_mrr:.4f}, H@1={mean_h1:.4f}, H@3={mean_h3:.4f}, H@10={mean_h10:.4f}")

    # Store the metric dictionaries to pickle files for later analysis
    # MRR
    with open(f"per_structure_mrr_1_{dataset}_{model_name_1}.pkl", "wb") as f:
        p.dump(dict(per_structure_mrr_1), f)
    with open(f"per_structure_mrr_2_{dataset}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_mrr_2), f)
    with open(f"per_structure_mrr_combined_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_mrr_combined), f)
    with open(f"per_structure_mrr_rrf_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_mrr_rrf), f)
    
    # Hits@1
    with open(f"per_structure_h1_1_{dataset}_{model_name_1}.pkl", "wb") as f:
        p.dump(dict(per_structure_h1_1), f)
    with open(f"per_structure_h1_2_{dataset}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h1_2), f)
    with open(f"per_structure_h1_combined_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h1_combined), f)
    with open(f"per_structure_h1_rrf_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h1_rrf), f)
    
    # Hits@3
    with open(f"per_structure_h3_1_{dataset}_{model_name_1}.pkl", "wb") as f:
        p.dump(dict(per_structure_h3_1), f)
    with open(f"per_structure_h3_2_{dataset}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h3_2), f)
    with open(f"per_structure_h3_combined_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h3_combined), f)
    with open(f"per_structure_h3_rrf_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h3_rrf), f)
    
    # Hits@10
    with open(f"per_structure_h10_1_{dataset}_{model_name_1}.pkl", "wb") as f:
        p.dump(dict(per_structure_h10_1), f)
    with open(f"per_structure_h10_2_{dataset}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h10_2), f)
    with open(f"per_structure_h10_combined_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h10_combined), f)
    with open(f"per_structure_h10_rrf_{dataset}_{model_name_1}_{model_name_2}.pkl", "wb") as f:
        p.dump(dict(per_structure_h10_rrf), f)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model_1", choices=["relax", "qto", "cone", "ultra"], default="relax")
    parser.add_argument("--model_2", choices=["relax", "qto", "cone", "ultra"], default="qto")
    parser.add_argument("--dataset", choices=["FB15k237+H", "NELL995+H", "ICEWS18+H"], default="FB15k237+H")
    parser.add_argument("--input_1", choices=["scores", "unfiltered_ranks"], default="scores", type=str,
                        help="Type of input for model 1: 'scores' or 'unfiltered_ranks'")
    parser.add_argument("--input_2", choices=["scores", "unfiltered_ranks"], default="scores", type=str,
                        help="Type of input for model 2: 'scores' or 'unfiltered_ranks'")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    main(args)
