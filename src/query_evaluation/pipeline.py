from query_evaluation.evaluation import Metrics, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker, TypedFrequencyRanker
from query_evaluation.dataset import QEDataset
from typing import Mapping
from gqs.loader import QueryGraphBatch
from gqs.query_representation.torch import TorchQuery
from gqs.import_ import KGReasoning_to_zero_qual_queries_dataset
from pathlib import Path
from query_evaluation.test_metrics import make_metrics_test, index_target_to_sets, scores_index_to_sets

# def KGReasoning_to_zero_qual_queries_dataset(import_source: pathlib.Path, dataset: Dataset) -> None:

import torch


def execute_pipeline(dataset: QEDataset) -> None:

    # TODO fix which type of ranker is called.
    frequency_ranker = FrequencyRanker(dataset)
    # frequency_ranker = TypedFrequencyRanker(dataset)
    metric_aggregator = RankingMetricAggregator()

    frequency_ranker = FrequencyRanker(dataset)
    metric_aggregator = RankingMetricAggregator()
    ########## TEST CODE ##########
    indices = []
    targets_only = []
    new_index = 0
    the_one_score = None
    ###############################
    for query_batch in dataset.test_queries():
        assert isinstance(query_batch, QueryGraphBatch)

        print("Edge index:")
        print(query_batch.edge_index)
        print("\nEdge type:")
        print(query_batch.edge_type)
        print("\nEasy Targets:")
        print(query_batch.easy_targets)
        print("\nHard Targets:")
        print(query_batch.hard_targets)

        scores: torch.Tensor = frequency_ranker.rank(query_batch)

        print("\nRanking:")
        print(scores)

        # TODO Right now only hard targets, should be a variable.
        targets = query_batch.hard_targets
        ########## TEST CODE ##########
        if the_one_score is None:
            the_one_score = scores[0]
        indices += (targets[0] + new_index).tolist()
        new_index += targets[0].max().item() + 1
        targets_only += targets[1].tolist()
        ###############################

        metric_aggregator.average = "micro"

        metric_aggregator.process_scores_(scores, targets)

    ########## TEST CODE ##########
    targets_list = index_target_to_sets(indices, targets_only)
    sorted_scores, sorted_indices = the_one_score.sort()
    ranking = scores_index_to_sets(sorted_scores.tolist(), sorted_indices.tolist())

    average = "macro"
    print("MACRO TEST START")
    make_metrics_test(average, targets_list, ranking)
    print("MACRO TEST END")

    average = "micro"
    print("MICRO TEST START")
    make_metrics_test(average, targets_list, ranking)
    print("MICRO TEST END")
    ###############################
    ranking_aggregator_results: Mapping[str, float] = metric_aggregator.finalize()
    metrics: Metrics = Metrics(ranking_aggregator_results)
    # TODO Add print to file - print options here
    metrics.print_results()


if __name__ == "__main__":
    dataset: QEDataset = QEDataset("hp")
    execute_pipeline(dataset)

# / main
# fun frequency
# run type frequency
