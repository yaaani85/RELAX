from query_evaluation.evaluation import Metrics, RankingMetricAggregator
from query_evaluation.ranker import OutDegreeRanker, InDegreeRanker
from query_evaluation.dataset import QEDataset
from gqs.loader import QueryGraphBatch
from pathlib import Path

import torch


def execute_pipeline(dataset: QEDataset) -> Metrics:

    # TODO fix which type of ranker is called.
    frequency_ranker = InDegreeRanker(dataset)
    metric_aggregator = RankingMetricAggregator()

    for query_batch in dataset.test_queries():

        assert isinstance(query_batch, QueryGraphBatch)

        scores: torch.Tensor = frequency_ranker.rank(query_batch)

        metric_aggregator.average = "micro"

        metric_aggregator.process_scores_(
            scores=scores,
            hard_targets=query_batch.hard_targets,
            easy_targets=query_batch.easy_targets)

    metrics: Metrics = metric_aggregator.finalize()
    print(metrics)
    return metrics


if __name__ == "__main__":
    dataset: QEDataset = QEDataset("fb", Path("/home/yaaani85/Documents/projects/query_evaluation/datasets/"))
    metrics: Metrics = execute_pipeline(dataset)
