from query_evaluation.evaluation import Metrics, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker
from query_evaluation.dataset import QEDataset
from typing import Mapping 
from gqs.loader import QueryGraphBatch
from gqs.query_representation.torch import TorchQuery
from gqs.import_ import KGReasoning_to_zero_qual_queries_dataset
from pathlib import Path

# def KGReasoning_to_zero_qual_queries_dataset(import_source: pathlib.Path, dataset: Dataset) -> None:

import torch

def execute_pipeline(dataset: QEDataset) -> None:
    
    # TODO fix which type of ranker is called. 

    frequency_ranker = FrequencyRanker(dataset)


    metric_aggregator = RankingMetricAggregator()
    print("test")
    for query_batch in dataset.test_queries():
        assert isinstance(query_batch, QueryGraphBatch)

        scores: torch.Tensor = frequency_ranker.rank(query_batch)

        # TODO Right now only hard targets, should be a variable.  
        targets = query_batch.hard_targets

        metric_aggregator.process_scores_(scores, targets)




    ranking_aggregator_results: Mapping[str, float] = metric_aggregator.finalize() 
    metrics: Metrics = Metrics(ranking_aggregator_results)
    #TODO Add print to file - print options here 
    metrics.print_results()
