from query_evaluation.evaluation import Metrics, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker
from query_evaluation.dataset import QEDataset
from typing import Mapping 
from gqs.sample import Sample
from gqs.loader import get_query_datasets, get_query_data_loaders, QueryGraphBatch
from gqs.query_representation.torch import TorchQuery


import torch

def execute_pipeline(dataset: QEDataset) -> None:
    print(dataset)
    
    # scores = Scores()
    frequency_ranker = FrequencyRanker(dataset)
    metric_aggregator = RankingMetricAggregator()


    #TODO current pipeline does not scale to multiple rankers, ideally collect scores per batch put them in scores class. 
    #Finalise after loop

    for query_batch in dataset.test_queries:

        assert isinstance(query_batch, QueryGraphBatch)

        # TODO this method does not do anything, freq are already calculated but for more complex rankers
        scores: torch.Tensor = frequency_ranker.rank(query_batch)
        # scores[query_id] 

        #(batch, entities)
        # TODO Right now we just superficially repeat the scores to match the hard targets, this is only possbile for the simple frequency ranker
        targets = query_batch.hard_targets

        metric_aggregator.process_scores_(scores, targets)


    ranking_aggregator_results: Mapping[str, float] = metric_aggregator.finalize() 

    metrics: Metrics = Metrics(ranking_aggregator_results)

    #TODO Add print to file - print options here 
    metrics.print_results()




#/ main 
# fun frequency
# run type frequency
    
