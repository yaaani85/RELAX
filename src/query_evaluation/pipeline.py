from query_evaluation.evaluation import Evaluator, Metrics, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker, Scores
from query_evaluation.dataset import QEDataset

from gqs.sample import Sample
from gqs.loader import get_query_datasets, get_query_data_loaders, QueryGraphBatch
from gqs.query_representation.torch import TorchQuery


def execute_pipeline(dataset: QEDataset) -> None:

    queries, information = get_query_data_loaders(dataset, [],[],[Sample("*", "*")])
    queries = queries['test']
    metric_aggregator = RankingMetricAggregator()
    ranker = FrequencyRanker(dataset)
    
    print("ranks", ranker)

    evaluator = Evaluator()

    for query in queries:

        print(type(query))

        assert isinstance(query, QueryGraphBatch)
        # TODO BatchProcessing
        scores: Scores = ranker.rank(query)
        print("scores", scores)
        metrics: Metrics = evaluator.evaluate(scores, query.hard_targets)
        print('metcis', metrics)
        # metric_aggregator.process_scores_(metrics)
        print("done")

    metric_aggregator.finalize()

if __name__ == '__main__':
    
    
    dataset: QEDataset = QEDataset("harrypotterdev")
    execute_pipeline(dataset)

