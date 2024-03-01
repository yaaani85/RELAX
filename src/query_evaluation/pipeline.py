from query_evaluation.evaluation import Evaluator, Metrics, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker, Scores
from query_evaluation.dataset import QEDataset

from gqs.sample import Sample
from gqs.loader import get_query_datasets, get_query_data_loaders, QueryGraphBatch
from gqs.query_representation.torch import TorchQuery

def pretty_print_results(results: dict[str,float]) -> None:
    print_dict = {"optimistic":{},"realistic":{},"pessimistic":{}}
    max_length = 0
    for key, value in results.items():
        experiment_name, metric = key.split(".")
        print_dict[experiment_name][metric] = value
        max_length = max(max_length, len(metric))
    
    for experiment_name, experiment_set in print_dict.items():
        print(experiment_name + ":")
        for metric, value in experiment_set.items():
            padding = " " * (max_length - len(metric))
            print(f"\t{metric}{padding} = {value}")

def execute_pipeline(dataset: QEDataset) -> None:

    queries, information = get_query_data_loaders(dataset, [],[],[Sample("*", "*")])
    queries = queries['test']
    ranker = FrequencyRanker(dataset)

    evaluator = Evaluator()

    for i, query_batch in enumerate(queries):
        assert isinstance(query_batch, QueryGraphBatch)
        # TODO BatchProcessing
        scores: Scores = ranker.rank(query_batch)
        
        # TODO Right now we just superficially repeat the scores to match the hard targets, this is only possbile for the simple frequency ranker
        evaluator.evaluate(query_batch.hard_targets, scores.scores.repeat(query_batch.hard_targets[0].max()+1, 1))
    result = evaluator.ranking_aggregator.finalize()
    pretty_print_results(result)

if __name__ == '__main__':
    
    # The data (mapping, queries, splits) should be stored in ../../datasets/hp/
    dataset: QEDataset = QEDataset("hp")
    execute_pipeline(dataset)

