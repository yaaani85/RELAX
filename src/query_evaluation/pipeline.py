from query_evaluation.evaluation import Evaluator, Metrics, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker, Scores
from query_evaluation.dataset import QEDataset
from torch.utils.data import DataLoader
from gqs.query_representation.torch import TorchQuery


def execute_pipeline(dataset: QEDataset) -> None:
    loader = DataLoader(dataset.test_queries, batch_size=1)

    metric_aggregator = RankingMetricAggregator()
    ranker = FrequencyRanker(dataset)

    evaluator = Evaluator()

    for query in loader:
        assert isinstance(query, TorchQuery)
        # TODO BatchProcessing
        scores: Scores = ranker.rank(query)

        metrics: Metrics = evaluator.evaluate(query, scores)

        metric_aggregator.process_score(metrics)

    metric_aggregator.finalize()
