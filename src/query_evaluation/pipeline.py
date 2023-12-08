from query_evaluation.evaluation import Evaluator, RankingMetricAggregator
from query_evaluation.ranker import FrequencyRanker
from query_evaluation.dataset import QEDataset
from torch.utils.data import DataLoader
from gqs.query_represenation.torch import TorchQuery


def execute_pipeline(dataset: QEDataset) -> None:
    loader = DataLoader(dataset.test_queries, batch_size=1)

    score_aggregator = RankingMetricAggregator()
    ranker = FrequencyRanker(dataset)

    evaluator = Evaluator()

    for query in loader:
        assert isinstance(query, TorchQuery)
        # TODO BatchProcessing
        ranking = ranker.rank(query)

        score = evaluator.evaluate(query, ranking)

        score_aggregator.process_score(score)

    score_aggregator.finalize()
