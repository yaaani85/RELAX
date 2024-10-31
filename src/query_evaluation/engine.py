from typing import List, Dict
from query_evaluation.evaluation import Metrics, RankingMetricAggregator
from query_evaluation.ranker import Ranker
from query_evaluation.custom_types import RankerType
from query_evaluation.factory import get_ranker
from query_evaluation.dataset import QEDataset
from gqs.loader import QueryGraphBatch
from pathlib import Path
import os
from dotenv import load_dotenv
from tqdm import tqdm


class QueryEvaluationEngine:
    def __init__(self, dataset: QEDataset, rankers: List[Ranker]):
        self.test_queries = dataset.test_queries
        self.rankers = rankers
        self.metric_aggregators = {
            ranker.__class__.__name__: RankingMetricAggregator() 
            for ranker in rankers
        }

    def evaluate(self) -> Dict[str, Metrics]:
        """Execute the evaluation pipeline for all rankers."""
        for query in tqdm(self.test_queries, desc="Evaluating queries"):
            self._process_query(query)
        return self._finalize_results()

    def _process_query(self, query: QueryGraphBatch) -> None:
        """Process a single query for all rankers."""
        for ranker in self.rankers:
            scores = ranker.rank(query).unsqueeze(0)
            aggregator = self.metric_aggregators[ranker.__class__.__name__]
            aggregator.average = "micro"
            aggregator.process_scores_(
                scores=scores,
                hard_targets=query.hard_targets.unsqueeze(0),
                easy_targets=query.easy_targets.unsqueeze(0)
            )

    def _finalize_results(self) -> Dict[str, Metrics]:
        """Compute final metrics for all rankers."""
        results = {}
        for ranker_name, aggregator in self.metric_aggregators.items():
            metrics: Metrics = aggregator.finalize()
            print(f"\nResults for {ranker_name}:")
            print(metrics)
            results[ranker_name] = metrics
        return results


if __name__ == "__main__":
    # For quick testing without CLI

    # Load environment variables
    load_dotenv()
    
    # Get repository ID from environment variable, fallback to harrypotterdev if not set
    repository_id = os.getenv("GRAPH_DB_REPO_ID", "harrypotterdev")
    print(f"Using repository ID: {repository_id}")
    dataset = QEDataset(repository_id, Path("../../datasets/"))
    rankers = [get_ranker(RankerType.RELAXED_ANCHOR, dataset, repository_id)]
    engine = QueryEvaluationEngine(dataset, rankers)
    metrics = engine.evaluate()
