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
import logging
import torch


class QueryEvaluationEngine:
    def __init__(self, dataset: QEDataset, rankers: List[Ranker], max_queries: int = None):
        self.test_queries = dataset.test_queries
        self.max_queries = max_queries or len(self.test_queries)  # Use all queries if max_queries is None
        self.rankers = rankers
        self.metric_aggregators = {
            ranker.__class__.__name__: RankingMetricAggregator()
            for ranker in rankers
        }

    def evaluate(self) -> Dict[str, Metrics]:
        """Execute the evaluation pipeline for all rankers."""
        for query_idx, query in tqdm(
            enumerate(self.test_queries), 
            desc="Evaluating queries",
            total=min(self.max_queries, len(self.test_queries))
        ):
            if query_idx >= self.max_queries:
                break
            try:
                self._process_query(query)
            except TimeoutError as e:
                logging.warning(f"Timeout occurred while processing query {query_idx, query.edge_index, query.edge_type}: {e}")
                continue
        return self._finalize_results()
    
    def _process_query(self, query: QueryGraphBatch) -> None:
        """Process a single query for all rankers."""
        for ranker in self.rankers:

            scores = ranker.rank(query)
            aggregator = self.metric_aggregators[ranker.__class__.__name__]
            aggregator.average = "micro"
            aggregator.process_scores_(
                scores=scores.unsqueeze(0),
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

    # Configure logging based on environment variable
    log_level = os.getenv('LOG_LEVEL', 'INFO').upper()
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    # Get repository ID from environment variable, fallback to harrypotterdev if not set
    repository_id = os.getenv("GRAPH_DB_REPO_ID", "harrypotterdev")
    print(f"Using repository ID: {repository_id}")
    dataset = QEDataset(repository_id, Path("../../datasets/"))
    rankers = [get_ranker(RankerType.RELAXED_ANCHOR, dataset, repository_id)]
    engine = QueryEvaluationEngine(dataset, rankers)
    metrics = engine.evaluate()
