import click
import os

from query_evaluation.engine import QueryEvaluationEngine
from query_evaluation.dataset import QEDataset
from query_evaluation.custom_types import RankerType
from query_evaluation.factory import get_ranker
from query_evaluation.utils import save_results_to_file
from dotenv import load_dotenv

@click.group(context_settings={'show_default': True})
def main() -> None:
    """The main entry point."""
    load_dotenv()

@main.command(help="Evaluate a query answering dataset")
@click.option(
    "--ranker",
    type=click.Choice([r.value for r in RankerType]),
    help="The ranker(s) to use for evaluation. If not specified, all rankers will be used.",
    multiple=True,
    default=[r.value for r in RankerType],
    show_default=False,
)
@click.option(
    "--dataset",
    type=str,
    required=True,
    help="Path to the datasets directory",
)
@click.option(
    "--output-file-path",
    type=str,
    default="results.json",
    help="Path to save the evaluation results",
    show_default=True,
)
def evaluate(dataset: str, ranker: tuple[str, ...], output_file_path: str) -> None:
    """Evaluate a query answering dataset"""
    repository_id = os.getenv("DEFAULT_REPOSITORY_ID", "harrypotterdev")
    
    print(f"Evaluating dataset: {dataset}")
    qe_dataset: QEDataset = QEDataset(dataset)
    
    # Initialize all requested rankers
    rankers = [get_ranker(RankerType(r), qe_dataset, repository_id) for r in ranker]
    
    # Create and run evaluation engine
    engine = QueryEvaluationEngine(qe_dataset, rankers)
    metrics = engine.evaluate()
    
    save_results_to_file(metrics, output_file_path)