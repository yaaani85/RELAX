import click

from query_evaluation.pipeline import execute_pipeline

from query_evaluation.dataset import QEDataset
from pathlib import Path

option_dataset = click.option(
    "--dataset",
    type=str,
    help="The name of the dataset, this name will also be used for the folder and as a prefix in the database. Must match [_a-z]+",
    required=True,
    #    callback=validate_dataset_name,
)


@click.group(context_settings={'show_default': True})
def main() -> None:
    """The main entry point."""
    

@main.command(help="Initialize the dataset with RDF data")
@option_dataset
def evaluate(dataset: str) -> None:
    """Evaluate a query answering dataset"""

    qe_dataset : QEDataset = QEDataset(dataset)

    execute_pipeline(qe_dataset)
