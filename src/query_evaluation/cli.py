import click
from query_evaluation.pipeline import execute_pipeline

from query_evaluation.dataset import QEDataset


option_dataset = click.option(
    "--dataset",
    type=QEDataset,
    help="The name of the dataset, this name will also be used for the folder and as a prefix in the database. Must match [_a-z]+",
    required=True,
    #    callback=validate_dataset_name,
)


@click.group(context_settings={'show_default': True})
def main() -> None:
    """The main entry point."""


@main.command(help="Initialize the dataset with RDF data")
@option_dataset
def evaluate(dataset: QEDataset) -> None:
    """Evaluate a query answering dataset"""
    execute_pipeline(dataset)
