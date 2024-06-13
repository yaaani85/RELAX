from typing import Optional
from gqs.dataset import Dataset as GQSDataset
from torch.utils.data.dataloader import DataLoader
# TODO either make "qet_query_dataset" class method of QEDataset or staticmethod at QQSDataset
from query_evaluation.graph.load import loadTripleFile_non_robust
from gqs.loader import get_query_data_loaders, QueryGraphBatch
from gqs.sample import Sample
from query_evaluation.graph.graph import HashVertexGraph

__ALL__ = ["QEDataset"]


class QEDataset(GQSDataset):
    """QueryEvaluation Dataset inherits (and assumes) a QQS dataset, please
        see https://github.com/miselico/graph_query_sampler/
       Starting from this GQSDatasets it then creates
    """

    def __init__(self, dataset_name: str):
        super().__init__(dataset_name)

    @property
    def train_and_validation_graph(self) -> HashVertexGraph[str, str]:
        with open(self.train_split_location()) as train:
            with open(self.validation_split_location()) as valid:
                train_and_validation_graph: HashVertexGraph[str, str] = loadTripleFile_non_robust([train, valid])
                return train_and_validation_graph

    # @property
    def test_queries(self, sample: Optional[Sample] = None) -> DataLoader[QueryGraphBatch]:
        sample = sample or Sample("**", "*")
        query_set, _ = get_query_data_loaders(self, [], [], [sample])
        test_queries: DataLoader[QueryGraphBatch] = query_set["test"]
        print("type", test_queries)
        return test_queries
