from abc import ABC, abstractmethod
from gqs.query_represenation.torch import TorchQuery
from query_evaluation.dataset import QEDataset

# #TODO merge with Frequency branch: Frequency --> Ranker


class Ranking:
    pass


class Ranker(ABC):

    @abstractmethod
    def rank(self, query: TorchQuery) -> Ranking:
        pass


class FrequencyRanker(Ranker):

    def __init__(self, dataset: QEDataset) -> None:
        super().__init__()

    def rank(self, query: TorchQuery) -> Ranking:
        return Ranking()


#     def _get_frequency(self, query: TorchQuery)-> Ranking:
#         print(query)
#         print(query.edge_type)
#         if query.edge_type == "1p":
#             return self._get_1p_freqs()

#         elif query.edge_type == "1n":
#             return self._get_ni_freqs(n=1)

#         elif query.edge_type == "2n":
#             return self._get_ni_freqs(n=1)

#         elif query.edge_type == "3n":
#             return self._get_ni_freqs(n=1)

#         else:
#             raise NotImplementedError()

#     def rank(self, query: TorchQuery)-> Ranking:
#         #TODO allow for other methods than frequency, think about design
#         return self._get_frequency(query)


# class FrequencyRanker():
#     pass

#     @abstractmethod
#     def rank(self, query: TorchQuery) -> Ranking:
#         pass
