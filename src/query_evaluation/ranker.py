from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from enum import Enum
import torch
from query_evaluation.dataset import QEDataset
from query_evaluation.graph.graph import HashVertexGraph

from gqs.loader import QueryGraphBatch
from gqs.mapping import RelationMapper, EntityMapper

# TODO Ive removed this class does not do anything, might be needed for multiple rankers.
# class Scores:

#     def __init__():
#         scores = defaultdict()

#     def add(self, scores: torch.Tensor, scores_key: str) -> None:

#         self.scores[scores_key] = scores


class Ranker(ABC):

    @abstractmethod
    def rank(self, query_batch: QueryGraphBatch) -> torch.Tensor:
        pass


# RankType = Literal["optimistic", "realistic", "pessimistic"]
# RANK_OPTIMISTIC: RankType = "optimistic"
# RANK_REALISTIC: RankType = "realistic"
# RANK_PESSIMISTIC: RankType = "pessimistic"


class RankType(Enum):
    RANK_OPTIMISTIC = ("optimistic")
    RANK_PESSIMISTIC = ("pessimistic")
    RANK_REALISTIC = ("realistic")

    def __init__(self, string_rep: str) -> None:
        super().__init__()
        self.string_rep = string_rep

    def __str__(self) -> str:
        return self.string_rep


# RANK_TYPES = (Rank.RANK_OPTIMISTIC, Rank.RANK_PESSIMISTIC, Rank.RANK_REALISTIC)


def convertRDF_to_ID_graph(rdf_graph: HashVertexGraph[str, str],
                           e2id: EntityMapper, r2id: RelationMapper) -> HashVertexGraph[int, int]:

    converted: HashVertexGraph[int, int] = HashVertexGraph()
    print("CONVERTRDF")

    for s in rdf_graph.get_vertices():
        converted.add_vertex(e2id.lookup(s))

    for s in rdf_graph.get_vertices():
        for p, o in rdf_graph.iterate_outgoing_edges_label_and_target(s):
            s_id = e2id.lookup(s)
            p_id = r2id.lookup(p)
            o_id = e2id.lookup(o)
            converted.add_edge(s_id, o_id, p_id)
    return converted


class InDegreeRanker(Ranker):
    def __init__(self, dataset: QEDataset) -> None:
        RDF_graph: HashVertexGraph[str,
                                   str] = dataset.train_and_validation_graph
        self.graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        frequencies = torch.zeros(
            (dataset.entity_mapper.number_of_real_entities()))
        for s in self.graph.get_vertices():
            for _, o in self.graph.iterate_outgoing_edges_label_and_target(s):
                # in_degrees.update([o])
                frequencies[o] += 1

        self._frequencies = frequencies / self.graph.get_total_number_of_edges()

    def rank(self, query_batch: QueryGraphBatch) -> torch.Tensor:
        # Frequency does not depend on the query, we simply take the batch_size and repeat the frequencies
        ranks: torch.Tensor = self._frequencies.repeat(
            len(query_batch.query_diameter), 1)
        return ranks

class OutDegreeRanker(Ranker):
    def __init__(self, dataset: QEDataset) -> None:
        RDF_graph: HashVertexGraph[str,
                                   str] = dataset.train_and_validation_graph
        self.graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        frequencies = torch.zeros(
            (dataset.entity_mapper.number_of_real_entities()))
        for s in self.graph.get_vertices():
            for _, o in self.graph.iterate_outgoing_edges_label_and_target(s):
                # in_degrees.update([o])
                frequencies[s] += 1

        self._frequencies = frequencies / self.graph.get_total_number_of_edges()

    def rank(self, query_batch: QueryGraphBatch) -> torch.Tensor:
        # Frequency does not depend on the query, we simply take the batch_size and repeat the frequencies
        ranks: torch.Tensor = self._frequencies.repeat(
            len(query_batch.query_diameter), 1)
        return ranks

class TypedFrequencyRanker(Ranker):
    def __init__(self, dataset: QEDataset) -> None:
        self.dataset = dataset
        self.num_entities = dataset.entity_mapper.number_of_real_entities()
        RDF_graph: HashVertexGraph[str,
                                   str] = dataset.train_and_validation_graph
        graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        in_degrees_per_type: defaultdict[int, Counter[int]] = defaultdict()

        for s in graph.get_vertices():
            for p, o in graph.iterate_outgoing_edges_label_and_target(s):
                if p not in in_degrees_per_type.keys():
                    in_degrees_per_type[p] = Counter()
                in_degrees_per_type[p].update([o])

        self.frequencies: dict[int, torch.Tensor] = dict()
        for p, in_degrees in in_degrees_per_type.items():
            frequency = torch.zeros((self.num_entities))
            for entity_id, entity_in_degree in in_degrees.items():
                frequency[entity_id] = entity_in_degree
            self.frequencies[p] = frequency

    def rank(self, query_batch: QueryGraphBatch) -> torch.Tensor:
        # TODO test  this one almost finished.
        scores = torch.empty(
            len(query_batch.query_diameter), self.num_entities)
        relevant_types: list[int] = []
        offset = 0
        for query_id, diameter in enumerate(query_batch.query_diameter):
            # in the other branch, this was fixed to:
            # for edge_id, s_o in enumerate(query_batch.edge_index[offset:offset + 2]):
            for edge_id, s_o in enumerate(query_batch.edge_index[offset:offset + diameter]):
                if self.dataset.entity_mapper.is_entity_target(int(s_o[1].item())):
                    edge_type = int(query_batch.edge_type[edge_id].item())
                    relevant_types.append(edge_type)

            # now we have all relevant types we rank the nodes having all on top,
            # then the ones having all but one and so on. within these groups we sort by sum of frequency
            entities = self.dataset.entity_mapper.number_of_real_entities()
            total_score = torch.zeros((entities))
            for rel in relevant_types:
                score_for_rel = self.frequencies[rel]
                offsets = entities * (score_for_rel > 0)
                assert isinstance(offsets, torch.Tensor)
                total_score += offsets
                total_score = total_score + score_for_rel
            # We need to invert the numbers to get the right ordering, but some will have remained zero, so we add one first
            total_score_shifted = total_score + 1

            offset += diameter

            scores[query_id] = 1 / total_score_shifted
        return scores
