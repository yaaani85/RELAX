from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from enum import Enum
import torch
from query_evaluation.dataset import QEDataset
from query_evaluation.graph.graph import HashVertexGraph
from query_evaluation.triple_store import TripleStore
from gqs.loader import QueryGraphBatch
from gqs.query_representation.torch import TorchQuery
from gqs.mapping import RelationMapper, EntityMapper
from typing import Dict, Any, List, Optional
import requests
from urllib.parse import quote
from rdflib import Graph
from pathlib import Path

class Ranker(ABC):
    """Base class for query ranking implementations.
    
    Args:
        dataset (QEDataset): The dataset containing entity and relation mappings
        triple_store (TripleStore, optional): Triple store for query execution
    """
    def __init__(self, dataset: QEDataset, triple_store: Optional[TripleStore] = None) -> None:
        self.dataset = dataset
        self.triple_store = triple_store

    @abstractmethod
    def rank(self, query: TorchQuery) -> torch.Tensor:
        """Rank entities based on the given query.
        
        Args:
            query (TorchQuery): The query to rank entities for
            
        Returns:
            torch.Tensor: Scores for each entity in the dataset
        """
        pass

    def rank_batch(self, queries: List[TorchQuery]) -> torch.Tensor:
        return torch.stack([self.rank(query) for query in queries])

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


class BaseFrequencyRanker(Ranker, ABC):
    """Abstract base class for frequency-based rankers to reduce code duplication"""
    def __init__(self, dataset: QEDataset, triple_store: TripleStore = None) -> None:
        super().__init__(dataset, triple_store)
        self.graph: HashVertexGraph[int, int] = self._convert_graph(dataset)
        self._frequencies = self._calculate_frequencies()
    
    def _convert_graph(self, dataset: QEDataset) -> HashVertexGraph[int, int]:
        return convertRDF_to_ID_graph(
            dataset.train_and_validation_graph,
            dataset.entity_mapper,
            dataset.relation_mapper
        )
    
    @abstractmethod
    def _calculate_frequencies(self) -> torch.Tensor:
        pass

class InDegreeRanker(BaseFrequencyRanker):
    def _calculate_frequencies(self) -> torch.Tensor:
        frequencies = torch.zeros((self.dataset.entity_mapper.number_of_real_entities()))
        for s in self.graph.get_vertices():
            for _, o in self.graph.iterate_outgoing_edges_label_and_target(s):
                frequencies[o] += 1
        return frequencies / self.graph.get_total_number_of_edges()

    def rank(self, query: TorchQuery) -> torch.Tensor:
        return self._frequencies

class OutDegreeRanker(BaseFrequencyRanker):
    def _calculate_frequencies(self) -> torch.Tensor:
        frequencies = torch.zeros((self.dataset.entity_mapper.number_of_real_entities()))
        for s in self.graph.get_vertices():
            for _, o in self.graph.iterate_outgoing_edges_label_and_target(s):
                frequencies[s] += 1
        return frequencies / self.graph.get_total_number_of_edges()

    def rank(self, query: TorchQuery) -> torch.Tensor:
        return self._frequencies

class IndegreeGivenRelationRanker(Ranker):
    def __init__(self, dataset: QEDataset, triple_store: TripleStore = None) -> None:
        super().__init__(dataset, triple_store)
        self.num_entities = dataset.entity_mapper.number_of_real_entities()
        self.num_relations = dataset.relation_mapper.number_of_relation_types()

        RDF_graph: HashVertexGraph[str,
                                   str] = dataset.train_and_validation_graph
        graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        self.frequencies_given_relation: torch.Tensor = torch.zeros((self.num_relations, self.num_entities))
        number_of_facts_per_type: dict[int, int] = {r: 0 for r in range(self.num_relations)}

        for s in graph.get_vertices():
            for p, o in graph.iterate_outgoing_edges_label_and_target(s):
                self.frequencies_given_relation[p][o] += 1
                number_of_facts_per_type[p] += 1

        for p, number_of_facts in number_of_facts_per_type.items():
            self.frequencies_given_relation[p] /= number_of_facts

    def rank(self, query: TorchQuery) -> torch.Tensor:

        scores_per_relation: list[int] = []
        # only loop trough the tails, and check if they are a target.
        for edge_id, tail in enumerate(query.edge_index[1]):
            if self.dataset.entity_mapper.is_entity_target(int(tail.item())):

                edge_type = int(query.edge_type[edge_id].item())
                scores_per_relation.append(self.frequencies_given_relation[edge_type].unsqueeze(1))

        scores = torch.cat(scores_per_relation, dim=1).mean(dim=1)
        return scores

class RelaxedAnchorRanker(Ranker):
    def __init__(self, dataset: QEDataset, triple_store: TripleStore) -> None:
        if triple_store is None:
            raise ValueError("RelaxedAnchorRanker requires a triple store")
        super().__init__(dataset, triple_store)
        
    def _build_relaxed_sparql_query(self, query: TorchQuery) -> str:
        """Builds SPARQL query using a two-pass approach:
        1. First pass: Identify anchors and structure
        2. Second pass: Build query with appropriate variable naming
        """
        edge_index = query.edge_index
        edge_types = query.edge_type
        
        # First pass: Identify anchors and query structure
        anchors = []  # List of (edge_idx, node_id) for anchor nodes
        variables = set()  # Set of variable node IDs
        target_edges = []  # List of edge indices that lead to target
        
        for i in range(query.get_number_of_triples()):
            subj = edge_index[0, i].item()
            obj = edge_index[1, i].item()
            
            # Track anchors (non-variable source nodes)
            if not self.dataset.entity_mapper.is_entity_variable(subj):
                anchors.append((i, subj))
                
            # Track variables
            if self.dataset.entity_mapper.is_entity_variable(subj):
                variables.add(subj)
            if self.dataset.entity_mapper.is_entity_variable(obj):
                variables.add(obj)
                
            # Track target edges
            if self.dataset.entity_mapper.is_entity_target(obj):
                target_edges.append(i)
        
        # Determine query type based on structure
        num_anchors = len(anchors)
        num_targets = len(target_edges)
        
        # Start building query
        if num_anchors > 1:
            # Intersection query (2i, 3i, etc)
            agg_expr = " + ".join(f"COUNT(DISTINCT ?a{i})" for i in range(num_anchors))
            sparql = f"SELECT ?t ({agg_expr} as ?count) WHERE {{\n"
        else:
            # Path query (1p, 2p, 3p)
            sparql = "SELECT ?t (COUNT(DISTINCT ?a) as ?count) WHERE {{\n"
        
        # Second pass: Build triple patterns with proper variable naming
        anchor_vars = {}  # Map anchor edges to their variable names
        var_names = {}   # Map variable IDs to their names
        
        # Assign anchor variables
        for idx, (edge_idx, anchor_id) in enumerate(anchors):
            anchor_vars[edge_idx] = f"?a{idx}" if num_anchors > 1 else "?a"
        
        # Build triple patterns
        for i in range(query.get_number_of_triples()):
            subj = edge_index[0, i].item()
            obj = edge_index[1, i].item()
            rel = edge_types[i].item()
            rel_uri = f"<{self.dataset.relation_mapper.inverse_lookup(rel)}>"
            
            # Handle subject
            if i in anchor_vars:
                subj_var = anchor_vars[i]
            else:
                if subj not in var_names:
                    var_names[subj] = f"?v{len(var_names)}"
                subj_var = var_names[subj]
            
            # Handle object
            if self.dataset.entity_mapper.is_entity_target(obj):
                obj_var = "?t"
            elif self.dataset.entity_mapper.is_entity_variable(obj):
                if obj not in var_names:
                    var_names[obj] = f"?v{len(var_names)}"
                obj_var = var_names[obj]
            else:
                obj_uri = f"<{self.dataset.entity_mapper.inverse_lookup(obj)}>"
                obj_var = obj_uri
            
            sparql += f"  {subj_var} {rel_uri} {obj_var} .\n"
        
        sparql += "}}\nGROUP BY ?t\nORDER BY DESC(?count)"
        
        return sparql
    
    def rank(self, query: TorchQuery) -> torch.Tensor:
        # Convert TorchQuery to SPARQL with relaxed anchors and aggregation
        sparql_query = self._build_relaxed_sparql_query(query)
        
        # Execute SPARQL query using triple store
        results = self.triple_store.execute_query(sparql_query)
        
        # Initialize scores tensor
        scores = torch.zeros(self.dataset.entity_mapper.number_of_real_entities())
        
        # Process pre-aggregated results
        for binding in results.get("results", {}).get("bindings", []):
            entity = binding.get("t", {}).get("value")  # Using ?t as target variable
            count = float(binding.get("count", {}).get("value", 0))
            print("count", count)
            if entity:
                entity_id = self.dataset.entity_mapper.lookup(entity)
                scores[entity_id] = count
        
        # Normalize scores
        if torch.sum(scores) > 0:
            scores = scores / torch.sum(scores)
            
        return scores

