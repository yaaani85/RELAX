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
import logging
from query_evaluation.triple_store import TripleStoreException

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

        RDF_graph: HashVertexGraph[str, str] = dataset.train_and_validation_graph
        graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        # Initialize both indegree and outdegree frequencies
        self.frequencies_given_relation: torch.Tensor = torch.zeros((self.num_relations, self.num_entities))
        self.outdegree_frequencies_given_relation: torch.Tensor = torch.zeros((self.num_relations, self.num_entities))
        number_of_facts_per_type: dict[int, int] = {r: 0 for r in range(self.num_relations)}

        # Calculate both frequencies in one pass
        for s in graph.get_vertices():
            for p, o in graph.iterate_outgoing_edges_label_and_target(s):
                self.frequencies_given_relation[p][o] += 1      # indegree
                self.outdegree_frequencies_given_relation[p][s] += 1  # outdegree
                number_of_facts_per_type[p] += 1

        # Normalize both frequencies
        for p, number_of_facts in number_of_facts_per_type.items():
            self.frequencies_given_relation[p] /= number_of_facts
            self.outdegree_frequencies_given_relation[p] /= number_of_facts

    def rank(self, query: TorchQuery) -> torch.Tensor:
        scores_per_relation: list[torch.Tensor] = []
        
        # Check both subjects and objects for targets
        for edge_id in range(len(query.edge_type)):
            subj = query.edge_index[0, edge_id].item()
            obj = query.edge_index[1, edge_id].item()
            edge_type = int(query.edge_type[edge_id].item())
            
            # If target is subject
            if self.dataset.entity_mapper.is_entity_target(subj):
                scores_per_relation.append(self.outdegree_frequencies_given_relation[edge_type].unsqueeze(1))
                
            # If target is object
            if self.dataset.entity_mapper.is_entity_target(obj):
                scores_per_relation.append(self.frequencies_given_relation[edge_type].unsqueeze(1))
        
        if not scores_per_relation:
            return torch.ones(self.num_entities) / self.num_entities
            
        scores = torch.cat(scores_per_relation, dim=1).prod(dim=1)
        return scores

class RelaxedAnchorRanker:
    def __init__(self, dataset: QEDataset, triple_store: TripleStore):
        self.dataset = dataset
        self.triple_store = triple_store

    # Public methods first
    def rank(self, query: TorchQuery) -> torch.Tensor:
        # Get query type and SPARQL query
        sparql_query = self._build_relaxed_sparql_query(query)
      
        # Execute SPARQL query with query type for logging
        try:
            results = self.triple_store.execute_query(sparql_query)
        except TripleStoreException as e:
            if hasattr(e, 'is_timeout') and e.is_timeout:
                logging.warning(f"Query timed out: {str(e)}")
                raise TimeoutError(f"Query execution timed out: {str(e)}")
            else:
                logging.error(f"Query failed with error: {str(e)}")
                raise  # Re-raise the original exception to crash the program
        # Process results as before
        scores = torch.zeros(self.dataset.entity_mapper.number_of_real_entities())
        for binding in results.get("results", {}).get("bindings", []):
            entity = binding.get("t", {}).get("value")
            count = float(binding.get("count", {}).get("value", 0))
       
            if entity:
                entity_id = self.dataset.entity_mapper.lookup(entity)
                scores[entity_id] = count

        if torch.sum(scores) > 0:
             scores = scores / torch.sum(scores)
            
        return scores

    # Private methods after
    def _build_relaxed_sparql_query(self, query: TorchQuery) -> Optional[str]:
        query_info = self._analyze_query(query)
        if query_info is None:
            return None
            
        match query_info['num_edges']:
            case 1:
                return self._handle_one_edge(
                    query_info['target_edges'], 
                    query_info['edge_types']
                )
            case 2:
                return self._handle_two_edges(
                    query_info['target_edges'], 
                    query_info['constants'],
                    query_info['variables'], 
                    query_info['edge_index'], 
                    query_info['edge_types']
                )
            case 3:
                return self._handle_three_edges(
                    query_info['target_edges'], 
                    query_info['constants'],
                    query_info['variables'], 
                    query_info['edge_index'], 
                    query_info['edge_types']
                )
            case _:
                return None

    def _get_relation_uri(self, edge_type):
        """Format relation URI from edge type"""
        return f"<{self.dataset.relation_mapper.inverse_lookup(edge_type.item())}>"

    def _get_sparql_select_count(self, use_distinct: bool = False) -> str:
        """Helper function to generate SPARQL SELECT and COUNT clause.
        
        Args:
            use_distinct (bool): Whether to use COUNT(DISTINCT ?a) or COUNT(*)
            
        Returns:
            str: SPARQL SELECT clause with appropriate COUNT
        """
        count_clause = "COUNT(DISTINCT ?a)" if use_distinct else "COUNT(*)"
        return f"SELECT ?t ({count_clause} as ?count) WHERE {{\n"

    def _get_sparql_group_by(self) -> str:
        """Helper function to generate SPARQL GROUP BY and ORDER BY clause.
        
        Returns:
            str: Standard GROUP BY and ORDER BY clause
        """
        return "}\nGROUP BY ?t\nORDER BY DESC(?count)"

    def _analyze_query(self, query: TorchQuery) -> Optional[dict]:
        edge_index = query.edge_index
        edge_types = query.edge_type
        num_edges = query.get_number_of_triples()
        target_edges = []  # (edge_idx, is_target_subject)
        constants = []    # (edge_idx, node_id, is_subject)
        variables = set() # variable node IDs
        
        for i in range(num_edges):
            subj = edge_index[0, i].item()
            obj = edge_index[1, i].item()
            
            # Track target positions (when node is target variable)
            if self.dataset.entity_mapper.is_entity_target(subj):
                target_edges.append((i, True))
            if self.dataset.entity_mapper.is_entity_target(obj):
                target_edges.append((i, False))
                
            # Track constants (when node is not variable and not target)
            if not self.dataset.entity_mapper.is_entity_variable(subj) and not self.dataset.entity_mapper.is_entity_target(subj):
                constants.append((i, subj, True))
            if not self.dataset.entity_mapper.is_entity_variable(obj) and not self.dataset.entity_mapper.is_entity_target(obj):
                constants.append((i, obj, False))
                
            # Track variables
            if self.dataset.entity_mapper.is_entity_variable(subj):
                variables.add(subj)
            if self.dataset.entity_mapper.is_entity_variable(obj):
                variables.add(obj)
        
        return {
            'num_edges': num_edges,
            'edge_index': edge_index,
            'edge_types': edge_types,
            'target_edges': target_edges,
            'constants': constants,
            'variables': variables,
        }
    
    def _handle_one_edge(self, target_edges, edge_types):
        sparql = self._get_sparql_select_count(use_distinct=True)
        edge_idx = 0
        rel_uri = self._get_relation_uri(edge_types[edge_idx])
        
        if target_edges[0][1]:  # target is subject
            sparql += f"  ?t {rel_uri} ?a .\n"
        else:  # target is object
            sparql += f"  ?a {rel_uri} ?t .\n"

        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_intersection(self, target_edges, edge_types):
        """Handle n-way intersection queries (2i, 3i)"""
        sparql = self._get_sparql_select_count(use_distinct=False)
        
        for i, (edge_idx, is_target_subj) in enumerate(target_edges):
            rel_uri = self._get_relation_uri(edge_types[edge_idx])
            if is_target_subj:
                sparql += f"  ?t {rel_uri} ?a{i} .\n"
            else:
                sparql += f"  ?a{i} {rel_uri} ?t .\n"
        
        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_projection(self, target_edges, variables, edge_index, edge_types, num_edges):
        """Handle n-way projection queries (2p, 3p)"""
        sparql = self._get_sparql_select_count(use_distinct=True)
        
        # Create a mapping for variables
        var_map = {v: f"v{i}" for i, v in enumerate(variables)}
        
        # Handle each edge
        for i in range(num_edges):
            rel_uri = f"<{self.dataset.relation_mapper.inverse_lookup(edge_types[i].item())}>"
            subj = edge_index[0][i].item()
            obj = edge_index[1][i].item()
            
            subj_str = f"?{var_map[subj]}" if subj in variables else "?a"
            obj_str = f"?{var_map[obj]}" if obj in variables else "?a"
                
            if (i, True) in target_edges: subj_str = "?t"
            if (i, False) in target_edges: obj_str = "?t"
            
            sparql += f"  {subj_str} {rel_uri} {obj_str} .\n"
        
        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_two_edges(self, target_edges, constants, variables, edge_index, edge_types):
        """Handle 2p and 2i queries"""
        if len(target_edges) == 2:  # 2i case
            return self._handle_intersection(target_edges, edge_types)
        # 2p case
        return self._handle_projection(target_edges, variables, edge_index, edge_types, num_edges=2)
    
    def _handle_two_i_one_p(self, target_edges, constants, variables, edge_index, edge_types, incoming_counts):
        pass
       
    def _handle_three_edges(self, target_edges, constants, variables, edge_index, edge_types):
        """Handle 3p, 3i, and 2i-1p queries"""
        if len(target_edges) == 3:  # 3i case
            return self._handle_intersection(target_edges, edge_types)
        elif len(target_edges) == 1:
            # Count incoming edges for each node
            #incoming_counts = defaultdict(int)
            # for i in range(3):
            #     incoming_counts[edge_index[1, i].item()] += 1
            
            # # If any node (except target) has 2 incoming edges, it's 2i-1p
            # has_intersection = any(count == 2 for node, count in incoming_counts.items() 
            #                      if not self.dataset.entity_mapper.is_entity_target(node))
            
            # if has_intersection:  # 2i-1p case
            #     print("Detected 2i-1p pattern")
            #     print(f"Edge index: {edge_index}")
            #     print(f"Incoming counts: {incoming_counts}")
            #     # ... rest of 2i-1p handling ...
            #     return self._handle_two_i_one_p(target_edges, constants, variables, edge_index, edge_types, incoming_counts)
            # else:
            # print("Detected 3p pattern")
            # print(f"Edge index: {edge_index}")
            # print(f"Incoming counts: {incoming_counts}")
            return self._handle_projection(target_edges, variables, edge_index, edge_types, num_edges=3)

