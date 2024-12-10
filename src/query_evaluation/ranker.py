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
            for p, o in self.graph.iterate_outgoing_edges_label_and_target(s):
                # Only count if relation ID is even (forward relation)
                if p % 2 == 0:
                    frequencies[o] += 1
        # Normalize by number of forward edges only
        forward_edge_count = sum(1 for s in self.graph.get_vertices() 
                               for p, _ in self.graph.iterate_outgoing_edges_label_and_target(s)
                               if p % 2 == 0)
        return frequencies / forward_edge_count if forward_edge_count > 0 else frequencies

    def rank(self, query: TorchQuery) -> torch.Tensor:
        return self._frequencies

class OutDegreeRanker(BaseFrequencyRanker):
    def _calculate_frequencies(self) -> torch.Tensor:
        frequencies = torch.zeros((self.dataset.entity_mapper.number_of_real_entities()))
        for s in self.graph.get_vertices():
            for p, _ in self.graph.iterate_outgoing_edges_label_and_target(s):
                # Only count if relation ID is even (forward relation)
                if p % 2 == 0:
                    frequencies[s] += 1
        # Normalize by number of forward edges only
        forward_edge_count = sum(1 for s in self.graph.get_vertices() 
                               for p, _ in self.graph.iterate_outgoing_edges_label_and_target(s)
                               if p % 2 == 0)
        return frequencies / forward_edge_count if forward_edge_count > 0 else frequencies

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

        # Convert vertices to list before getting length
        vertices = list(graph.get_vertices())
        print(f"\nGraph stats:")
        print(f"Number of vertices: {len(vertices)}")
        
        edge_count = sum(1 for s in vertices 
                        for _ in graph.iterate_outgoing_edges_label_and_target(s))
        print(f"Total edges: {edge_count}")

        # Initialize frequencies
        self.frequencies_given_relation = torch.zeros((self.num_relations, self.num_entities))
        number_of_facts_per_type: dict[int, int] = {r: 0 for r in range(self.num_relations)}

        # Calculate frequencies using vertices list
        for s in vertices:
            for p, o in graph.iterate_outgoing_edges_label_and_target(s):
                if p % 2 == 0:  # forward relation
                    self.frequencies_given_relation[p][o] += 1
                    number_of_facts_per_type[p] += 1

        # print("\nFrequency stats before normalization:")
        # for p in range(0, self.num_relations, 2):  # only forward relations
        #     if number_of_facts_per_type[p] > 0:
        #         print(f"Relation {p}:")
        #         freqs = self.frequencies_given_relation[p]
                # print(f"  Non-zero counts: {(freqs > 0).sum().item()}")
                # print(f"  Max frequency: {freqs.max().item()}")
                # print(f"  Total facts: {number_of_facts_per_type[p]}")

    def rank(self, query: TorchQuery) -> torch.Tensor:
        scores_per_relation: list[torch.Tensor] = []
        
        # Check both subjects and objects for targets
        for edge_id in range(len(query.edge_type)):
            subj = query.edge_index[0, edge_id].item()
            obj = query.edge_index[1, edge_id].item()
            edge_type = int(query.edge_type[edge_id].item())
            
            # Convert to forward relation if inverse
            forward_edge_type = edge_type - 1 if edge_type % 2 == 1 else edge_type
            
            # If target is subject (inverse relationship)
            if self.dataset.entity_mapper.is_entity_target(subj):
                # Use forward relation frequencies (since subject position = inverse)
                scores_per_relation.append(self.frequencies_given_relation[forward_edge_type].unsqueeze(1))
                
            # If target is object (forward relationship)
            if self.dataset.entity_mapper.is_entity_target(obj):
                scores_per_relation.append(self.frequencies_given_relation[forward_edge_type].unsqueeze(1))
        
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
      
        # Execute SPARQL query
        try:
            results = self.triple_store.execute_query(sparql_query)
        except TripleStoreException as e:
            if hasattr(e, 'is_timeout') and e.is_timeout:
                logging.warning(f"Query timed out: {str(e)}")
                raise TimeoutError(f"Query execution timed out: {str(e)}")
            else:
                logging.error(f"Query failed with error: {str(e)}")
                raise

        # Process results
        scores = torch.zeros(self.dataset.entity_mapper.number_of_real_entities())
        for binding in results.get("results", {}).get("bindings", []):
            entity = binding.get("t", {}).get("value")
            count = float(binding.get("count", {}).get("value", 0))
            
            if entity:
                entity_id = self.dataset.entity_mapper.lookup(entity)
                scores[entity_id] = count

        # Normalize non-zero scores if any exist
        if scores.sum() > 0:
            scores = scores / scores.sum()
            
        return scores

    # Private methods after
    def _build_relaxed_sparql_query(self, query: TorchQuery) -> Optional[str]:
        query_info = self._analyze_query(query)
        # print(f"Query info: {query_info}")
        # exit()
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
        """Analyze query structure to determine type and components"""
        edge_index = query.edge_index
        edge_types = query.edge_type
        num_edges = query.get_number_of_triples()
        target_edges = []  # (edge_idx, is_target_subject)
        constants = []     # (edge_idx, node_id, is_subject)
        variables = set()  # variable node IDs
        
        for i in range(num_edges):
            subj = edge_index[0, i].item()
            obj = edge_index[1, i].item()
            
            # Track target positions
            if self.dataset.entity_mapper.is_entity_target(subj):
                target_edges.append((i, True))
            if self.dataset.entity_mapper.is_entity_target(obj):
                target_edges.append((i, False))
                
            # Track constants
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
        """Handle 1p queries: ?a -> target"""
        sparql = self._get_sparql_select_count(use_distinct=False)
        rel_uri = self._get_relation_uri(edge_types[0])
        sparql += f"  ?a {rel_uri} ?t .\n"
        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_intersection(self, target_edges, edge_types):
        """Handle n-way intersection queries (2i, 3i) using optimized subqueries
        2i: ?a1 -> target <- ?a2
        3i: ?a1 -> target <- ?a2 <- ?a3
        """
        sparql = "SELECT ?t ?count WHERE {\n"
        
        # Generate subqueries
        for i in range(len(target_edges)):
            rel_uri = self._get_relation_uri(edge_types[i])
            sparql += f"""
    {{
      SELECT ?t (COUNT(*) as ?inner{i+1}) WHERE {{
        ?a{i} {rel_uri} ?t .
      }} GROUP BY(?t)
    }}"""
        
        # Bind multiplication of counts
        sparql += "\n    BIND("
        count_terms = [f"?inner{i+1}" for i in range(len(target_edges))]
        sparql += "*".join(count_terms)
        sparql += " AS ?count)\n"
        
        sparql += "} ORDER BY DESC(?count)"
        
        return sparql

    def _handle_two_edges(self, target_edges, constants, variables, edge_index, edge_types):
        """Handle 2p and 2i queries
        2p: ?a -> var -> target
        2i: ?a1 -> target <- ?a2
        """
        # Check if it's a 2i query by counting target edges
        if len(target_edges) == 2:  # 2i case
            return self._handle_intersection(target_edges, edge_types)
        
        # 2p case
        sparql = self._get_sparql_select_count(use_distinct=False)
        rel1_uri = self._get_relation_uri(edge_types[0])
        rel2_uri = self._get_relation_uri(edge_types[1])
        
        sparql += f"  ?a {rel1_uri} ?v1 .\n"
        sparql += f"  ?v1 {rel2_uri} ?t .\n"
        
        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_two_i_one_p(self, target_edges, constants, variables, edge_index, edge_types):
        """Handle 2i-1p queries: ?a1 -> var -> target"""
        sparql = self._get_sparql_select_count(use_distinct=False)
        
        rel1_uri = self._get_relation_uri(edge_types[0])
        rel2_uri = self._get_relation_uri(edge_types[1])
        rel3_uri = self._get_relation_uri(edge_types[2])
        
        sparql += f"  ?a1 {rel1_uri} ?v .\n"
        sparql += f"  ?a2 {rel2_uri} ?v .\n"
        sparql += f"  ?v {rel3_uri} ?t .\n"
        
        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_one_p_two_i(self, target_edges, edge_types):
        """Handle 1p-2i queries: ?a1 -> ?v -> target <- ?a2"""
        sparql = self._get_sparql_select_count(use_distinct=False)
        
        rel1_uri = self._get_relation_uri(edge_types[0])
        rel2_uri = self._get_relation_uri(edge_types[1])
        rel3_uri = self._get_relation_uri(edge_types[2])
        
        sparql += f"  ?a1 {rel1_uri} ?v .\n"
        sparql += f"  ?v {rel2_uri} ?t .\n"
        sparql += f"  ?a2 {rel3_uri} ?t .\n"
        
        sparql += self._get_sparql_group_by()
        return sparql

    def _handle_three_edges(self, target_edges, constants, variables, edge_index, edge_types):
        """Handle 3p, 3i, 2i1p, and 1p2i queries"""
        if len(target_edges) == 3:  # 3i case
            return self._handle_intersection(target_edges, edge_types)
        elif len(target_edges) == 2:  # 1p2i case
            # Check if both targets are the same node
            target_positions = set(edge_index[1, pos].item() for pos, _ in target_edges)
            if len(target_positions) == 1:  # Both targets point to same node
                return self._handle_one_p_two_i(target_edges, edge_types)
        elif len(target_edges) == 1:  # Could be 3p or 2i1p
            target_pos = target_edges[0][0]
            
            # Check if it's a 2i1p pattern by looking for two edges pointing to the same variable
            var_counts = defaultdict(int)
            for i in range(edge_index.shape[1]):
                obj = edge_index[1, i].item()
                if obj in variables:
                    var_counts[obj] += 1
            
            # If any variable has 2 incoming edges, it's a 2i1p pattern
            if any(count >= 2 for count in var_counts.values()):
                return self._handle_two_i_one_p(target_edges, constants, variables, edge_index, edge_types)
            
            # Otherwise it's a 3p pattern
            if target_pos == 2:
                sparql = self._get_sparql_select_count(use_distinct=False)
                rel1_uri = self._get_relation_uri(edge_types[0])
                rel2_uri = self._get_relation_uri(edge_types[1])
                rel3_uri = self._get_relation_uri(edge_types[2])
                
                # For 3p, we only relax the anchor
                sparql += f"  ?a {rel1_uri} ?v1 .\n"
                sparql += f"  ?v1 {rel2_uri} ?v2 .\n"
                sparql += f"  ?v2 {rel3_uri} ?t .\n"
                
                sparql += self._get_sparql_group_by()
                return sparql

    def _get_entity_uri(self, entity_id: int) -> str:
        """Convert entity ID to its URI representation for SPARQL queries.
        
        Args:
            entity_id: The internal ID of the entity
            
        Returns:
            The full URI string wrapped in < > for SPARQL
        """
        # Get entity URI from mapper
        entity_uri = self.dataset.entity_mapper.reverse_lookup(entity_id)
        
        # Wrap in <> for SPARQL
        return f"<{entity_uri}>"

    def _get_constants(self, query: TorchQuery) -> list[int]:
        """Get all non-target entity IDs from the query."""
        constants = []
        for node_idx in range(query.edge_index.shape[1]):
            # Check both subject and object positions
            subj = query.edge_index[0, node_idx].item()
            obj = query.edge_index[1, node_idx].item()
            
            # Add if not a target
            if not self.dataset.entity_mapper.is_entity_target(subj):
                constants.append(subj)
            if not self.dataset.entity_mapper.is_entity_target(obj):
                constants.append(obj)
            
        print(f"Query edges: {query.edge_index.tolist()}")  # Debug
        print(f"Constants found: {constants}")  # Debug
        return constants

class CombinedRanker(Ranker):
    """Uses RelaxedAnchor as primary signal, with IndegreeGivenRelation as first tiebreaker,
    and general Indegree as second tiebreaker.
    """
    def __init__(self, dataset: QEDataset, triple_store: TripleStore) -> None:
        super().__init__(dataset, triple_store)
        self.indegree_ranker = InDegreeRanker(dataset, triple_store)
        self.indegree_given_relation_ranker = IndegreeGivenRelationRanker(dataset, triple_store)
        self.anchor_ranker = RelaxedAnchorRanker(dataset, triple_store)

    def rank(self, query: TorchQuery) -> torch.Tensor:
        try:
            anchor_scores = self.anchor_ranker.rank(query)
            relation_scores = self.indegree_given_relation_ranker.rank(query)
            indegree_scores = self.indegree_ranker.rank(query)
        except (TimeoutError, Exception) as e:
            logging.warning(f"Anchor ranker failed: {str(e)}. Using only indegree scores.")
            return self.indegree_ranker.rank(query)
        
        # Find groups of tied scores
        unique_scores = torch.unique(anchor_scores)
        scores = anchor_scores.clone()
        
        # For each anchor score value
        for score_value in unique_scores:
            # Find entities with this anchor score
            anchor_tied_mask = (anchor_scores == score_value)
            if anchor_tied_mask.sum() > 1:  # If there are anchor ties
                # Get relation-specific scores for tied entities
                tied_relation_scores = relation_scores[anchor_tied_mask]
                
                # Find unique relation scores within this tie group
                unique_relation_scores = torch.unique(tied_relation_scores)
                
                # For each relation score, check for second-level ties
                for relation_score in unique_relation_scores:
                    relation_tied_mask = anchor_tied_mask & (relation_scores == relation_score)
                    if relation_tied_mask.sum() > 1:  # If there are still ties
                        # Use general indegree as final tiebreaker
                        tied_indegrees = indegree_scores[relation_tied_mask]
                        scaled_indegrees = tied_indegrees / tied_indegrees.sum() if tied_indegrees.sum() > 0 else tied_indegrees
                        # Add tiny perturbation for final tiebreaking
                        scores[relation_tied_mask] = score_value + (relation_score * 1e-8) + (scaled_indegrees * 1e-16)
                    else:
                        # Just use relation score as tiebreaker
                        scores[relation_tied_mask] = score_value + (relation_score * 1e-8)
                
        # Normalize final scores
        if torch.sum(scores) > 0:
            scores = scores / torch.sum(scores)
            
        return scores

