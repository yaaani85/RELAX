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
from typing import Dict, Any, List, Optional, Tuple
import requests
from urllib.parse import quote
from rdflib import Graph
from pathlib import Path
import logging
from query_evaluation.triple_store import TripleStoreException
from itertools import combinations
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
    def rank(self, query_idx: int, query: TorchQuery, return_intermediate_entities: bool = False) -> torch.Tensor:
        """Rank entities based on the given query.
        
        Args:
            query (TorchQuery): The query to rank entities for
            
        Returns:
            torch.Tensor: Scores for each entity in the dataset
        """
        pass

    def rank_batch(self, queries: List[TorchQuery]) -> torch.Tensor:
        return torch.stack([self.rank(query_idx, query) for query_idx, query in enumerate(queries)])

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
       
        return frequencies / torch.sum(frequencies)

    def rank(self, query_idx: int, query: TorchQuery) -> torch.Tensor:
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

    def rank(self, query_idx: int, query: TorchQuery) -> torch.Tensor:
        return self._frequencies

class IndegreeGivenRelationRanker(Ranker):
    def __init__(self, dataset: QEDataset, triple_store: TripleStore = None) -> None:
        super().__init__(dataset, triple_store)
        self.num_entities = dataset.entity_mapper.number_of_real_entities()
        self.num_relations = dataset.relation_mapper.number_of_relation_types()

        RDF_graph: HashVertexGraph[str, str] = dataset.train_and_validation_graph
        graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        vertices = list(graph.get_vertices())
        
        # Initialize frequencies
        self.frequencies_given_relation = torch.zeros((self.num_relations, self.num_entities))
        
        # Calculate frequencies - count all relations
        for s in vertices:
            for p, o in graph.iterate_outgoing_edges_label_and_target(s):
                self.frequencies_given_relation[p][o] += 1

        # Normalize each relation's frequencies
        for r in range(self.num_relations):
            relation_sum = self.frequencies_given_relation[r].sum()
            if relation_sum > 0:
                self.frequencies_given_relation[r] = self.frequencies_given_relation[r] / relation_sum

    def rank(self, query_idx: int, query: TorchQuery) -> torch.Tensor:
        # Find the edge that points to the target
        for edge_id, tail in enumerate(query.edge_index[1]):
            if self.dataset.entity_mapper.is_entity_target(int(tail.item())):
                # Get the relation type for this edge
                edge_type = int(query.edge_type[edge_id].item())
                # Return frequencies for this relation
                return self.frequencies_given_relation[edge_type]
                
  

class OutDegreeGivenRelationRanker(Ranker):
    def __init__(self, dataset: QEDataset, triple_store: TripleStore = None) -> None:
        super().__init__(dataset, triple_store)
        self.num_entities = dataset.entity_mapper.number_of_real_entities()
        self.num_relations = dataset.relation_mapper.number_of_relation_types()

        RDF_graph: HashVertexGraph[str, str] = dataset.train_and_validation_graph
        graph: HashVertexGraph[int, int] = convertRDF_to_ID_graph(
            RDF_graph, dataset.entity_mapper, dataset.relation_mapper)

        vertices = list(graph.get_vertices())
        
        # Initialize frequencies
        self.frequencies_given_relation = torch.zeros((self.num_relations, self.num_entities))
        
        # Calculate frequencies - count outgoing edges for each entity per relation
        for s in vertices:
            for p, o in graph.iterate_outgoing_edges_label_and_target(s):
                self.frequencies_given_relation[p][s] += 1  # Note: counting s not o

        # Normalize each relation's frequencies
        for r in range(self.num_relations):
            relation_sum = self.frequencies_given_relation[r].sum()
            if relation_sum > 0:
                self.frequencies_given_relation[r] = self.frequencies_given_relation[r] / relation_sum

    def rank(self, query_idx: int, query: TorchQuery) -> torch.Tensor:
        # Find the edge that points to the target
        for edge_id, tail in enumerate(query.edge_index[1]):
            if self.dataset.entity_mapper.is_entity_target(int(tail.item())):
                # Get the relation type for this edge
                edge_type = int(query.edge_type[edge_id].item())
                # Return frequencies for this relation
                return self.frequencies_given_relation[edge_type]
                
        # If no target found (shouldn't happen), return uniform distribution
        return torch.ones(self.num_entities) / self.num_entities

class RelaxedAnchorRanker:
    def __init__(self, dataset: QEDataset, triple_store: TripleStore):
        self.dataset = dataset
        self.triple_store = triple_store

    # Public methods first
    def rank(self, query_idx: int, query: TorchQuery, return_intermediate_entities: bool = False) -> Tuple[torch.Tensor, Dict]:
        sparql_query = self._build_relaxed_sparql_query(query)
        results = self.triple_store.execute_query(sparql_query)
        
        scores = torch.zeros(self.dataset.entity_mapper.number_of_real_entities())
        intermediate_entities = set()
        target_counts = defaultdict(float)  # Use float to accumulate counts
        
        for binding in results.get("results", {}).get("bindings", []):
            target = binding.get("t", {}).get("value")
            intermediate = binding.get("v1", {}).get("value")
            count = float(binding.get("count", {}).get("value", 0))
            
            if target:
                entity_id = self.dataset.entity_mapper.lookup(target)
                target_counts[entity_id] += count  # Accumulate counts for each target
            
            if intermediate:
                int_id = self.dataset.entity_mapper.lookup(intermediate)
                intermediate_entities.add(int_id)
        
        # Set final scores from accumulated counts
        for entity_id, total_count in target_counts.items():
            scores[entity_id] = total_count

        # print(f"Num unique scores: {len(torch.unique(scores))}")
        # print(f" Non-zero scores: {len(scores[scores > 0])}")
        if return_intermediate_entities:
            return scores, {'intermediate_entities': list(intermediate_entities)}
        return scores
    # Private methods after
    def _build_relaxed_sparql_query(self, query: TorchQuery) -> Optional[str]:
        query_info = self._analyze_query(query)
        # print(f"Query info: {query_info}")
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
    
    # def _handle_two_edges(self, target_edges, constants, variables, edge_index, edge_types):
    #     """Handle 2p and 2i queries
    #     2p: ?a -> var -> target
    #     2i: ?a1 -> target <- ?a2
    #     """
    #     # Check if it's a 2i query by counting target edges
    #     if len(target_edges) == 2:  # 2i case
    #         return self._handle_intersection(target_edges, edge_types)
        
    #     # 2p case
    #     sparql = self._get_sparql_select_count(use_distinct=False)
    #     rel1_uri = self._get_relation_uri(edge_types[0])
    #     rel2_uri = self._get_relation_uri(edge_types[1])
        
    #     sparql += f"  ?a {rel1_uri} ?v1 .\n"
    #     sparql += f"  ?v1 {rel2_uri} ?t .\n"
        
    #     sparql += self._get_sparql_group_by()
    #     print(f"Generated SPARQL query:\n{sparql}")  # Let's see the full query
    #     return sparql
    def _handle_two_edges(self, target_edges, constants, variables, edge_index, edge_types):
        """Handle 2p and 2i queries"""
        if len(target_edges) == 2:
            return self._handle_intersection(target_edges, edge_types)
        
        # 2p case - match original EXACTLY but add v1
        rel1_uri = self._get_relation_uri(edge_types[0])
        rel2_uri = self._get_relation_uri(edge_types[1])
        
        sparql = f"SELECT ?t ?v1 (COUNT(*) as ?count) WHERE {{\n"  # Note: double {{ for f-string
        sparql += f"  ?a {rel1_uri} ?v1 .\n"
        sparql += f"  ?v1 {rel2_uri} ?t .\n"
        sparql += "}\n"  # Line break after closing brace
        sparql += "GROUP BY ?t ?v1\n"  # Line break after GROUP BY
        sparql += "ORDER BY DESC(?count)"  # No line break at end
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
            Thge full URI string wrapped in < > for SPARQL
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
    """Combines a primary ranker with optional tie-breaking strategies.
    Tie breakers can only break ties within the same score group from the primary ranker.
    
    Args:
        dataset: The dataset containing entity and relation mappings
        primary_ranker: Main ranker that determines initial ordering
        tie_breakers: Optional list of rankers to successively break ties
    """
    def __init__(self, 
                 dataset: QEDataset, 
                 primary_ranker: Ranker,
                 tie_breakers: List[Ranker] = None) -> None:
        super().__init__(dataset, None)
        self.primary_ranker = primary_ranker
        self.tie_breakers = tie_breakers or []

    def rank(self, query_idx: int, query: TorchQuery) -> torch.Tensor:
        try:
            # Get initial scores from primary ranker
            primary_scores = self.primary_ranker.rank(query_idx, query)
            
            # Get all unique scores in descending order to identify tie groups
            unique_scores, _ = torch.sort(primary_scores.unique(), descending=True)
            # tie_groups = {score.item(): idx + 1 for idx, score in enumerate(unique_scores)}
            
            # Dictionary to store position info for each target
            # target_positions = {}
            
            # for hard_target in query.hard_targets:
            #     target_score = primary_scores[hard_target]
            #     tie_group_num = tie_groups[target_score.item()]
                
            #     # Find all entities with the same score (tie group)
            #     tie_mask = (primary_scores == target_score)
            #     tie_indices = tie_mask.nonzero().flatten()
                
            #     # Calculate positions for this specific target
            #     better_scores_mask = (primary_scores > target_score)
            #     equal_scores_mask = (primary_scores == target_score)
                
            #     opt_pos = 1 + better_scores_mask.sum().item()
            #     pes_pos = opt_pos + equal_scores_mask.sum().item() - 1
                
            #     target_positions[hard_target.item()] = {
            #         'opt_pos': opt_pos,
            #         'pes_pos': pes_pos,
            #         'tie_size': len(tie_indices),
            #         'tie_group': tie_group_num
            #     }
                
            #     logging.debug(f"\nHard target {hard_target.item():4d}:")
            #     logging.debug(f"  Primary score: {target_score:.6f}")
            #     logging.debug(f"  Tie group: #{tie_group_num} (of {len(tie_groups)} groups)")
            #     logging.debug(f"  Tie range: {opt_pos} to {pes_pos}")
            #     logging.debug(f"  Num entities in tie group: {len(tie_indices)}")
                
            #     if len(self.tie_breakers) > 0:
            #         tb_scores = self.tie_breakers[0].rank(query_idx, query)
            #         tie_group_scores = tb_scores[tie_indices]
            #         target_tb_score = tb_scores[hard_target]
            #         logging.debug(f"  Tie breaker score for target: {target_tb_score:.6f}")
            #         logging.debug(f"  Tie group score range: {tie_group_scores.min():.6f} to {tie_group_scores.max():.6f}")
            
            # Add debug logging for tie analysis
            # unique_scores = torch.unique(primary_scores)
            
            # Count entities with non-zero scores
            # non_zero = (primary_scores > 0).sum()
            
            # Process score groups in descending order
            score_groups = self._get_score_groups(primary_scores)
            
            # Log size of largest tie group
            # max_tie_size = max(len(self._get_tied_indices(primary_scores, score)) 
            #                   for score in score_groups)
            # logging.debug(f"Largest tie group size: {max_tie_size}")
            
            # Convert to ranks (0 is best)
            ranks = torch.zeros_like(primary_scores)
            current_rank = 0
            
            # Process score groups in descending order
            for score_group in score_groups:
                tied_indices = self._get_tied_indices(primary_scores, score_group)
                
                if len(tied_indices) == 1:
                    # Single entity - assign current rank
                    ranks[tied_indices] = current_rank
                    current_rank += 1
                else:
                    # Multiple entities with same score - use tie breakers
                    current_rank = self._break_ties(
                        query_idx, query, tied_indices, ranks, current_rank
                    )
            
            # Get final position after tie breaking
            final_scores = self._ranks_to_scores(ranks)
            # final_sorted_indices = torch.argsort(final_scores, descending=True)
            
            # Log comparison for each hard target using its specific position info
            # for hard_target in query.hard_targets:
            #     target_id = hard_target.item()
            #     pos_info = target_positions[target_id]
            #     final_pos = (final_sorted_indices == hard_target).nonzero().item()
                
            #     logging.debug(f"Hard target {target_id:4d} (tie group #{pos_info['tie_group']}): " 
            #                 f"posO {pos_info['opt_pos']:4d} posP {pos_info['pes_pos']:4d} → {final_pos:4d}")
                
            #     if not (pos_info['opt_pos'] <= final_pos <= pos_info['pes_pos']):
            #         logging.debug(f"Warning: Final position {final_pos} outside tie range [{pos_info['opt_pos']}, {pos_info['pes_pos']}]")
            
            return final_scores
            
        except Exception as e:
            logging.error(f"Primary ranker failed: {str(e)}")
            # Fall back to first tie breaker if available
            if self.tie_breakers:
                logging.info("Falling back to tie breaker scores")
                return self.tie_breakers[0].rank(query_idx, query)
            else:
                # If no tie breakers, return uniform distribution
                logging.info("No tie breakers available, returning uniform scores")
                return torch.ones(self.dataset.entity_mapper.number_of_real_entities())

    def _break_ties(self, query_idx: int, query: TorchQuery, tied_indices: torch.Tensor,
                    ranks: torch.Tensor, current_rank: int) -> int:
        logging.debug(f"\nBreaking ties for {len(tied_indices)} indices")
        
        # Check if any hard targets are in this tied group
        hard_targets_in_group = set(query.hard_targets.tolist()) & set(tied_indices.tolist())
        if hard_targets_in_group:
            logging.debug(f"Found hard targets {hard_targets_in_group} in tied group of size {len(tied_indices)}")
        
        remaining_ties = tied_indices
        
        for tie_breaker in self.tie_breakers:
            if len(remaining_ties) <= 1:
                break
                
            # Get scores just for the tied entities
            tiebreaker_scores = tie_breaker.rank(query_idx, query)[remaining_ties]
            
            
            # Process each distinct score group from tie breaker
            score_groups = self._get_score_groups(tiebreaker_scores)
            new_remaining_ties = []
            
            for score in score_groups:
                # Find entities with this tie breaker score
                score_indices = remaining_ties[tiebreaker_scores == score]
                
                if len(score_indices) == 1:
                    # Single entity - assign current rank
                    ranks[score_indices] = current_rank
                    current_rank += 1
                else:
                    # Still tied - save for next tie breaker
                    new_remaining_ties.extend(score_indices.tolist())
            
            remaining_ties = torch.tensor(new_remaining_ties)
            
        # Assign same rank to any remaining ties
        if len(remaining_ties) > 0:
            ranks[remaining_ties] = current_rank
            current_rank += len(remaining_ties)
            
        return current_rank

    def _ranks_to_scores(self, ranks: torch.Tensor) -> torch.Tensor:
        """Convert ranks to scores for evaluation (higher score = better rank).
        If we have n entities:
        - Rank 0 -> score n
        - Rank 1 -> score n-1
        etc.
        """
        n = len(ranks)
        return  1- ranks  # Remove normalization

    def _get_score_groups(self, scores: torch.Tensor) -> torch.Tensor:
        """Returns unique scores in descending order."""
        unique_scores = torch.unique(scores)
        return torch.sort(unique_scores, descending=True)[0]
    def _get_tied_indices(self, scores: torch.Tensor, score: float) -> torch.Tensor:
        """Returns indices of entities that have the given score."""
        return torch.where(scores == score)[0]


class CQDRanker(Ranker):
    """Ranker that uses CQD model to get scores"""
    def __init__(self, dataset: QEDataset):
        super().__init__(dataset)
        from query_evaluation.cqd_setup import CQDWrapper
        self.cqd = CQDWrapper(dataset)
        self.total_duplicates = 0
    def rank(self, query_idx: int, query: TorchQuery, relaxed_targets: List[int] = None) -> torch.Tensor:
        print(f"CQD ranker called with query_idx: {query_idx, relaxed_targets}")
        cqd_scores = self.cqd.get_scores_for_id(query_idx, relaxed_targets)
        self.total_duplicates += len(cqd_scores) - len(set(cqd_scores))
        return cqd_scores

class HybridRanker(Ranker):
    def __init__(self, dataset: QEDataset, primary_ranker: Ranker, tie_breakers: Ranker):
        super().__init__(dataset)
        self.primary_ranker = primary_ranker  # Relaxed Anchor
        self.tie_breakers = tie_breakers[0]   # CQD
        self.total_duplicates = 0
        self.total_filtered_targets = 0
        self.total_hard_targets = 0

    def rank(self, query_idx: int, query: TorchQuery) -> torch.Tensor:
        # Get scores and intermediate entities from Relaxed Anchor
        scores, intermediate_info = self.primary_ranker.rank(query_idx, query, return_intermediate_entities=True)
        # Use CQD with these intermediate entities
        scores = scores / torch.sum(scores + 1e-10)
        #print(f"Intermediate entities: {intermediate_info['intermediate_entities']}")
        if intermediate_info['intermediate_entities']:
            cqd_scores = self.tie_breakers.rank(
                query_idx, 
                query, 
                relaxed_targets=intermediate_info['intermediate_entities']
               # relaxed_targets=None
            )
            self.total_duplicates += len(cqd_scores) - len(set(cqd_scores))
            #anchor_mask = (scores == 0)
            

            return cqd_scores
        print("No intermediates found")
        return scores  # Fallback to Relaxed Anchor scores if no intermediates found
