"""Factory functions for creating ranker instances."""
from typing import Optional
import sys

from query_evaluation.custom_types import RankerType
from query_evaluation.dataset import QEDataset
from query_evaluation.ranker import Ranker, InDegreeRanker, OutDegreeRanker, IndegreeGivenRelationRanker, RelaxedAnchorRanker, CombinedRanker
from query_evaluation.triple_store import TripleStore, TripleStoreException

def get_ranker(ranker_type: RankerType, dataset: QEDataset, repository_id: str = None) -> Ranker:
    """Create a ranker instance based on the specified type.
    
    Args:
        ranker_type: Type of ranker to instantiate
        dataset: Dataset instance containing graph data
        repository_id: Optional repository ID for triple store-based rankers
        
    Returns:
        An instance of the specified ranker
        
    Raises:
        ValueError: If repository_id is missing for RelaxedAnchor ranker
    """
    try:
        if ranker_type == RankerType.RELAXED_ANCHOR:
            if repository_id is None:
                raise ValueError("repository_id is required for RelaxedAnchor ranker")
            triple_store = TripleStore(repository_id, dataset)
            return RelaxedAnchorRanker(dataset, triple_store)
        
        elif ranker_type == RankerType.COMBINED:
            triple_store = TripleStore(repository_id, dataset)
            return CombinedRanker(dataset, triple_store)
        
        rankers = {
            RankerType.INDEGREE: InDegreeRanker,
            RankerType.OUTDEGREE: OutDegreeRanker,
            RankerType.INDEGREE_RELATION: IndegreeGivenRelationRanker,
        }
        
        ranker_class = rankers.get(ranker_type)
        if ranker_class is None:
            raise ValueError(f"Unknown ranker type: {ranker_type}")
        
        return ranker_class(dataset)
    except TripleStoreException as e:
        print(f"\nError: {str(e)}")
        sys.exit(1)