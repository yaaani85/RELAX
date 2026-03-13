"""Factory functions for creating ranker instances."""

import sys
from typing import Optional

from query_evaluation.custom_types import RankerType
from query_evaluation.dataset import QEDataset
from query_evaluation.ranker import (
    CombinedRanker,
    IndegreeGivenRelationRanker,
    InDegreeRanker,
    OutDegreeGivenRelationRanker,
    OutDegreeRanker,
    Ranker,
    RelaxedAnchorRanker,
)
from query_evaluation.triple_store import TripleStore, TripleStoreException


def get_ranker(
    ranker_type: RankerType | str,
    dataset: QEDataset,
    repository_id: Optional[str] = None,
    primary_ranker: Optional[Ranker | RelaxedAnchorRanker | CombinedRanker] = None,
    tie_breakers: Optional[tuple[str, ...] | list[Ranker]] = None,
) -> (
    RelaxedAnchorRanker
    | CombinedRanker
    | IndegreeGivenRelationRanker
    | InDegreeRanker
    | OutDegreeGivenRelationRanker
    | OutDegreeRanker
):
    """Create a ranker instance based on the specified type.

    Args:
        ranker_type: Type of ranker to instantiate (RankerType or str)
        dataset: Dataset instance containing graph data
        repository_id: Optional repository ID for triple store-based rankers
        tie_breakers: Optional tie breaker types (as strings) or ranker instances
        primary_ranker: Optional primary ranker for CombinedRanker

    Returns:
        An instance of the specified ranker
    """
    try:
        if isinstance(ranker_type, str):
            ranker_type = RankerType(ranker_type)

        if ranker_type == RankerType.COMBINED:
            # Create default primary ranker for CombinedRanker if needed.
            if primary_ranker is None:
                if repository_id is None:
                    raise ValueError(
                        "repository_id is required when no primary_ranker is provided"
                    )
                triple_store = TripleStore(repository_id, dataset)
                primary_ranker = RelaxedAnchorRanker(dataset, triple_store)

            tie_breaker_rankers: list[Ranker | RelaxedAnchorRanker]
            if tie_breakers and all(isinstance(tb, str) for tb in tie_breakers):
                tie_breaker_rankers = [
                    get_ranker(RankerType(tb), dataset, repository_id)
                    for tb in tie_breakers
                ]
            elif isinstance(tie_breakers, list):
                tie_breaker_rankers = tie_breakers
            else:
                tie_breaker_rankers = [IndegreeGivenRelationRanker(dataset)]

            return CombinedRanker(dataset, primary_ranker, tie_breaker_rankers)

        # Handle specific ranker types
        if ranker_type == RankerType.RELAXED_ANCHOR:
            if repository_id is None:
                raise ValueError("repository_id is required for RelaxedAnchor ranker")
            triple_store = TripleStore(repository_id, dataset)
            return RelaxedAnchorRanker(dataset, triple_store)

        rankers = {
            RankerType.INDEGREE: InDegreeRanker,
            RankerType.OUTDEGREE: OutDegreeRanker,
            RankerType.INDEGREE_RELATION: IndegreeGivenRelationRanker,
            RankerType.OUTDEGREE_RELATION: OutDegreeGivenRelationRanker,
        }

        ranker_class = rankers.get(ranker_type)
        if ranker_class is None:
            raise ValueError(f"Unknown ranker type: {ranker_type}")

        return ranker_class(dataset)

    except TripleStoreException as e:
        print(f"\nError: {str(e)}")
        sys.exit(1)


# def _init_ranker(
#     dataset: QEDataset,
#     primary_ranker_type: str,
#     tie_breaker_types: tuple[str, ...],
#     repository_id: str,
# ) -> List[Ranker]:
#     """Initialize primary ranker and optional tie breakers.

#     Returns:
#         List containing either the primary ranker or a CombinedRanker with tie breakers
#     """
#     # Get triple store
#     triple_store = dataset.get_triple_store(repository_id)

#     # Get primary ranker with triple store
#     primary_ranker = get_ranker(
#         RankerType(primary_ranker_type),
#         dataset,
#         triple_store,  # Pass triple_store instead of repository_id
#     )

#     # Get tie breakers if specified
#     tie_breaker_rankers = [
#         get_ranker(RankerType(tb), dataset, triple_store)  # Pass triple_store here too
#         for tb in tie_breaker_types
#     ]

#     if tie_breaker_rankers:
#         ranker = CombinedRanker(dataset, primary_ranker, tie_breaker_rankers)
#         logging.info(
#             f"Initialized CombinedRanker with {primary_ranker.__class__.__name__} "
#             f"and tie breakers: {[r.__class__.__name__ for r in tie_breaker_rankers]}"
#         )
#         return [ranker]
#     else:
#         logging.info(f"Initialized ranker: {primary_ranker.__class__.__name__}")
#         return [primary_ranker]
