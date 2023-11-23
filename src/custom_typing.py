"""Type aliases."""
import torch
from typing import Literal, Tuple, Mapping, cast

# Placeholder for subclasses of torch.Tensor until the torch methods have correct return type annotations
FloatTensor = torch.Tensor
LongTensor = torch.Tensor
BoolTensor = torch.Tensor

#: the rank types
RankType = Literal["optimistic", "realistic", "pessimistic"]
RANK_OPTIMISTIC: RankType = "optimistic"
RANK_REALISTIC: RankType = "realistic"
RANK_PESSIMISTIC: RankType = "pessimistic"
# RANK_TYPES: Tuple[RankType, ...] = typing.get_args(RankType) # Python >= 3.8
RANK_TYPES: Tuple[RankType, ...] = (RANK_OPTIMISTIC, RANK_REALISTIC, RANK_PESSIMISTIC)
RANK_TYPE_SYNONYMS: Mapping[str, RankType] = {
    "best": RANK_OPTIMISTIC,
    "worst": RANK_PESSIMISTIC,
    "avg": RANK_REALISTIC,
    "average": RANK_REALISTIC,
}


def normalize_rank_type(rank: str | None) -> RankType:
    """Normalize a rank type."""
    if rank is None:
        return RANK_REALISTIC
    rank = rank.lower()
    rank = RANK_TYPE_SYNONYMS.get(rank, rank)
    if rank not in RANK_TYPES:
        raise ValueError(f"Invalid target={rank}. Possible values: {RANK_TYPES}")
    return cast(RankType, rank)

