"""Evaluation utilities."""
import dataclasses
import logging
from abc import abstractmethod
from typing import Collection, List, Mapping, MutableMapping, Optional, Tuple, Union, cast

import numpy
import pandas
import torch

from query_evaluation.custom_types import FloatTensor, LongTensor, RankType

__all__ = [
    "RankingletricAggregator",
    "Metrics"
]

logger = logging.getLogger(__name__)

MICRO_AVERAGE = "micro"
MACRO_AVERAGE = "macro"


@dataclasses.dataclass
class Metrics:
    def __init__(self, metrics: dict[str, float]) -> None:
        self.metrics = metrics

    def to_dict(self) -> dict[str, float]:
        """Convert metrics to a dictionary format."""
        return self.metrics

    def __repr__(self) -> str:
        """Return string representation for debugging."""
        return self.__str__()

    def __str__(self):
        # Group metrics by their prefix (everything before the dot)
        grouped_metrics = {}
        max_length = 0
        
        for key, value in self.metrics.items():
            if "." in key:
                prefix, metric = key.split(".")
                if prefix not in grouped_metrics:
                    grouped_metrics[prefix] = {}
                grouped_metrics[prefix][metric] = value
                max_length = max(max_length, len(metric))
            else:
                # Handle metrics without a prefix
                if "general" not in grouped_metrics:
                    grouped_metrics["general"] = {}
                grouped_metrics["general"][key] = value
                max_length = max(max_length, len(key))

        # Format the output
        result = []
        for group_name, group_metrics in grouped_metrics.items():
            result.append(f"\n{group_name}:")
            for metric, value in group_metrics.items():
                padding = " " * (max_length - len(metric))
                result.append(f"\t{metric}{padding} = {value}")

        return "\n".join(result)
@dataclasses.dataclass
class _Ranks:
    """Rank results."""
    #: The optimistic rank (i.e. best among equal scores)
    optimistic: LongTensor

    #: The pessimistic rank (i.e. worst among equal scores)
    pessimistic: LongTensor

    #: The expected rank
    expected_rank: Optional[FloatTensor] = None

    # weight
    weight: Optional[FloatTensor] = None

    @property
    def realistic(self) -> FloatTensor:
        """Return the realistic rank, i.e. the average of optimistic and pessimistic rank."""
        average: FloatTensor = (
            self.optimistic + self.pessimistic).float() * 0.5
        return average

    def __post_init__(self) -> None:
        """Error checking."""
        assert (self.optimistic > 0).all()  # type:ignore[attr-defined]
        assert (self.pessimistic > 0).all()  # type:ignore[attr-defined]


def compute_ranks_from_scores(
    scores: FloatTensor,
    positive_scores: FloatTensor,
) -> _Ranks:
    """
    Compute (unfiltered) ranks from a batch of scores.

    :param scores: shape: (batch_size, num_choices)
        The scores for all choices.
    :param positive_scores: (batch_size,)
        The scores for the true choice.

    :return:
        A rank object, comprising optimistic and pessimistic rank.
    """
    positive_scores = positive_scores.unsqueeze(dim=-1)
    best_rank = 1 + (scores > positive_scores).sum(dim=-1)
    worst_rank = (scores >= positive_scores).sum(dim=-1)
    return _Ranks(optimistic=best_rank, pessimistic=worst_rank)


def filter_ranks(
    ranks: LongTensor,
    batch_id: LongTensor,
) -> LongTensor:
    """
    Adjust ranks for filtered setting.

    Determines for each rank, how many smaller ranks there are in the same batch and subtracts this number. Notice that
    this requires that ranks contains all ranks for a certain batch which will be considered for filtering!

    :param ranks: shape: (num_choices,)
        The unfiltered ranks.
    :param batch_id: shape: (num_choices,)
        The batch ID for each rank.

    :return: shape: (num_choices,)
        Filtered ranks.
    """
    smaller_rank = ranks.unsqueeze(dim=0) < ranks.unsqueeze(dim=1)
    same_batch: FloatTensor = batch_id.unsqueeze(
        dim=0) == batch_id.unsqueeze(dim=1)
    adjusted_ranks: FloatTensor = ranks - \
        (smaller_rank & same_batch).sum(dim=1)
    assert cast(torch.BoolTensor, (adjusted_ranks > 0)).all()
    return adjusted_ranks


def score_to_rank_multi_target(
    scores: FloatTensor,
    hard_targets: LongTensor,
    easy_targets: LongTensor,
    average: str = MICRO_AVERAGE,
) -> _Ranks:
    """
    Compute ranks, and optional weights for "macro" average.

    :param scores: shape: (batch_size, num_choices)
        The scores for all choices.
    :param hard_targets: shape: (2, num_hard_targets)
        Answers as pairs (batch_id, entity_id) that cannot be obtained with traversal
    :param easy_targets: shape: (2, num_easy_targets)
        Answers as pairs (batch_id, entity_id) that can be obtained with traversal
    :param average:
        'micro':
            Calculate metrics globally by counting the total true positives, false negatives and false positives.
        'macro':
            Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into
            account.

    :return: shape: (num_true_choices,)
        A rank object comprising the filtered optimistic, realistic, pessimistic, and expected ranks, and weights in
        case macro is selected.
    """
    # Debug prints
    # print("\nEvaluation.py order:")
    # if hard_targets.shape[1] > 1:

    # print(f"Hard targets shape: {hard_targets.shape}")
    # print(f"Hard target IDs: {hard_targets.tolist()}")  # Just print the whole tensor
    # print(f"Easy target IDs: {easy_targets.tolist()}")  # Just print the whole tensor
    
    # Continue with existing code...
    num_hard_targets = hard_targets.shape[1]
    batch_id = torch.tensor([0])
    targets = torch.cat((hard_targets, easy_targets), dim=-1)
    entity_id = targets
    positive_scores = scores[batch_id, entity_id]

    # get unfiltered ranks
    ranks = compute_ranks_from_scores(
        scores=scores[batch_id], positive_scores=positive_scores)

    # filter ranks
    ranks.optimistic = filter_ranks(ranks=ranks.optimistic, batch_id=batch_id)
    ranks.pessimistic = filter_ranks(ranks=ranks.pessimistic, batch_id=batch_id)

    # Keep only hard target ranks
    ranks.optimistic = ranks.optimistic[:num_hard_targets]
    ranks.pessimistic = ranks.pessimistic[:num_hard_targets]

    # Compute metrics for hard targets only
    ranks.optimistic = ranks.optimistic[:num_hard_targets]
    ranks.pessimistic = ranks.pessimistic[:num_hard_targets]

    # Compute expected rank with hard answers only
    batch_id = batch_id[:num_hard_targets]

    if average == MICRO_AVERAGE:
        uniq, counts = batch_id.unique(return_counts=True)
    elif average == MACRO_AVERAGE:
        # add sample weights such that all answers for the same query sum up to one
        uniq, inverse, counts = batch_id.unique(
            return_counts=True, return_inverse=True)
        ranks.weight = counts.float().reciprocal()[inverse]
    else:
        raise ValueError(f"Unknown average={average}")

    # expected filtered rank: shape: (nnz,)
    expected_rank = torch.full(
        size=(scores.shape[0],), fill_value=scores.shape[1], device=scores.device)
    expected_rank[uniq] -= counts
    expected_rank = 0.5 * (1 + 1 + expected_rank.float())
    expected_rank = expected_rank[batch_id]
    ranks.expected_rank = expected_rank

    # Print rankings and MRRs
    # print(f"Their rankings: {ranks.realistic[:num_hard_targets].tolist()}")
    # print(f"Their MRRs: {ranks.realistic[:num_hard_targets].float().reciprocal().tolist()}")
    return ranks


class ScoreAggregator:
    """An aggregator for scores."""

    @abstractmethod
    def process_scores_(
        self,
        scores: torch.FloatTensor,
        hard_targets: torch.LongTensor,
        easy_targets: torch.LongTensor
    ) -> None:
        """
        Process a batch of scores.

        Updates internal accumulator of ranks.

        :param scores: shape: (batch_size, num_choices)
            The scores for each batch element.
        :param hard_targets: shape: (2, nnz)
            The answer entities, in format (batch_id, entity_id) that cannot be obtained with traversal
        :param easy_targets: shape: (2, nnz)
            The answer entities, in format (batch_id, entity_id) that can be obtained with traversal
        """
        raise NotImplementedError

    def finalize(self) -> Metrics:
        """
        Finalize aggregation and extract result.

        :return:
            A mapping from metric names to the scalar metric values.
        """
        raise NotImplementedError


def _weighted_mean(
    tensor: torch.Tensor,
    weight: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Compute weighted mean.

    :param tensor:
        The tensor.
    :param weight:
        An optional weight.

    :return:
        The (weighted) mean. If weight is None, uniform weights are assumed.
    """
    # tensor = tensor.float()
    the_mean: FloatTensor
    if weight is None:
        the_mean = tensor.float().mean()
        return the_mean
    the_mean = (tensor * weight).sum() / weight.sum()
    return the_mean


class _RankingMetricAggregator:
    """An aggregator for fixed rank-type ranking metrics."""

    def __init__(
        self,
        ks: Collection[int] = (1, 3, 5, 10),
    ):
        self.ks = ks
        self._data: List[Tuple[Union[int, float], ...]] = []

    def process_ranks(self, ranks: torch.Tensor, weight: Optional[torch.Tensor]) -> None:
        """Process a tensor of ranks, with optional weights."""
        assert cast(torch.BoolTensor, (ranks > 0)).all()
        rank_reciprocal = ranks.float().reciprocal()

        weighted_number_elements: int = ranks.shape[0] if weight is None else int(
            weight.sum())  # assume sum to integer
        weighted_rank: float = _weighted_mean(ranks, weight=weight).item()
        weighted_reciprocal_rank: float = _weighted_mean(
            rank_reciprocal, weight=weight).item()

        hits_metrics = (_weighted_mean(
            (ranks <= k).float(),  # type: ignore
            weight=weight).item()
            for k in self.ks)

        self._data.append((
            weighted_number_elements,
            weighted_rank,
            weighted_reciprocal_rank,
            *hits_metrics
        ))

    def finalize(self) -> Mapping[str, float]:
        """Aggregates ranks into various single-figure metrics."""
        df = pandas.DataFrame(self._data, columns=[
            "batch_size",
            "mean_rank",
            "mean_reciprocal_rank",
            *(
                f"hits_at_{k}"
                for k in self.ks
            ),
        ])
        total = df["batch_size"].sum()
        result = dict(
            num_ranks=int(total),
        )
        for column in df.columns:
            if column == "batch_size":
                continue
            value = (df[column] * df["batch_size"]).sum() / total
            if numpy.issubdtype(value.dtype, numpy.integer):
                value = int(value)
            elif numpy.issubdtype(value.dtype, numpy.floating):
                value = float(value)
            result[column] = value
        return result


class RankingMetricAggregator(ScoreAggregator):
    """An aggregator for ranking metrics."""

    def __init__(
        self,
        ks: Collection[int] = (1, 3, 5, 10),
        average: str = MICRO_AVERAGE,
    ):
        """
        Initialize the aggregator.

        :param ks:
            The values for which to compute Hits@k.
        :param average:
            The average mode to use for computing aggregated metrics.
        """
        self.ks = ks
        self.average = average
        self._aggregators: MutableMapping[RankType, _RankingMetricAggregator] = {
            rank_type: _RankingMetricAggregator(ks=ks)
            for rank_type in RankType
        }
        self._expected_ranks: List[torch.Tensor] = []
        self._expected_ranks_weights: List[Optional[torch.Tensor]] = []
        # Add storage for per-query metrics
        self.per_query_metrics: List[Dict[str, float]] = []

    @torch.no_grad()
    def process_scores_(
        self,
        scores: FloatTensor,
        hard_targets: LongTensor,
        easy_targets: LongTensor,
    ) -> None:
        if not torch.isfinite(scores).all():
            raise RuntimeError(f"Non-finite scores: {scores}")

        ranks = score_to_rank_multi_target(
            scores=scores,
            hard_targets=hard_targets,
            easy_targets=easy_targets,
            average=self.average,
        )
        
        # Get number of targets
        num_hard_targets = hard_targets.shape[1]
        num_easy_targets = easy_targets.shape[1]
        
        # Calculate per-query metrics for all rank types
        def get_rank_metrics(rank_tensor):
            ranks_slice = rank_tensor.flatten()[:num_hard_targets]
            reciprocal = ranks_slice.float().reciprocal()
            hits_at_10 = (ranks_slice <= 10).float()
            return {
                'ranks': [int(r) for r in ranks_slice.tolist()],  # Convert to integers
                'mrr': float(reciprocal.mean().item()),
                'hits@10': float(hits_at_10.mean().item()),
                'mrrs': [round(mrr, 4) for mrr in reciprocal.tolist()]  # Round MRRs
            }
        
        opt_metrics = get_rank_metrics(ranks.optimistic)
        pes_metrics = get_rank_metrics(ranks.pessimistic)
        real_metrics = get_rank_metrics(ranks.realistic)
        
        # Log per-query stats with cleaner formatting
        logging.debug("\n" + "="*50)
        logging.debug(f"Query Statistics:")
        logging.debug(f"Targets: {num_hard_targets} hard, {num_easy_targets} easy")
        logging.debug("-"*50)
        
        for name, metrics in [
            ("Optimistic", opt_metrics),
            ("Pessimistic", pes_metrics),
            ("Realistic", real_metrics)
        ]:
            logging.debug(f"{name}:")
            logging.debug(f"  Ranks:    {metrics['ranks']}")
            logging.debug(f"  MRR:      {metrics['mrr']:.4f}")
            logging.debug(f"  Hits@10:  {metrics['hits@10']:.4f}")
            logging.debug(f"  Per-target MRRs: {metrics['mrrs']}")
            logging.debug("-"*50)

        # Continue with existing processing
        self._aggregators[RankType.RANK_OPTIMISTIC].process_ranks(
            ranks.optimistic, weight=ranks.weight)
        self._aggregators[RankType.RANK_PESSIMISTIC].process_ranks(
            ranks.pessimistic, weight=ranks.weight)
        self._aggregators[RankType.RANK_REALISTIC].process_ranks(
            ranks.realistic, weight=ranks.weight)
        assert ranks.expected_rank is not None
        self._expected_ranks.append(ranks.expected_rank.detach().cpu())
        if ranks.weight is not None:
            self._expected_ranks_weights.append(ranks.weight.detach().cpu())

    def finalize(self) -> Metrics:
        result: dict[str, float] = dict()
        for rank_type, agg in self._aggregators.items():
            for key, value in agg.finalize().items():
                rank_type_str = rank_type.value  # Convert enum to string value
                result[f"{rank_type_str}.{key}"] = value
        self._aggregators.clear()
        # adjusted mean rank (index)
        if len(self._expected_ranks_weights) == 0 or any(w is None for w in self._expected_ranks_weights):
            weights = None
        else:
            weights = torch.cat(
                cast(List[torch.Tensor], self._expected_ranks_weights))
        expected_mean_rank = _weighted_mean(tensor=torch.cat(
            self._expected_ranks), weight=weights).item()
        result[f"{RankType.RANK_REALISTIC.value}.expected_mean_rank"] = expected_mean_rank
        result[f"{RankType.RANK_REALISTIC.value}.adjusted_mean_rank"] = result[f"{RankType.RANK_REALISTIC.value}.mean_rank"] / expected_mean_rank
        result[f"{RankType.RANK_REALISTIC.value}.adjusted_mean_rank_index"] = 1 - \
            ((result[f"{RankType.RANK_REALISTIC.value}.mean_rank"] - 1) /
             (expected_mean_rank - 1))

        metrics: Metrics = Metrics(result)

        return metrics