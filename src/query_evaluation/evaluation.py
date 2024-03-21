# -*- coding: utf-8 -*-

"""Implementation of ranked based evaluator."""
import dataclasses
import logging
from abc import ABC, abstractmethod

from query_evaluation.custom_typing import LongTensor, FloatTensor, RANK_OPTIMISTIC, RANK_PESSIMISTIC, RANK_REALISTIC, \
    RANK_TYPES
from typing import Collection, Mapping, MutableMapping, Optional, cast

from gqs.loader import QueryGraphBatch
from gqs.query_representation.torch import TorchQuery

import numpy as np
import pandas as pd
import torch


__all__ = [
    "RankingMetricAggregator",
    # "evaluate", # TODO: Make evaluate to work for offline evaluation
]

logger = logging.getLogger(__name__)

MICRO_AVERAGE = "micro"
MACRO_AVERAGE = "macro"


@dataclasses.dataclass
class _Ranks:
    """Rank results."""
    # The optimistic rank (i.e. best among equal scores)
    optimistic: LongTensor

    # The pessimistic rank (i.e. worst among equal scores)
    pessimistic: LongTensor

    #: The expected rank
    expected_rank: Optional[FloatTensor] = None

    # weight
    weight: Optional[FloatTensor] = None

    @property
    def realistic(self) -> FloatTensor:
        """Return the realistic rank, i.e. the average of optimistic and pessimistic rank."""
        sum: LongTensor = self.optimistic + self.pessimistic
        float_sum: FloatTensor = sum.float()
        return float_sum * 0.5   # type:ignore[return-value]

    def __post_init__(self) -> None:
        """Error checking."""
        assert (self.optimistic > 0).all()  # type:ignore[attr-defined]
        assert (self.pessimistic > 0).all()  # type:ignore[attr-defin/home/yaaani85/.local/lib/python3.10/site-packages/torch/utils/data/dataloader.pyed]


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
    same_batch = batch_id.unsqueeze(dim=0) == batch_id.unsqueeze(dim=1)
    adjusted_ranks = ranks - (smaller_rank & same_batch).sum(dim=1)
    assert (adjusted_ranks > 0).all()
    return adjusted_ranks   # type:ignore[no-any-return]


def score_to_rank_multi_target(
        scores: FloatTensor,
        targets: LongTensor,
        average: str = MICRO_AVERAGE,
) -> _Ranks:
    """
    Compute ranks, and optional weights for "macro" average.

    :param scores: shape: (batch_size, num_choices)
        The scores for all choices.
    :param targets: shape: (2, num_true_choices)
        The true choices, as pairs (batch_id, entity_id).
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
    # scores: (batch_size, num_entities)
    # Scores: (batch_size, num_entities, num_rankers)
    # targets: (2, nnz)
    batch_id, entity_id = targets
    # get positive scores: shape: (nnz,)
    positive_scores = scores[batch_id, entity_id]

    # get unfiltered ranks: shape: (nnz,)
    ranks = compute_ranks_from_scores(scores=scores[batch_id], positive_scores=positive_scores)

    # filter ranks
    ranks.optimistic = filter_ranks(ranks=ranks.optimistic, batch_id=batch_id)
    ranks.pessimistic = filter_ranks(ranks=ranks.pessimistic, batch_id=batch_id)

    if average == MICRO_AVERAGE:
        uniq, counts = batch_id.unique(return_counts=True)
    elif average == MACRO_AVERAGE:
        # add sample weights such that all answers for the same query sum up to one
        uniq, inverse, counts = batch_id.unique(return_counts=True, return_inverse=True)
        ranks.weight = counts.float().reciprocal()[inverse]
    else:
        raise ValueError(f"Unknown average={average}")

    # expected filtered rank: shape: (nnz,)
    expected_rank = torch.full(size=(scores.shape[0],), fill_value=scores.shape[1], device=scores.device)
    expected_rank[uniq] -= counts
    expected_rank = 0.5 * (1 + 1 + expected_rank.float())
    expected_rank = expected_rank[batch_id]
    ranks.expected_rank = expected_rank
    return ranks


class ScoreAggregator(ABC):
    """An aggregator for scores."""

    # @abstractmethod
    # def process_score(self, score: Metrics) -> None:
    #     pass

    @abstractmethod
    def process_scores_(
            self,
            scores: torch.FloatTensor,
            targets: torch.LongTensor,
    ) -> None:
        """
        Process a batch of scores.

        Updates internal accumulator of ranks.

        :param scores: shape: (batch_size, num_choices)
            The scores for each batch element.
        :param targets: shape: (2, nnz)
            The answer entities, in format (batch_id, entity_id).
        """
        pass

    @abstractmethod
    def finalize(self) -> Mapping[str, float]:
        """
        Finalize aggregation and extract result.

        :return:
            A mapping from metric names to the scalar metric values.
        """
        pass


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
    tensor = tensor.float()
    if weight is None:
        return tensor.mean()  # type:ignore[no-any-return]

    weighted_mean = (tensor * weight).sum() / weight.sum()
    return weighted_mean    # type:ignore[no-any-return]


class _RankingMetricAggregator:
    """An aggregator for fixed rank-type ranking metrics."""

    def __init__(
            self,
            ks: Collection[int] = (1, 3, 5, 10),
    ):
        self.ks = ks
        self._data: list[tuple[int | float, ...]] = []

    def process_ranks(self, ranks: torch.Tensor, weight: Optional[torch.Tensor]) -> None:
        """Process a tensor of ranks, with optional weights."""
        assert (ranks > 0).all()  # type:ignore[attr-defined]
        self._data.append((
            ranks.shape[0] if weight is None else int(weight.sum()),  # assume sum to integer
            _weighted_mean(ranks, weight=weight).item(),
            _weighted_mean(ranks.float().reciprocal(), weight=weight).item(),
            *(
                _weighted_mean(
                    ranks <= k,  # type:ignore[arg-type]
                    weight=weight).item()
                for k in self.ks
            ),
        ))

    def finalize(self) -> Mapping[str, float]:
        """Aggregates ranks into various single-figure metrics."""
        df = pd.DataFrame(self._data, columns=[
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
            if np.issubdtype(value.dtype, np.integer):
                value = int(value)
            elif np.issubdtype(value.dtype, np.floating):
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
        self._aggregators: MutableMapping[str, _RankingMetricAggregator] = {
            rank_type: _RankingMetricAggregator(ks=ks)
            for rank_type in RANK_TYPES
        }
        self._expected_ranks: list[torch.Tensor] = []
        self._expected_ranks_weights: list[Optional[torch.Tensor]] = []


    @torch.no_grad()
    def process_scores_(
            self,
            scores: FloatTensor,
            targets: LongTensor,
    ) -> None:  # noqa: D102
        if not torch.isfinite(scores).all():
            raise RuntimeError(f"Non-finite scores: {scores}")

        ranks = score_to_rank_multi_target(
            scores=scores,
            targets=targets,
            average=self.average,
        )
        self._aggregators[RANK_OPTIMISTIC].process_ranks(ranks.optimistic, weight=ranks.weight)
        self._aggregators[RANK_PESSIMISTIC].process_ranks(ranks.pessimistic, weight=ranks.weight)
        self._aggregators[RANK_REALISTIC].process_ranks(ranks.realistic, weight=ranks.weight)
        assert ranks.expected_rank is not None
        self._expected_ranks.append(ranks.expected_rank.detach().cpu())
        self._expected_ranks_weights.append(ranks.weight)

    def finalize(self) -> Mapping[str, float]:  # noqa: D102
        result = dict()
        for rank_type, agg in self._aggregators.items():
            for key, value in agg.finalize().items():
                result[f"{rank_type}.{key}"] = value
        self._aggregators.clear()
        # adjusted mean rank (index)
        if any(w is None for w in self._expected_ranks_weights):
            weights = None
        else:
            weights = torch.cat(cast(list[torch.Tensor], self._expected_ranks_weights))
        expected_mean_rank = _weighted_mean(tensor=torch.cat(self._expected_ranks), weight=weights).item()
        result[f"{RANK_REALISTIC}.expected_mean_rank"] = expected_mean_rank
        result[f"{RANK_REALISTIC}.adjusted_mean_rank"] = result[f"{RANK_REALISTIC}.mean_rank"] / expected_mean_rank
        result[f"{RANK_REALISTIC}.adjusted_mean_rank_index"] = 1 - (
            (result[f"{RANK_REALISTIC}.mean_rank"] - 1) / (expected_mean_rank - 1))
        return result


class Metrics:
    def __init__(self, metrics: dict[RankingMetricAggregator]) -> None:
        self.metrics = metrics

    @property
    def mean_reciprocal_rank(self):
        return self.metrics.mean_reciprocal_rank

    @property 
    def hits_at_1(self):
        return self.metrics.hits_at_1

    @property 
    def hits_at_5(self):
        return self.metrics.hits_at_5

    @property 
    def hits_at_10(self):
        return self.metrics.hits_at_10


    def print_results(self) -> None:
        '''@ruud needs doc'''
        print_dict = {"optimistic":{},"realistic":{},"pessimistic":{}}
        max_length = 0
        for key, value in self.metrics.items():
            experiment_name, metric = key.split(".")
            print_dict[experiment_name][metric] = value
            max_length = max(max_length, len(metric))
        
        for experiment_name, experiment_set in print_dict.items():
            print(experiment_name + ":")
            for metric, value in experiment_set.items():
                padding = " " * (max_length - len(metric))
                print(f"\t{metric}{padding} = {value}")


