# -*- coding: utf-8 -*-

"""Implementation of ranked based evaluator."""
import dataclasses
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from custom_typing import LongTensor, FloatTensor, BoolTensor
from typing import Collection, List, Mapping, MutableMapping, Optional, Tuple, Union, cast

from pykeen.evaluation.rank_based_evaluator import RANK_OPTIMISTIC, RANK_PESSIMISTIC, RANK_REALISTIC, RANK_TYPES

import numpy as np
import pandas as pd
import torch

__all__ = [
    "RankingMetricAggregator",
    "evaluate",
]

logger = logging.getLogger(__name__)

MICRO_AVERAGE = "micro"
MACRO_AVERAGE = "macro"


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
        return 0.5 * (self.optimistic + self.pessimistic).float()

    def __post_init__(self):
        """Error checking."""
        assert (self.optimistic > 0).all()
        assert (self.pessimistic > 0).all()



