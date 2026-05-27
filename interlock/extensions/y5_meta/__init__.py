"""Year 5 — 메타학습 기반 횡·종 전개."""

from .similarity import EquipmentSimilarity
from .transfer import TransferAdapter
from .meta_learner import MetaLearner

__all__ = [
    "EquipmentSimilarity",
    "TransferAdapter",
    "MetaLearner",
]
