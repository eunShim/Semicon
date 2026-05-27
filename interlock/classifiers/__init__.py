"""Classifiers — pluggable engines that map an event to a Verdict."""

from .base import Classifier
from .rule_based import RuleBasedClassifier
from .statistical import StatisticalClassifier
from .ensemble import EnsembleClassifier

__all__ = [
    "Classifier",
    "RuleBasedClassifier",
    "StatisticalClassifier",
    "EnsembleClassifier",
]
