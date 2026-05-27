"""Knowledge base — domain rules over interlock events."""

from .base import KnowledgeBase
from .rules import Rule, CallableRule

__all__ = ["KnowledgeBase", "Rule", "CallableRule"]
