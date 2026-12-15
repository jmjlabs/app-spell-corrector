from __future__ import annotations

from .distance import damerau_levenshtein
from .engine import CandidateScore, SpellCorrectionResult, SpellCorrector

__all__ = [
    "CandidateScore",
    "SpellCorrectionResult",
    "SpellCorrector",
    "damerau_levenshtein",
]
