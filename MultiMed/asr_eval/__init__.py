"""Dependency-free ASR scoring utilities for MultiMed.

>>> from asr_eval import score
>>> score(["Take aspirin daily."], ["take aspirin daily"], "English").wer
0.0
"""

from .metrics import EditCounts, ScoreReport, align, score
from .normalize import characters, is_cjk_language, normalize, tokenize
from .terms import TermReport, load_terms, term_recall

__all__ = [
    "EditCounts",
    "ScoreReport",
    "TermReport",
    "align",
    "characters",
    "is_cjk_language",
    "load_terms",
    "normalize",
    "score",
    "term_recall",
    "tokenize",
]
