"""Medical term recall for ASR output.

Overall WER/CER weights every word equally, but in clinical speech a missed
drug name or diagnosis matters far more than a missed filler word. Given a
user-supplied list of domain terms, this module reports for each term:

* ``ref_count`` – occurrences in the references,
* ``hit_count`` – occurrences recovered in the aligned hypothesis
  (per utterance, ``min(ref, hyp)``),
* ``recall`` – ``hit_count / ref_count``,
* ``extra_count`` – occurrences in a hypothesis beyond those in its
  reference (spurious insertions of the term).

Matching is done on normalized text (see ``normalize.normalize``). For
space-delimited languages a term must match on word boundaries; for Chinese
it is a substring match on the space-free text, since there are no word
boundaries to rely on.

No term list ships with the package; supply your own (one term per line).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional

from .normalize import is_cjk_language, normalize


@dataclass
class TermStat:
    term: str
    ref_count: int = 0
    hit_count: int = 0
    extra_count: int = 0

    @property
    def recall(self) -> Optional[float]:
        return None if self.ref_count == 0 else self.hit_count / self.ref_count


@dataclass
class TermReport:
    terms: Dict[str, TermStat] = field(default_factory=dict)

    @property
    def ref_total(self) -> int:
        return sum(t.ref_count for t in self.terms.values())

    @property
    def hit_total(self) -> int:
        return sum(t.hit_count for t in self.terms.values())

    @property
    def extra_total(self) -> int:
        return sum(t.extra_count for t in self.terms.values())

    @property
    def recall(self) -> Optional[float]:
        return None if self.ref_total == 0 else self.hit_total / self.ref_total

    def rows(self) -> List[dict]:
        return [
            {
                "term": t.term,
                "ref_count": t.ref_count,
                "hit_count": t.hit_count,
                "recall": t.recall,
                "extra_count": t.extra_count,
            }
            for t in sorted(self.terms.values(), key=lambda s: (-s.ref_count, s.term))
        ]


def load_terms(path: str) -> List[str]:
    """Read a UTF-8 term list: one term per line, ``#`` starts a comment."""
    terms: List[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                terms.append(line)
    return terms


def _counter(term_norm: str, language: str) -> Callable[[str], int]:
    if is_cjk_language(language):
        needle = term_norm.replace(" ", "")

        def count(text: str) -> int:
            return text.replace(" ", "").count(needle) if needle else 0

        return count
    pattern = re.compile(r"(?<!\S)" + re.escape(term_norm) + r"(?!\S)")

    def count(text: str) -> int:
        return len(pattern.findall(text)) if term_norm else 0

    return count


def term_recall(
    references: Iterable[Optional[str]],
    hypotheses: Iterable[Optional[str]],
    terms: Iterable[str],
    language: str,
    script_converter: Optional[Callable[[str], str]] = None,
) -> TermReport:
    refs = [normalize(r, script_converter=script_converter) for r in references]
    hyps = [normalize(h, script_converter=script_converter) for h in hypotheses]
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")

    report = TermReport()
    for raw in terms:
        tnorm = normalize(raw, script_converter=script_converter)
        if not tnorm or tnorm in report.terms:
            continue
        stat = TermStat(term=tnorm)
        count = _counter(tnorm, language)
        for r, h in zip(refs, hyps):
            rc, hc = count(r), count(h)
            stat.ref_count += rc
            stat.hit_count += min(rc, hc)
            stat.extra_count += max(0, hc - rc)
        report.terms[tnorm] = stat
    return report
