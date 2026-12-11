"""Edit-distance based ASR metrics (WER / CER / MER) with no dependencies.

Scores are aggregated at corpus level: total edits divided by total reference
units, which is what ``jiwer`` and HuggingFace ``evaluate`` report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from .normalize import characters, is_cjk_language, normalize, tokenize


@dataclass
class EditCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_len(self) -> int:
        return self.substitutions + self.deletions + self.hits

    def rate(self) -> float:
        if self.ref_len == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.ref_len

    def __iadd__(self, other: "EditCounts") -> "EditCounts":
        self.substitutions += other.substitutions
        self.deletions += other.deletions
        self.insertions += other.insertions
        self.hits += other.hits
        return self


def align(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Levenshtein alignment returning S/D/I/H counts.

    Ties are broken in favour of hits, then substitutions, so the counts match
    the usual minimum-edit alignment.
    """
    n, m = len(ref), len(hyp)
    # Each cell holds (cost, S, D, I, H); keep two rows to bound memory.
    prev: List[Tuple[int, int, int, int, int]] = [(j, 0, 0, j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur: List[Tuple[int, int, int, int, int]] = [(i, 0, i, 0, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                c, s, d, ins, h = prev[j - 1]
                diag = (c, s, d, ins, h + 1)
            else:
                c, s, d, ins, h = prev[j - 1]
                diag = (c + 1, s + 1, d, ins, h)
            c, s, d, ins, h = prev[j]
            dele = (c + 1, s, d + 1, ins, h)
            c, s, d, ins, h = cur[j - 1]
            inse = (c + 1, s, d, ins + 1, h)
            cur.append(min(diag, dele, inse, key=lambda t: t[0]))
        prev = cur
    _, s, d, ins, h = prev[m]
    return EditCounts(substitutions=s, deletions=d, insertions=ins, hits=h)


@dataclass
class ScoreReport:
    language: str
    utterances: int = 0
    word: EditCounts = field(default_factory=EditCounts)
    char: EditCounts = field(default_factory=EditCounts)
    per_utterance: List[dict] = field(default_factory=list)

    @property
    def wer(self) -> float:
        """Word error rate; for CJK languages this is the mixed error rate."""
        return self.word.rate()

    @property
    def cer(self) -> float:
        return self.char.rate()

    @property
    def word_metric_name(self) -> str:
        return "MER" if is_cjk_language(self.language) else "WER"

    def summary(self) -> dict:
        return {
            "language": self.language,
            "utterances": self.utterances,
            self.word_metric_name.lower(): self.wer,
            "cer": self.cer,
            "word_ref_len": self.word.ref_len,
            "char_ref_len": self.char.ref_len,
            "substitutions": self.word.substitutions,
            "deletions": self.word.deletions,
            "insertions": self.word.insertions,
        }


def score(
    references: Iterable[Optional[str]],
    hypotheses: Iterable[Optional[str]],
    language: str,
    ids: Optional[Iterable[str]] = None,
    script_converter: Optional[Callable[[str], str]] = None,
    keep_per_utterance: bool = False,
) -> ScoreReport:
    refs = list(references)
    hyps = list(hypotheses)
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    id_list = list(ids) if ids is not None else [str(i) for i in range(len(refs))]

    report = ScoreReport(language=language)
    for uid, ref, hyp in zip(id_list, refs, hyps):
        r = normalize(ref, script_converter=script_converter)
        h = normalize(hyp, script_converter=script_converter)
        w = align(tokenize(r, language), tokenize(h, language))
        c = align(characters(r, language), characters(h, language))
        report.word += w
        report.char += c
        report.utterances += 1
        if keep_per_utterance:
            report.per_utterance.append(
                {
                    "id": uid,
                    "reference_norm": r,
                    "hypothesis_norm": h,
                    "word_errors": w.errors,
                    "word_ref_len": w.ref_len,
                    "char_errors": c.errors,
                    "char_ref_len": c.ref_len,
                }
            )
    return report
