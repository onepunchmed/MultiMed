"""Command-line scorer for MultiMed-style prediction CSVs.

Single-file mode (the CSV written by ``whisper_asr_infer.py`` already holds
both the reference and the prediction)::

    python -m asr_eval --pred Whisper-small/Test/Chinese_predictions.csv \
        --language Chinese

Two-file mode (references and predictions joined on a key column)::

    python -m asr_eval --ref multimed/Test/English.csv \
        --pred Whisper-small/Test/English_predictions.csv \
        --key path --language English

Add ``--terms terms.txt`` for medical term recall, ``--per-utterance out.csv``
to dump per-utterance errors, and ``--json`` for machine-readable output.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from .metrics import score
from .normalize import opencc_converter
from .terms import load_terms, term_recall

DEFAULT_REF_COL = "Original Text"
DEFAULT_HYP_COL = "Prediction"


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _require(rows: List[Dict[str, str]], col: str, path: str) -> None:
    if rows and col not in rows[0]:
        raise SystemExit(
            f"column {col!r} not found in {path}; available: {list(rows[0].keys())}"
        )


def load_pairs(
    pred_path: str,
    ref_path: Optional[str],
    ref_col: str,
    hyp_col: str,
    key: Optional[str],
) -> Tuple[List[str], List[str], List[str]]:
    """Return (ids, references, hypotheses)."""
    preds = _read_csv(pred_path)
    _require(preds, hyp_col, pred_path)

    if ref_path is None:
        _require(preds, ref_col, pred_path)
        id_col = key if key and preds and key in preds[0] else None
        ids = [r[id_col] if id_col else str(i) for i, r in enumerate(preds)]
        return ids, [r[ref_col] for r in preds], [r[hyp_col] for r in preds]

    refs = _read_csv(ref_path)
    _require(refs, ref_col, ref_path)
    if key is None:
        if len(refs) != len(preds):
            raise SystemExit(
                f"{ref_path} has {len(refs)} rows but {pred_path} has {len(preds)}; "
                "pass --key to join on an ID column"
            )
        ids = [str(i) for i in range(len(refs))]
        return ids, [r[ref_col] for r in refs], [p[hyp_col] for p in preds]

    _require(refs, key, ref_path)
    _require(preds, key, pred_path)
    pred_by_key: Dict[str, str] = {}
    for p in preds:
        if p[key] in pred_by_key:
            raise SystemExit(f"duplicate key {p[key]!r} in {pred_path}")
        pred_by_key[p[key]] = p[hyp_col]
    ids, r_out, h_out, missing = [], [], [], 0
    for r in refs:
        k = r[key]
        if k not in pred_by_key:
            # A missing prediction is scored as an empty hypothesis (all
            # deletions) rather than silently dropped, so coverage problems
            # show up in the error rate.
            missing += 1
        ids.append(k)
        r_out.append(r[ref_col])
        h_out.append(pred_by_key.get(k, ""))
    if missing:
        print(f"warning: {missing} reference rows have no prediction", file=sys.stderr)
    return ids, r_out, h_out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="asr_eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="CSV with predictions")
    p.add_argument("--ref", help="CSV with references (omit if --pred has both)")
    p.add_argument("--language", required=True,
                   help="English, German, French, Vietnamese or Chinese")
    p.add_argument("--ref-col", default=DEFAULT_REF_COL)
    p.add_argument("--hyp-col", default=DEFAULT_HYP_COL)
    p.add_argument("--key", help="ID column used to join --ref and --pred")
    p.add_argument("--terms", help="UTF-8 term list, one per line")
    p.add_argument("--opencc", metavar="CONFIG",
                   help="convert both sides with OpenCC first, e.g. t2s "
                        "(Traditional->Simplified); needs the opencc package")
    p.add_argument("--per-utterance", metavar="CSV",
                   help="write per-utterance errors to this CSV")
    p.add_argument("--json", action="store_true", help="print JSON")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    conv = opencc_converter(args.opencc) if args.opencc else None
    ids, refs, hyps = load_pairs(args.pred, args.ref, args.ref_col, args.hyp_col, args.key)

    report = score(refs, hyps, args.language, ids=ids, script_converter=conv,
                   keep_per_utterance=bool(args.per_utterance))
    out: Dict[str, object] = report.summary()

    if args.terms:
        tr = term_recall(refs, hyps, load_terms(args.terms), args.language,
                         script_converter=conv)
        out["term_recall"] = tr.recall
        out["term_ref_total"] = tr.ref_total
        out["term_extra_total"] = tr.extra_total
        out["terms"] = tr.rows()

    if args.per_utterance:
        with open(args.per_utterance, "w", encoding="utf-8", newline="") as fh:
            fields = list(report.per_utterance[0].keys()) if report.per_utterance else ["id"]
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(report.per_utterance)

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        name = report.word_metric_name
        print(f"Utterances: {report.utterances}")
        print(f"{name}: {report.wer * 100:.2f}%  (ref tokens: {report.word.ref_len})")
        print(f"CER: {report.cer * 100:.2f}%  (ref chars: {report.char.ref_len})")
        if args.terms:
            rec = out["term_recall"]
            rec_s = "n/a" if rec is None else f"{rec * 100:.2f}%"
            print(f"Term recall: {rec_s}  (term occurrences: {out['term_ref_total']}, "
                  f"extra in hypotheses: {out['term_extra_total']})")
            for row in out["terms"]:  # type: ignore[union-attr]
                r = row["recall"]
                r_s = "  n/a " if r is None else f"{r * 100:6.2f}%"
                print(f"  {r_s}  {row['hit_count']}/{row['ref_count']}"
                      f"  +{row['extra_count']}  {row['term']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
