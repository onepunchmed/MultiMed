# asr_eval: language-aware scoring for MultiMed

A small, dependency-free scorer (Python ≥ 3.8, standard library only) for the
prediction CSVs produced by `whisper_asr_infer.py`.

## What it adds

| Feature | Detail |
|---|---|
| Per-language tokenization | Word tokens for English / German / French / Vietnamese; for Chinese, one token per CJK character while Latin/digit runs (`CT`, `HbA1c`) stay whole – the *Mixed Error Rate* (MER) convention for code-switched Mandarin. |
| Unicode-aware normalization | NFKC (folds full-width `ＣＴ` → `ct`), lower-casing, removal of **all** Unicode punctuation (`，。？「」` as well as ASCII), Vietnamese diacritics preserved. |
| Corpus-level WER / MER / CER | Total edits ÷ total reference units, with substitution / deletion / insertion counts. |
| Medical term recall | Optional term list → per-term recall and spurious-insertion counts, so errors on drug names and diagnoses are visible separately from filler words. |
| Traditional / Simplified Chinese | Optional `--opencc t2s` so a Traditional-Chinese reference (e.g. Taiwan) is not scored as all substitutions against Simplified output. Needs `pip install opencc-python-reimplemented`; off by default. |
| Robust CSV joining | Single-file mode reads `Original Text` + `Prediction` from the same CSV; two-file mode joins on `--key`. Missing predictions count as deletions and are reported, not silently dropped. |

## Usage

Run from the `MultiMed/` folder.

```bash
# CSV from whisper_asr_infer.py (has both columns)
python -m asr_eval --pred Whisper-small/Test/Chinese_predictions.csv --language Chinese

# Separate reference CSV, joined on an ID column, with a term list
python -m asr_eval --ref multimed/Test/English.csv \
    --pred Whisper-small/Test/English_predictions.csv \
    --key path --language English --terms my_terms.txt --json
```

Synthetic examples are in `examples/asr_eval/`:

```bash
python -m asr_eval --pred examples/asr_eval/en_predictions.csv \
    --language English --terms examples/asr_eval/en_terms.txt
```

```
Utterances: 3
WER: 14.29%  (ref tokens: 21)
CER: 2.63%  (ref chars: 114)
Term recall: 50.00%  (term occurrences: 4, extra in hypotheses: 0)
  100.00%  1/1  +0  aspirin
    0.00%  0/1  +0  ct scan
  100.00%  1/1  +0  hba1c
    0.00%  0/1  +0  hypertension
```

Python API:

```python
from asr_eval import score, term_recall
report = score(refs, hyps, "Chinese")
print(report.wer, report.cer)          # report.wer is MER for Chinese
tr = term_recall(refs, hyps, ["高血壓", "CT"], "Chinese")
print(tr.recall, tr.rows())
```

## Conventions

* CER drops spaces for Chinese and keeps single spaces for the other
  languages (the `jiwer` / `evaluate` convention).
* Term matching uses word boundaries for space-delimited languages and
  substring matching for Chinese.
* No term list or threshold is shipped; supply your own list.

## Tests

```bash
python -m unittest discover -s tests     # or: python -m pytest tests
```
