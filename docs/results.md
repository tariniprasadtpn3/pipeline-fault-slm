# Results

Measured on the synthetic held-out split (`--n 600 --seed 42`, 60 test records,
10 per fault type) and on a reworded copy of it. Only the rule baseline has been
run. The untuned base model
and the LoRA-tuned SLM have **not** been run yet (the training notebook is
committed unexecuted), so no numbers are claimed for them.

## Rule baseline: templated test split

| system | n | valid JSON | action acc | exact match |
|---|---:|---:|---:|---:|
| rule-baseline | 60 | 100.0% | 100.0% | 100.0% |

Exact match by fault type:

| fault type | rule-baseline |
|---|---:|
| bad_timestamp | 10/10 |
| duplicate_events | 10/10 |
| late_data | 10/10 |
| null_spike | 10/10 |
| partition_skew | 10/10 |
| schema_drift | 10/10 |

## Rule baseline: reworded test split

The same 60 faults and labels, with the message lines rewritten in two other
phrasings per fault type (`src/dataset/reworded.py`). The run header is
unchanged and every value the action needs is still in the log.

| system | n | valid JSON | action acc | exact match |
|---|---:|---:|---:|---:|
| rule-baseline | 60 | 0.0% | 0.0% | 0.0% |

Exact match by fault type:

| fault type | rule-baseline |
|---|---:|
| bad_timestamp | 0/10 |
| duplicate_events | 0/10 |
| late_data | 0/10 |
| null_spike | 0/10 |
| partition_skew | 0/10 |
| schema_drift | 0/10 |

## How to read this

The perfect score on the templated split is expected and says little about
real-world quality: the regex rules were written against the same fixed message
templates the generator uses. On that split a fine-tuned model can at best tie
the baseline.

The zero on the reworded split is by construction too: the phrasings were chosen
so that no rule matches (a test enforces it), and the baseline answers nothing
rather than answering wrongly. It is not a measurement of how often rules fail
on real logs. Its use is to leave room for a difference: a model trained only on
the templated wording has to read these messages to score. A good score would
show that it copes with these twelve hand-written phrasings, not with logs in
general. Reordered and noisy lines are not covered.

## Reproduce

```
python -m src.dataset.builder --out data --n 600 --seed 42
python -m src.eval.compare --data data/test.jsonl
python -m src.dataset.reworded --out data --n 600 --seed 42
python -m src.eval.compare --data data/test_reworded.jsonl
```

`tests/test_results_doc.py` fails if the tables above drift from the code.

## Adding model results

The [training notebook](training.md) writes `preds_base.jsonl`,
`preds_slm.jsonl` and `comparison.md`. To rebuild the report from saved
predictions on any machine (no GPU needed):

```
python -m src.eval.compare --data data/test.jsonl \
    --pred base-model=preds_base.jsonl --pred slm-lora=preds_slm.jsonl \
    --out comparison.md
```

Copy the tables from `comparison.md` into this file.

The notebook does not yet generate predictions for `test_reworded.jsonl`. Those
records have their own ids (ending in `-R`), so predictions saved for
`test.jsonl` count as missing there; run the models on the reworded prompts and
pass the new files with `--data data/test_reworded.jsonl`.
