# pipeline-fault-slm

A small language model (SLM) that diagnoses data-pipeline failures and picks a
safe remediation, built to show that a small, narrowly fine-tuned model can do
a focused data-engineering job well, cheaply and with an audit trail.

> All data in this repository is synthetic. Pipeline, table and column names
> are invented. Nothing here comes from any employer or client.

## Idea

1. A seeded generator produces realistic pipeline failure logs (schema drift,
   null spikes, duplicate events, late data, bad timestamps, partition skew),
   each paired with the correct structured action.
2. A small open model (for example Qwen2.5-0.5B/1.5B or Llama-3.2-1B) is
   fine-tuned with LoRA to read a log and emit a JSON action.
3. An agent loop executes the chosen action through a small set of safe tools
   and writes every step to an audit log.
4. An eval harness compares the SLM with a rule-based baseline and the
   untuned base model on held-out faults.

## Layout

```
pipeline-fault-slm/
├── src/
│   ├── faults/      # synthetic fault generator
│   ├── baseline/    # keyword/rule-based diagnoser
│   ├── dataset/     # train/val/test and reworded test builders (JSONL)
│   ├── agent/       # action validation, safe tools, agent loop, audit log
│   ├── inference/   # constrained JSON inference wrapper and mock model
│   ├── demo/        # local web demo (standard library only)
│   └── eval/        # metrics and comparison harness
├── notebooks/       # Colab/Kaggle LoRA training notebook
├── tests/           # unit tests
└── docs/            # design notes and results
```

## Roadmap

1. [x] Synthetic fault generator with a fixed seed
2. [x] Rule-based baseline diagnoser, with tests
3. [x] Dataset builder: train/val/test split to instruction-tuning JSONL
4. [x] Action schema validation (closed action vocabulary, required params)
5. [x] Eval harness: accuracy, valid-JSON rate and per-fault confusion
6. [x] Colab/Kaggle LoRA fine-tuning notebook (see `docs/training.md`; not yet executed)
7. [x] Inference wrapper with constrained JSON output and a mock model for tests
8. [x] Safe tools (quarantine, dedupe, replay, normalize, repartition) on a toy table
9. [x] Agent loop with audit log and guardrails (allow-list, dry-run, max steps)
10. [x] Comparison report: SLM vs baseline vs base model
11. [x] Demo UI and docs with results (rule baseline only; model runs pending)

## Status

Every roadmap step has code and CPU tests. The LoRA notebook has not been
executed, so the only measured results are the rule baseline's
([docs/results.md](docs/results.md)): 100% on the templated synthetic test
split and 0% on a reworded copy of it. Both are expected from how the splits are
written, and neither yet shows whether a model adds value.

## Demo

```
python -m src.demo.app            # open http://127.0.0.1:8000
```

Pick a synthetic fault, see the diagnosed action and a dry-run or applied step
on a toy table, or paste a log for a diagnosis only. See
[docs/demo.md](docs/demo.md).

## Running the tests

```
pip install pytest
pytest
```

## Building the dataset

```
python -m src.dataset.builder --out data --n 600 --seed 42
```

Writes `train.jsonl`, `val.jsonl` and `test.jsonl` (80/10/10, stratified by
fault type, disjoint by sample id). Each line has `prompt`, `completion` (the
target JSON action) and a chat-style `messages` list for SFT trainers. An `--n`
below 18 (three per fault type) is refused, since some fault types, or the whole
val and test files, would be missing.

```
python -m src.dataset.reworded --out data --n 600 --seed 42
```

Writes `test_reworded.jsonl`: the same test faults and labels with the message
lines rephrased in wording the rule baseline does not match, to check whether a
predictor depends on the training templates. Ids end in `-R`.

## Validating model output

```python
from src.agent import parse_action
result = parse_action(model_text)   # tolerates a ```json fence
result.ok, result.errors, result.action
```

`src/agent/schema.py` enforces the closed action vocabulary: a known action,
exactly its required params (missing or extra params are rejected),
identifier-safe names, an integer partition count from 1 to 4096 and an ordered
replay window of real calendar minutes. An object that repeats a key is rejected
as ambiguous instead of keeping the last value. Malformed output (an unhashable
action name, extremely deep nesting) is reported as invalid rather than raising.
Nothing unvalidated reaches a tool.

## Evaluating a predictor

```
python -m src.dataset.builder --out data --n 600 --seed 42
python -m src.eval.harness --data data/test.jsonl
```

`src/eval/harness.py` scores any `prompt -> text` callable (the rule baseline,
a mock model, a fine-tuned SLM) on held-out records and reports valid-JSON
rate, action accuracy, exact match (action plus all params) and a per-fault
confusion of predicted actions (`<invalid>` for unparseable or schema-failing
output).

## Inference wrapper

```python
from src.inference import ActionModel, MockModel
model = ActionModel(generator, max_retries=2)   # generator: (messages, prefill) -> text
result = model.predict(log)                     # ok, action, errors, attempts
```

`src/inference/wrapper.py` rebuilds the training prompt, prefills the reply with
`{"action": "` to keep output inside a JSON action object, extracts the first
balanced JSON object, validates it with the action schema and retries with the
validation errors fed back. Unvalidated output is never returned as `ok`.
`action_json_schema()` exports the vocabulary for grammar-guided decoders,
including value rules (identifier names, fixed choices, the partition range and
the timestamp shape; calendar validity and window order are still checked only by
the validator), and
`ActionModel.as_predictor()` plugs any model into the eval harness. `MockModel`
scripts replies for CPU-only tests.

## Safe tools

```python
from src.agent import ToyTable, apply_action
table, report = apply_action(table, action)   # action: a validated model output
```

`src/agent/tools.py` implements the six actions on an in-memory `ToyTable`.
Tools are pure (they return a new table and a `ToolReport`, never mutate), the
action is schema-validated and must target the supplied table, `add_column_mapping`
refuses to overwrite an existing column or to rename from or to the internal
`_partition` column that `repartition` writes, and `normalize_timestamps` quarantines
values it cannot parse instead of guessing. `quarantine_records`, `deduplicate`,
`normalize_timestamps` and `repartition` refuse a column that no row in a
non-empty table has, so a misspelt or made-up name cannot quarantine every row or
be logged as applied. `replay_window` is idempotent,
compares `event_ts` in UTC and does not re-add a row that is already in the table
or its quarantine, including after `repartition` or after `event_ts` has been
normalized. Rows are matched on content, so a row changed in other ways (for
example by a column rename) is not recognised. Nested values (JSON lists and
objects) are compared by content, both there and when `deduplicate` keys on
such a column. `repartition` puts keys that compare equal, such as `1` and `1.0`
or the same object with its fields in another order, in the same partition.

The rule baseline (`src.baseline.diagnose`) validates its own action against this
schema and returns `None` (no answer) when a rule matched but extracted an
out-of-range value, such as a partition hint of 0 or a replay window that ends
before it starts.

## Agent loop

```python
from src.agent import AgentLoop
loop = AgentLoop(model, allowed_actions=["deduplicate"], dry_run=True, max_steps=3,
                 audit_path="audit.jsonl")
result = loop.run(table, log)   # result.table, result.audit, result.stopped
```

`src/agent/loop.py` asks the model for an action and runs it through guardrails
before the safe tools: an action allow-list, dry-run mode (computed and logged,
table untouched), a max-steps cap and a repeat guard (same action twice in a
row stops the run). Invalid model output, tool errors and a model call that raises
(status `model_error`) are logged and stop the run; the result keeps the table and
audit entries from the steps before it. Every step is appended to the audit log (in memory and, optionally, JSONL)
with timestamp, status, action and tool report; for `normalize_timestamps` the
report also counts the unparseable rows it quarantines (or, in a dry run, would
quarantine), which `changed` leaves out. Pass `next_log` to re-inspect
the table after each step for multi-step remediation.

## Comparison report

```
python -m src.eval.compare --data data/test.jsonl \
    --pred base-model=preds_base.jsonl --pred slm-lora=preds_slm.jsonl --out comparison.md
```

`src/eval/compare.py` scores the rule baseline plus any number of named systems
on the same held-out split and prints a markdown table (valid JSON, action
accuracy, exact match) with per-fault exact match. Model outputs generated on a
GPU are passed as predictions JSONL (`{"id", "output"}` per line), so the report
runs on CPU with no model or network. Missing parent folders of `--out` are
created. Missing predictions count as invalid and the
command warns how many there are. A predictions file with no id in common with the
split (such as `preds_slm.jsonl` scored against `test_reworded.jsonl`) is refused
instead of being reported as 0%. So is a repeated system name, including
`rule-baseline`, which would otherwise silently replace that row. A predictions
file that repeats an id (for example two runs appended together) is refused too,
rather than scoring only the last output for that record. A line without an `id`
or without a string `output` is refused as well: an action saved as a nested
JSON object instead of raw model text would otherwise be scored as invalid.
Stored outputs are replayed by prompt, so a split in which two records share a
prompt but their predictions differ (or only one has a prediction) is refused
rather than scoring one record with the other's output. The builders' splits have
a random timestamp and run id in every log, so this is aimed at hand-made files.

The training notebook produces both model files: `hf_predictor(model, tokenizer)`
in `src/inference/hf.py` runs a chat model on the test prompts and
`write_predictions` saves its raw outputs, once with the LoRA adapter switched
off (base model) and once with it on. It does this for `test.jsonl` and again
for the reworded split, writing `comparison.md` and `comparison_reworded.md`.
