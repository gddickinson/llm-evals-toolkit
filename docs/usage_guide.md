# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8278, pick a tool, read its help, hover the **?** next to
   any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV.
2. **Command line**: `python -m evalkit list`, `python -m evalkit help TOOL`,
   `python -m evalkit run TOOL responses.jsonl -p name=value -o results/`.
3. **Python**:
   ```python
   from evalkit import registry, io
   data = io.load_path("jsonl", "responses.jsonl")
   res = registry.get("numeric_match").execute(data, {"rel_tol": 2})
   res.save("results/")      # result.json + PNGs + CSVs
   ```

Without a file every tool runs on its synthetic demo data and also reports how close it came to the known truth.
Everything runs offline; no API key or network access is needed.

## Input files

Every tool takes **JSONL** (one JSON object per line), a JSON array, or **CSV/TSV** with the same columns. Column
names are matched case-insensitively, and common aliases are accepted (`id`/`question_id` for `item_id`, `output`/
`completion` for `response`, `gold`/`target`/`answer` for `reference`, `is_correct`/`pass` for `correct`,
`conf`/`prob` for `confidence`). Correctness may be 0/1, true/false, yes/no or a partial-credit number in [0, 1].

| Tools | Columns (one row per ...) |
|---|---|
| exact_match, numeric_match, mc_extract, text_similarity | `item_id, model, response, reference` (response) |
| accuracy_ci, paired_compare, irt_2pl | `item_id, model, correct` (item x model) |
| clustered_se | same + `cluster` (passage / document / template id) |
| prompt_sensitivity | same + `paraphrase` (prompt variant) |
| pass_at_k | `item_id, model, n, c` (problem) or `item_id, model, correct` (sample) |
| rubric_score | `item_id, model, criterion, met[, weight]` (criterion judgement) |
| calibration, selective | `item_id, model, confidence, correct` |
| refusal | `item_id, model, response, set` (`flagged` / `benign`) |
| kappa | one row per item, one column per rater, e.g. `item_id, human, judge` |
| multi_rater | `item_id, rater, label` (rating) |
| judge_bias | `item_id, model_first, model_second, winner[, len_first, len_second]` (judgement) |
| elo_bt | `model_a, model_b, winner` (comparison; winner = a / b / tie or a model name) |
| contamination | `kind` (item / corpus), `id`, `text` |
| eval_set_qc | `item_id, question, answer[, category]` |
| power_analysis | no file: parameters only |

Example JSONL line for the scoring tools:
```json
{"item_id": "num007", "model": "my-model", "response": "The rate is 3.3 µM/s.", "reference": "3.33 µM/s"}
```

To see a valid file for any tool, export its demo input:
```python
from evalkit import registry
registry.get("calibration").demo()["df"].to_json("calibration_demo.jsonl", orient="records", lines=True,
                                                 force_ascii=False)
```

## Parameters that matter most

- **numeric_match `rel_tol`**: match it to the precision the question implies (1% for three significant figures).
  `which = last` reads the final number of a worked answer.
- **mc_extract `letters`**: set `ABCDE` for five options. Report the unparseable rate with the accuracy.
- **accuracy_ci `method`**: Wilson for 0/1 scores, bootstrap for partial credit; never Wald at small n.
- **paired_compare `model_a`, `model_b`**: names exactly as in the `model` column.
- **power_analysis `rho`**: take it from a previous `paired_compare` run ("Outcome correlation").
- **clustered_se `cluster_col`**: whatever makes items fail together (source paper, template, conversation).
- **kappa `order` and `weights`**: list the labels from lowest to highest and use quadratic weights for ordered
  grades.
- **multi_rater `level`**: interval for 1-5 scores, nominal for categories.
- **calibration `n_bins` / `scheme`**: fewer bins for fewer answers; equal-mass when confidences cluster.
- **contamination `n`**: 5-8 for short questions, 13 for long passages; lower `threshold` to catch edited copies.
- **eval_set_qc `threshold`**: 0.8 catches one-word edits of a 15-word question; lower it to find looser
  paraphrases.

## Worked example: compare two models (command line)

```bash
# 1. score free-text numeric answers; the "scored responses" CSV has item_id, model, correct
python -m evalkit run numeric_match responses.jsonl -p rel_tol=1 -o out/score
SCORED=$(ls out/score/*scored_responses*.csv)
# 2. intervals and the paired test straight from that CSV
python -m evalkit run accuracy_ci "$SCORED" -o out/ci
python -m evalkit run paired_compare "$SCORED" -p model_a=base -p model_b=tuned -o out/paired
python -m evalkit run power_analysis -p n_items=400 -p acc_a=0.7 -p delta=0.03 -p rho=0.35
```

## Worked example: validate a judge (Python)

```python
import pandas as pd
from evalkit import registry

pairs = pd.DataFrame({"item_id": ids, "human": human_labels, "judge": judge_labels})
res = registry.get("kappa").execute(pairs, {"order": "incorrect,partial,correct", "weights": "quadratic"})
print({m["label"]: m["value"] for m in res.metrics})

long = pd.DataFrame(rows)          # item_id, rater, label for several humans + the judge
registry.get("multi_rater").execute(long, {"level": "interval", "judge": "my-judge"}).save("out/raters")
```

## Collecting responses (optional, off by default)

`evalkit.adapters` can turn a list of prompts into a JSONL response file. `EchoAdapter` works offline (for testing
a pipeline); `HTTPJSONAdapter` posts JSON to an `https://` endpoint you configure, reads the API key from an
environment variable you name, and refuses to run unless `EVALKIT_ALLOW_NETWORK=1` is set. No provider SDK is
required; nothing in the tests, demos or web app uses the network.

```python
from evalkit.adapters import EchoAdapter, collect, write_jsonl
recs = collect([{"item_id": "q1", "prompt": "Convert 2.5 µM to nM.", "reference": "2500 nM"}],
               EchoAdapter("2500 nM"), model="echo", n_samples=3)
write_jsonl(recs, "responses.jsonl")
```
