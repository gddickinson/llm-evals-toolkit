# Scientific LLM Evaluation Toolkit

`evalkit` measures how well language models do scientific work, with the statistics taken seriously. It scores
model responses (exact and normalised matching, numbers with units and tolerances, multiple-choice extraction,
rubrics, string similarity, pass@k), puts honest error bars on the results (Wilson and bootstrap intervals, paired
tests, power analysis, clustered standard errors), validates LLM judges against human raters (kappa, Krippendorff's
alpha, position and verbosity bias), checks calibration and abstention, ranks models (Bradley-Terry, Elo, item
response theory) and audits eval sets (duplicates, contamination, prompt sensitivity). Everything runs **offline**
on response files you already have (JSONL or CSV); no API key, no network, no paid calls. Every tool ships with
synthetic demo data from simulated models with known accuracies, biases and contamination, and reports how close
it gets to that truth.

![Home page](docs/img/home.png)

## Who it is for

- **Lab and team tasks**: deciding whether a new model or prompt really beats the old one on a science QA set;
  checking that an automatic grader agrees with people; finding out whether a model knows when it is wrong; cleaning
  a question bank before using it; ranking models from preference votes.
- **Job roles**: research engineer (evals), model evaluation scientist, applied AI scientist, AI-for-science
  researcher, data scientist.

## Tools

21 tools in 6 areas (12 routine, 9 advanced). Each has a help page (what it does, when to use it, how it works,
pitfalls), tooltips on every parameter, references, and a demo with known ground truth.

| id | area | level | what it does |
|---|---|---|---|
| `exact_match` | Scoring | routine | Exact, normalised (SQuAD) or contains matching with aliases |
| `numeric_match` | Scoring | routine | Numbers with units (nM/µM/mM, Da/kDa, nm/µm, s/ms ...) and relative/absolute tolerance |
| `mc_extract` | Scoring | routine | Robust multiple-choice letter extraction with an unparseable rate |
| `rubric_score` | Scoring | routine | Weighted checklist scores with critical criteria and bootstrap CIs |
| `text_similarity` | Scoring | routine | Token F1 and ROUGE-L for short free-text answers |
| `pass_at_k` | Scoring | routine | Unbiased pass@k from n samples (vs the biased plug-in) |
| `accuracy_ci` | Statistics | routine | Wilson / Clopper-Pearson / bootstrap / Wald intervals plus a coverage simulation |
| `paired_compare` | Statistics | routine | McNemar, paired bootstrap and permutation test for two models |
| `power_analysis` | Statistics | advanced | Items needed, power and minimum detectable effect, with a simulation check |
| `clustered_se` | Statistics | advanced | Cluster-robust standard errors, design effect and ICC for items sharing a passage |
| `kappa` | Judges & agreement | routine | Cohen's kappa (weighted), confusion matrix, judge precision/recall |
| `multi_rater` | Judges & agreement | advanced | Krippendorff's alpha, Fleiss' kappa, leave-one-rater-out, judge offset |
| `judge_bias` | Judges & agreement | advanced | Position and verbosity bias of a pairwise judge, swap consistency |
| `elo_bt` | Rankings | routine | Bradley-Terry ratings with bootstrap CIs and rank ranges, plus online Elo |
| `irt_2pl` | Rankings | advanced | 2PL item response theory: ability, difficulty, discrimination, broken items |
| `calibration` | Calibration & abstention | advanced | Reliability diagram, ECE, Brier decomposition, calibration slope |
| `selective` | Calibration & abstention | advanced | Risk-coverage curve, AURC, AUROC, abstention threshold for a target risk |
| `refusal` | Calibration & abstention | routine | Refusal rate on flagged prompts vs over-refusal on benign prompts |
| `prompt_sensitivity` | Robustness & data quality | advanced | Spread across paraphrases (noise-corrected), flip rate, Cochran's Q |
| `contamination` | Robustness & data quality | advanced | Word n-gram overlap between eval items and a supplied corpus |
| `eval_set_qc` | Robustness & data quality | routine | Duplicates (MinHash), conflicting keys, missing answers, balance, lengths |

Six worked workflows chain them (compare two models properly; validate an LLM judge; calibration and abstention
study; build a clean eval set; rank models from pairwise preferences; grade open-ended answers), and an
interactive **error-bar explorer** shows in the browser how interval width and power depend on eval size.

![Calibration result](docs/img/result_calibration.png)

## Quick start

```bash
git clone https://github.com/gddickinson/llm-evals-toolkit && cd llm-evals-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m evalkit list                         # every tool by area
python -m evalkit run paired_compare           # demo data, prints headline numbers
python run_web.py                              # web app on http://127.0.0.1:8278
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8278 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).
Open http://127.0.0.1:8278 (local only). Pick a tool, read its help, hover the **?** next to any parameter, upload a
JSONL or CSV file (or keep the demo data) and press **Run**. Tables download as CSV. The **Explorer** page is a
live eval-size calculator.

## Command line

```bash
python -m evalkit list
python -m evalkit help numeric_match
python -m evalkit run numeric_match responses.jsonl -p rel_tol=2 -p which=last -o results/numeric
python -m evalkit run power_analysis -p n_items=400 -p delta=0.03 -p rho=0.4
```
Results go to the output folder: `result.json`, one CSV per table, one PNG per image. The scoring tools write a
"scored responses" CSV with a `correct` column that the statistics tools read directly.

## Python API

```python
from evalkit import io, registry
from evalkit.core_stats import wilson, paired_n, clustered_se
from evalkit.core_units import numeric_match

numeric_match("2.5e-6 M", "2500 nM")["status"]          # 'correct'
paired_n(0.75, 0.03, rho=0.4)                            # 1881 items for 80% power
df = io.load_path("jsonl", "responses.jsonl")
res = registry.get("calibration").execute(df, {"n_bins": 15})
res.save("results/calibration")
```
The pure functions live in `core_*.py` (statistics, units, text, agreement, rankings, calibration); tools in
`evalkit/tools/` wrap them into results. See [docs/usage_guide.md](docs/usage_guide.md).

## Static demo site

`python scripts/build_static.py --out site` exports every tool's demo result (computed by the Python code) plus the
docs to plain JSON and HTML (about 0.3 MB), suitable for GitHub Pages. Uploading your own files needs the local app.

## Input formats

JSONL (one JSON object per line), a JSON array, or CSV/TSV. Typical columns: `item_id, model, response, reference`
for scoring; `item_id, model, correct` for statistics and IRT; `item_id, model, confidence, correct` for
calibration; `model_a, model_b, winner` for rankings; `item_id, rater, label` for agreement; `kind, id, text` for
contamination; `item_id, question, answer` for eval-set QC. Aliases (`id`, `output`, `gold`, `is_correct` ...) are
recognised. The full table is in the [usage guide](docs/usage_guide.md#input-files).

Optional: `evalkit.adapters` can collect responses from an API into JSONL. It is disabled unless
`EVALKIT_ALLOW_NETWORK=1` is set, reads its key from an environment variable, uses only the standard library (no
provider SDK) and is never used by tests or demos.

## Validation summary

Measured on the seeded synthetic demos (details and more numbers in [docs/methods.md](docs/methods.md)).

| Tool | Check | Result |
|---|---|---|
| numeric_match | verdict = truth, 180 responses in mixed units | 1.000 (string match: 0.056 accuracy) |
| mc_extract | extracted letter = true choice, 288 responses | 0.962 (naive first letter: 0.656) |
| pass_at_k | max abs error vs true pass@k, k = 1, 5, 10 | 0.012 (plug-in biased by -0.014) |
| accuracy_ci | coverage at n = 30, p = 0.9 (target 0.95) | Wilson 0.974, bootstrap 0.956, Wald 0.804 |
| power_analysis | simulated McNemar power at the computed n (target 0.80) | 0.794 |
| clustered_se | CI coverage, 60 passages x 5 items | clustered 0.944 vs naive 0.880 |
| multi_rater | Krippendorff (2011) worked example | 0.743 / 0.815 / 0.849 (exact match) |
| judge_bias | position / verbosity bias, mean of 20 seeds (true 0.50 / 0.70) | 0.505 / 0.705 |
| elo_bt | rank correlation with true strengths; max error | 1.0; 25.9 Elo points |
| irt_2pl | correlation with true ability / difficulty; wrong keys found | 0.979 / 0.928; 6 of 6 |
| calibration | ECE vs true continuous ECE; slope vs true 0.55 | 0.141 vs 0.135; 0.608 |
| selective | accuracy at 80% coverage vs population truth | within 0.032 |
| contamination | recall / precision at n = 6 | 0.95 / 1.00 |
| eval_set_qc | planted duplicate and conflict pairs found | 22/22, 5/5, no false pairs |

![Power analysis result](docs/img/result_power_analysis.png)

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q                      # 160+ tests, about 10 s
python -m ruff check .
python scripts/screenshots.py --static "" tools explorer tool/calibration   # browser smoke test (Playwright)
```
Tests check every tool against its ground truth with tolerances, reproduce published worked examples
(Krippendorff's alpha, Fleiss' kappa, Wilson interval), cover edge cases (empty input, missing columns, impossible
parameters) and run the web API, the static build and the JavaScript maths.

## Project layout

```
evalkit/
  registry.py results.py render.py io.py frames.py cli.py   framework, loaders, column handling
  core_stats.py core_units.py core_text.py                   intervals, tests, power; units; text, MinHash
  core_agree.py core_rank.py core_calib.py                   kappa/alpha; Elo/BT/IRT; calibration
  synth_items.py synth_scoring.py synth_stats.py ...          synthetic data with ground truth
  tools/        scoring_match, scoring_graded, statistics_ci, statistics_design, agreement, judge_bias,
                rankings, calibration, data_quality
  adapters/     optional response collection (off by default)
  web/          FastAPI app + static front end
docs/           usage guide, methods and validation, screenshots
scripts/        build_static.py, screenshots.py
tests/          contract tests + one test file per area
```
See [INTERFACE.md](INTERFACE.md) for every module and function.

## Credits

Built by George Dickinson with Claude Code (Anthropic). Methods are from the cited papers, notably Wilson (1927),
McNemar (1947), Cohen (1960), Fleiss (1971), Krippendorff (2004), Bradley and Terry (1952), Hunter (2004), Birnbaum
(1968), Guo et al. (2017), Geifman and El-Yaniv (2017), Chen et al. (2021), Broder (1997), Brown et al. (2020),
Zheng et al. (2023) and Miller (2024, "Adding error bars to evals"). All demo data are synthetic and benign.

## Licence

MIT (see LICENSE).
