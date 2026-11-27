# INTERFACE: navigation map

Package `evalkit` (Scientific LLM Evaluation Toolkit). Read this before opening source files.

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, tool table, quick start, "Run the web app", CLI, Python API, validation summary |
| `CLAUDE.md` | Collaboration notes for Claude Code |
| `ROADMAP.md`, `SESSION_LOG.md` | Plans (Done / Next / Ideas) and dated session entries |
| `docs/usage_guide.md` | Input formats per tool, key parameters, CLI and Python worked examples, adapters |
| `docs/methods.md` | Per tool: algorithm, assumptions, validation as measured, references |
| `docs/img/` | Screenshots used by the README (`home.png`, `tools.png`, `result_*.png`, `tool_*.png`, `explorer.png`) |
| `run_web.py` | Starts the FastAPI app on http://127.0.0.1:8278 |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `requirements*.txt`, `pyproject.toml` | Pinned dependencies (numpy, scipy, pandas, fastapi ...; no LLM SDK) |

## Framework modules (`evalkit/`)
| Module | Key contents |
|---|---|
| `registry.py` | `Param`, `Tool` (`execute`, `resolve`, `describe`), `register`, `get`, `all_tools`, `areas`, `LEVELS` |
| `results.py` | `Result` (`metric`, `image`, `table`, `plot`, `note`, `to_dict`, `save`); `_clean` (JSON-safe, incl. pandas) |
| `render.py` | Colour maps and `to_png_data_url` for image blocks (heatmaps of confusion / win rates) |
| `io.py` | Loaders by input kind: `load_jsonl` (JSONL, JSON array, or CSV by extension), `load_table`, `load_text`; `load`, `load_path`, `KINDS` |
| `frames.py` | Input handling shared by tools: `unpack` (DataFrame or demo dict), `need` (column aliases), `as01`, `pick_models`, `wide_correct` |
| `cli.py`, `__main__.py` | `python -m evalkit list / help TOOL / run TOOL [FILE] -p k=v -o DIR` |
| `glossary.py` | `GLOSSARY` (56 terms) |
| `workflows.py` | `WORKFLOWS` (6 workflows with roles and steps) |

## Method cores (pure functions, no Result objects)
| Module | Functions |
|---|---|
| `core_stats.py` | `wilson`, `wald`, `clopper_pearson`, `bootstrap_mean_ci`, `ci`; `mcnemar`, `paired_bootstrap`, `permutation_paired`, `unpaired_diff_ci`; `joint_probs`, `paired_power`, `paired_n`, `unpaired_n`, `paired_mde`, `simulate_power`; `clustered_se`, `naive_se`, `icc_oneway`; `logistic_fit` (Newton/IRLS with SEs) |
| `core_units.py` | `UNITS` table, `canon_unit` (incl. `a/b` compounds), `parse_quantities`, `pick_quantity`, `numeric_match` |
| `core_text.py` | `normalise`, `token_f1`, `lcs_len`, `rouge_l`; `extract_choice`, `first_letter_naive`; `is_refusal`; `word_ngrams`, `shingles`, `jaccard`, `minhash`, `near_duplicate_pairs` (LSH) |
| `core_agree.py` | `confusion`, `kappa_from_table`, `cohen_kappa`, `fleiss_kappa`, `krippendorff_alpha` (nominal/ordinal/interval), `ratings_matrix` |
| `core_rank.py` | `outcomes` (pairwise table parsing), `elo`, `bradley_terry` (MM), `bootstrap_bt`, `irt_2pl` (penalised JML), `point_biserial`, `ELO_SCALE` |
| `core_calib.py` | `bins`, `reliability` (ECE/MCE), `brier`, `murphy`, `recalibration_fit`, `risk_coverage`, `aurc`, `selective_at`, `auroc` |

## Synthetic data (ground truth for demos and tests)
| Module | Generators |
|---|---|
| `synth_items.py` | `FACTS` (benign cell-biology facts), `numeric_items` (conversions, Michaelis-Menten, dilutions), `mc_items`, `random_questions`, `FILLER_WORDS`, `STEMS` |
| `synth_scoring.py` | `exact_demo`, `numeric_demo`, `mc_demo`, `similarity_demo`, `rubric_demo`, `passk_demo` |
| `synth_stats.py` | `offset_for`, `correctness` (item difficulty, clusters), `ci_demo`, `paired_demo`, `clustered_demo`, `simulate_cluster_means`, `irt_demo` |
| `synth_judges.py` | `kappa_demo`, `raters_demo`, `pairwise_demo`, `judge_bias_demo` |
| `synth_calib.py` | `calibration_demo`, `true_curve`, `selective_demo`, `refusal_demo` (flagged prompts are content-free placeholders) |
| `synth_data.py` | `paraphrase_demo`, `contamination_demo`, `evalset_demo` |

## Tools (`evalkit/tools/`, importing the package registers them)
| Module | Tool ids (level) | Helper functions |
|---|---|---|
| `scoring_match.py` | `exact_match` (R), `numeric_match` (R), `mc_extract` (R) | `score_exact`, `scored_table` |
| `scoring_graded.py` | `rubric_score` (R), `text_similarity` (R), `pass_at_k` (R) | `rubric_scores`, `pass_at_k` |
| `statistics_ci.py` | `accuracy_ci` (R), `paired_compare` (R) | `coverage`, `compare_paired` |
| `statistics_design.py` | `power_analysis` (A), `clustered_se` (A) | |
| `agreement.py` | `kappa` (R), `multi_rater` (A) | |
| `judge_bias.py` | `judge_bias` (A) | `judge_design`, `swap_consistency` |
| `rankings.py` | `elo_bt` (R), `irt_2pl` (A) | |
| `calibration.py` | `calibration` (A), `selective` (A), `refusal` (R) | |
| `data_quality.py` | `prompt_sensitivity` (A), `contamination` (A), `eval_set_qc` (R) | `cochran_q`, `sensitivity`, `overlap_scores` |

Areas: Scoring, Statistics, Judges & agreement, Rankings, Calibration & abstention, Robustness & data quality.

## Optional adapters (`evalkit/adapters/`)
`base.py`: `Adapter` (interface), `EchoAdapter` (offline), `HTTPJSONAdapter` (generic https JSON; needs
`EVALKIT_ALLOW_NETWORK=1` and a key in an env var), `NetworkDisabled`, `collect`, `write_jsonl`. Not used by tools,
tests (except offline checks), demos or the web app.

## Web (`evalkit/web/`)
| File | Purpose |
|---|---|
| `app.py` | FastAPI: `/api/info`, `/api/tools`, `/api/demo/{id}`, POST `/api/run/{id}`, `/api/glossary`, `/api/workflows`, `/api/docs/{name}`; `STATIC_ENDPOINTS` |
| `static/core.js`, `static/style.css` | Shared kit (do not edit) |
| `static/main.js`, `index.html` | Router entry, nav (Tools, Workflows, Explorer, Glossary, Docs) |
| `static/home.js`, `tools.js`, `result.js`, `plot.js`, `workflows.js`, `docs.js`, `md.js`, `static_api.js` | Pages and renderers from the template |
| `static/explorer.js`, `explorer_math.js` | Interactive error-bar explorer (Wilson width, paired power, MDE) |
| `static/background.js`, `icon.svg`, `style_app.css` | Results-matrix background animation, icon, project styles |
| `static/*.test.mjs` | Node tests (`plot`, `explorer`) run by `tests/test_web.py` |

## Scripts
`scripts/build_static.py` (static demo site from the real API responses), `scripts/screenshots.py` (Playwright
smoke test and `docs/img` screenshots).

## Tests (`tests/`)
`test_registry.py` and `test_web.py` (contract), `test_scoring.py`, `test_statistics.py`, `test_agreement.py`,
`test_calibration.py`, `test_rankings.py`, `test_data_quality.py`, `test_io_adapters.py`.

## Data flow
Response file (JSONL/CSV) -> `io.load_jsonl` -> DataFrame -> tool `_run` (`frames.need` maps columns) -> `core_*`
functions -> `Result` -> CLI folder (`result.json`, CSV, PNG) / web JSON / static site. Demo path: `synth_*` ->
`{"df", "truth"}` -> the same `_run`, which adds truth-vs-estimate metrics. Scoring tools emit a "scored responses"
table (`item_id, model, correct`) that the statistics, calibration and ranking tools read.
