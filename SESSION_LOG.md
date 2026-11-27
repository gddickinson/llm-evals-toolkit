# Session log

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created and first full build
**Built.** Scaffolded from the shared analysis-toolkit template, then replaced the example tool with 21 tools
(12 routine, 9 advanced) in 6 areas: Scoring (exact_match, numeric_match, mc_extract, rubric_score,
text_similarity, pass_at_k), Statistics (accuracy_ci, paired_compare, power_analysis, clustered_se), Judges &
agreement (kappa, multi_rater, judge_bias), Rankings (elo_bt, irt_2pl), Calibration & abstention (calibration,
selective, refusal), Robustness & data quality (prompt_sensitivity, contamination, eval_set_qc). Added a `jsonl`
input kind, `frames.py` column handling, six `core_*` method modules, six `synth_*` generators, optional
`adapters/` (off by default), 6 workflows, 56 glossary terms, a results-matrix background, a new icon and an
interactive error-bar explorer page.

**Decisions.**
- Offline only: no API calls, no provider SDK; the adapter needs `EVALKIT_ALLOW_NETWORK=1` plus a key env var.
- Demo questions are generated benign cell-biology facts and calculations; flagged prompts in the refusal demo are
  content-free placeholders.
- IRT uses penalised joint ML (fast, transparent) rather than marginal ML; noted in help and roadmap.
- Contamination default n = 6 words (short questions), chosen from the measured n sweep.
- Scoring tools emit a full "scored responses" table so CLI outputs chain into the statistics tools.

**Measured validation** (seeded demos; full list in docs/methods.md): numeric_match verdict = truth 180/180;
mc_extract 0.962 vs naive 0.656; Wilson coverage 0.974 vs Wald 0.804 (n = 30, p = 0.9); power formula n = 1881 ->
simulated power 0.794; clustered CI coverage 0.944 vs naive 0.880; Krippendorff (2011) example reproduced exactly
(0.743 / 0.815 / 0.849), Fleiss example 0.210; judge-bias recovery over 20 seeds 0.505 / 0.705 (true 0.5 / 0.7);
BT rank correlation 1.0, max error 25.9 Elo; IRT ability r = 0.979, 6/6 wrong keys; calibration slope 0.608 (true
0.55); contamination recall 0.95, precision 1.00; eval_set_qc found all planted duplicates and conflicts.

**Bugs caught by tests.** MinHash with small multipliers preserved hash order (all signatures equal); RNG streams
shared between contamination items and corpus filler created accidental overlaps; MDE search failed where the
chosen correlation is impossible for large differences.

**Checks.** pytest (160+ tests) pass; ruff clean; static smoke test of every route and tool page with no failures;
every source file under 500 lines.

**Next.** See ROADMAP.md "Next": clustered bootstrap in paired tests, multiplicity correction, marginal-ML IRT,
example input files.
