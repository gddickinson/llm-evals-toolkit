# Scientific LLM Evaluation Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests
- [x] 21 tools in 6 areas (scoring, statistics, judges & agreement, rankings, calibration & abstention, robustness &
      data quality), each with synthetic ground truth and truth-vs-estimate metrics
- [x] JSONL / JSON / CSV input with column aliases; scored-response CSV that feeds the statistics tools
- [x] Validation against published worked examples (Krippendorff 2011, Fleiss 1971, Wilson interval)
- [x] 6 workflows, 56-term glossary, interactive error-bar explorer (JS, tested in node)
- [x] Optional, disabled-by-default response-collection adapters (no provider SDK)

## Next
- [ ] Clustered (passage-level) bootstrap option in `paired_compare` and `rubric_score`
- [ ] Multiple-comparison correction (Holm, Benjamini-Hochberg) when comparing many models
- [ ] Marginal maximum likelihood (EM with quadrature) for `irt_2pl`, and a 3PL guessing parameter for MC items
- [ ] Debiased / smoothed calibration error (e.g. kernel or adaptive-binning ECE) next to binned ECE
- [ ] Length-controlled win rates in `elo_bt` using the `judge_bias` length term
- [ ] Example response files under `docs/examples/` for each input format

## Ideas
- [ ] Item selection for a short benchmark from IRT information (tinyBenchmarks-style)
- [ ] Contamination: answer-overlap and canary-string checks; per-item performance gap flagged vs clean items
- [ ] Self-consistency confidence (agreement among sampled answers) as a calibration input
- [ ] Sequential testing for evals that run continuously (stop early when the difference is clear)
