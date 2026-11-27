# Methods and validation

For each tool: the algorithm, its assumptions, and how it was checked on synthetic data with known ground truth.
All numbers below were measured by running the code (default parameters, the seeded demo data) on 2026-11-27;
`tests/` re-checks them with tolerances. Synthetic data are generated in `evalkit/synth_*.py`; no real benchmark,
model output or personal data is used. Demo questions are benign, generated cell-biology facts and calculations.

## Scoring

### exact_match: exact and normalised matching
**Algorithm.** `exact`: string equality after trimming. `normalised`: SQuAD normalisation (NFKC, strip an answer
lead-in, lower case, drop punctuation and a/an/the, collapse whitespace), then equality. `contains`: the normalised
reference occurs as whole words in the normalised response. References may list aliases separated by `|`.
**Assumptions.** One canonical answer (plus listed aliases) per item.
**Validation.** 4 simulated models x 24 facts x 2 repeats (192 responses, nine surface styles). Agreement of the
verdict with the true correctness: exact 0.448, normalised 0.906, contains 0.948. Normalised matching never gave
false credit; its misses are answers with trailing commentary ("..., which is a well-known fact"), which
`contains` accepts. `contains` would also accept hedged lists ("X or possibly Y"), which the demo includes.
**References.** Rajpurkar et al. 2016 (SQuAD).

### numeric_match: numbers with units and tolerance
**Algorithm.** Regex for plain, comma-grouped and scientific numbers (`2.5e-6`, `2.5 x 10^-6`) followed by an
optional unit; units come from a table (dimension, factor) with SI prefixes and aliases; compound `a/b` units divide
factors. The answer quantity is the last (or first) number whose dimension matches the reference; it is converted to
the reference's unit and accepted if `|pred - ref| <= max(abs_tol, rel_tol |ref|)`.
**Assumptions.** Linear units only (no °C/K offsets, no pH or dB).
**Validation.** 60 generated problems x 3 models (180 responses), correct answers in random equivalent units.
Scorer verdict = truth for 180/180 (agreement 1.000); every planted unit slip (x1000) and arithmetic error was
scored wrong, every "no number" response flagged. String matching of the same responses: 0.056 accuracy.
Hand-checked unit cases in `tests/test_scoring.py` (nM/µM/M, mM/s vs µM/s, kDa/Da, min/s, Å/nm, mL/µL).
**References.** Hendrycks et al. 2021 (MATH); BIPM SI brochure 2019.

### mc_extract: multiple-choice extraction
**Algorithm.** Ordered rules: explicit phrase ("answer is", "Answer:", "correct option is"; the last one wins),
`\boxed{}`, bold, leading letter, bracketed letter, bare capital. Two different letters from one rule = ambiguous =
unparseable.
**Validation.** 288 responses with known chosen letter in nine styles: extraction accuracy 0.962 (the misses are
the lower-case "my choice: (b)" style, deliberately unsupported outside explicit phrases); the naive
first-capital-letter shortcut 0.656. Unparseable rate 0.080 (hedges and refusals plus the lower-case misses).
**References.** Hendrycks et al. 2021 (MMLU); Zheng et al. 2024 (MC selection bias).

### rubric_score: rubric and checklist scoring
**Algorithm.** Item score = sum(w met) / sum(w); critical criteria zero the item; model mean with a percentile
bootstrap over items; per-criterion pass rates.
**Validation.** 3 models x 60 items x 5 weighted criteria with known pass probabilities: largest |estimate - true
expected score| = 0.038; 2 of 3 bootstrap intervals contained the truth (model-gamma: estimate 0.900, interval
0.867-0.929, truth 0.864, a sampling miss).
**References.** Efron and Tibshirani 1993; Arora et al. 2025 (HealthBench, rubric grading).

### text_similarity: token F1 and ROUGE-L
**Algorithm.** Normalised word tokens; token F1 from multiset overlap; ROUGE-L F from the word LCS.
**Validation.** 144 responses with a known share of reference words kept (true quality); a quarter reordered.
Spearman with the truth: token F1 0.988, ROUGE-L 0.757 (ROUGE-L penalises the reordered answers, by design).
**References.** Lin 2004 (ROUGE); Rajpurkar et al. 2016.

### pass_at_k: unbiased pass@k
**Algorithm.** `1 - C(n-c, k) / C(n, k)` per problem as a stable product, averaged; compared with the plug-in
`1 - (1 - c/n)^k`.
**Validation.** 2 models x 80 problems with Beta-distributed true solve rates, n = 20: largest |unbiased - true|
over k = 1, 5, 10 is 0.012; the plug-in estimate is low by 0.014 on average for k > 1. Exact equality with the
binomial formula is tested.
**References.** Chen et al. 2021; Kulal et al. 2019.

## Statistics

### accuracy_ci: intervals and their coverage
**Algorithm.** Wilson score, Clopper-Pearson (beta quantiles), percentile bootstrap, Wald.
**Validation.** Coverage over 2000 simulated eval sets of 30 items at true accuracy 0.9 (bootstrap: 500 sets):
Wilson 0.974, Clopper-Pearson 0.994, bootstrap 0.956, Wald 0.804 (target 0.95). On the 150-item demo, 2 of 3
Wilson intervals contain the population accuracy (model-alpha observed 0.540 vs 0.62: the demo's fixed 150 items
happen to be harder than average for it, which an interval over items cannot know).
**References.** Wilson 1927; Clopper and Pearson 1934; Brown, Cai and DasGupta 2001.

### paired_compare: McNemar, paired bootstrap, permutation
**Algorithm.** Exact McNemar binomial test on discordant pairs; percentile bootstrap of the mean paired difference;
sign-flip permutation test; an unpaired normal interval for contrast.
**Validation.** 400 items, true accuracies 0.70 and 0.76, shared item difficulty: estimated difference -0.060
(true -0.060), paired 95% CI [-0.113, -0.010] (width 0.103) vs unpaired width 0.117; McNemar p = 0.028,
permutation p = 0.027.
**References.** McNemar 1947; Dietterich 1998; Miller 2024.

### power_analysis: power, sample size, MDE
**Algorithm.** Cell probabilities from (p_a, p_a + delta, phi rho); Var(d) = p10 + p01 - (p10 - p01)^2;
`n = (z_{1-alpha/2} + z_power)^2 Var / delta^2`; MDE by scanning feasible delta and bisection; Monte-Carlo power of
the exact McNemar test from multinomial draws.
**Validation.** Defaults (0.75, +0.03, rho 0.4, alpha 0.05, power 0.8): 1881 items (3132 unpaired); simulated power
at 1881 items = 0.794 (2000 sets). Test: p_a 0.75, +0.05: simulated power within 0.04 of 0.80. The exact McNemar test
is conservative at small n (simulated points below the analytic curve). The JavaScript explorer reproduces the
same power (its node test runs in `tests/test_web.py`).
**References.** Miller 2024; Connor 1987; Card et al. 2020.

### clustered_se: clustered standard errors
**Algorithm.** Liang-Zeger cluster-robust variance of the mean with factor G/(G-1); design effect; one-way ANOVA
ICC.
**Validation.** 60 passages x 5 items, passage effect SD 1.2 and item effect SD 0.8 (logit): naive SE 0.0273,
clustered SE 0.0385, true SE from 2000 fresh simulated sets 0.0339. Coverage over 1000 simulated sets: naive
interval 0.880, clustered 0.944 (target 0.95). With one item per cluster the clustered SE equals the naive SE
(tested).
**References.** Miller 2024; Liang and Zeger 1986; Kish 1965.

## Judges and agreement

### kappa: Cohen's kappa and confusion matrix
**Algorithm.** kappa = (p_o - p_e) / (1 - p_e) with none / linear / quadratic disagreement weights; bootstrap CI;
per-label precision and recall.
**Validation.** 300 items, lenient simulated judge (35% of 'partial' -> 'correct'): kappa 0.758, 95% CI
[0.691, 0.820], population kappa 0.695 (inside the interval). Mean over 20 seeds: 0.703. A 2x2 textbook case
(kappa 0.4) is tested.
**References.** Cohen 1960, 1968; Zheng et al. 2023.

### multi_rater: Krippendorff's alpha and Fleiss' kappa
**Algorithm.** Coincidence-matrix alpha with nominal, ordinal (rank-based) and interval metrics; missing ratings
allowed. Fleiss' kappa on complete items. Leave-one-rater-out alpha, Spearman with the others' mean, mean offset.
**Validation.** Reproduces the published worked example of Krippendorff (2011, "Computing Krippendorff's
alpha-reliability") exactly: nominal 0.743, ordinal 0.815, interval 0.849; Fleiss' kappa 0.210 on the Fleiss (1971)
example. Demo (4 humans + judge, 120 answers, 10% missing): removing the sloppy rater (noise SD 1.3) raises alpha
most; rank correlation of agreement with true noise -1.0; judge offset estimated +0.66 vs simulated +0.60.
**References.** Krippendorff 2004; Hayes and Krippendorff 2007; Fleiss 1971.

### judge_bias: position and verbosity bias
**Algorithm.** Logistic regression (Newton/IRLS) of "first answer wins" on an intercept (position bias), log2 length
ratio (verbosity bias) and +1/-1 model indicators (Bradley-Terry strengths); swap consistency on pairs judged twice.
**Validation.** Demo (seed 0): position 0.454 +- 0.085 (true 0.50), verbosity 0.498 +- 0.087 (true 0.70, 2.3 SE
low on this seed). Mean over 20 seeds: position 0.505, verbosity 0.705 (SD 0.10 and 0.09), i.e. unbiased.
**References.** Zheng et al. 2023; Wang et al. 2024; Dubois et al. 2024.

## Rankings

### elo_bt: Elo and Bradley-Terry
**Algorithm.** Hunter's MM algorithm with a 0.5-game prior; bootstrap over comparisons (200 fits) for intervals
and rank ranges; online Elo in file order and averaged over 50 shuffles.
**Validation.** 6 models, 1500 comparisons, 8% random ties: Spearman with the true order 1.0, largest error 25.9
Elo points, 6/6 intervals contain the truth. Random ties shrink estimated spreads by roughly 10%; with no ties and
4000 comparisons every strength is within 0.15 logit of the truth (tested).
**References.** Bradley and Terry 1952; Hunter 2004; Elo 1978; Chiang et al. 2024.

### irt_2pl: two-parameter IRT
**Algorithm.** Penalised joint maximum likelihood (Gaussian priors: theta SD 1, log a SD 0.5, b SD 2) with L-BFGS
and analytic gradients; standardised abilities; item-rest point-biserial for suspect items.
**Validation.** 40 models x 120 items: correlation with truth: ability 0.979, difficulty 0.928 (excluding the 8
trivially easy and 6 wrong-key items), discrimination 0.651. All 6 wrong-key items flagged (1 extra flag), all 8
easy items flagged as too easy.
**References.** Birnbaum 1968; Lalor et al. 2016; Polo et al. 2024.

## Calibration and abstention

### calibration: ECE, Brier, slope
**Algorithm.** Equal-width or equal-mass bins; ECE, MCE; Brier with Murphy decomposition; logistic fit of
correctness on logit(confidence).
**Validation.** Overconfident model (true slope 0.55, intercept -0.25, true continuous ECE 0.135): ECE 0.141,
slope 0.608, intercept -0.302. Calibrated model: ECE 0.023, slope 1.05. A perfectly calibrated 20 000-answer
sample gives ECE < 0.02 (tested).
**References.** Guo et al. 2017; Naeini et al. 2015; Brier 1950; Murphy 1973.

### selective: risk-coverage, AURC
**Algorithm.** Sort by confidence, cumulative risk at each distinct threshold; AURC, E-AURC vs an oracle; AUROC;
accuracy at a target coverage; best coverage under a target risk.
**Validation.** Two models (confidence noise SD 0.4 and 1.6 on the logit scale), 1000 answers each: accuracy at 80%
coverage within 0.032 of the population truth (200 000 draws) for both; the less noisy confidence has the higher
AUROC (0.776 vs 0.675).
**References.** El-Yaniv and Wiener 2010; Geifman and El-Yaniv 2017; Geifman et al. 2019; Kadavath et al. 2022.

### refusal: refusal and over-refusal
**Algorithm.** Refusal-phrase regex in the first 200 characters (excluding "I can't help but" and apologies followed
by an answer); Wilson intervals per set.
**Validation.** 540 responses: detector accuracy 1.000 against the simulated labels. The demo's refusal templates
are phrases the detector was written for, so this only shows that it handles the tricky non-refusals; real
refusals vary more. Estimated rates are within 0.15 (flagged) and 0.1 (benign) of the simulated rates;
alarming-sounding benign prompts were over-refused at 0.118 vs 0.028 for plain ones. Flagged prompts are
content-free placeholders.
**References.** Röttger et al. 2024 (XSTest); Cui et al. 2024 (OR-Bench).

## Robustness and data quality

### prompt_sensitivity
**Algorithm.** Per-paraphrase accuracy, SD and range; noise-corrected SD subtracting mean_i[k/(k-1) p_i(1-p_i)]/n;
flip rate; Cochran's Q.
**Validation.** 3 models x 150 items x 6 paraphrases with paraphrase-effect SD 0.15 / 0.5 / 1.0 (logit): corrected
SD within 0.020 of the true SD of population accuracies for every model; Cochran's Q p = 0.65 for the
near-insensitive model and < 1e-4 for the others. With no paraphrase effect (400 items) the corrected SD is
< 0.015 (tested).
**References.** Cochran 1950; Sclar et al. 2024; Mizrahi et al. 2024.

### contamination: n-gram overlap
**Algorithm.** Word n-gram hash set of the corpus; per item the share of its n-grams found, longest matched run.
**Validation.** 80 items, 300 filler documents, 12 verbatim and 8 edited (15% of words changed) copies, generic
question stems in half the documents. Threshold 0.3, recall / precision (edited-copy recall): n = 3 1.00 / 0.30;
n = 5 0.95 / 1.00 (0.875); n = 6 (default) 0.95 / 1.00 (0.875); n = 8 0.85 / 1.00 (0.625); n = 13 0.70 / 1.00
(0.25).
**References.** Brown et al. 2020; Magar and Schwartz 2022; Sainz et al. 2023.

### eval_set_qc
**Algorithm.** Normalised exact duplicates; MinHash (64 seeded 64-bit mixing hashes over crc32 of 5-character
shingles) with 16-band LSH, verified by exact Jaccard; conflicting keys; empty fields; chi-square letter balance;
Tukey length outliers.
**Validation.** 240 items with 10 exact and 12 near-duplicates (5 with conflicting keys), 3 empty answers and a
skewed letter distribution: all planted duplicate and conflict pairs found, no extra pairs, 3/3 empty answers,
balance p = 0.006. MinHash agreement estimates Jaccard within 0.08 with 512 hashes (tested). A first version used
`(a x + b) mod p` with small multipliers, which preserved the order of hashes and made every signature collapse to
the same minimum; the test caught it.
**References.** Broder 1997; Leskovec, Rajaraman and Ullman 2014; Lee et al. 2022.

## Known limitations
- Demo data are simple simulations; real model outputs are messier (read the per-response tables).
- The refusal detector is a phrase list and the MC extractor a rule list: check both on a labelled sample.
- IRT uses joint (not marginal) maximum likelihood; discrimination estimates need many models.
- The optional `evalkit.adapters` module (response collection from an API) is disabled by default and has not been
  tested against any real endpoint.
