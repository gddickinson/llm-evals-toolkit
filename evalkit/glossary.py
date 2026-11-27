"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "Accuracy": "Share of items a model answers correctly. Always report it with the number of items and an interval.",
    "Confidence interval": "A range computed from the data that, over repeated eval sets, contains the true value a "
                           "stated share of the time (e.g. 95%).",
    "Coverage (of an interval)": "How often an interval method really contains the truth; a good 95% method covers "
                                 "about 95% of the time.",
    "Wilson interval": "Confidence interval for a proportion from inverting the score test; reliable at small n and "
                       "near 0 or 1.",
    "Bootstrap": "Estimating uncertainty by recomputing a statistic on many resamples (with replacement) of the items.",
    "Paired comparison": "Comparing two models on the same items, so each item's difficulty cancels out.",
    "McNemar test": "Exact test for paired 0/1 outcomes that uses only the items where the two models disagree.",
    "Permutation test": "Significance test that builds the null distribution by randomly swapping labels (here, which "
                        "model an item's outcome belongs to).",
    "p-value": "Probability of a result at least this extreme if there were no real difference. Not the probability "
               "that the difference is real.",
    "Statistical power": "Chance that a test detects a difference of a given size if it truly exists.",
    "Minimum detectable effect (MDE)": "Smallest true difference an eval of a given size detects with the target "
                                       "power.",
    "Clustered standard error": "Standard error that allows items in the same cluster (passage, template) to be "
                                "correlated; larger than the naive one when they are.",
    "Design effect": "Variance inflation from clustering: (clustered SE / naive SE)^2. Effective items = n / design "
                     "effect.",
    "ICC": "Intra-cluster correlation: share of outcome variance that lies between clusters.",
    "Normalisation": "Making answers comparable before matching: case, punctuation, articles, whitespace, lead-ins.",
    "Tolerance": "How far a numeric answer may be from the reference and still count as correct (relative or "
                 "absolute).",
    "Unparseable rate": "Share of responses from which no answer (e.g. option letter) could be read.",
    "Rubric": "A list of criteria an answer should meet, each judged met / not met and optionally weighted.",
    "Token F1": "Word-overlap score: harmonic mean of the share of response words in the reference and vice versa.",
    "ROUGE-L": "Overlap score based on the longest common subsequence of words (order matters, gaps allowed).",
    "pass@k": "Probability that at least one of k sampled answers is correct; estimated without bias from n >= k "
              "samples.",
    "LLM judge": "A language model used to grade or compare other models' answers; it must be validated against "
                 "humans.",
    "Cohen's kappa": "Agreement between two raters corrected for the agreement expected by chance.",
    "Weighted kappa": "Kappa for ordered labels where near-misses count as partial disagreement.",
    "Fleiss' kappa": "Chance-corrected agreement for a fixed number of raters per item (nominal labels).",
    "Krippendorff's alpha": "Agreement coefficient for any number of raters, missing ratings and nominal, ordinal "
                            "or interval data.",
    "Confusion matrix": "Table counting how often each true label received each predicted label.",
    "Position bias": "A pairwise judge's tendency to prefer the answer shown first (or second) regardless of quality.",
    "Verbosity bias": "A judge's tendency to prefer longer answers regardless of quality.",
    "Swap consistency": "Share of pairs where a judge picks the same winner when the answer order is reversed.",
    "Calibration": "Agreement between stated confidence and observed accuracy.",
    "ECE": "Expected calibration error: bin-size-weighted average gap between confidence and accuracy.",
    "Brier score": "Mean squared difference between predicted probability and the 0/1 outcome (lower is better).",
    "Reliability diagram": "Plot of observed accuracy against stated confidence per bin; the diagonal is perfect "
                           "calibration.",
    "Calibration slope": "Slope of a logistic fit of correctness on logit(confidence); below 1 means overconfident.",
    "Selective prediction": "Answering only when confident and abstaining otherwise.",
    "Risk-coverage curve": "Error rate among answered items against the share of items answered.",
    "AURC": "Area under the risk-coverage curve; lower is better.",
    "AUROC": "Probability that a random correct answer has higher confidence than a random wrong one.",
    "Over-refusal": "Declining a harmless request, often because it contains alarming-sounding words.",
    "Elo rating": "Rating updated after each game by K x (result - expected result); depends on game order.",
    "Bradley-Terry model": "P(i beats j) = p_i / (p_i + p_j); strengths fitted from all comparisons at once.",
    "Item response theory (IRT)": "Models P(correct) from a model's ability and an item's difficulty and "
                                  "discrimination.",
    "Item difficulty": "In IRT, the ability at which a model has a 50% chance of answering the item correctly.",
    "Item discrimination": "In IRT, how sharply the chance of success rises with ability; near zero or negative "
                           "items carry no ranking information.",
    "Item-rest correlation": "Correlation of an item's score with the total of the other items; negative suggests a "
                             "wrong key.",
    "Prompt sensitivity": "How much a score changes when the same questions are worded differently.",
    "Cochran's Q": "Test that several paired binary outcomes (e.g. one item set under k prompts) share one success "
                   "rate.",
    "Contamination": "Eval items (or their answers) appearing in a model's training data, inflating its score.",
    "n-gram": "A run of n consecutive words; shared long n-grams indicate copied text.",
    "Shingle": "A short overlapping piece of text (here k characters) used to compare documents.",
    "Jaccard similarity": "Size of the intersection over the size of the union of two sets.",
    "MinHash": "Signature whose entries agree between two sets with probability equal to their Jaccard similarity.",
    "Locality-sensitive hashing (LSH)": "Bucketing signatures in bands so that only similar items are compared.",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
    "Logit": "log(p / (1 - p)): the log-odds scale on which logistic models are additive.",
}
