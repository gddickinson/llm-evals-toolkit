"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "compare-two-models", "title": "Compare two models on a science QA set, properly",
     "goal": "Decide whether model B really beats model A, with honest error bars, before announcing a gain.",
     "roles": ["Research engineer (evals)", "Model evaluation scientist", "Applied AI scientist"],
     "steps": [
         {"tool": "power_analysis", "why": "Before running: is the eval set big enough to detect the gain you care "
                                           "about? If not, add items or stop claiming small gains."},
         {"tool": "numeric_match", "why": "Score calculation answers with unit conversion and tolerance, so models "
                                          "are not punished for writing µM instead of nM."},
         {"tool": "accuracy_ci", "why": "Accuracy per model with Wilson intervals."},
         {"tool": "clustered_se", "why": "If several questions come from one paper or template, widen the error "
                                         "bars accordingly."},
         {"tool": "paired_compare", "why": "Test the difference on the shared items (McNemar, paired bootstrap)."},
         {"tool": "prompt_sensitivity", "why": "Check that the winner does not change with the prompt wording."}]},
    {"id": "validate-judge", "title": "Validate an LLM judge against human raters",
     "goal": "Show that an automatic grader agrees with people well enough to replace them, and find its biases.",
     "roles": ["Model evaluation scientist", "Research engineer (evals)", "Data scientist"],
     "steps": [
         {"tool": "kappa", "why": "Judge vs a reference human on the same sample: kappa and where it errs."},
         {"tool": "multi_rater", "why": "Does the judge agree with humans as well as they agree with each other? "
                                        "Is it systematically lenient?"},
         {"tool": "judge_bias", "why": "For pairwise judging: position and length bias, swap consistency."},
         {"tool": "rubric_score", "why": "Once validated, turn per-criterion verdicts into scores with intervals."}]},
    {"id": "calibration-abstention", "title": "Calibration and abstention study",
     "goal": "Find out whether a model knows when it is wrong, and how accurate it is if allowed to abstain.",
     "roles": ["Applied AI scientist", "AI-for-science researcher", "Model evaluation scientist"],
     "steps": [
         {"tool": "mc_extract", "why": "Score multiple-choice answers robustly and record the unparseable rate."},
         {"tool": "calibration", "why": "Reliability diagram, ECE, Brier and calibration slope of the stated "
                                        "confidence."},
         {"tool": "selective", "why": "Risk-coverage curve: the threshold that meets a target error rate, and the "
                                      "coverage it costs."},
         {"tool": "refusal", "why": "Make sure abstaining does not turn into refusing harmless science questions."}]},
    {"id": "clean-eval-set", "title": "Build a clean eval set",
     "goal": "Turn a pile of candidate questions into a set that measures what it claims.",
     "roles": ["Research engineer (evals)", "AI-for-science researcher", "Data scientist"],
     "steps": [
         {"tool": "eval_set_qc", "why": "Remove duplicates, fix conflicting or missing keys, check letter balance."},
         {"tool": "contamination", "why": "Flag questions already present in a training-data sample or crawl."},
         {"tool": "irt_2pl", "why": "After a pilot run on many models: drop too-easy items, check the key of items "
                                    "with negative item-rest correlation."},
         {"tool": "power_analysis", "why": "Decide how many items the final set needs."}]},
    {"id": "rank-models", "title": "Rank models from pairwise preferences",
     "goal": "Produce a leaderboard with intervals from human or judge votes between model pairs.",
     "roles": ["Research engineer (evals)", "Data scientist", "Model evaluation scientist"],
     "steps": [
         {"tool": "judge_bias", "why": "If a judge cast the votes, measure and remove its position/length bias."},
         {"tool": "elo_bt", "why": "Bradley-Terry ratings with bootstrap intervals and rank ranges."},
         {"tool": "irt_2pl", "why": "With per-item results for many models: ability estimates that account for item "
                                    "difficulty."}]},
    {"id": "grade-open-answers", "title": "Grade open-ended scientific answers",
     "goal": "Score explanations and sampled solutions fairly when there is no single exact answer.",
     "roles": ["AI-for-science researcher", "Applied AI scientist", "Research engineer (evals)"],
     "steps": [
         {"tool": "exact_match", "why": "Start with the cheap check for short canonical answers (with aliases)."},
         {"tool": "text_similarity", "why": "Token F1 / ROUGE-L as a screen for one-sentence answers."},
         {"tool": "rubric_score", "why": "Criteria-based grading for explanations, with per-criterion breakdown."},
         {"tool": "pass_at_k", "why": "For checkable tasks with several samples: pass@k without the plug-in bias."}]},
]
