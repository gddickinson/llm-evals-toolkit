"""Scientific LLM Evaluation Toolkit: measure how well language models do scientific work (scoring with units and
tolerances, rubric grading, rater agreement, confidence intervals, calibration, contamination checks, judge bias,
pass@k and model rankings), offline, on response files and synthetic data with known answers.

Subpackages and modules:
- registry.py  Param, Tool, register(), get(), all_tools(): the tool registry everything else reads
- results.py   Result (metrics, images, tables, plots, notes; save to a folder)
- render.py    arrays -> PNG data URLs (colour maps, label colours, composites)
- io.py        input loaders by kind (jsonl responses, table, text, ...)
- frames.py    column aliases and input unpacking shared by the tools
- core_*.py    method implementations (stats, units, text, agreement, rankings, calibration)
- synth_*.py   synthetic data with ground truth for demos and tests
- adapters/    optional response collection from an API (disabled by default)
- tools/       one module per group of tools; importing it registers them
- cli.py       `python -m evalkit list | help TOOL | run TOOL [FILE]`
- web/         FastAPI app + static front end (`python run_web.py`)
"""
__version__ = "0.1.0"
