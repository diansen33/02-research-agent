# Experiment Copilot / Research Agent

Research tooling for archival experiment decisions, multi-agent scrutiny, bounded skill optimization, and cache-policy research. This is a research snapshot, not a production service.

## Contents

- experiment_copilot/research_cycle_v2.py: historical-action gate, three independent feedback axes, selective and always-on review, GEPA candidate selection, request ledger and frozen dev/regression evaluation.
- Earlier research planning, workflow, fault rubric and evaluation core are retained. Original archives and external services are required to reproduce historical jobs; those inputs are not bundled. The public snapshot expects a local research_inputs directory for operator-supplied data.
- experiment_copilot/cache_lab: immutable policy trial history, bounded Monty evaluation, Optuna comparator, frozen holdout verification. The initial LRU emulation must exactly match the fixed-offer reference before search.
- experiments/m5: byte-accounted StateCache, offline archive parsing and fixed-offer replay. The unused native launch import is removed from this exported replay module. Runtime/device launch sources are not included.
- experiment_copilot/reports/public: V2 aggregate evidence and two redacted, runnable historical-case derivatives. The latter summarize privately retained earlier observations rather than shipping original logs and source paths. Their hashes and outputs differ from the original frozen inputs; never use them as a bit-for-bit reproduction of original reported scores.

## Offline checks

Install the listed requirements into a dedicated Python environment (Python 3.12 is recommended). On an appropriately configured model endpoint:

    python -m pip install -r experiment_copilot/workflow-requirements.txt
    python -m pip install -r experiment_copilot/cache_lab/requirements.txt
    python -m unittest discover -s experiment_copilot -p test_research_cycle_v2.py
    python -m unittest discover -s experiment_copilot/cache_lab -p test_lab.py
    python experiment_copilot/research_cycle_v2.py experiment_copilot/reports/public/new6 unused --validate-only

Pass a new output directory and exact model identity to run V2; the model API is configured with RESEARCH_API. Example (requires a running compatible OpenAI-style endpoint, no credentials included):

    python experiment_copilot/research_cycle_v2.py experiment_copilot/reports/public/new6 results/v2-public --rounds 1 --calls 12 --max-requests 120 --model-revision YOUR_PINNED_MODEL_CONFIG

The cache lab requires the original rank-0 offer archives and native reference endpoints. Supply an authorized archive root; synthetic unit tests exercise the policy boundary without it:

    python experiment_copilot/cache_lab/lab.py start results/cache-lab --root YOUR_ARCHIVE_ROOT --model YOUR_MODEL --effort off
    python experiment_copilot/cache_lab/lab.py verify results/cache-lab --root YOUR_ARCHIVE_ROOT

## Evidence and limitations

V2 historical replay, new six: single planner matched 5/6 actions and 2/6 full cases; reviewed team matched 6/6 and 3/6 full cases. Selective review fired on all six. On an older six-case diagnostic set the team reduced final action matches to 4/6 from 6/6; it is not a generalization result. GEPA retained generation zero. See [the numerical summary](experiment_copilot/reports/public/v2-results.json). The V1 and V2 diagnostic labels and ranking differ; compare only matched versions.

Cache lab uses fixed offers and native restoration lower bounds; reduced recomputation rows alone do not establish GPU speedups. The model and Optuna compare flexible-policy search to a fixed weighted family, not identical search spaces. No new cache-lab performance result is claimed here.

No original private logs, conversations, account credentials, weight files, device endpoints, or unrelated files are distributed.
