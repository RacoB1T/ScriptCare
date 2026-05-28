# ScriptCare

Code for the ScriptCare: Staged Reasoning with Illness Scripts for Longitudinal.
![](https://github.com/RacoB1T/ScriptCare/blob/master/Scriptcare.png)

## Datasets

- **MIMIC-III**: requires PhysioNet credentialing at [physionet.org](https://physionet.org/content/mimiciii/)
- **EHRSHOT**: requires application at [https://stanford.redivis.com/datasets/53gc-8rhx41kgt](https://stanford.redivis.com/datasets/53gc-8rhx41kgt)

## Setup

```bash
pip install pandas numpy torch transformers tqdm rouge
# Memory (optional): sentence-transformers pyarrow
```

Set environment variables (or pass via CLI):

```bash
export LOCAL_LLM_MODEL=<model-name>
export LOCAL_LLM_BASE_URL=<api-endpoint>
export LOCAL_LLM_API_KEY=<your-key>    # optional
```

## Data Extraction

Place MIMIC-III CSV files under `data/MIMIC-III/`, then run:

```bash
./extract.sh --sample-size 2000
```

This filters the target cohort, builds DS/AP patient timelines, and splits each task: 1/10 into `data/memory/<task>/` (fact/event memory index source) and 9/10 into `data/<task>/input/` (inference).

## Run

```bash
# Multi-agent pipeline (memory bank enabled by default)
./run.sh ds                        # Discharge Summary
./run.sh ap                        # Assessment & Plan
./run.sh ehrshot                   # EHRSHOT disease prediction

# Custom model / endpoint
./run.sh ds --model deepseek-v4-flash --base-url https://api.deepseek.com

# Disable fact/event memory
./run.sh ds --disable-fact-event-memory

# Limit patients for testing
./run.sh ap --limit 5
```

## Evaluate

```bash
# Standalone evaluation on any run directory
./evaluate.sh ds results/runs/<run_dir>
./evaluate.sh ap results/runs/<run_dir>
./evaluate.sh ehrshot results/runs/<run_dir>
```

## Output

Each run creates a timestamped directory under `results/runs/`:

```
<timestamp>_<model>_<task>/
├── intermediate/     # Per-patient agent outputs
├── final/            # Generated summaries / predictions
├── scores/           # rouge_l.json, sapbert.json, total.json
└── summary.json      # Run metadata, scores, and cost
```
