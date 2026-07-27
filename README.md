# ATHENA

Code for the paper *ATHENA: Knowledge-Guided Agentic Neural Architecture Search
for Transformer-Based Electronic Health Record Modeling* (under review).

ATHENA searches Transformer architectures for clinical prediction. Candidates are
finetuned as sub-paths of a weight-sharing supernet, and the search is driven by
a set of LLM agents (proposal, critic, experiment) conditioned on a cross-hospital
prior. The prior has two parts: source-hospital architectures retrieved by task
similarity (Layer 1), and an architecture-effects prior fit by a mixed-effect
meta-regression over source-hospital results (Layer 2).

![ATHENA framework](assets/study_workflow.jpg)

## Setup

```
pip install -r requirements.txt
cp .env.example .env      # set OPENROUTER_API_KEY and ATHENA_PROJECT_ROOT
```

`ATHENA_PROJECT_ROOT` is the storage root holding processed data and supernet
checkpoints; `utils/paths.py` routes large artifacts there.

## Building the prior

For each source hospital, pretrain the supernet and sweep architectures:

```
python run_pipeline.py --hospital <H> --tasks <task> --num_archs 100 \
    --output_dir $ATHENA_PROJECT_ROOT/results
```

Pool the source hospitals and fit the two-layer prior (writes
`architecture_prior.json` per task):

```
python shap_analysis.py --results_dir $ATHENA_PROJECT_ROOT/results --hospitals <H1> <H2> ...
python run_meta_regression.py --results_dir $ATHENA_PROJECT_ROOT/results
```

## Running the search

```
python dataset_summary.py --hospital <H> --output_dir $ATHENA_PROJECT_ROOT/results
python mas_search.py --hospital <H> --task <task> \
    --ckpt_path <supernet.pt> --history_root $ATHENA_PROJECT_ROOT/results --budget 30
```

`--history_root` supplies the metadata, dataset summaries, and prior the agents
read. Restrict Layer 1 retrieval to a fixed source pool with
`--include_layer1 <H1> <H2> ...`.

## Data

MIMIC-IV and OneFlorida+ are access-restricted and not included here; obtain them
under their respective data use agreements. Processed data and checkpoints are
expected under `ATHENA_PROJECT_ROOT`.

## Citation

To be added after publication.
