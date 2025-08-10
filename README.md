# Reproducibility Pack (npj Digital Medicine style)

This package provides code and *de-identified, feature-level* example data to verify the analysis workflow
without exposing protected patient information. 

## What is included
- `src/`: Python source code for data loading, preprocessing, training and evaluation.
- `data/`: Two small synthetic sample dataset (`sample_nonseq.csv`, `sample_pa.csv`) that matches the input format. One label set (`label.csv`).
- `requirements.txt`: Exact versions for Python dependencies.
- `config.yaml`: Centralized parameters for training and evaluation.
- `CODE_AVAILABILITY.md` / `DATA_AVAILABILITY.md`: Journal-ready statements.

## Quick start
```bash
# 1) (Optional) Create a clean environment for Python 3.12
#    conda create -n npj-env python=3.12 -y && conda activate npj-env

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run a minimal pipeline on synthetic data
python src/train.py --config config.yaml
python src/evaluate.py --config config.yaml
```

## Input data format
See `data/README.md`. Real clinical datasets are not included due to privacy
and data-sharing agreements. The provided synthetic data adheres to the same schema.

## Reproducibility checklist
See `docs/REPRO_CHECKLIST.md`.
