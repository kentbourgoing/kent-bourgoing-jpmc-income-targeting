# Income-Based Marketing Targeting

This repo contains a take-home project built on the UCI Census-Income (KDD) data from the 1994 and 1995 Current Population Survey.

The project looks at two related questions:

1. **Classification**  
   Can we rank respondents by how likely they are to earn more than $50k? This helps build more focused marketing or product outreach lists.

2. **Segmentation**  
   Can we group the population into a small number of clear customer segments, then use the classifier to see which segments are the strongest targets?

The final written report is saved at the repo root as:

`kent_bourgoing_jpmc_takehome_report.pdf`

That report explains the business goal, main modeling choices, results, and key limitations. This README gives a quick overview of the repo and shows how to reproduce the main outputs.

## Repo structure

```text
.
├── data/
│   ├── census-bureau.columns
│   └── census-bureau.data
├── notebooks/
│   ├── eda.ipynb
│   ├── classification.ipynb
│   └── segmentation.ipynb
├── outputs/
│   ├── figures/
│   └── tables/
├── scripts/
│   ├── run_classification.py
│   └── run_segmentation.py
├── src/
│   ├── data_prep.py
│   ├── eda.py
│   ├── modeling.py
│   ├── segmentation.py
│   └── utils.py
├── kent_bourgoing_jpmc_takehome_report.pdf
├── requirements.txt
└── README.md
```

## Setup

Install the required packages from the repo root:

```bash
pip install -r requirements.txt
```

Python 3.11+ is recommended.

## Reproducing the main outputs

Run the two scripts below from the repo root. They will write CSV tables to `outputs/tables/` and PNG figures to `outputs/figures/`.

```bash
python -m scripts.run_classification
python -m scripts.run_segmentation
```

### Classification output

The classification run:

- compares a baseline model, logistic regression, and histogram gradient boosting
- selects the final model using weighted PR-AUC on the validation set
- refits the selected model on train + validation
- evaluates it once on the held-out test set
- saves the main metrics, coefficient table, permutation importance table, and figures

### Segmentation output

The segmentation run:

- builds population segments using MiniBatchKMeans
- compares a small set of candidate values for k
- profiles each segment using weighted summaries
- overlays the classifier scores on top of the segments
- saves segment tables, targeting summaries, row-level assignments, and figures

## Notebooks

The notebooks under `notebooks/` are the best way to follow the full project story in order:

1. `eda.ipynb`
2. `classification.ipynb`
3. `segmentation.ipynb`

They walk through the project step by step, explain the main decisions, and show the results in a more readable format than the scripts.

- `eda.ipynb` reviews the data, cleaning decisions, and the main patterns in the sample
- `classification.ipynb` walks through model comparison, selection, and final evaluation
- `segmentation.ipynb` shows the segment selection, segment profiles, and targeting overlay

The scripts are the fastest way to reproduce the final tables and figures. The notebooks are the easiest way to understand the reasoning behind the work.

## Requirements

The project uses the following Python packages:

- pandas >= 2.0
- numpy >= 1.24
- matplotlib >= 3.7
- scikit-learn >= 1.3
- seaborn >= 0.12
- tabulate >= 0.9
- jupyter >= 1.0

## Notes

- The analysis uses survey weights where appropriate for reporting and model evaluation.
- Sensitive attributes are excluded by default from the classifier and segmentation.
- The data is from 1994 to 1995, so the results should be treated as illustrative rather than directly production-ready for a modern population.
