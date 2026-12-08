# AIML Practical Assignments

This repository contains two Python implementations based on the supplied practical PDFs.

## Files
- `clustering_assignment.py` — Wine dataset clustering: K-Means, Agglomerative Clustering, DBSCAN, Gaussian Mixture, evaluation and plots.
- `ensemble_learning.py` — Breast Cancer dataset classification: base classifiers, hard/soft Voting, Stacking, AdaBoost and evaluation.
- `requirements.txt` — Python packages needed to run the programs.

## Requirements
Python 3.9 or newer is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the clustering practical:

```bash
python clustering_assignment.py
```

Run the ensemble learning practical:

```bash
python ensemble_learning.py
```

Both datasets are included in scikit-learn. No separate dataset download is required.

## Notes
- The supplied PDFs display `GITHUB_LINK` as a placeholder; replace it with your repository URL after creating the GitHub repository.
- The scripts are reconstructed as runnable `.py` files from the PDF code cells. Some code lines in the PDF text extraction were clipped at the page margins, so those lines have been completed to make the scripts executable while preserving the assignment's algorithms and workflow.
- The Breast Cancer dataset is used only as a machine-learning educational dataset. This project is not a medical diagnostic tool.
