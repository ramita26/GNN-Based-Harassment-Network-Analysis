# Reproducible research benchmark

This independent runner evaluates **hateful-account classification** on the public Hateful Users on Twitter retweet network (Ribeiro et al., ICWSM 2018). It does not validate harassment incidents or infer intent. Source: https://github.com/manoelhortaribeiro/HatefulUsersTwitter

## Inputs

Use the previously downloaded 'users.edges' and extracted 'user_labels.csv' files. Do not copy in or invent event-level labels, timestamps, or interaction weights. The supplied dataset records unique directed edges; direction is useful but frequencies are not available. The input contains one self-loop per node: remove these for structural features, add self-neighbors explicitly where required by GCN/GAT.

## Windows / VS Code

From the extracted project folder, put your two dataset files into a folder named data under the project root. The benchmark was executed with Python 3.12 and CPU PyTorch 2.5.1. Run:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r research/requirements-research.txt
    .venv\Scripts\python.exe research/run_benchmark.py --edges data/users.edges --labels data/user_labels.csv --seeds 17 --epochs 12 --cap 12 --output research/pilot_reproduction

For the planned repeated-seed study, use:

    .venv\Scripts\python.exe research/run_benchmark.py --edges data/users.edges --labels data/user_labels.csv --seeds 17 42 123 256 512 --epochs 40 --cap 12 --output research/final_results

These scripts do not need MySQL or the Flask server. Adjust --threads if necessary. The full study can take a while on a CPU; leave it running. The optional --models flag lets you choose models (quote names with spaces).

## Protocol

- Full static observed graph; transductive evaluation (not temporal or inductive).
- Account-label splits are stratified ~70/15/15; validation chooses decision threshold and GNN checkpoint using macro-F1. Fit scaling on train only. All GNN training losses and baseline training use only train labels. Unknown labels remain unknown.
- Features are topology-only (log degrees, reciprocity, PageRank and neighbour degree summaries), extracted without labels. No raw texts, features from the large .content files, future labels, or abuse indicators are used.
- Models: majority baseline, Logistic Regression, Random Forest, compact row-normalized GCN-style network, single-head GAT, mean GraphSAGE-style network, and incoming/outgoing graph convolution variant. The undirected-neighborhood models use a fixed label-independent sampled neighbor cap; directed model samples incoming and outgoing neighbors separately. This variant has more channels and can access more neighbors; it is exploratory, not a controlled demonstration that direction alone improves performance.
- Class-weighted training except majority baseline; threshold chosen on validation for each model. Report threshold, precision, recall, positive and macro F1, ROC-AUC, average precision, confusion matrix, elapsed model fit/evaluation time. Average precision is not trapezoidal PR-AUC. Runtime excludes shared graph feature preparation and sampling.
- Pilot is not a definitive final paper result: one split, 12 epochs, cap 12, no cross-dataset evaluation. Repeated-seed study should report mean and standard deviation (and document all hyperparameters and the known transductive setting); a matched-budget direction ablation and an independent labeled harassment dataset are needed before stronger claims. Dataset weights and timestamps are absent, so a weighted or temporal claim cannot be made from this data.
- The optional app tests are separate from real-data predictive evaluation. The dashboard model architecture is not replaced by this independent runner. The original URL importer and app are not production-secure. No GitHub changes were pushed.
- Inputs remain separate to avoid duplicating large source data or distributing data unnecessarily.

## Changes to original project

- Fixed repeated-edge labelled_count to increment for every known interaction label.
- Separated link-prediction training/test negative samples.
- Added missing re import used by URL import.
- Added regression test covering repeated-edge counts and abuse rates.
- Added this separate sparse-matrix benchmark with real dataset and reproducible results.

## Results files

The executed pilot is stored in pilot_results/ (single seed 17, 12 epochs). Additional runs, when completed, use the same 12-epoch protocol; combined_results/ reports their mean and sample standard deviation. They are preliminary repeated-seed results, not the planned 40-epoch final study. Failed or absent runs must not be included. The combination script verifies matching protocol and completed runs.

The companion test_log.txt reflects unit-test execution on the supplied project copy. This does not certify a production deployment, a browser end-to-end session, or database integration. Network edges are retweets, not confirmed harassment events; the account class is the provided human annotation, not a finding of misconduct.

## Completed exploratory results (five seeds)

All 35 model fits/evaluations completed using seeds 17, 42, 123, 256 and 512, 12 epochs and cap 12. The directed variant has mean macro-F1 0.6952 (sample SD 0.0420) versus standard GCN 0.6935 (SD 0.0113), and mean average precision 0.4255 versus 0.3355. The macro-F1 difference is small, with substantially greater variability for the directed model; these runs do not establish statistical superiority or isolate the effect of direction. Standard GCN has the highest mean positive-class recall (0.5648). The majority baseline has mean accuracy 0.8909 yet zero positive recall. See combined_results/summary.csv and per_run_results.csv for the exact figures.

Generate the included comparison chart from the results:

    .venv\Scripts\python.exe research/plot_results.py --results research/combined_results

After running the 40-epoch study, substitute research/final_results if it contains summary.csv. For the final paper, document model selection, use matched neighbor and parameter budgets, and do not repeatedly tune hyperparameters on the held-out test results. Treat the current five-seed results as exploratory.
