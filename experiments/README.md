# Synthetic ablation laboratory

Run from the repository root: `python experiments/ablation.py`.

All 64 subsets are evaluated on a common synthetic scalar prediction task using negative MSE as utility. Mask bits follow the module order in the JSON report. Each module supplies a toy feature; affine calibrations are fitted on seed 42, then held fixed on independent seeds 43 and 44. Subsets average calibrated predictions. Seed 44 increases observation noise; missing observations also occur in both regimes. Shapley values attribute the difference between the full ensemble and the intercept-only baseline.

This is an adapter-level experiment, not evidence that the underlying financial theories are valid. The control module is used as a toy feature transformation, not a financial hedging performance test; the structural module is not yet spectral inference. Correlated features, arbitrary synthetic data design, and the averaging rule constrain interpretation. No live trading or external data. The six smoke tests and Shapley efficiency identity are checked by CI. Future work: realistic tasks, repeated seeds, confidence intervals, dedicated integration contracts and independent empirical validation.
