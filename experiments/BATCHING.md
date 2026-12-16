# Batched scientific validation

Run from the repository root:

    python experiments/regime_trials.py --replications 1 --batch-size 64 --sleep 2 --output pilot-v1.jsonl

Full first-stage benchmark:

    python experiments/regime_trials.py --replications 100 --batch-size 256 --sleep 2 --output regime-trials-v1.jsonl

One sequential worker, configurable cooling intervals, flushed JSONL checkpoints.
Resume with the same output path and unchanged code/configuration. Use a new output
file after changing the experiment. A damaged final JSONL line must be repaired
before resuming. Sleep is not a temperature guarantee; monitor hardware locally.
The first stage evaluates 19,200 coalition/regime/replication cells, with separate
training, selection and holdout samples. Regimes use common random numbers within
a replication for paired comparisons. Select coalitions using selection losses
only, then assess their holdout losses. Do not select on holdout. This is a
synthetic benchmark, not empirical validation. The eight optimizer variants and
adaptive switching are not implemented here; they require separate reviewed
experiments. Existing CI is unchanged. No automatic full-scale run is enabled.
