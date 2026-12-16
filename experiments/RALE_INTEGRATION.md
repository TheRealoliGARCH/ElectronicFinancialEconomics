# RALE integration baseline

Use a separate local checkout of TheRealoliGARCH/RALE with the reviewed
rale_solvers.py blob 0cc52e22943b1d3922948ea8e6e88699a36a0c04.
Install numpy in the Python environment. Run from the EFE root:

    python experiments/rale_integration.py --rale-root ../RALE --replications 1

After reviewing the pilot, run with --replications 100 --output rale-full-v1.jsonl.
One sequential replication per batch, two-second pauses by default. Resume only
with identical source/configuration. Each replication compares all three policies
on the same holdout, with training and selection disjoint. The oracle knows the
synthetic noise label but not holdout targets. All policies share fitted affine
module calibrations. Inferred labels use training-only noise centroids; coalition
selection uses selection-only groups.

The target is next-period single-bank RALE assets, using the existing scalar
solver at t=1, no interbank assets. Reserve shocks and measurement noise are
synthetic independent draws conditional on the noise label; this is not a
longitudinal RARB simulation or empirical bank data. Module outputs are proxy
features, not actual inflation or hedge fund alpha observations. No claim of
economic identification. Multi-bank, cross-country, switching costs and
Ghoshian Learning are deferred until baseline validation. No changes to RALE
or existing CI. Pilot not yet executed.
