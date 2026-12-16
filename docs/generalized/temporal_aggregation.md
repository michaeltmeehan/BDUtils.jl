# Temporal aggregation experiments (R26–R28)

The experiment compares continuous occurrence recording (C), its exact
cumulative counts, and a scheduled binomial survey (S). The latter uses
p = 1-exp(-omega Delta), a modelling choice. Rates are constant within
a window; births and deaths are natural demographic events, and each
occurrence removes its individual with probability r.

For a = lambda-mu and g = a-r omega, starting from n founders,

    E[YC] = n omega expm1(g Delta)/g
    E[YS] = n p exp(a Delta)
    E[NC] = n exp(g Delta)
    E[NS] = n exp(a Delta)(1-r p)

The continuous limit at g=0 is n omega Delta. The leading differences
are n omega [a-(1-r)omega] Delta^2/2 for counts and
n r(1-r)omega^2 Delta^2/2 for population. The endpoint joint TV bound
under R27 is

    min(1, n[(omega Delta)^2/2 +
       omega Delta (exp(lambda Delta)-exp(-(lambda+mu)Delta))]).

It applies to the joint discrete endpoint (N,Y), with fixed n and the
constant-rate coupling. The conditional bound 2 epsilon / P_C(Y=y),
capped at one, requires positive evidence under both models. It does
not bound exact-time or genealogy densities.

## Computation

Run:

    julia --project=. validation/temporal_aggregation.jl
    python validation/plot_temporal_aggregation.py

The second command requires matplotlib. The table sweeps founder count,
birth/death rates, occurrence rate, removal probability and duration.
The continuous joint law is propagated with an augmented sparse generator;
the scheduled law uses natural propagation and a binomial survey.
Population and count cutoffs remove probability mass. The reported TV
interval uses the missing mass as a conservative error allowance.
Conditional TV is weighted by the continuous count probability on
supported counts; unsupported mass is reported separately.

The exact-time experiment simulates records under C, evaluates their
density using a no-occurrence generator and a point-event operator, and
compares endpoint posteriors with those given only the count. The average
KL estimates I(N; times | Y) in nats. It is distinct from the discrepancy
between C and S conditional on the same count. Finite differences of
record likelihoods estimate score moments for omega. A grid maximizes
the expected scheduled count log likelihood under C; this is a truncated
pseudo-true parameter calculation, not a finite-sample estimator bias.

Figures: [endpoint TV](../../validation/aggregation_endpoint_tv.svg) and
[conditional TV](../../validation/aggregation_conditional_tv.svg).
The table and status are in validation/temporal_aggregation.csv and
[the experiment status](../../validation/temporal-aggregation-20261216.status.txt).
# Recovery and path experiment

`validation/aggregation_recovery.jl` simulates continuous records independently
and fits the count likelihood and scheduled approximation on the same rate
grid. It reports estimator RMSE, approximate grid likelihood ratio coverage,
midpoint squared error and interval coverage at the generating parameters,
and removal times. Midpoint distributions use a two interval augmented
generator for the continuous model and a natural transition followed by the
scheduled survey for the approximation. The scheduled removal time is the
end of the window. See
[the measured results](../../validation/aggregation-recovery-20261216.status.txt).
The discrete intervals can be conservative. The finite grid, known other
parameters and finite sample sizes limit interpretation.
