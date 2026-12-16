using BDUtils
include(joinpath(@__DIR__,"..","test","generalized","c2e_reference_datasets.jl"))

length(ARGS)==2 || error("usage: benchmark_cumulative_smoothing.jl fixture backend")
case=only(c for c in c2e_reference_cases() if c.name==Symbol(ARGS[1]))
backend=Symbol(ARGS[2])
initial=positive_forward(positive_sum((positive_monomial(p,n-1)
    for (n,p) in enumerate(case.initial) if p>0)...))
GC.gc()
run=@timed analytical_cumulative_smooth(case.model,initial,case.observations,case.counts,1.0;
    genealogy=case.genealogy,initial_lineages=case.k0,query_times=case.times,backward_backend=backend)
println("fixture=$(case.name) backend=$backend seconds=$(run.time) allocated_bytes=$(run.bytes) "*
    "gc_seconds=$(run.gctime) loglik=$(run.value.loglik)")
