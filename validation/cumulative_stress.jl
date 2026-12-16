using BDUtils, Printf
length(ARGS)==1 || error("usage: cumulative_stress.jl id")
cases=[(1,1,false),(4,1,false),(8,1,false),(2,2,false),(2,1,true)]
id=parse(Int,ARGS[1]); n,count,overlap=cases[id]
model=GeneralizedBDModel([
    MarkedBranchingMechanism(:birth,0.25,[BranchingOutcome(2,1.0)]),
    MarkedBranchingMechanism(:sample,0.2,[BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)];
        role=ComplementarySampling)],0)
windows=[CumulativeCountObservation(:sample,0.0,1.0,count)]
overlap && push!(windows,CumulativeCountObservation(:birth,0.25,0.85,1))
obs=[LikelihoodObservation(0.55,:presence;value=true,detection=0.4)]
initial=positive_forward(positive_monomial(1.0,n))
times=[0.15,0.7]
f=()->analytical_cumulative_smooth(model,initial,obs,windows,1.0;query_times=times,backward_backend=:derivative)
GC.gc()
cold_measure=@timed f()
GC.gc()
warm=@timed f()
a=warm.value
ref(cutoff)=finite_state_cumulative_smooth(model,[zeros(n)...,1.0,zeros(cutoff-n)...],
    obs,windows,1.0,cutoff;query_times=times)
lo=ref(n+40); hi=ref(n+60)
err=abs(a.loglik-hi.loglik); delta=abs(lo.loglik-hi.loglik)
pmf=maximum(abs(Float64(a.smoothed[t].post.population_probability(i))-hi.smoothed[t].post.population_pmf[i+1])
    for t in times for i in 0:n+5)
err<2e-7 && delta<2e-7 && pmf<2e-7 || error("reference discrepancy $((err,delta,pmf))")
fd=[positive_diagnostics(cell) for t in a.times for cell in values(a.forward[t].post.coefficients)]
bd=[L for t in a.times for L in values(a.derivative_backward.backward[t].post)]
ratios=[backward_cancellation(L,i) for L in bd for i in 0:n+5]
cancellation=maximum((v for v in ratios if isfinite(v));init=big(1.0))
extract=@timed [a.smoothed[t].post.population_probability(i) for t in times for i in 0:n+5]
@printf("id=%d n=%d count=%d overlap=%s first_seconds=%.6g warm_seconds=%.6g allocated_bytes=%d extraction_seconds=%.6g extraction_allocated_bytes=%d nodes=%d depth=%d resolvent_multiplicity=%d backward_terms=%d backward_order=%d active_dimensions=%d max_cancellation=%.6g log_error=%.3g cutoff_delta=%.3g pmf_error=%.3g\n",
    id,n,count,string(overlap),cold_measure.time,warm.time,warm.bytes,extract.time,extract.bytes,
    maximum(x.expression_nodes for x in fd),maximum(x.expression_depth for x in fd),
    maximum(x.maximum_resolvent_multiplicity for x in fd),maximum(length(x.coefficients) for x in bd),
    maximum(backward_diagnostics(x).max_order for x in bd),
    maximum(length(a.forward[t].post.bounds) for t in a.times),Float64(cancellation),err,delta,pmf)
