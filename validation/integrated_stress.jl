using BDUtils, Printf
include(joinpath(@__DIR__, "..", "test", "generalized", "c2e_reference_datasets.jl"))

# Each invocation is isolated by measure_integrated_stress.ps1.
length(ARGS)==1 || error("usage: integrated_stress.jl scenario")
scenarios = [
    (1, 2, 1.0, :regular), (5, 6, 1.0, :regular),
    (12, 3, 0.5, :regular), (12, 6, 1.0, :regular),
    (5, 6, 1.0, :mixed), (12, 4, 0.5, :mixed),
    (1, 4, 1.0, :rare), (5, 4, 1.0, :rare),
    (5, 1, 1.0, :simple), (12, 1, 0.5, :simple),
    (12, 2, 1.0, :simple), (5, 2, 1.0, :rare_simple),
]
id=parse(Int,ARGS[1]); n, count, duration, mode=scenarios[id]
simple=mode in (:simple,:rare_simple)
birth = MarkedBranchingMechanism(:birth, simple ? 0.3 : PiecewiseConstantRate([0.4duration],[0.25,0.55]),
    [BranchingOutcome(2,1.0)])
sample = MarkedBranchingMechanism(:sample, simple ? 0.15 : (t->0.12+0.08t),
    [BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)]; role=GenealogicalSampling)
model=GeneralizedBDModel([birth,sample],0)
observations=LikelihoodObservation[]
for j in 1:count
    t=duration*j/(count+1)
    if mode==:mixed
        o = j%3==0 ? LikelihoodObservation(t,:occurrence;mechanism=:sample,removal=:retained) :
            j%3==1 ? LikelihoodObservation(t,:presence;value=true,detection=0.35) :
            LikelihoodObservation(t,:count;value=1,detection=0.55,removal_probability=0.2)
    else
        d=mode in (:rare,:rare_simple) ? 1e-5 : 0.65
        o=LikelihoodObservation(t,:count;value=1,detection=d,removal_probability=0.2)
    end
    push!(observations,o)
end
times=sort!(unique!([0.0,duration,(id<=8 ? [duration/2] : Float64[])...,
    (o.time for o in observations)...]))
initial=positive_forward(positive_monomial(1.0,n))
solve=()->analytical_smooth(model,initial,observations,duration;query_times=times)
GC.gc()
first_run=@timed solve()
GC.gc()
warm=@timed solve()
a=warm.value
isfinite(a.loglik) || error("unexpected impossible record")
reference(cutoff)=finite_state_smooth(model,[zeros(n)...,1.0,zeros(cutoff-n)...],
    observations,duration,cutoff;query_times=times)
r=reference(n+30); r2=reference(n+45)
referr=abs(r.loglik-r2.loglik)
logerr=abs(a.loglik-r2.loglik)
pmferr=maximum(abs(a.smoothed[t].post.probability_hidden(j)-r2.smoothed[t].post.hidden_pmf[j+1])
    for t in times for j in 0:n+12)
referr<2e-7 && logerr<2e-7 && pmferr<2e-7 ||
    error("reference mismatch: $((referr,logerr,pmferr))")
fd=[positive_diagnostics(a.forward[t].post.message) for t in times]
bd=[backward_diagnostics(a.backward[t].post.message) for t in times]
cancel=maximum(backward_cancellation(a.backward[t].post.message,j) for t in times for j in 0:n+12)
extract=@timed [a.smoothed[t].post.probability_hidden(j) for t in times for j in 0:n+12]
@printf("id=%d n=%d observations=%d duration=%.3g mode=%s first_seconds=%.6g warm_seconds=%.6g warm_allocated_bytes=%d extraction_seconds=%.6g extraction_allocated_bytes=%d nodes=%d depth=%d resolvent_multiplicity=%d backward_terms=%d backward_order=%d max_cancellation=%.6g reference_log_delta=%.3g log_error=%.3g pmf_error=%.3g\n",
    id,n,count,duration,string(mode),first_run.time,warm.time,warm.bytes,extract.time,extract.bytes,
    maximum(x.expression_nodes for x in fd),maximum(x.expression_depth for x in fd),
    maximum(x.maximum_resolvent_multiplicity for x in fd),maximum(x.terms for x in bd),
    maximum(x.max_order for x in bd),Float64(cancel),referr,logerr,pmferr)
