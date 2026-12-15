using BDUtils, Printf
include("../test/generalized/c2e_reference_datasets.jl")

println("Julia ", VERSION)
println("Times are minimum steady-state elapsed time over three calls after warmup; allocations are per call, not peak resident memory.")

function steady_measure(f)
    f() # compile and warm caches
    GC.gc()
    samples = [@timed(f()) for _ in 1:3]
    return minimum(x.time for x in samples), minimum(x.bytes for x in samples)
end

if length(ARGS)==3 && ARGS[1]=="--finite"
    name=Symbol(ARGS[2]); cutoff=parse(Int,ARGS[3])
    case_index=findfirst(c->c.name==name,c2e_reference_cases())
    case_index===nothing && error("unknown cumulative fixture $name")
    case_index in (6,7) || error("--finite is intended for the two cumulative fixtures")
    c=c2e_reference_cases()[case_index]
    reference=() -> c2e_evaluate_reference_case(c;cutoff)
    result=reference()
    seconds,bytes=steady_measure(reference)
    @printf("finite_state %s cutoff=%d min_seconds=%.6g allocated_bytes=%d loglik=%.12g\n",
        c.name,cutoff,seconds,bytes,result.loglik)
    exit()
end

for c in c2e_reference_cases()[1:5]
    initial = positive_forward(positive_monomial(1.0, 1))
    smoother = () -> analytical_smooth(c.model, initial, c.observations, 1.0;
        genealogy=c.genealogy, initial_lineages=c.k0, query_times=c.times)
    a = smoother()
    smooth_seconds, smooth_bytes = steady_measure(smoother)
    extraction = () -> [a.smoothed[t].post.probability_hidden(n) for t in c.times for n in 0:10]
    extraction_seconds, extraction_bytes = steady_measure(extraction)
    reference = c2e_evaluate_reference_case(c; cutoff=40)
    difflog = abs(a.loglik - reference.loglik)
    tv = maximum(sum(abs(a.smoothed[t].post.probability_hidden(n)-reference.smoothed[t].post.hidden_pmf[n+1]) for n in 0:15)/2 for t in c.times)
    fdiag = [positive_diagnostics(a.forward[t].post.message) for t in a.times]
    bdiag = [backward_diagnostics(a.backward[t].post.message) for t in a.times]
    signed = maximum(count(<(0), values(a.backward[t].post.message.coefficients)) for t in a.times)
    cancellation = maximum(backward_cancellation(a.backward[t].post.message, n) for t in a.times for n in 0:10)
    @printf("analytical %s min_seconds=%.6g allocated_bytes=%d extraction_min_seconds=%.6g extraction_allocated_bytes=%d nodes=%d depth=%d resolvent_multiplicity=%d backward_terms=%d backward_order=%d negative_terms=%d max_cancellation=%.3g max_abs_loglik=%.3g partial_tv_0_15=%.3g\n",
        c.name, smooth_seconds, smooth_bytes, extraction_seconds, extraction_bytes,
        maximum(x.expression_nodes for x in fdiag), maximum(x.expression_depth for x in fdiag),
        maximum(x.maximum_resolvent_multiplicity for x in fdiag), maximum(x.terms for x in bdiag),
        maximum(x.max_order for x in bdiag), signed, Float64(cancellation), difflog, tv)
end

for c in c2e_reference_cases()[6:7], cutoff in (20, 40, 80)
    reference = () -> c2e_evaluate_reference_case(c; cutoff)
    result = reference()
    seconds, bytes = steady_measure(reference)
    @printf("finite_state %s cutoff=%d min_seconds=%.6g allocated_bytes=%d loglik=%.12g\n",
        c.name, cutoff, seconds, bytes, result.loglik)
end
