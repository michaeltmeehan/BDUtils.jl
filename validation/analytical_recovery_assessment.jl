using BDUtils, Printf
include("../test/generalized/c2e_reference_datasets.jl")
println("Julia ",VERSION)
for c in c2e_reference_cases()[1:5]
    initial=positive_forward(positive_monomial(1.0,1))
    run=@timed analytical_smooth(c.model,initial,c.observations,1.0;
        genealogy=c.genealogy,initial_lineages=c.k0,query_times=c.times)
    a=run.value
    extraction=@timed [a.smoothed[t].post.probability_hidden(n) for t in c.times for n in 0:10]
    reference=c2e_evaluate_reference_case(c;cutoff=40)
    difflog=abs(a.loglik-reference.loglik)
    tv=maximum(sum(abs(a.smoothed[t].post.probability_hidden(n)-reference.smoothed[t].post.hidden_pmf[n+1]) for n in 0:15)/2 for t in c.times)
    fdiag=[positive_diagnostics(a.forward[t].post.message) for t in a.times]
    bdiag=[backward_diagnostics(a.backward[t].post.message) for t in a.times]
    signed=maximum(count(<(0),values(a.backward[t].post.message.coefficients)) for t in a.times)
    cancellation=maximum(backward_cancellation(a.backward[t].post.message,n) for t in a.times for n in 0:10)
    @printf("%s seconds=%.6g allocated_bytes=%d coefficient_seconds=%.6g nodes=%d depth=%d resolvent_multiplicity=%d backward_terms=%d backward_order=%d negative_terms=%d max_cancellation=%.3g max_abs_loglik=%.3g partial_tv_0_15=%.3g\n",
        c.name,run.time,run.bytes,extraction.time,maximum(x.expression_nodes for x in fdiag),
        maximum(x.expression_depth for x in fdiag),maximum(x.maximum_resolvent_multiplicity for x in fdiag),
        maximum(x.terms for x in bdiag),maximum(x.max_order for x in bdiag),signed,Float64(cancellation),difflog,tv)
end
