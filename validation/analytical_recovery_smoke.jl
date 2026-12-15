using BDUtils
include("../test/generalized/c2e_reference_datasets.jl")
c=c2e_reference_cases()[1]
a=analytical_smooth(c.model,positive_forward(positive_monomial(1.0,1)),c.observations,1.0;genealogy=c.genealogy,initial_lineages=c.k0,query_times=c.times)
println((loglik=a.loglik,identity=a.identity_by_time))
