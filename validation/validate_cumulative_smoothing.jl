using BDUtils, Test
include(joinpath(@__DIR__,"..","test","generalized","c2e_reference_datasets.jl"))

name=isempty(ARGS) ? :overlapping_cumulative_counts : Symbol(ARGS[1])
backend=length(ARGS)>=2 ? Symbol(ARGS[2]) : :functional
case=only(c for c in c2e_reference_cases() if c.name==name)
initial=positive_forward(positive_sum((positive_monomial(p,n-1)
    for (n,p) in enumerate(case.initial) if p>0)...))
result=analytical_cumulative_smooth(case.model,initial,case.observations,case.counts,1.0;
    genealogy=case.genealogy,initial_lineages=case.k0,query_times=case.times,backward_backend=backend)
lo=c2e_evaluate_reference_case(case;cutoff=16)
hi=c2e_evaluate_reference_case(case;cutoff=24)
@test abs(lo.loglik-hi.loglik)<2e-7
@test result.loglik≈hi.loglik atol=2e-7
error_max=0.0
for t in case.times, phase in (:pre,:post)
    haskey(hi.smoothed,t) || continue
    ref=getproperty(hi.smoothed[t],phase)
    sm=getproperty(result.smoothed[t],phase)
    for n in 0:3
        err=abs(Float64(sm.population_probability(n))-ref.population_pmf[n+1])
        global error_max=max(error_max,err)
        @test err<2e-7
    end
    for idx in CartesianIndices(Tuple(w.count+1 for w in ref.active_counts)), n in 0:2
        counts=Tuple(idx).-1
        @test abs(Float64(sm.joint_probability(n,counts))-ref.joint_pmf[(n+1,Tuple(idx)...)...])<2e-7
    end
end
println("fixture=$name backend=$backend loglik=$(result.loglik) reference=$(hi.loglik) max_population_error=$error_max")
