"""Reproducible independent finite-state fixtures for C3–C6 comparisons."""
function c2e_reference_cases()
    birth=MarkedBranchingMechanism(:birth,0.32,[BranchingOutcome(2,1.0,[0])])
    sample=MarkedBranchingMechanism(:sample,0.18,
        [BranchingOutcome(0,0.35,[1]),BranchingOutcome(1,0.65,[1])])
    model=GeneralizedBDModel([birth,sample],1)
    initial=[0.0,1.0]
    cases=NamedTuple[]
    push!(cases,(name=:population_occurrences,model=model,initial=initial,
        observations=[LikelihoodObservation(0.4,:occurrence;mechanism=:sample,removal=:unknown),
                      LikelihoodObservation(0.8,:occurrence;mechanism=:sample,removal=:unknown)],
        counts=CumulativeCountObservation[],genealogy=nothing,k0=0,times=[0.2,0.4,0.7,0.8,1.0]))
    push!(cases,(name=:scheduled_counts_presence,model=model,initial=initial,
        observations=[LikelihoodObservation(0.35,:count;value=1,detection=0.7),
                      LikelihoodObservation(0.75,:presence;value=true,detection=0.8)],
        counts=CumulativeCountObservation[],genealogy=nothing,k0=0,times=[0.2,0.35,0.6,0.75,1.0]))
    push!(cases,(name=:combined_partial_removal,model=model,initial=initial,
        observations=[LikelihoodObservation(0.5,:count;value=1,detection=0.8,
            removal_probability=0.35,removal=:known,removed_count=0)],
        counts=CumulativeCountObservation[],genealogy=nothing,k0=0,times=[0.25,0.5,0.75,1.0]))
    genealogy=GenealogySchedule([LikelihoodObservation(0.4,:branching;branching_rate=0.32),
        LikelihoodObservation(0.7,:tip;sampling_rate=0.18,removal_probability=0.35,
                             removal=:retained,mechanism=:sample)])
    push!(cases,(name=:reconstructed_genealogy,model=model,initial=initial,
        observations=LikelihoodObservation[],counts=CumulativeCountObservation[],
        genealogy=genealogy,k0=1,times=[0.2,0.4,0.6,0.7,1.0]))
    push!(cases,(name=:genealogy_complementary,model=model,initial=initial,
        observations=[LikelihoodObservation(0.55,:occurrence;mechanism=:sample,removal=:removed)],
        counts=CumulativeCountObservation[],genealogy=genealogy,k0=1,times=[0.2,0.4,0.55,0.7,1.0]))
    push!(cases,(name=:overlapping_cumulative_counts,model=model,initial=initial,
        observations=LikelihoodObservation[],counts=[CumulativeCountObservation(:sample,0.0,0.7,1),
          CumulativeCountObservation(:birth,0.25,1.0,1)],genealogy=nothing,k0=0,
        times=[0.2,0.25,0.5,0.7,0.85,1.0]))
    timed=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,PiecewiseConstantRate([0.5],[0.2,0.45]),
                                 [BranchingOutcome(2,1.0,[0])]),
        MarkedBranchingMechanism(:sample,t->0.1+0.1t,
                                 [BranchingOutcome(0,0.25,[1]),BranchingOutcome(1,0.75,[1])])],1)
    push!(cases,(name=:time_varying_rates,model=timed,initial=initial,
        observations=[LikelihoodObservation(0.6,:presence;value=true,detection=0.75)],
        counts=[CumulativeCountObservation(:sample,0.0,1.0,1)],genealogy=nothing,k0=0,
        times=[0.25,0.5,0.6,0.8,1.0]))
    return cases
end

function c2e_evaluate_reference_case(case; cutoff=80)
    init=vcat(case.initial,zeros(max(0,cutoff+1-length(case.initial))))[1:cutoff+1]
    qs=filter(t->!any(c->t==c.start||t==c.stop,case.counts),case.times)
    if isempty(case.counts)
        return finite_state_smooth(case.model,init,case.observations,1.0,cutoff;
            k0=case.k0,genealogy=case.genealogy,query_times=qs)
    end
    finite_state_cumulative_smooth(case.model,init,case.observations,case.counts,1.0,cutoff;
        k0=case.k0,genealogy=case.genealogy,query_times=qs)
end

const C2E_REFERENCE_LOG_LIKELIHOODS = Dict(
    :population_occurrences => -3.30779037071908,
    :scheduled_counts_presence => -0.634763298649668,
    :combined_partial_removal => -0.7814878313250284,
    :reconstructed_genealogy => -3.321196855035198,
    :genealogy_complementary => -5.583507585359795,
    :overlapping_cumulative_counts => -3.963431744251354,
    :time_varying_rates => -2.274042195,
)

"Persisted normalized hidden-population PMFs at each case's evaluation times (cutoff 40)."
const C2E_REFERENCE_PMFS = Dict{Symbol,Dict{Float64,Vector{Float64}}}()
function c2e_generate_reference_pmfs(;cutoff=40)
    empty!(C2E_REFERENCE_PMFS)
    for case in c2e_reference_cases()
        result=c2e_evaluate_reference_case(case;cutoff)
        C2E_REFERENCE_PMFS[case.name]=Dict(t=>copy(result.smoothed[t].post.hidden_pmf)
            for t in case.times)
    end
    C2E_REFERENCE_PMFS
end
