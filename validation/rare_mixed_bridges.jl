using BDUtils, Random

"""Joint midpoint and survey-removal checks in rare mixed bridges."""
function rare_mixed_case(birth,death,r; draws=40)
    occurrence=MarkedBranchingMechanism(:occurrence,0.0025,
        [BranchingOutcome(0,r),BranchingOutcome(1,1-r)];role=ComplementarySampling)
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,birth,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,death,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        occurrence],0)
    record=LikelihoodObservation[
        LikelihoodObservation(0.5,:count;value=1,detection=0.5,removal=:unknown,removal_probability=0.85),
        LikelihoodObservation(0.75,:occurrence;mechanism=:occurrence,source=:hidden,removal=:removed)]
    queries=[0.3,0.5,0.7]
    function reference(cap)
        initial=zeros(cap+1); initial[5]=1
        terminal=zeros(cap+1); terminal[2]=1
        finite_state_smooth(model,initial,record,1.0,cap;k0=0,
            genealogy=GenealogySchedule(LikelihoodObservation[]),genealogy_mechanisms=[:occurrence],
            query_times=queries,terminal_likelihood=terminal,reltol=1e-11,abstol=1e-14)
    end
    lo=reference(12); hi=reference(18)
    cutoff_error=maximum(sum(abs.(lo.smoothed[t].post.hidden_pmf.-hi.smoothed[t].post.hidden_pmf[1:13])) for t in queries)
    cutoff_error<2e-8 || error("finite-state reference did not converge: $cutoff_error")
    target=hi.loglik
    target < -8 || error("case is insufficiently rare")
    incoming=hi.forward[0.5].pre.vector
    outgoing=hi.backward[0.5].post.vector
    removed=sum(incoming[n+1]*n*0.5^n*0.85*outgoing[n] for n in 1:18)
    retained=sum(incoming[n+1]*n*0.5^n*0.15*outgoing[n+1] for n in 1:18)
    expected_removal=removed/(removed+retained)
    paths=map(1:draws) do i
        i%10==0 && (println(stderr,"completed bridges: ",i-1); flush(stderr))
        analytical_birth_death_trajectory_sample(MersenneTwister(19000+i),birth,death,4,record,1.0;
        occurrence_mechanisms=[occurrence],terminal_likelihood=backward_fixed_endpoint(1),
        query_times=queries,max_next=28,tail_tolerance=1e-9,allow_approximation=true,
        time_tolerance=1e-7)
    end
    all(p->last(p.states).hidden==1 && abs(p.loglik-target)<2e-6 &&
        p.max_tail_bound<=1e-9,paths) || error("bridge endpoint or likelihood mismatch")
    errors=Float64[]
    for t in queries
        values=[last(filter(s->s.time<=t,p.states)).hidden for p in paths]
        empirical=[count(<=(n),values)/draws for n in 0:18]
        push!(errors,maximum(abs.(empirical.-cumsum(hi.smoothed[t].post.hidden_pmf))))
    end
    maximum(errors)<0.23 || error("bridge population CDF mismatch: $errors")
    observed_removal=count(p->p.latent_outcomes[1].outcome.hidden_removed==1,paths)/draws
    abs(observed_removal-expected_removal)<0.23 || error("survey removal mismatch")
    (removal=r,draws=draws,loglik=target,cutoff_error=cutoff_error,cdf_errors=errors,
     expected_survey_removal=expected_removal,observed_survey_removal=observed_removal,
     max_loglik_error=maximum(abs(p.loglik-target) for p in paths))
end

if abspath(PROGRAM_FILE)==@__FILE__
    println(rare_mixed_case(t->0.003*(0.8+0.4t),t->0.004*(0.8+0.4t),0.8))
    println(rare_mixed_case(PiecewiseConstantRate([0.4],[0.002,0.006]),
        PiecewiseConstantRate([0.6],[0.006,0.0025]),1.0))
end
