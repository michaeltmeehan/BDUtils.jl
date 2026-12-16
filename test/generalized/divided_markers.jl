using Test, BDUtils
@testset "positive divided marked interval" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0,[1])]),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0,[0])])],1)
    for y in 0:2
        series=transition_marker_series(model,0.0,0.7,[y])
        for target in 0:4, initial in 0:5
            terminal=positive_divided(ntuple(_->0,target+1))
            result=divided_marked_interval(terminal,series,(y,))
            ref=marked_transition_coefficient(model,0.0,0.7,initial,target,[y])
            @test Float64(divided_value(result,initial)) ≈ ref atol=2e-10 rtol=2e-8
        end
    end
    # A state-preserving marked Poisson event has an independent closed form.
    x=0.4
    for y in 0:3
        series=(ξ=zeros(y+1),β=[exp(-x)*x^q/factorial(q) for q in 0:y],η=zeros(y+1))
        for k in 0:2, j in 0:2, i in 0:6
            a=positive_divided(ntuple(_->big"0.7",j+1))
            got=divided_value(divided_marked_interval(a,series,(y,);k),i)
            phi=divided_value(a,i)
            expected=phi*exp(-(i+k)*x)*((i+k)*x)^y/factorial(y)
            @test Float64(got) ≈ Float64(expected) atol=2e-12 rtol=1e-12
        end
    end
    windows=[CumulativeCountObservation(:birth,0.0,0.7,1),
             CumulativeCountObservation(:birth,0.3,1.0,1)]
    obs=[LikelihoodObservation(0.5,:presence;value=true,detection=0.4)]
    a=divided_cumulative_backward(model,obs,windows,1.0;query_times=[0.2,0.6])
    b=analytical_cumulative_backward(model,obs,windows,1.0;query_times=[0.2,0.6])
    f=positive_cumulative_forward_filter(model,positive_forward(positive_monomial(1.0,1)),obs,windows,1.0)
    for t in f.times
        @test Float64(divided_marker_pair(f.history[t],a.backward[t].post)) ≈ Float64(f.likelihood) atol=2e-9 rtol=2e-8
    end
    for t in a.times, side in (:pre,:post)
        aa=getproperty(a.backward[t],side); bb=getproperty(b.backward[t],side)
        @test Set(keys(aa))==Set(keys(bb))
        for key in keys(aa), i in 0:4
            @test Float64(divided_value(aa[key],i)) ≈ backward_value(bb[key],i) atol=2e-9 rtol=2e-8
        end
    end
    init=positive_forward(positive_monomial(1.0,1))
    one=[CumulativeCountObservation(:birth,0.0,1.0,1)]
    sm=divided_cumulative_smooth(model,init,LikelihoodObservation[],one,1.0;query_times=[0.4])
    ref=finite_state_cumulative_smooth(model,[0.0,1.0,zeros(19)...],LikelihoodObservation[],one,1.0,20;
        query_times=[0.4])
    @test sm.loglik≈ref.loglik atol=2e-8
    for i in 0:5
        @test Float64(sm.smoothed[0.4].post.probability_hidden(i))≈ref.smoothed[0.4].post.hidden_pmf[i+1] atol=2e-8
    end
end
