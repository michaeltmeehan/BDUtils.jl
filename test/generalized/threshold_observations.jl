using Test, BDUtils

@testset "Positive threshold survey operators" begin
    model=GeneralizedBDModel(MarkedBranchingMechanism[],0)
    for k in 0:2,h in 0:4
        obs=LikelihoodObservation(0.5,:threshold;value=h,detection=0.3,removal_probability=0.4)
        U=BDUtils._scheduled_observation_operator(obs,10,k)
        L=backward_basis(0.7,1)
        B=backward_apply_observation(L,model,obs;k)
        for n in 0:8
            f=positive_apply_observation(positive_forward(positive_monomial(1.0,n)),model,obs;k)
            for dest in 0:n
                @test positive_coefficient(f.expression,dest)≈U[dest+1,n+1] atol=2e-13
            end
            expected=sum(U[d+1,n+1]*backward_value(L,d) for d in 0:n)
            @test backward_value(B,n)≈expected atol=2e-13
        end
    end
    obs=LikelihoodObservation(0.5,:threshold;value=3,detection=0.35,removal_probability=0.6)
    f=positive_apply_observation(positive_forward(positive_resolvent(0.5)),model,obs)
    U=BDUtils._scheduled_observation_operator(obs,90,0)
    for d in 0:10
        expected=sum(U[d+1,n+1]*0.5^n for n in 0:90)
        @test positive_coefficient(f.expression,d)≈expected atol=2e-13
    end
    rare=LikelihoodObservation(0.5,:threshold;value=3,detection=1e-20)
    B=backward_apply_observation(backward_basis(1.0,0),model,rare)
    @test backward_value(B,3)≈1e-60 rtol=1e-12
    for h in 0:3,d in 0:3,k in 0:1
        obs=LikelihoodObservation(0.5,:threshold;value=h,detection=0.45,removal_probability=0.6,
            removal=:known,removed_count=d)
        U=BDUtils._scheduled_observation_operator(obs,8,k)
        B=backward_apply_observation(backward_basis(0.8,0),model,obs;k)
        for n in 0:8
            f=positive_apply_observation(positive_forward(positive_monomial(1.0,n)),model,obs;k)
            for dest in 0:n
                @test positive_coefficient(f.expression,dest)≈U[dest+1,n+1] atol=2e-13
            end
            @test backward_value(B,n)≈sum(U[dest+1,n+1]*0.8^dest for dest in 0:n) atol=2e-13
        end
    end
    edge=LikelihoodObservation(0.5,:threshold;value=2,detection=1.0,removal_probability=1.0,
        removal=:known,removed_count=3)
    f=positive_apply_observation(positive_forward(positive_monomial(1.0,3)),model,edge)
    @test positive_coefficient(f.expression,0)==1
end

@testset "Threshold analytical smoothing" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    initial=positive_forward(positive_monomial(1.0,2))
    observations=[LikelihoodObservation(0.5,:threshold;value=2,detection=0.4,
        removal_probability=0.3,removal=:known,removed_count=1)]
    a=analytical_smooth(model,initial,observations,1.0;query_times=[0.25,0.75])
    p=zeros(26); p[3]=1
    ref=finite_state_smooth(model,p,observations,1.0,25;query_times=[0.25,0.75])
    @test a.loglik≈ref.loglik atol=2e-8
    for t in [0.25,0.5,0.75],phase in (:pre,:post),n in 0:5
        x=getproperty(a.smoothed[t],phase).probabilities_hidden(5)[n+1]
        y=getproperty(ref.smoothed[t],phase).hidden_pmf[n+1]
        @test x≈y atol=2e-8
    end
end
