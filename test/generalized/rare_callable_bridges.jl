using Test, BDUtils, Random

@testset "rare callable pure birth endpoint" begin
    # A time change of Yule gives three IID bridge birth times, sorted.
    # The unconditioned endpoint probability is exp(-Λ)(1-exp(-Λ))^3.
    rate=t->0.002+0.001t
    Λ(t)=0.002t+0.0005t^2
    F(t)=expm1(Λ(t))/expm1(Λ(1.0))
    @test exp(-Λ(1))* (-expm1(-Λ(1)))^3 < 2e-8
    paths=[birth_death_endpoint_bridge_sample(MersenneTwister(81000+i),rate,0.0,1.0,1,4)
        for i in 1:120]
    @test all(p->p.events==fill(:birth,3) && p.states[end].population==4 &&
        issorted(p.event_times) && all(t->0<t<1,p.event_times),paths)
    # Union of two DKW bounds at failure probability 0.01 each.
    eps=sqrt(log(200)/(2length(paths)))
    for t in (0.2,0.5,0.8)
        first_cdf=1-(1-F(t))^3
        last_cdf=F(t)^3
        @test abs(count(p->first(p.event_times)<=t,paths)/length(paths)-first_cdf)<eps
        @test abs(count(p->last(p.event_times)<=t,paths)/length(paths)-last_cdf)<eps
    end
end

@testset "rare callable birth death time change" begin
    # Both rates share a time change, so the reference is a constant-rate
    # bridge at the integrated times, independent of the bridge simulator.
    c=t->0.8+0.4t
    clock=t->0.8t+0.2t^2
    birth=t->0.04*c(t); death=t->0.06*c(t)
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.04,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:death,0.06,[BranchingOutcome(0,1.0)])],0)
    n=10; endpoint=2; mid=0.5
    P(s,t)=transition_matrix(model,s,t)
    whole=transition_coefficient(P(0,clock(1)),n,endpoint)
    @test 0<whole<1e-7
    left=P(0,clock(mid)); right=P(clock(mid),clock(1))
    probs=[transition_coefficient(left,n,j)*transition_coefficient(right,j,endpoint)/whole for j in 0:40]
    @test sum(probs)≈1 atol=1e-12
    paths=[birth_death_endpoint_bridge_sample(MersenneTwister(82000+i),birth,death,1.0,n,endpoint)
        for i in 1:80]
    @test all(p->last(p.states).population==endpoint,paths)
    mids=[last(filter(s->s.time<=mid,p.states)).population for p in paths]
    empirical=[count(<=(j),mids)/length(mids) for j in 0:40]
    # DKW bound at failure probability 0.01.
    @test maximum(abs.(empirical.-cumsum(probs)))<sqrt(log(200)/(2length(paths)))+1e-10
end
