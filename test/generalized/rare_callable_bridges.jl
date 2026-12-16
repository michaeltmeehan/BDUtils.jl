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
