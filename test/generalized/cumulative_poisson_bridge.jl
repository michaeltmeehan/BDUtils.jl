using Test, BDUtils, Random

@testset "homogeneous Poisson cumulative-count bridge" begin
    windows=[CumulativeCountObservation(:sample,0.0,0.7,1),
             CumulativeCountObservation(:sample,0.25,1.0,1)]
    rate=2.0
    rng=MersenneTwister(31_415)
    draws=[homogeneous_poisson_cumulative_bridge_sample(rng,windows;rate,origin=0.0,horizon=1.0)
        for _ in 1:1200]
    @test all(d->issorted(d.event_times),draws)
    @test all(d->count(t->0.0<=t<0.7,d.event_times)==1,draws)
    @test all(d->count(t->0.25<=t<1.0,d.event_times)==1,draws)
    @test all(d->d.loglikelihood≈-rate+log((rate*0.25)*(rate*0.30)+rate*0.45),draws)
    # The feasible segment allocations are (1,0,1) and (0,1,0).
    # Their independent Poisson weights give P(one event in the overlap)=0.75.
    overlap_frequency=count(d->d.segment_counts[2]==1,draws)/length(draws)
    @test abs(overlap_frequency-0.75)<0.06
    overlap_times=[t for d in draws for t in d.event_times if 0.25<=t<0.7]
    first_half=count(t->t<0.475,overlap_times)/length(overlap_times)
    @test abs(first_half-0.5)<0.08

    one_window=[CumulativeCountObservation(:sample,0.0,1.0,3)]
    paths=[homogeneous_poisson_cumulative_bridge_sample(MersenneTwister(40_000+i),
        one_window;rate=0.8) for i in 1:500]
    @test all(p->length(p.event_times)==3&&issorted(p.event_times),paths)
    @test all(p->p.loglikelihood≈-0.8+3log(0.8)-log(6),paths)
    time_fraction=sum(count(<=(0.4),p.event_times) for p in paths)/(3*length(paths))
    # 1,500 conditional event times are independent uniforms on the window;
    # this band exceeds the two-sided 95% Hoeffding bound.
    @test abs(time_fraction-0.4)<0.06

    repeated_a=homogeneous_poisson_cumulative_bridge_sample(MersenneTwister(7),
        one_window;rate=0.8)
    repeated_b=homogeneous_poisson_cumulative_bridge_sample(MersenneTwister(7),
        one_window;rate=0.8)
    @test repeated_a.event_times==repeated_b.event_times
    @test_throws ArgumentError homogeneous_poisson_cumulative_bridge_sample(rng,windows;
        rate=0.0,origin=0.0,horizon=1.0)
    @test_throws ArgumentError homogeneous_poisson_cumulative_bridge_sample(rng,windows;
        rate=2.0,origin=0.0,horizon=1.0,max_allocations=0)
end
