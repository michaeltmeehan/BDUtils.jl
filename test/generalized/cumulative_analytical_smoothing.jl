using Test, BDUtils, Random

@testset "Cumulative analytical functional smoothing" begin
    sample=MarkedBranchingMechanism(:sample,0.4,[BranchingOutcome(1,1.0)];role=ComplementarySampling)
    model=GeneralizedBDModel([sample],0)
    initial=positive_forward(positive_monomial(1.0,3))
    windows=[CumulativeCountObservation(:sample,0.0,0.7,1),
             CumulativeCountObservation(:sample,0.3,1.0,2)]
    result=analytical_cumulative_smooth(model,initial,LikelihoodObservation[],windows,1.0;query_times=[0.5])
    pois(k,dt)=exp(-1.2dt)*(1.2dt)^k/factorial(k)
    weights=Dict{Tuple,Float64}()
    for x in 0:1,u in 0:1,v in 0:1,z in 0:2
        x+u+v==1 && u+v+z==2 || continue
        idx=(x+u,u)
        weights[idx]=get(weights,idx,0.0)+pois(x,0.3)*pois(u,0.2)*pois(v,0.2)*pois(z,0.3)
    end
    likelihood=sum(values(weights))
    @test result.likelihood≈likelihood rtol=1e-9
    @test positive_marker_value(result.forward[0.5].post,1.0,(0,0))≈exp(-0.6) rtol=1e-9
    for a in 0:1,b in 0:2
        idx=(a,b)
        @test result.smoothed[0.5].post.allocation_probability(idx)≈get(weights,idx,0.0)/likelihood atol=1e-9
        @test result.smoothed[0.5].post.joint_probability(3,idx)≈get(weights,idx,0.0)/likelihood atol=1e-9
    end
    @test result.smoothed[0.5].post.population_probability(3)≈1.0 rtol=1e-9
    @test cumulative_backward_value(result.backward[0.5].post,3,(0,0))>0
    @test_throws ArgumentError cumulative_backward_value(result.backward[0.5].post,3,(2,0))
    for t in result.times, phase in (:pre,:post)
        @test getproperty(result.smoothed[t],phase).population_probability(3)≈1.0 rtol=1e-9
    end
    rng=MersenneTwister(8300)
    paths=[analytical_cumulative_bffs_sample(rng,result;max_population=5) for _ in 1:300]
    allocations=[only(filter(s->s.time==0.5,p.states)).counts for p in paths]
    @test all(p->all(s->s.hidden==3,p.states),paths)
    @test all(idx->abs(count(==(idx),allocations)/length(paths)-get(weights,idx,0.0)/likelihood)<0.12,
        keys(weights))
    reverse_paths=[analytical_cumulative_ffbs_sample(rng,result;max_population=5) for _ in 1:300]
    reverse_allocations=[only(filter(s->s.time==0.5,p.states)).counts for p in reverse_paths]
    @test all(p->all(s->s.hidden==3,p.states),reverse_paths)
    @test all(idx->abs(count(==(idx),reverse_allocations)/length(reverse_paths)-get(weights,idx,0.0)/likelihood)<0.12,
        keys(weights))
end

@testset "Continuous cumulative count-only bridge" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [BranchingOutcome(1,1.0)];role=ComplementarySampling)],0)
    windows=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    expected_time=1-rand(MersenneTwister(9301))
    path=analytical_cumulative_path_sample(MersenneTwister(9301),model,3,windows,1.0;
        time_tolerance=1e-5)
    @test length(path.events)==1
    @test only(path.events).time≈expected_time atol=1e-5
    @test only(path.events).increment==(1,)
    @test all(s->s.population==3,path.states)
    @test path.max_bracket_width<=1e-5
    occurrence=[LikelihoodObservation(0.5,:occurrence;mechanism=:sample,removal=:retained)]
    recorded=analytical_cumulative_path_sample(MersenneTwister(9302),model,3,windows,1.0;
        observations=occurrence,time_tolerance=1e-5)
    @test isempty(recorded.events)
    @test only(recorded.latent_outcomes).outcome.offspring==1
    @test recorded.loglik≈log(1.2)-1.2 atol=1e-8
    survey=[LikelihoodObservation(0.5,:count;value=1,detection=0.5,removal_probability=1.0)]
    surveyed=analytical_cumulative_path_sample(MersenneTwister(9303),model,3,windows,1.0;
        observations=survey,time_tolerance=1e-5)
    @test length(surveyed.events)==1
    @test only(surveyed.latent_outcomes).outcome.removed==1
    @test last(surveyed.states).population==2
    varying=GeneralizedBDModel([MarkedBranchingMechanism(:sample,t->0.4+0.2t,
        [BranchingOutcome(1,1.0)];role=ComplementarySampling)],0)
    timed=analytical_cumulative_path_sample(MersenneTwister(9304),varying,2,windows,1.0;
        time_tolerance=1e-5)
    u=rand(MersenneTwister(9304))
    expected=(-0.4+sqrt(0.16+0.2*(1-u)))/0.2
    @test only(timed.events).time≈expected atol=1e-5
    @test timed.loglik≈log(1.0)-1.0 atol=1e-8
    overlapping=[CumulativeCountObservation(:sample,0.0,0.7,1),
        CumulativeCountObservation(:sample,0.3,1.0,1)]
    overlap=analytical_cumulative_path_sample(MersenneTwister(9305),model,3,overlapping,1.0;
        time_tolerance=1e-4)
    @test all(sum((e.increment[findfirst(==(j),e.active_windows)] for e in overlap.events
        if j in e.active_windows);init=0)==1 for j in 1:2)
    @test all(e->all(w->e.time!=w.start && e.time!=w.stop,overlapping),overlap.events)
end

@testset "Continuous cumulative genealogy bridge" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:geo,0.2,
        [BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    windows=[CumulativeCountObservation(:geo,0.0,1.0,1)]
    genealogy=GenealogySchedule([LikelihoodObservation(0.5,:tip;sampling_rate=0.3,removal_probability=1.0)])
    path=analytical_cumulative_path_sample(MersenneTwister(9401),model,1,windows,1.0;
        genealogy,initial_lineages=1,time_tolerance=1e-5)
    @test path.loglik≈log(0.09)-0.3 atol=1e-8
    @test length(path.events)==1
    @test only(path.events).increment==(1,)
    @test only(path.latent_outcomes).outcome.removed
    @test last(path.states).k==0 && last(path.states).population==1

    birth=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.4,
        [BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    side=analytical_cumulative_path_sample(MersenneTwister(9402),birth,0,
        [CumulativeCountObservation(:birth,0.0,1.0,1)],1.0;
        genealogy=GenealogySchedule(LikelihoodObservation[]),initial_lineages=1,time_tolerance=1e-5)
    @test length(side.events)==1 && only(side.events).kind==:side_branch
    @test last(side.states).population==1 && last(side.states).k==1
end

@testset "Cumulative smoothing with reconstructed genealogy" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:geo,0.15,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    genealogy=GenealogySchedule([
        LikelihoodObservation(0.3,:branching;branching_rate=0.3),
        LikelihoodObservation(0.7,:tip;sampling_rate=0.15,removal_probability=0.4)])
    windows=[CumulativeCountObservation(:geo,0.1,0.9,1)]
    initial=positive_forward(positive_monomial(1.0,1))
    result=analytical_cumulative_smooth(model,initial,LikelihoodObservation[],windows,1.0;
        genealogy,initial_lineages=1,query_times=[0.5])
    p=zeros(19); p[2]=1.0
    ref=finite_state_cumulative_smooth(model,p,LikelihoodObservation[],windows,1.0,18;
        genealogy,k0=1,query_times=[0.5])
    @test result.loglik≈ref.loglik atol=2e-7
    @test result.forward[0.5].k_post==2
    @test result.forward[0.7].k_post==1
    for n in 0:4, c in 0:1
        @test result.smoothed[0.5].post.joint_probability(n,(c,))≈ref.smoothed[0.5].post.joint_pmf[n+1,c+1] atol=2e-7
    end
end

@testset "Cumulative smoothing with changing populations" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.1,[BranchingOutcome(1,1.0)];role=ComplementarySampling)],0)
    initial=positive_forward(positive_monomial(1.0,2))
    observations=[LikelihoodObservation(0.55,:count;value=1,detection=0.6,removal_probability=0.25)]
    windows=[CumulativeCountObservation(:birth,0.0,0.8,1),
             CumulativeCountObservation(:sample,0.2,1.0,1)]
    queries=[0.4,0.9]
    result=analytical_cumulative_smooth(model,initial,observations,windows,1.0;query_times=queries)
    function reference(cutoff)
        p=zeros(cutoff+1); p[3]=1.0
        finite_state_cumulative_smooth(model,p,observations,windows,1.0,cutoff;query_times=queries)
    end
    lo=reference(14); hi=reference(20)
    @test abs(lo.loglik-hi.loglik)<1e-7
    @test result.loglik≈hi.loglik atol=2e-8
    for t in result.times, phase in (:pre,:post)
        f=getproperty(result.forward[t],phase); b=getproperty(result.backward[t],phase)
        @test b.action(f)≈result.likelihood rtol=2e-8
    end
    for t in [0.4,0.55,0.9], phase in (:pre,:post)
        ref=getproperty(hi.smoothed[t],phase)
        sm=getproperty(result.smoothed[t],phase)
        for n in 0:5
            @test sm.population_probability(n)≈ref.population_pmf[n+1] atol=2e-8
        end
        for idx in CartesianIndices(Tuple(w.count+1 for w in ref.active_counts))
            counts=Tuple(idx).-1
            for n in 0:3
                @test sm.joint_probability(n,counts)≈ref.joint_pmf[(n+1,Tuple(idx)...)...] atol=2e-8
            end
        end
    end
end
