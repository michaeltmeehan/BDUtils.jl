using Test, BDUtils
@testset "analytical schedule and endpoints" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)
    initial=positive_forward(positive_monomial(1.0,2))
    obs=[LikelihoodObservation(0.5,:count;value=1,detection=0.5),LikelihoodObservation(0.5,:presence;value=true,detection=0.4)]
    r=analytical_smooth(m,initial,obs,1.0;query_times=[0.25,0.5,0.75],terminal_likelihood=backward_fixed_endpoint(2))
    @test r.likelihood ≈ 0.5*0.64 atol=1e-12
    @test length(r.history)==2
    @test r.history[1].smooth_post.loglik ≈ r.loglik
    @test r.history[2].smooth_pre.loglik ≈ r.loglik
    @test r.smoothed[0.5].pre.probability_hidden(2) ≈ 1
    @test r.smoothed[0.5].post.total_pgf(0.5) ≈ 0.25
    @test r.smoothed[0.75].post.mean_hidden ≈ 2
    @test r.smoothed[0.75].post.variance_hidden ≈ 0 atol=1e-12
    @test r.smoothed[0.75].post.quantile_hidden(0.95)==2
    @test r.smoothed[0.75].post.quantile_hidden(1.0)==2
    br=analytical_backward_filter(m,obs,1.0;evaluation_times=[0.25,0.5,0.75],terminal_likelihood=backward_fixed_endpoint(2))
    @test backward_value(br.query_messages[0.25].message,2) ≈ r.likelihood
    @test backward_value(br.query_messages[0.25].message,1)==0
    noend=analytical_smooth(m,initial,LikelihoodObservation[],1.0;terminal_likelihood=backward_fixed_endpoint(3))
    @test noend.impossible && noend.loglik == -Inf
    terminal=[LikelihoodObservation(1.0,:terminal;sampling_probability=1.0)]
    perfect=analytical_smooth(m,positive_forward(positive_monomial(1.0,0)),terminal,1.0)
    @test perfect.likelihood ≈ 1
    @test_throws ArgumentError positive_forward_filter(m,initial,obs,1.0;cumulative_counts=[1])
    @test_throws ArgumentError analytical_backward_filter(m,obs,1.0;cumulative_counts=[1])
end
@testset "static Poisson occurrences and rejection" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    obs=[LikelihoodObservation(t,:occurrence;mechanism=:sample,source=:hidden) for t in (0.2,0.7)]
    s=analytical_smooth(m,positive_forward(positive_monomial(1.0,1)),obs,1.0;
        genealogy=GenealogySchedule(LikelihoodObservation[]),initial_lineages=0,genealogy_mechanisms=[:sample],query_times=[0.5])
    @test s.loglik ≈ 2log(0.4)-0.4 atol=1e-9
    @test s.smoothed[0.5].post.probability_hidden(1) ≈ 1
    @test s.identity_by_time[0.5].post ≈ s.loglik atol=1e-10
    threshold=analytical_backward_filter(m,[LikelihoodObservation(0.2,:threshold;value=1,detection=0.5)],1.0)
    @test backward_value(threshold.message,2)≈0.75 atol=1e-12
end
@testset "TreeSim schedule analytical reconstruction" begin
    import TreeSim
    tree=TreeSim.Tree([0.0,0.4,0.7,0.8,0.9],
        [2,3,4,0,0],[0,5,0,0,0],[0,1,2,3,2],
        [TreeSim.Root,TreeSim.Binary,TreeSim.SampledUnary,TreeSim.SampledLeaf,TreeSim.SampledLeaf],
        [1,1,1,1,1],[0,0,0,1,1])
    converted=treesim_genealogy_schedule(tree;origin=0.0,horizon=1.2,branching_rate=0.4,
        sampling_rate=0.2,removal_probability=0.5,terminal_sampling_probability=0.8)
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.4,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:fossil,0.2,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    a=analytical_smooth(model,positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],1.2;
        genealogy=converted.schedule,initial_lineages=converted.k0,query_times=[0.3,0.4,0.7,0.8,0.9,1.2])
    ref=finite_state_smooth(model,[0.0,1.0,zeros(29)...],LikelihoodObservation[],1.2,30;
        genealogy=converted.schedule,k0=converted.k0,query_times=[0.3,0.4,0.7,0.8,0.9,1.2])
    @test a.loglik ≈ ref.loglik atol=2e-7
    @test [x.event.k_post for x in a.history]==[2,2,1,0,0]
    for t in (0.3,0.4,0.7,0.8,0.9,1.2), n in 0:5
        @test a.smoothed[t].post.probability_hidden(n) ≈ ref.smoothed[t].post.hidden_pmf[n+1] atol=2e-7
    end
end
@testset "analytical interval rate regimes" begin
    models=[
        GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)])],0),
        GeneralizedBDModel([MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)])],0),
        GeneralizedBDModel([MarkedBranchingMechanism(:birth,PiecewiseConstantRate([0.5],[0.15,0.35]),[BranchingOutcome(2,1.0)]),
                            MarkedBranchingMechanism(:death,t->0.05+0.1t,[BranchingOutcome(0,1.0)])],0)]
    obs=[LikelihoodObservation(0.6,:count;value=1,detection=0.7,removal_probability=0.2)]
    for model in models
        a=analytical_smooth(model,positive_forward(positive_monomial(1.0,1)),obs,1.0;query_times=[0.25,0.6,0.8])
        f=finite_state_smooth(model,[0.0,1.0,zeros(19)...],obs,1.0,20;query_times=[0.25,0.6,0.8])
        @test a.loglik ≈ f.loglik atol=2e-7
        for t in (0.25,0.6,0.8), n in 0:5
            @test a.smoothed[t].post.probability_hidden(n) ≈ f.smoothed[t].post.hidden_pmf[n+1] atol=2e-7
            @test a.identity_by_time[t].post ≈ a.loglik atol=2e-7
        end
    end
end
@testset "cumulative records are rejected" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.2,[BranchingOutcome(2,1.0,[1])])],1)
    initial=positive_forward(positive_monomial(1.0,1))
    counts=[CumulativeCountObservation(:birth,0.0,1.0,1)]
    @test_throws ArgumentError positive_forward_filter(m,initial,counts,1.0)
    @test_throws ArgumentError analytical_backward_filter(m,counts,1.0)
    @test_throws ArgumentError analytical_smooth(m,initial,counts,1.0)
end
@testset "zero-lineage tip operator" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.2,[BranchingOutcome(1,1.0)])],0)
    tip=LikelihoodObservation(0.5,:tip;sampling_rate=0.2,removal_probability=0.3)
    forward=positive_apply_observation(positive_forward(positive_monomial(1.0,2)),m,tip;k=0)
    @test positive_value(forward,1.0)==0
    @test all(iszero,observation_operator(m,tip,5;k=0))
    @test_throws ArgumentError positive_apply_observation(positive_forward(positive_monomial(1.0,1)),m,
        LikelihoodObservation(0.5,:occurrence;mechanism=:sample,mark_index=1))
end
@testset "configurable reconstructed lineage count" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    emptytree=GenealogySchedule(LikelihoodObservation[])
    a=analytical_smooth(m,positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],1.0;
        origin=0.2,genealogy=emptytree,initial_lineages=2,query_times=[0.6])
    b=finite_state_smooth(m,[0.0,1.0,zeros(19)...],LikelihoodObservation[],1.0,20;
        origin=0.2,genealogy=emptytree,k0=2,query_times=[0.6])
    @test a.loglik ≈ b.loglik atol=1e-8
    @test a.forward[0.6].post.k==2
    @test a.backward[0.6].post.k==2
    for n in 0:5
        @test a.smoothed[0.6].post.probability_total(n+2) ≈ b.smoothed[0.6].post.hidden_pmf[n+1] atol=1e-8
    end
end
@testset "unbounded analytical upper quantile" begin
    f=positive_forward(positive_resolvent(0.4))
    distribution=analytical_forward_summary(f)
    @test distribution.quantile_hidden(1.0)==Inf
    @test distribution.hidden_pgf(1.0) ≈ 1.0
end
@testset "unsupported survey combinations" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.1,[BranchingOutcome(2,1.0)])],0)
    f=positive_forward(positive_monomial(1.0,1)); b=backward_basis(1.0,0)
    for obs in (LikelihoodObservation(0.5,:presence;value=true,detection=0.5,removal=:known),
                LikelihoodObservation(0.5,:survey;detection=0.5,removal=:known),
                LikelihoodObservation(0.5,:absence;detection=1.2),
                LikelihoodObservation(0.5,:count;value=1,detection=0.5,removal=:removed))
        @test_throws ArgumentError positive_apply_observation(f,m,obs)
        @test_throws ArgumentError backward_apply_observation(b,m,obs)
        @test_throws ArgumentError backward_apply_observation(BackwardLikelihood(),m,obs)
    end
end

@testset "known-removal scheduled analytical operators" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:neutral,0.0,
        [BranchingOutcome(1,1.0)])],0)
    records=(
        LikelihoodObservation(0.5,:presence;value=true,detection=0.7,removal_probability=0.3,removed_count=0),
        LikelihoodObservation(0.5,:presence;value=true,detection=0.7,removal_probability=0.3,removal=:known,removed_count=1),
        LikelihoodObservation(0.5,:absence;detection=0.7,removal_probability=0.3,removed_count=0),
        LikelihoodObservation(0.5,:absence;detection=0.7,removal_probability=0.3,removed_count=1),
        LikelihoodObservation(0.5,:survey;detection=0.7,removal_probability=0.3,removal=:known,removed_count=1),
        LikelihoodObservation(0.5,:unrecorded_survey;detection=0.7,removal_probability=0.3,removed_count=0))
    nmax=8; k=2; backward=backward_basis(0.6,2)
    for obs in records
        K=observation_operator(model,obs,nmax;k)
        for i in 0:4
            f=positive_forward(positive_monomial(1.0,i))
            updated=positive_apply_observation(f,model,obs;k)
            for j in 0:nmax
                @test positive_coefficient(updated,j) ≈ K[j+1,i+1] atol=1e-11
            end
            adjoint=backward_apply_observation(backward,model,obs;k)
            reference=sum(K[j+1,i+1]*backward_value(backward,j) for j in 0:nmax)
            @test backward_value(adjoint,i) ≈ reference atol=1e-10
        end
    end
end
