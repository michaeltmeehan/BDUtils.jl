using Test, BDUtils, Random, LinearAlgebra

@testset "analytical conditional transition sampling" begin
    exact_yule=yule_endpoint_bridge_sample(MersenneTwister(1),0.5,1.0,4)
    @test length(exact_yule.event_times)==3
    @test issorted(exact_yule.event_times)
    @test all(t->0<=t<=1,exact_yule.event_times)
    @test exact_yule.states[end].population==4
    @test yule_endpoint_bridge_sample(MersenneTwister(1),0.0,1.0,1).event_times==Float64[]
    yule_multi_initial=yule_endpoint_bridge_sample(MersenneTwister(3),0.5,1.0,5;initial_population=3)
    @test length(yule_multi_initial.event_times)==2
    @test yule_multi_initial.states[1].population==3 && yule_multi_initial.states[end].population==5
    @test yule_endpoint_bridge_sample(MersenneTwister(3),0.5,1.0,0;initial_population=0).states[end].population==0
    @test_throws ArgumentError yule_endpoint_bridge_sample(MersenneTwister(1),0.0,1.0,2)
    @test_throws ArgumentError yule_endpoint_bridge_sample(MersenneTwister(1),0.5,0.0,2)
    @test_throws ArgumentError yule_endpoint_bridge_sample(MersenneTwister(1),0.5,1.0,2;initial_population=3)
    death_path=pure_death_endpoint_bridge_sample(MersenneTwister(2),0.7,1.0,5,2)
    @test length(death_path.event_times)==3
    @test issorted(death_path.event_times)
    @test all(t->0<=t<=1,death_path.event_times)
    @test death_path.states[end].population==2
    @test pure_death_endpoint_bridge_sample(MersenneTwister(2),0.0,1.0,5,5).event_times==Float64[]
    @test_throws ArgumentError pure_death_endpoint_bridge_sample(MersenneTwister(2),0.0,1.0,5,4)
    μ=0.7; death_mid=0.4
    death_cdf=(1-exp(-μ*death_mid))/(1-exp(-μ))
    death_samples=[pure_death_endpoint_bridge_sample(MersenneTwister(3000+i),μ,1.0,5,2).event_times for i in 1:1000]
    empirical_death_fraction=sum(count(t->t<=death_mid,ts) for ts in death_samples)/(3*length(death_samples))
    @test abs(empirical_death_fraction-death_cdf)<0.04
    rare_death=pure_death_endpoint_bridge_sample(MersenneTwister(2026),0.7,1.0,50,1)
    @test length(rare_death.event_times)==49
    @test issorted(rare_death.event_times) && all(t->0<t<1,rare_death.event_times)
    @test first(rare_death.states).population==50 && last(rare_death.states).population==1

    # A true birth-death bridge compared with the independently truncated
    # finite-state smoother at an intermediate time.
    bd_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.6,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.3,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    bd_cutoff=30; bd_endpoint=zeros(bd_cutoff+1); bd_endpoint[3]=1.0
    bd_initial=zeros(bd_cutoff+1); bd_initial[3]=1.0
    bd_reference=finite_state_smooth(bd_model,bd_initial,LikelihoodObservation[],1.0,bd_cutoff;
        query_times=[0.5],terminal_likelihood=bd_endpoint)
    bd_cutoff_hi=50; bd_endpoint_hi=zeros(bd_cutoff_hi+1); bd_endpoint_hi[3]=1.0
    bd_initial_hi=zeros(bd_cutoff_hi+1); bd_initial_hi[3]=1.0
    bd_reference_hi=finite_state_smooth(bd_model,bd_initial_hi,LikelihoodObservation[],1.0,bd_cutoff_hi;
        query_times=[0.5],terminal_likelihood=bd_endpoint_hi)
    @test maximum(abs.(cumsum(bd_reference.smoothed[0.5].post.hidden_pmf) .-
        cumsum(bd_reference_hi.smoothed[0.5].post.hidden_pmf)[1:bd_cutoff+1]))<1e-8
    bd_paths=[birth_death_endpoint_bridge_sample(MersenneTwister(4000+i),0.6,0.3,1.0,2,2).states for i in 1:350]
    bd_empirical=[count(path->last(filter(s->s.time<=0.5,path)).population<=n,bd_paths)/length(bd_paths) for n in 0:bd_cutoff]
    bd_cdf=cumsum(bd_reference_hi.smoothed[0.5].post.hidden_pmf)[1:bd_cutoff+1]
    @test maximum(abs.(bd_empirical.-bd_cdf))<0.09
    @test_throws ArgumentError birth_death_endpoint_bridge_sample(MersenneTwister(1),0.0,0.3,1.0,1,2)
    # A birth-death endpoint with probability about 1.1e-8 stresses the
    # Doob bridge where it must combine one compensating birth with 30 deaths.
    rare_bd=birth_death_endpoint_bridge_sample(MersenneTwister(20261216),0.45,0.8,1.0,30,1;
        time_tolerance=1e-8)
    @test transition_coefficient(transition_piecewise(GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.45,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.8,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0),
        0.0,1.0),30,1;admissibility=:probability)≈1.1008e-8 rtol=1e-4
    @test count(==(:birth),rare_bd.events)==1 && count(==(:death),rare_bd.events)==30
    @test first(rare_bd.states).population==30 && last(rare_bd.states).population==1
    @test issorted(rare_bd.event_times) && all(t->0<t<1,rare_bd.event_times)
    @test rare_bd.diagnostics.max_bracket_width<=1e-8
    bd_example=birth_death_endpoint_bridge_sample(MersenneTwister(44),0.6,0.3,1.0,2,2)
    @test bd_example.states[end].population==2
    @test bd_example.diagnostics.max_bracket_width<=1e-10
    @test_throws ErrorException birth_death_endpoint_bridge_sample(MersenneTwister(1),1.0,0.0,1.0,1,2;
        max_bisections=1)
    @test birth_death_endpoint_bridge_sample(MersenneTwister(1),0.0,0.0,1.0,0,0;
        max_events=0).states[end].population==0
    @test_throws ErrorException birth_death_endpoint_bridge_sample(MersenneTwister(1),1.0,0.0,1.0,1,2;
        max_events=0)
    piecewise_bridge=birth_death_endpoint_bridge_sample(MersenneTwister(45),
        PiecewiseConstantRate([0.5],[0.6,0.8]),0.3,1.0,2,2)
    @test piecewise_bridge.states[end].population==2
    callable_bridge=birth_death_endpoint_bridge_sample(MersenneTwister(46),
        t->0.6+0.1t,0.0,1.0,1,2)
    @test callable_bridge.events==[:birth] && 0<only(callable_bridge.event_times)<1
    callable_rate=t->0.6+0.1t
    callable_birth_times=[only(birth_death_endpoint_bridge_sample(MersenneTwister(5000+i),
        callable_rate,0.0,1.0,1,2).event_times) for i in 1:300]
    callable_F(s)=(exp(0.6s+0.05s^2)-1)/(exp(0.65)-1)
    @test abs(count(<=(0.4),callable_birth_times)/length(callable_birth_times)-callable_F(0.4))<0.08
    piecewise_birth=PiecewiseConstantRate([0.5],[0.4,0.8])
    piecewise_birth_times=[only(birth_death_endpoint_bridge_sample(MersenneTwister(6000+i),
        piecewise_birth,0.0,1.0,1,2).event_times) for i in 1:300]
    piecewise_F=(exp(0.4*0.5+0.8*(0.75-0.5))-1)/(exp(0.4*0.5+0.8*0.5)-1)
    @test abs(count(<=(0.75),piecewise_birth_times)/length(piecewise_birth_times)-piecewise_F)<0.08

    # Distribution-level piecewise-rate birth-death bridge check. The
    # independently truncated finite-state smoother supplies the midpoint
    # population law; two cutoffs check that its tail is negligible here.
    piecewise_b=PiecewiseConstantRate([0.45],[0.55,0.85])
    piecewise_d=PiecewiseConstantRate([0.7],[0.25,0.4])
    piecewise_bd=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,piecewise_b,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,piecewise_d,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    function piecewise_bd_reference(cutoff)
        initial=zeros(cutoff+1); initial[3]=1.0
        endpoint=zeros(cutoff+1); endpoint[3]=1.0
        finite_state_smooth(piecewise_bd,initial,LikelihoodObservation[],1.0,cutoff;
            query_times=[0.5],terminal_likelihood=endpoint).smoothed[0.5].post.hidden_pmf
    end
    piecewise_ref_lo=piecewise_bd_reference(35)
    piecewise_ref_hi=piecewise_bd_reference(55)
    piecewise_ref_cdf=cumsum(piecewise_ref_hi)
    @test maximum(abs.(cumsum(piecewise_ref_lo).-piecewise_ref_cdf[1:length(piecewise_ref_lo)]))<1e-8
    piecewise_paths=[birth_death_endpoint_bridge_sample(MersenneTwister(6500+i),
        piecewise_b,piecewise_d,1.0,2,2).states for i in 1:250]
    piecewise_empirical=[count(path->last(filter(s->s.time<=0.5,path)).population<=n,
        piecewise_paths)/length(piecewise_paths) for n in 0:55]
    # DKW 95% bound for n=250 is 0.086; 0.10 also covers finite-state tail error.
    @test maximum(abs.(piecewise_empirical.-piecewise_ref_cdf))<0.10

    # Callable-rate birth-death paths are compared with an independent
    # finite-state midpoint smoother, again at two population cutoffs.
    callable_b=t->0.55+0.15t
    callable_d=t->0.25+0.10t
    callable_bd=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,callable_b,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,callable_d,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    function callable_bd_reference(cutoff)
        initial=zeros(cutoff+1); initial[3]=1.0
        endpoint=zeros(cutoff+1); endpoint[3]=1.0
        finite_state_smooth(callable_bd,initial,LikelihoodObservation[],1.0,cutoff;
            query_times=[0.5],terminal_likelihood=endpoint).smoothed[0.5].post.hidden_pmf
    end
    callable_ref_lo=callable_bd_reference(30)
    callable_ref_hi=callable_bd_reference(50)
    callable_ref_cdf=cumsum(callable_ref_hi)
    @test maximum(abs.(cumsum(callable_ref_lo).-callable_ref_cdf[1:length(callable_ref_lo)]))<1e-8
    callable_paths=[birth_death_endpoint_bridge_sample(MersenneTwister(6700+i),
        callable_b,callable_d,1.0,2,2).states for i in 1:160]
    callable_empirical=[count(path->last(filter(s->s.time<=0.5,path)).population<=n,
        callable_paths)/length(callable_paths) for n in 0:50]
    # 95% DKW radius is 0.108 for 160 paths; 0.14 includes reference-tail margin.
    @test maximum(abs.(callable_empirical.-callable_ref_cdf))<0.14

    # Mix continuous hidden births/deaths with a scheduled count observation
    # and a fixed terminal endpoint.
    scheduled_record=[LikelihoodObservation(0.5,:count;value=1,detection=0.8,removal_probability=0.25)]
    scheduled_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(7000+i),
        0.6,0.3,2,scheduled_record,1.0;query_times=[0.25,0.75],
        terminal_likelihood=backward_fixed_endpoint(2),max_next=30,tail_tolerance=1e-8,
        allow_approximation=true) for i in 1:60]
    @test all(path->last(path.states).hidden==2,scheduled_paths)
    @test all(path->only(path.latent_outcomes).outcome.recorded_count==1,scheduled_paths)
    @test all(path->any(s->s.time==0.25,path.states)&&any(s->s.time==0.75,path.states),scheduled_paths)
    @test all(path->begin
        pre=only(filter(s->s.time==0.5&&s.event==:terminal,path.states))
        post=only(filter(s->s.time==0.5&&s.event==:observation,path.states))
        post.hidden==pre.hidden-only(path.latent_outcomes).outcome.hidden_removed
    end,scheduled_paths)

    # Exact-time retained occurrences are simulated as state-preserving
    # observations; their density changes the record likelihood, not N(t).
    retained_occurrence=MarkedBranchingMechanism(:retained,0.2,
        [BranchingOutcome(1,1.0)];role=ComplementarySampling)
    occurrence_record=[LikelihoodObservation(0.5,:occurrence;mechanism=:retained,
        source=:hidden,removal=:retained)]
    occurrence_path=analytical_birth_death_trajectory_sample(MersenneTwister(7250),
        0.0,0.0,2,occurrence_record,1.0;occurrence_mechanisms=[retained_occurrence])
    @test only(occurrence_path.latent_outcomes).time==0.5
    @test only(occurrence_path.latent_outcomes).outcome.source==:hidden &&
        only(occurrence_path.latent_outcomes).outcome.offspring==1
    @test all(s->s.hidden==2,occurrence_path.states)
    @test occurrence_path.loglik≈log(2*0.2)-0.4
    reconstructed_occurrence_path=analytical_birth_death_trajectory_sample(MersenneTwister(7252),
        0.0,0.0,2,[LikelihoodObservation(0.5,:occurrence;mechanism=:retained,
            source=:reconstructed,removal=:retained)],1.0;
        initial_lineages=1,occurrence_mechanisms=[retained_occurrence])
    @test only(reconstructed_occurrence_path.latent_outcomes).outcome.source==:reconstructed
    @test only(reconstructed_occurrence_path.latent_outcomes).outcome.offspring==1
    @test all(s->s.hidden==2&&s.k==1&&s.total==3,reconstructed_occurrence_path.states)
    # With k>0 the genealogy interval also records the no-event competing
    # hazard for this complementary channel across the full unit interval.
    @test reconstructed_occurrence_path.loglik≈log(0.2)-0.6
    removed_occurrence=MarkedBranchingMechanism(:removed,0.2,
        [BranchingOutcome(0,1.0)];role=ComplementarySampling)
    removal_path=analytical_birth_death_trajectory_sample(MersenneTwister(7253),0.0,0.0,2,
        [LikelihoodObservation(0.5,:occurrence;mechanism=:removed,source=:hidden,removal=:removed)],
        1.0;occurrence_mechanisms=[removed_occurrence])
    @test removal_path.loglik≈log(0.4)-0.3
    @test only(removal_path.latent_outcomes).outcome.offspring==0
    @test last(removal_path.states).hidden==1
    mixed_occurrence=MarkedBranchingMechanism(:mixed,0.2,
        [BranchingOutcome(0,0.5),BranchingOutcome(1,0.5)];role=ComplementarySampling)
    mixed_record=[LikelihoodObservation(0.5,:occurrence;mechanism=:mixed,source=:hidden)]
    mixed_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(8200+i),0.0,0.0,2,
        mixed_record,1.0;occurrence_mechanisms=[mixed_occurrence]) for i in 1:80]
    removed_weight=0.2*exp(-0.3); retained_weight=0.2*exp(-0.4)
    @test all(p->isapprox(exp(p.loglik),removed_weight+retained_weight;rtol=1e-10),mixed_paths)
    @test abs(count(p->only(p.latent_outcomes).outcome.offspring==0,mixed_paths)/80-
        removed_weight/(removed_weight+retained_weight))<0.18
    @test all(p->last(p.states).hidden==1+only(p.latent_outcomes).outcome.offspring,mixed_paths)
    @test_throws ArgumentError analytical_birth_death_trajectory_sample(MersenneTwister(7251),
        0.0,0.0,2,occurrence_record,1.0;occurrence_mechanisms=[MarkedBranchingMechanism(
            :invalid,0.2,[BranchingOutcome(0,0.5),BranchingOutcome(2,0.5)];role=ComplementarySampling)])

    # A random finite initial population law is sampled from its origin
    # posterior; with a static process and no observations this is the prior.
    random_initial=positive_forward(positive_sum(positive_monomial(0.4,1),
        positive_monomial(0.6,3)))
    random_initial_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(7300+i),
        0.0,0.0,random_initial,LikelihoodObservation[],1.0) for i in 1:100]
    @test all(path->first(path.states).hidden in (1,3)&&last(path.states).hidden in (1,3),random_initial_paths)
    @test abs(count(path->first(path.states).hidden==3,random_initial_paths)/length(random_initial_paths)-0.6)<0.18
    @test all(path->only(filter(d->hasproperty(d,:stage)&&d.stage==:initial,path.diagnostics)).endpoint_tail_bound==0,
        random_initial_paths)
    @test all(path->count(s->s.event==:terminal,path.states)==1,random_initial_paths)
    random_initial_record=analytical_birth_death_trajectory_sample(MersenneTwister(7350),
        0.0,0.0,random_initial,[LikelihoodObservation(0.0,:count;value=3)],1.0)
    @test first(random_initial_record.states).hidden==3
    @test only(random_initial_record.latent_outcomes).outcome.recorded_count==3
    @test last(random_initial_record.states).hidden==3

    # The continuous API can also carry a fixed reconstructed-lineage count.
    # Total population remains hidden plus lineages through survey removals.
    lineage_survey=[LikelihoodObservation(0.5,:count;value=1,detection=0.7,
        removal_probability=0.4)]
    lineage_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(7100+i),
        0.0,0.0,2,lineage_survey,1.0;initial_lineages=1,
        terminal_likelihood=backward_fixed_endpoint(3;k=1),max_next=30,
        tail_tolerance=1e-8,allow_approximation=true) for i in 1:50]
    @test all(path->first(path.states).hidden==2 && first(path.states).k==1 &&
        first(path.states).total==3 && last(path.states).hidden==2 &&
        last(path.states).k==1 && last(path.states).total==3,lineage_paths)
    @test all(path->all(s->s.total==s.hidden+s.k,path.states),lineage_paths)
    @test all(path->only(path.latent_outcomes).outcome.recorded_count==1,lineage_paths)

    # Fixed reconstructed lineages change the compatible generator: births
    # include side branches at rate 2k*lambda and the diagonal is -gamma(k+i).
    # Compare the continuous bridge midpoint with that independent generator.
    function fixed_lineage_reference(cutoff)
        K=Matrix(finite_state_propagator(genealogy_generator(0.3,0.2,0.5,1,cutoff),0.5))
        forward=K[:,2]; backward=K[2,:]
        weights=forward.*backward
        weights./sum(weights),sum(weights)
    end
    fixed_lineage_lo,_=fixed_lineage_reference(30)
    fixed_lineage_hi,fixed_lineage_likelihood=fixed_lineage_reference(50)
    @test maximum(abs.(cumsum(fixed_lineage_lo).-cumsum(fixed_lineage_hi)[1:31]))<1e-8
    fixed_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    fixed_tr=BDUtils._genealogy_interval_transition(fixed_model,0.0,0.5,Symbol[])
    coefficient_errors=Float64[]
    for k in 1:2
        K=Matrix(finite_state_propagator(genealogy_generator(0.3,0.2,0.5,k,50),0.5))
        for i in 0:4, n in 0:5
            push!(coefficient_errors,abs(Float64(BDUtils._fixed_lineage_endpoint_likelihood(fixed_tr,k,i,n))-K[n+1,i+1]))
        end
    end
    @test maximum(coefficient_errors)<1e-12
    fixed_lineage_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(7400+i),
        0.3,0.2,1,LikelihoodObservation[],1.0;initial_lineages=1,query_times=[0.5],
        terminal_likelihood=backward_fixed_endpoint(2;k=1),max_next=50,
        tail_tolerance=1e-10,allow_approximation=true,time_tolerance=1e-8) for i in 1:100]
    fixed_lineage_mid=[last(filter(s->s.time<=0.5,path.states)).hidden for path in fixed_lineage_paths]
    fixed_lineage_empirical=[count(<=(n),fixed_lineage_mid)/length(fixed_lineage_mid) for n in 0:50]
    @test maximum(abs.(fixed_lineage_empirical.-cumsum(fixed_lineage_hi)))<0.18
    @test all(path->isapprox(exp(path.loglik),fixed_lineage_likelihood;rtol=1e-10),fixed_lineage_paths)
    @test all(path->last(path.states).hidden==1 && all(s->s.k==1&&s.total==s.hidden+1,path.states),
        fixed_lineage_paths)
    @test any(path->any(s->s.event==:side_branch,path.states),fixed_lineage_paths)
    @test any(path->any(s->s.event==:birth,path.states),fixed_lineage_paths)

    # An explicit branch and sampled tip change k at their recorded times.
    # Compose independent finite-state operators to obtain the midpoint law.
    genealogy_record=GenealogySchedule([
        LikelihoodObservation(0.25,:branching;branching_rate=0.3),
        LikelihoodObservation(0.75,:tip;sampling_rate=0.4,removal_probability=0.35)])
    K1=Matrix(finite_state_propagator(genealogy_generator(0.3,0.2,0.5,1,50),0.25))
    K2=Matrix(finite_state_propagator(genealogy_generator(0.3,0.2,0.5,2,50),0.25))
    tip_operator=zeros(51,51)
    for i in 0:50
        tip_operator[i+1,i+1]=0.4*0.35
        i<50 && (tip_operator[i+2,i+1]=0.4*0.65)
    end
    left_genealogy=K2*(0.3*K1[:,2])
    right_genealogy=K2' * tip_operator' * K1[2,:]
    genealogy_weights=left_genealogy.*right_genealogy
    genealogy_likelihood=sum(genealogy_weights)
    genealogy_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(8100+i),
        0.3,0.2,1,LikelihoodObservation[],1.0;genealogy=genealogy_record,query_times=[0.5],
        terminal_likelihood=backward_fixed_endpoint(2;k=1),max_next=50,
        tail_tolerance=1e-10,allow_approximation=true,time_tolerance=1e-8) for i in 1:60]
    genealogy_mid=[last(filter(s->s.time<=0.5,path.states)).hidden for path in genealogy_paths]
    genealogy_empirical=[count(<=(n),genealogy_mid)/length(genealogy_mid) for n in 0:50]
    @test maximum(abs.(genealogy_empirical.-cumsum(genealogy_weights./genealogy_likelihood)))<0.24
    @test all(path->isapprox(exp(path.loglik),genealogy_likelihood;rtol=1e-10),genealogy_paths)
    @test all(path->[(s.time,s.k) for s in path.states if s.event in (:branching,:tip)]==
        [(0.25,2),(0.75,1)] && last(path.states).hidden==1,genealogy_paths)
    @test all(path->all(s->s.total==s.hidden+s.k,path.states),genealogy_paths)

    # Distribution-level validation of the continuous path law conditioned
    # on a scheduled count survey and a fixed terminal population. The
    # finite-state smoother is an independent oracle at both query times.
    scheduled_queries=[0.25,0.75]
    function scheduled_bridge_reference(cutoff)
        initial=zeros(cutoff+1); initial[3]=1.0
        endpoint=zeros(cutoff+1); endpoint[3]=1.0
        finite_state_smooth(bd_model,initial,scheduled_record,1.0,cutoff;
            query_times=scheduled_queries,terminal_likelihood=endpoint)
    end
    scheduled_ref_lo=scheduled_bridge_reference(35)
    scheduled_ref_hi=scheduled_bridge_reference(55)
    scheduled_ref_cdf=Dict(t=>cumsum(scheduled_ref_hi.smoothed[t].post.hidden_pmf)
        for t in scheduled_queries)
    cutoff_cdf_error=maximum(maximum(abs.(
        cumsum(scheduled_ref_lo.smoothed[t].post.hidden_pmf).-scheduled_ref_cdf[t][1:36]))
        for t in scheduled_queries)
    @test cutoff_cdf_error<1e-8
    scheduled_bridge_paths=[analytical_birth_death_trajectory_sample(MersenneTwister(7200+i),
        0.6,0.3,2,scheduled_record,1.0;query_times=scheduled_queries,
        terminal_likelihood=backward_fixed_endpoint(2),max_next=60,tail_tolerance=1e-8,
        allow_approximation=true)
        for i in 1:200]
    @test all(path->path.approximate && path.max_tail_bound<=1e-8 &&
        last(path.states).hidden==2 &&
        only(path.latent_outcomes).outcome.recorded_count==1,scheduled_bridge_paths)
    schedule_cdf_error=maximum(begin
        values=[last(filter(s->s.time<=t,path.states)).hidden for path in scheduled_bridge_paths]
        empirical=[count(<=(n),values)/length(values) for n in 0:55]
        maximum(abs.(empirical.-scheduled_ref_cdf[t]))
    end for t in scheduled_queries)
    # Simultaneous 95% DKW bound for two query-time CDFs at n=200 is 0.105;
    # the 0.13 band includes finite-state cutoff error and Monte Carlo margin.
    @test schedule_cdf_error<0.13

    # Pure birth over a short interval. Finite-state coefficients are an
    # independent oracle for both conditional directions.
    tr=LFTransition(0.0,0.35,0.35)
    initial=positive_forward(positive_monomial(1.0,1))
    rng=MersenneTwister(812)
    # A deterministic one-to-one transition checks the FFBS conditional law.
    deterministic=LFTransition(0.0,1.0,0.0)
    @test analytical_ffbs_sample(rng,deterministic,0,1,initial;max_previous=1,tail_tolerance=0.0)==1
    @test analytical_ffbs_pmf(deterministic,0,1,initial;max_previous=1)==[0.0,1.0]

    # Independent deterministic kernel enumeration gives the same unique
    # predecessor/successor for the identity transition.
    model=GeneralizedBDModel([MarkedBranchingMechanism(:neutral,0.0,[BranchingOutcome(1,1.0)])],0)
    Q=population_generator(model,0.0,3)
    K=finite_state_propagator(Q,1.0)
    @test Matrix(K) ≈ Matrix{Float64}(I,4,4)

    # BFFS with a fixed endpoint likelihood has a deterministic conditional law.
    finite=LFTransition(0.0,1.0,0.0)
    endpoint=backward_fixed_endpoint(1)
    @test analytical_bffs_sample(rng,finite,0,1,endpoint;max_next=3,tail_tolerance=1e-12)==1
    @test analytical_bffs_pmf(finite,0,1,endpoint;max_next=3)==[0.0,1.0]
    @test analytical_bffs_sample(rng,finite,0,2,backward_basis(1.0,0);
        max_next=2,tail_tolerance=0.0)==2
    @test_throws ArgumentError analytical_bffs_sample(rng,finite,0,2,backward_basis(1.0,0);
        max_next=0,tail_tolerance=0.0)
    @test_throws ArgumentError analytical_ffbs_trajectory_sample(rng,model,initial,1.0;
        terminal_likelihood=backward_fixed_endpoint(2),max_population=3,max_previous=3)
    @test_throws ArgumentError analytical_bffs_trajectory_sample(rng,model,initial,
        LikelihoodObservation[],1.0;terminal_likelihood=backward_fixed_endpoint(2),
        max_population=3,max_next=3)
    impossible_obs=[LikelihoodObservation(0.5,:count;value=2,detection=1.0)]
    @test_throws ArgumentError analytical_ffbs_trajectory_sample(rng,model,initial,1.0;
        observations=impossible_obs,max_population=3,max_previous=3)

    # A nontrivial backward weight gives a directly checkable finite law.
    b=backward_basis(0.5,0)
    @test_throws ErrorException analytical_bffs_sample(rng,tr,0,1,b;max_next=12,tail_tolerance=1e-10)
    @test_throws ErrorException analytical_ffbs_sample(rng,LFTransition(0.0,0.8,0.0),0,1,
        positive_forward(positive_resolvent(1.0,0.9));max_previous=2,tail_tolerance=0.0)

    f_inf=positive_forward(positive_resolvent(1.0,0.5))
    approx_f=analytical_ffbs_sample(rng,LFTransition(0.2,0.5,0.2),0,0,f_inf;
        max_previous=2,tail_tolerance=0.002,allow_approximation=true,return_diagnostics=true)
    @test approx_f.approximate && approx_f.tail_bound <= 0.002
    @test_throws ErrorException analytical_ffbs_sample(rng,LFTransition(0.2,0.5,0.2),0,0,f_inf;
        max_previous=2,tail_tolerance=1e-5,allow_approximation=true,return_diagnostics=true)
    b_inf=analytical_bffs_sample(rng,tr,0,1,backward_basis(0.5,0);
        max_next=12,tail_tolerance=1e-8,allow_approximation=true,return_diagnostics=true)
    @test b_inf.approximate && b_inf.tail_bound <= 1e-8
    @test_throws ErrorException analytical_bffs_sample(rng,tr,0,1,backward_basis(0.5,0);
        max_next=2,tail_tolerance=1e-12,allow_approximation=true,return_diagnostics=true)

    # Conditional count outcomes: enumerate the same finite biological law
    # independently and compare seeded frequencies across removal counts.
    survey=LikelihoodObservation(0.5,:count;value=1,detection=0.7,removal_probability=0.35)
    after=backward_basis(1.0,0)
    rs=MersenneTwister(991)
    outcomes=[analytical_sample_observation_outcome(rs,model,survey,2,1,after) for _ in 1:5000]
    @test all(x->x.recorded_count==1 && x.post_hidden==2-x.hidden_removed,outcomes)
    # For k=1 and hidden population 2, direct enumeration gives these weights.
    raw=Dict{Int,Float64}()
    p=0.7; r=0.35
    for rec in 0:1, q in 0:2
        rec+q==1 || continue
        for d in 0:q
            w=binomial(1,rec)*p^rec*(1-p)^(1-rec)*binomial(2,q)*p^q*(1-p)^(2-q)*binomial(q,d)*r^d*(1-r)^(q-d)
            raw[d]=get(raw,d,0.0)+w
        end
    end
    z=sum(values(raw)); expected=[get(raw,d,0.0)/z for d in 0:1]
    observed=[count(x->x.hidden_removed==d,outcomes)/length(outcomes) for d in 0:1]
    @test maximum(abs.(expected.-observed)) < 0.035

    sample_model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)];role=ComplementarySampling)],0)
    occurrence=LikelihoodObservation(0.4,:occurrence;mechanism=:sample,source=:hidden)
    occ=[analytical_sample_observation_outcome(rs,sample_model,occurrence,2,0,after) for _ in 1:3000]
    @test all(x->x.source==:hidden && x.post_hidden in (1,2),occ)
    @test abs(count(x->x.offspring==0,occ)/length(occ)-0.3)<0.04
    tip=LikelihoodObservation(0.6,:tip;sampling_rate=0.5,removal_probability=0.2)
    tips=[analytical_sample_observation_outcome(rs,model,tip,1,1,after) for _ in 1:3000]
    @test all(x->x.post_hidden in (1,2),tips)
    @test abs(count(x->x.removed,tips)/length(tips)-0.2)<0.04
    @test_throws ArgumentError analytical_sample_observation_outcome(rs,model,occurrence,0,0,after)
    @test_throws ArgumentError analytical_ffbs_observation_outcome(rs,sample_model,
        LikelihoodObservation(0.4,:occurrence;mechanism=:sample,mark_index=2),1,0,
        positive_forward(positive_monomial(1.0,1)))
    @test_throws ArgumentError analytical_ffbs_observation_outcome(rs,sample_model,
        LikelihoodObservation(0.4,:occurrence;mechanism=:sample,source=:invalid),1,0,
        positive_forward(positive_monomial(1.0,1)))

    # Presence and absence retain the full latent detection allocation.
    present=LikelihoodObservation(0.7,:presence;value=true,detection=0.6,removal_probability=0.25)
    pres=[analytical_sample_observation_outcome(rs,model,present,3,1,after) for _ in 1:3500]
    @test all(x->x.recorded_count>0,pres)
    absent=LikelihoodObservation(0.8,:absence;detection=0.6,removal_probability=0.25)
    absdraw=[analytical_sample_observation_outcome(rs,model,absent,3,1,after) for _ in 1:500]
    @test all(x->x.recorded_count==0 && x.hidden_removed==0 && x.reconstructed_detected==0,absdraw)

    # Schedule-level BFFS bridge for a Yule process conditioned on its endpoint.
    yule=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.5,[BranchingOutcome(2,1.0)])],0)
    bridge=analytical_bffs_trajectory_sample(MersenneTwister(76),yule,
        positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],1.0;
        query_times=[0.5],terminal_likelihood=backward_fixed_endpoint(2),
        max_population=12,max_next=12,tail_tolerance=1e-10)
    bridge_replay=analytical_bffs_trajectory_sample(MersenneTwister(76),yule,
        positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],1.0;
        query_times=[0.5],terminal_likelihood=backward_fixed_endpoint(2),
        max_population=12,max_next=12,tail_tolerance=1e-10)
    @test bridge.states==bridge_replay.states && bridge.latent_outcomes==bridge_replay.latent_outcomes
    @test bridge.states[1].hidden==1
    @test bridge.states[end].hidden==2
    @test bridge.states[end].time==1.0
    @test bridge.states[end-1].time==1.0
    @test bridge.states[end-1].hidden in (1,2)

    λ=0.5; t=0.5; T=1.0
    bmid=backward_apply_interval(backward_fixed_endpoint(2),yule,t,T)
    trmid=transition_matrix(yule,0.0,t)
    conditional_draws=[analytical_bffs_sample(MersenneTwister(i),trmid,0,1,bmid;
        max_next=10,tail_tolerance=1e-10) for i in 1:1200]
    F=(exp(λ*t)-1)/(exp(λ*T)-1)
    yule_probability=count(==(2),conditional_draws)/length(conditional_draws)
    @test abs(yule_probability-F)<0.04
    initial_f=[0.0,1.0,zeros(18)...]
    terminal_f=zeros(20); terminal_f[3]=1.0
    reference=finite_state_smooth(yule,initial_f,LikelihoodObservation[],T,19;
        query_times=[t],terminal_likelihood=terminal_f)
    @test reference.smoothed[t].post.hidden_pmf[3] ≈ F atol=1e-8
    @test abs(yule_probability-reference.smoothed[t].post.hidden_pmf[3])<0.04

    # Two-time joint law: conditioned Yule birth times are iid order statistics
    # with CDF F(t), so the counts in the three time bands are multinomial.
    t1=0.3; t2=0.7; terminal_population=4
    F1=(exp(λ*t1)-1)/(exp(λ*T)-1); F2=(exp(λ*t2)-1)/(exp(λ*T)-1)
    joint_draws=[analytical_ffbs_trajectory_sample(MersenneTwister(10_000+i),yule,
        positive_forward(positive_monomial(1.0,1)),T;query_times=[t1,t2],
        terminal_likelihood=backward_fixed_endpoint(terminal_population),
        max_population=10,max_previous=10,tail_tolerance=1e-10,allow_approximation=true).states for i in 1:1800]
    band_counts=Dict{Tuple{Int,Int},Int}()
    for path in joint_draws
        n1=only(filter(x->x.time==t1,path)).post.hidden
        n2=only(filter(x->x.time==t2,path)).post.hidden
        band_counts[(n1,n2)]=get(band_counts,(n1,n2),0)+1
        @test n1<=n2<=terminal_population
    end
    for x1 in 0:terminal_population-1, x2 in 0:terminal_population-1-x1
        p=Float64(factorial(big(terminal_population-1)) /
            (factorial(big(x1))*factorial(big(x2))*factorial(big(terminal_population-1-x1-x2)))) *
            F1^x1*(F2-F1)^x2*(1-F2)^(terminal_population-1-x1-x2)
        empirical=get(band_counts,(x1+1,x1+x2+1),0)/length(joint_draws)
        @test abs(empirical-p)<0.04
    end
    bffs_joint=[analytical_bffs_trajectory_sample(MersenneTwister(20_000+i),yule,
        positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],T;
        query_times=[t1,t2],terminal_likelihood=backward_fixed_endpoint(terminal_population),
        max_population=10,max_next=10,tail_tolerance=1e-10,allow_approximation=true).states for i in 1:1200]
    bffs_band_counts=Dict{Tuple{Int,Int},Int}()
    for path in bffs_joint
        n1=only(filter(x->x.time==t1 && x.phase==:post,path)).hidden
        n2=only(filter(x->x.time==t2 && x.phase==:post,path)).hidden
        bffs_band_counts[(n1,n2)]=get(bffs_band_counts,(n1,n2),0)+1
        @test n1<=n2<=terminal_population
    end
    for x1 in 0:terminal_population-1, x2 in 0:terminal_population-1-x1
        p=Float64(factorial(big(terminal_population-1)) /
            (factorial(big(x1))*factorial(big(x2))*factorial(big(terminal_population-1-x1-x2)))) *
            F1^x1*(F2-F1)^x2*(1-F2)^(terminal_population-1-x1-x2)
        empirical=get(bffs_band_counts,(x1+1,x1+x2+1),0)/length(bffs_joint)
        @test abs(empirical-p)<0.05
    end

    # A heterogeneous observation schedule: compare the FFBS two-time joint
    # law directly with a separately assembled finite-state bridge kernel.
    mixed_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.35,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)])],0)
    mixed_obs=[LikelihoodObservation(0.65,:presence;value=true,detection=0.7,
                    removal_probability=0.2),
               LikelihoodObservation(0.85,:count;value=1,detection=0.8,
                    removal_probability=0.25)]
    mixed_T=1.0; mixed_t1=0.15; mixed_t2=0.5; mixed_cutoff=24
    mixed_initial=zeros(mixed_cutoff+1); mixed_initial[3]=1.0
    mixed_terminal=zeros(mixed_cutoff+1); mixed_terminal[3]=1.0
    mixed_ref=finite_state_smooth(mixed_model,mixed_initial,mixed_obs,mixed_T,mixed_cutoff;
        query_times=[mixed_t1,mixed_t2],terminal_likelihood=mixed_terminal)
    Q(a,b)=Matrix(finite_state_interval_generator(mixed_model,(a+b)/2,mixed_cutoff))
    K(a,b)=exp(Q(a,b)*(b-a))
    K12=K(mixed_t1,mixed_t2)
    forward_t1=mixed_ref.forward[mixed_t1].post.vector
    backward_t2=mixed_ref.backward[mixed_t2].pre.vector
    mixed_joint=Diagonal(forward_t1)*transpose(K12)*Diagonal(backward_t2)
    mixed_joint ./= sum(mixed_joint)
    mixed_analytical=analytical_smooth(mixed_model,
        positive_forward(positive_monomial(1.0,2)),mixed_obs,mixed_T;
        query_times=[mixed_t1,mixed_t2],terminal_likelihood=backward_fixed_endpoint(2))
    mixed_transition=transition_piecewise(mixed_model,mixed_t1,mixed_t2)
    mixed_draws=[begin
        rng=MersenneTwister(30_000+i)
        n2=BDUtils._analytical_sample_pmf(rng,mixed_analytical.smoothed[mixed_t2].post;
            max_population=mixed_cutoff,tail_tolerance=1e-10,allow_approximation=true).value
        n1=analytical_ffbs_sample(rng,mixed_transition,0,n2,
            mixed_analytical.forward[mixed_t1].post.message;
            max_previous=mixed_cutoff,tail_tolerance=1e-10,allow_approximation=true,
            return_diagnostics=true).value
        (n1,n2)
    end for i in 1:1200]
    mixed_empirical=zeros(mixed_cutoff+1,mixed_cutoff+1)
    for (n1,n2) in mixed_draws
        mixed_empirical[n1+1,n2+1]+=1/length(mixed_draws)
    end
    mixed_cdf=cumsum(cumsum(mixed_joint,dims=1),dims=2)
    mixed_empirical_cdf=cumsum(cumsum(mixed_empirical,dims=1),dims=2)
    # Hoeffding plus a union bound over 25×25 CDF entries at n=1,200 gives
    # a 95% simultaneous tolerance below 0.07.
    @test maximum(abs.(mixed_cdf.-mixed_empirical_cdf))<0.09
    mixed_bffs_draws=[begin
        rng=MersenneTwister(40_000+i)
        n1=BDUtils._analytical_sample_pmf(rng,mixed_analytical.smoothed[mixed_t1].post;
            max_population=mixed_cutoff,tail_tolerance=1e-10,allow_approximation=true).value
        n2=analytical_bffs_sample(rng,mixed_transition,0,n1,
            mixed_analytical.backward[mixed_t2].pre.message;
            max_next=mixed_cutoff,tail_tolerance=1e-10,allow_approximation=true,
            return_diagnostics=true).value
        (n1,n2)
    end for i in 1:1200]
    mixed_bffs_empirical=zeros(mixed_cutoff+1,mixed_cutoff+1)
    for (n1,n2) in mixed_bffs_draws
        mixed_bffs_empirical[n1+1,n2+1]+=1/length(mixed_bffs_draws)
    end
    mixed_bffs_cdf=cumsum(cumsum(mixed_bffs_empirical,dims=1),dims=2)
    @test maximum(abs.(mixed_cdf.-mixed_bffs_cdf))<0.09

    # R16 joint two-time path check with an exact occurrence event between
    # queries. Build the independent joint law from finite-state interval
    # propagators and the directly enumerated occurrence observation matrix.
    occurrence_joint_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.35,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.4,
            [BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)];role=ComplementarySampling)],0)
    occurrence_joint_event=LikelihoodObservation(0.5,:occurrence;mechanism=:sample,source=:hidden)
    occurrence_joint_record=[occurrence_joint_event]
    function occurrence_joint_reference(cutoff)
        K=Matrix(finite_state_propagator(population_generator(occurrence_joint_model,0.0,cutoff),0.25))
        J=Matrix(observation_operator(occurrence_joint_model,occurrence_joint_event,cutoff;k=0))
        initial=zeros(cutoff+1); initial[3]=1.0
        at_t1=K*initial
        terminal_row=K[3,:]
        joint=zeros(cutoff+1,cutoff+1)
        for n1 in 0:cutoff
            pre_event=K[:,n1+1].*at_t1[n1+1]
            at_t2=K*(J*(K*pre_event))
            joint[n1+1,:].=at_t2.*terminal_row
        end
        joint./=sum(joint)
        joint
    end
    occurrence_joint_lo=occurrence_joint_reference(35)
    occurrence_joint_hi=occurrence_joint_reference(55)
    occurrence_joint_ref_cdf=cumsum(cumsum(occurrence_joint_hi,dims=1),dims=2)
    @test maximum(abs.(cumsum(cumsum(occurrence_joint_lo,dims=1),dims=2).-
        occurrence_joint_ref_cdf[1:size(occurrence_joint_lo,1),1:size(occurrence_joint_lo,2)]))<1e-8
    occurrence_joint_bffs=[analytical_bffs_trajectory_sample(MersenneTwister(45_000+i),
        occurrence_joint_model,positive_forward(positive_monomial(1.0,2)),
        occurrence_joint_record,1.0;query_times=[0.25,0.75],
        terminal_likelihood=backward_fixed_endpoint(2),max_population=55,max_next=55,
        tail_tolerance=1e-10,allow_approximation=true) for i in 1:120]
    occurrence_joint_ffbs=[analytical_ffbs_trajectory_sample(MersenneTwister(46_000+i),
        occurrence_joint_model,positive_forward(positive_monomial(1.0,2)),1.0;
        observations=occurrence_joint_record,query_times=[0.25,0.75],
        terminal_likelihood=backward_fixed_endpoint(2),max_population=55,max_previous=55,
        tail_tolerance=1e-10,allow_approximation=true) for i in 1:120]
    function trajectory_query_pairs(paths,direction)
        pairs=Tuple{Int,Int}[]
        for path in paths
            if direction==:bffs
                push!(pairs,(only(filter(s->s.time==0.25&&s.phase==:pre,path.states)).hidden,
                    only(filter(s->s.time==0.75&&s.phase==:pre,path.states)).hidden))
            else
                push!(pairs,(only(filter(s->s.time==0.25,path.states)).post.hidden,
                    only(filter(s->s.time==0.75,path.states)).post.hidden))
            end
        end
        pairs
    end
    function occurrence_joint_error(paths,direction)
        pairs=trajectory_query_pairs(paths,direction)
        empirical=zeros(size(occurrence_joint_hi))
        for (n1,n2) in pairs
            empirical[n1+1,n2+1]+=1/length(pairs)
        end
        empirical_cdf=cumsum(cumsum(empirical,dims=1),dims=2)
        maximum(abs.(empirical_cdf.-occurrence_joint_ref_cdf))
    end
    @test all(path->last(filter(s->s.time==1.0,path.states)).hidden==2,occurrence_joint_bffs)
    @test all(path->length(path.latent_outcomes)==1&&path.latent_outcomes[1].time==0.5&&
        path.latent_outcomes[1].outcome.offspring in (0,1),occurrence_joint_bffs)
    @test all(path->last(filter(s->s.time==1.0,path.states)).post.hidden==2,occurrence_joint_ffbs)
    @test all(path->length(path.latent_outcomes)==1&&path.latent_outcomes[1].time==0.5&&
        path.latent_outcomes[1].outcome.offspring in (0,1),occurrence_joint_ffbs)
    # A 95% Hoeffding/union-bound radius over the 56×56 joint-CDF grid is
    # 0.221 for n=120; 0.25 leaves room for the negligible cutoff tail.
    @test occurrence_joint_error(occurrence_joint_bffs,:bffs)<0.25
    @test occurrence_joint_error(occurrence_joint_ffbs,:ffbs)<0.25

    # Genealogy tip joint law: the lineage count changes from one to zero at
    # the tip, and a retained tip adds one hidden individual. The independent
    # reference uses the fixed-k genealogy generators on each side.
    tip_joint_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    tip_joint_event=LikelihoodObservation(0.5,:tip;sampling_rate=0.4,removal_probability=0.35)
    tip_joint_genealogy=GenealogySchedule([tip_joint_event])
    function tip_joint_reference(cutoff)
        before=Matrix(finite_state_propagator(genealogy_generator(0.3,0.2,0.5,1,cutoff),0.25))
        after=Matrix(finite_state_propagator(genealogy_generator(0.3,0.2,0.5,0,cutoff),0.25))
        tip_operator=Matrix(observation_operator(tip_joint_model,tip_joint_event,cutoff;k=1))
        initial=zeros(cutoff+1); initial[2]=1.0
        at_t1=before*initial; terminal_row=after[2,:]
        joint=zeros(cutoff+1,cutoff+1)
        for n1 in 0:cutoff
            pre_tip=before[:,n1+1].*at_t1[n1+1]
            at_t2=after*(tip_operator*pre_tip)
            joint[n1+1,:].=at_t2.*terminal_row
        end
        likelihood=sum(joint)
        joint./likelihood,likelihood
    end
    tip_joint_lo,_=tip_joint_reference(35)
    tip_joint_hi,tip_joint_likelihood=tip_joint_reference(55)
    tip_joint_cdf=cumsum(cumsum(tip_joint_hi,dims=1),dims=2)
    @test maximum(abs.(cumsum(cumsum(tip_joint_lo,dims=1),dims=2).-
        tip_joint_cdf[1:size(tip_joint_lo,1),1:size(tip_joint_lo,2)]))<1e-8
    tip_joint_initial=positive_forward(positive_monomial(1.0,1))
    tip_joint_bffs=[analytical_bffs_trajectory_sample(MersenneTwister(47_000+i),
        tip_joint_model,tip_joint_initial,LikelihoodObservation[],1.0;genealogy=tip_joint_genealogy,
        initial_lineages=1,query_times=[0.25,0.75],terminal_likelihood=backward_fixed_endpoint(1;k=0),
        max_population=55,max_next=55,tail_tolerance=1e-10,allow_approximation=true) for i in 1:120]
    tip_joint_ffbs=[analytical_ffbs_trajectory_sample(MersenneTwister(48_000+i),
        tip_joint_model,tip_joint_initial,1.0;genealogy=tip_joint_genealogy,
        initial_lineages=1,query_times=[0.25,0.75],terminal_likelihood=backward_fixed_endpoint(1;k=0),
        max_population=55,max_previous=55,tail_tolerance=1e-10,allow_approximation=true) for i in 1:120]
    function tip_joint_error(paths,direction)
        pairs=trajectory_query_pairs(paths,direction); empirical=zeros(size(tip_joint_hi))
        for (n1,n2) in pairs; empirical[n1+1,n2+1]+=1/length(pairs); end
        maximum(abs.(cumsum(cumsum(empirical,dims=1),dims=2).-tip_joint_cdf))
    end
    @test exp(first(tip_joint_bffs).loglik)≈tip_joint_likelihood rtol=1e-10
    @test exp(first(tip_joint_ffbs).loglik)≈tip_joint_likelihood rtol=1e-10
    @test all(p->only(p.latent_outcomes).k_post==0 &&
        all(s->s.total==s.hidden+s.k,p.states),tip_joint_bffs)
    @test all(p->only(p.latent_outcomes).outcome.k_pre==1 &&
        only(p.latent_outcomes).outcome.k_post==0 &&
        all(s->s.pre.total==s.pre.hidden+s.pre.k && s.post.total==s.post.hidden+s.post.k,p.states),tip_joint_ffbs)
    # The same 56×56, n=120 simultaneous Hoeffding bound is 0.221.
    @test tip_joint_error(tip_joint_bffs,:bffs)<0.25
    @test tip_joint_error(tip_joint_ffbs,:ffbs)<0.25

    ffbs_draws=[analytical_ffbs_trajectory_sample(MersenneTwister(i),yule,
        positive_forward(positive_monomial(1.0,1)),T;query_times=[t],
        terminal_likelihood=backward_fixed_endpoint(2),max_population=8,max_previous=8,
        tail_tolerance=1e-10,allow_approximation=true).states[2].pre.hidden for i in 1:1200]
    @test abs(count(==(2),ffbs_draws)/length(ffbs_draws)-F)<0.04

    neutral_count=GeneralizedBDModel([MarkedBranchingMechanism(:neutral,0.0,
        [BranchingOutcome(1,1.0)])],0)
    count_record=[LikelihoodObservation(0.5,:count;value=1,detection=0.5)]
    count_path=analytical_bffs_trajectory_sample(MersenneTwister(99),neutral_count,
        positive_forward(positive_monomial(1.0,2)),count_record,1.0;
        max_population=4,max_next=4,tail_tolerance=1e-12)
    @test length(count_path.latent_outcomes)==1
    @test count_path.latent_outcomes[1].outcome.recorded_count==1
    @test count_path.latent_outcomes[1].outcome.post_hidden==2
    # With a fixed post-population of two, independent enumeration gives
    # conditional removal probability 1/3 across the two compatible pairs.
    latent_record=LikelihoodObservation(0.5,:count;value=1,detection=0.5,
        removal_probability=0.4,removal=:unknown)
    latent_forward=positive_forward(positive_sum(positive_monomial(0.5,2),
        positive_monomial(0.5,3)))
    latent_ffbs=[analytical_ffbs_observation_outcome(MersenneTwister(50_000+i),
        neutral_count,latent_record,2,0,latent_forward;max_previous=4,
        tail_tolerance=1e-12,allow_approximation=true) for i in 1:250]
    @test all(x->x.tail_bound<=1e-12,latent_ffbs)
    @test all(x->x.recorded_count==1,latent_ffbs)
    @test all(x->x.hidden_removed==x.pre_hidden-2,latent_ffbs)
    # For 250 Bernoulli draws, Hoeffding's 95% bound is below 0.087;
    # the 0.12 acceptance band leaves room for this finite-sample variation.
    @test abs(count(x->x.hidden_removed==1,latent_ffbs)/length(latent_ffbs)-1/3)<0.12
    count_ffbs=analytical_ffbs_trajectory_sample(MersenneTwister(100),neutral_count,
        positive_forward(positive_monomial(1.0,2)),1.0;observations=count_record,
        max_population=4,max_previous=4,tail_tolerance=1e-12)
    count_ffbs_replay=analytical_ffbs_trajectory_sample(MersenneTwister(100),neutral_count,
        positive_forward(positive_monomial(1.0,2)),1.0;observations=count_record,
        max_population=4,max_previous=4,tail_tolerance=1e-12)
    @test count_ffbs.states==count_ffbs_replay.states &&
        count_ffbs.latent_outcomes==count_ffbs_replay.latent_outcomes
    @test count_ffbs.states[2].pre.hidden==2
    @test count_ffbs.states[2].post.hidden==2
    @test count_ffbs.latent_outcomes[1].outcome.recorded_count==1

    # BFFS trajectory survey outcomes agree with direct finite-state kernel
    # enumeration when initial and terminal populations are fixed.
    bffs_removal_record=[LikelihoodObservation(0.5,:count;value=1,detection=0.7,
        removal_probability=0.4,removal=:unknown)]
    removal_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.4,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    bffs_removal_paths=[analytical_bffs_trajectory_sample(MersenneTwister(52_000+i),
        removal_model,positive_forward(positive_monomial(1.0,2)),bffs_removal_record,1.0;
        terminal_likelihood=backward_fixed_endpoint(2),max_population=8,max_next=8,
        tail_tolerance=1e-10,allow_approximation=true) for i in 1:600]
    removal_cutoff=18
    removal_transition=Matrix(finite_state_propagator(
        finite_state_interval_generator(removal_model,0.25,removal_cutoff),0.5))
    exact_outcome_weights=Tuple{Int,Float64}[]
    for pre in 0:removal_cutoff
        incoming=removal_transition[pre+1,3]
        for detected in 0:pre, removed in 0:detected
            detected==1 || continue
            post=pre-removed
            outgoing=removal_transition[3,post+1]
            w=incoming*binomial(pre,detected)*0.7^detected*0.3^(pre-detected)*
                binomial(detected,removed)*0.4^removed*0.6^(detected-removed)*outgoing
            w>0 && push!(exact_outcome_weights,(removed,w))
        end
    end
    exact_removed_fraction=sum(w for (d,w) in exact_outcome_weights if d==1)/
        sum(last,exact_outcome_weights)
    sampled_removed_fraction=count(x->only(x.latent_outcomes).outcome.hidden_removed==1,
        bffs_removal_paths)/length(bffs_removal_paths)
    @test 0<exact_removed_fraction<1
    # A 95% Hoeffding allowance for 600 Bernoulli paths is below 0.056.
    @test abs(sampled_removed_fraction-exact_removed_fraction)<0.07
    @test all(x->last(x.states).hidden==2 &&
        only(x.latent_outcomes).outcome.recorded_count==1,bffs_removal_paths)

    geo_model=GeneralizedBDModel([MarkedBranchingMechanism(:fossil,0.0,
        [BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    tip=LikelihoodObservation(0.5,:tip;sampling_rate=0.5,removal_probability=0.4)
    geo_path=analytical_ffbs_trajectory_sample(MersenneTwister(101),geo_model,
        positive_forward(positive_monomial(1.0,0)),1.0;
        genealogy=GenealogySchedule([tip]),initial_lineages=1,
        max_population=4,max_previous=4,tail_tolerance=1e-12)
    tpoint=only(filter(x->x.time==0.5,geo_path.states))
    @test tpoint.pre.k==1 && tpoint.post.k==0
    @test tpoint.post.hidden==tpoint.pre.hidden+(geo_path.latent_outcomes[1].outcome.removed ? 0 : 1)
    @test geo_path.latent_outcomes[1].outcome.k_pre==tpoint.pre.k &&
        geo_path.latent_outcomes[1].outcome.k_post==tpoint.post.k
    @test all(s->s.total==s.hidden+s.k,(geo_path.states[1].pre,geo_path.states[1].post,
        geo_path.states[end].pre,geo_path.states[end].post))
    @test geo_path.states[1].pre.total==1 && geo_path.states[1].post.total==1
    @test geo_path.states[end].post.total==geo_path.states[end].post.hidden
    tip_record=GenealogySchedule([tip])
    bffs_tip_paths=[analytical_bffs_trajectory_sample(MersenneTwister(53_000+i),geo_model,
        positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],1.0;
        genealogy=tip_record,initial_lineages=1,terminal_likelihood=backward_basis(1.0,0),
        max_population=4,max_next=4,tail_tolerance=0.0) for i in 1:400]
    @test all(x->only(x.latent_outcomes).k_post==0,bffs_tip_paths)
    @test all(x->all(s->s.total==s.hidden+s.k,x.states),bffs_tip_paths)
    tip_removed_fraction=count(x->only(x.latent_outcomes).outcome.removed,bffs_tip_paths)/
        length(bffs_tip_paths)
    tip_kernel=Matrix(observation_operator(geo_model,tip,4;k=1))
    tip_removed_reference=tip_kernel[2,2]/sum(tip_kernel[:,2])
    @test tip_removed_reference≈0.4 atol=1e-14
    # A 95% Hoeffding allowance for 400 Bernoulli paths is below 0.068.
    @test abs(tip_removed_fraction-tip_removed_reference)<0.08

    # BFFS can carry deterministic genealogical branching, ancestor and
    # terminal outcomes through the same sampled path representation.
    branch_record=GenealogySchedule([LikelihoodObservation(0.5,:branching;branching_rate=0.8)])
    branch_path=analytical_bffs_trajectory_sample(MersenneTwister(102),geo_model,
        positive_forward(positive_monomial(1.0,0)),LikelihoodObservation[],1.0;
        genealogy=branch_record,initial_lineages=1,max_population=3,max_next=3)
    @test branch_path.latent_outcomes[1].outcome.kind==:branching
    @test branch_path.latent_outcomes[1].k_post==2
    branch_ffbs=analytical_ffbs_trajectory_sample(MersenneTwister(102),geo_model,
        positive_forward(positive_monomial(1.0,0)),1.0;
        genealogy=branch_record,initial_lineages=1,max_population=3,max_previous=3)
    @test branch_ffbs.latent_outcomes[1].outcome.k_pre==1 &&
        branch_ffbs.latent_outcomes[1].outcome.k_post==2
    ancestor_record=GenealogySchedule([LikelihoodObservation(0.5,:ancestor;
        sampling_rate=0.8,removal_probability=0.25)])
    ancestor_path=analytical_bffs_trajectory_sample(MersenneTwister(103),geo_model,
        positive_forward(positive_monomial(1.0,0)),LikelihoodObservation[],1.0;
        genealogy=ancestor_record,initial_lineages=1,max_population=3,max_next=3)
    @test ancestor_path.latent_outcomes[1].outcome.kind==:ancestor
    @test ancestor_path.latent_outcomes[1].k_post==1
    terminal_record=GenealogySchedule([LikelihoodObservation(0.5,:terminal;
        sampling_probability=0.5)])
    terminal_path=analytical_bffs_trajectory_sample(MersenneTwister(104),geo_model,
        positive_forward(positive_monomial(1.0,1)),LikelihoodObservation[],1.0;
        genealogy=terminal_record,initial_lineages=1,max_population=3,max_next=3)
    @test terminal_path.latent_outcomes[1].outcome.kind==:terminal
    @test terminal_path.latent_outcomes[1].k_post==1
end
