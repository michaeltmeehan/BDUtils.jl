using Test, BDUtils, Random, LinearAlgebra

@testset "analytical conditional transition sampling" begin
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

    # Presence and absence retain the full latent detection allocation.
    present=LikelihoodObservation(0.7,:presence;value=true,detection=0.6,removal_probability=0.25)
    pres=[analytical_sample_observation_outcome(rs,model,present,3,1,after) for _ in 1:3500]
    @test all(x->x.recorded_count>0,pres)
    absent=LikelihoodObservation(0.8,:absence;detection=0.6,removal_probability=0.25)
    absdraw=[analytical_sample_observation_outcome(rs,model,absent,3,1,after) for _ in 1:500]
    @test all(x->x.recorded_count==0 && x.hidden_removed==0 && x.reconstructed_detected==0,absdraw)
end
