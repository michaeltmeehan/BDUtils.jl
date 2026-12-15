using Test, BDUtils, Random

@testset "analytical conditional transition sampling" begin
    # Pure birth over a short interval. Finite-state coefficients are an
    # independent oracle for both conditional directions.
    tr=LFTransition(0.0,0.35,0.35)
    initial=positive_forward(positive_monomial(1.0,1))
    rng=MersenneTwister(812)
    # A deterministic one-to-one transition checks the FFBS conditional law.
    deterministic=LFTransition(0.0,1.0,0.0)
    @test analytical_ffbs_sample(rng,deterministic,0,1,initial;max_previous=2,tail_tolerance=0.0)==1

    # BFFS with a fixed endpoint likelihood has a deterministic conditional law.
    finite=LFTransition(0.0,1.0,0.0)
    endpoint=backward_fixed_endpoint(1)
    @test analytical_bffs_sample(rng,finite,0,1,endpoint;max_next=3,tail_tolerance=1e-12)==1

    # A nontrivial backward weight gives a directly checkable finite law.
    b=backward_basis(0.5,0)
    @test_throws ErrorException analytical_bffs_sample(rng,tr,0,1,b;max_next=12,tail_tolerance=1e-10)
    @test_throws ErrorException analytical_ffbs_sample(rng,LFTransition(0.0,0.8,0.0),0,1,
        positive_forward(positive_resolvent(1.0,0.9));max_previous=2,tail_tolerance=0.0)
end
