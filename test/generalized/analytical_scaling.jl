using Test, BDUtils
@testset "long observation scaling" begin
    m=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)
    f=positive_forward(positive_monomial(1.0,1))
    obs=[LikelihoodObservation(0.0,:absence;detection=0.5) for _ in 1:1100]
    result=positive_forward_filter(m,f,obs,0.0)
    @test isfinite(result.loglik)
    @test result.loglik ≈ -1100log(2) atol=1e-9
    @test result.message.logscale < -500
    backward=analytical_backward_filter(m,obs,0.0)
    @test backward_logvalue(backward.message,1) ≈ -1100log(2) atol=1e-9
    @test backward_ratio(backward.message,1,0) ≈ big(2.0)^(-1100) rtol=1e-12
end
