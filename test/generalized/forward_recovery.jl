using Test, BDUtils
@testset "forward joint mass and impossible records" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)
    initial=BDUtils.PositiveForwardLikelihood(positive_monomial(1.0,1);logscale=log(2.0))
    obs=[LikelihoodObservation(t,:count;value=1,detection=0.5,removal_probability=0.0) for t in (0.2,0.7)]
    result=positive_forward_filter(model,initial,obs,1.0)
    @test result.loglik ≈ log(0.5)
    @test result.history[1].loglik ≈ 0.0 atol=1e-14
    @test result.history[2].loglik ≈ log(0.5)
    @test positive_value(result.history[1].pre,1.0) ≈ 2.0
    @test positive_value(result.history[2].pre,1.0) ≈ 1.0
    @test positive_coefficient(result.message,1) ≈ 0.5
    impossible=positive_forward_filter(model,initial,[LikelihoodObservation(0.5,:count;value=2,detection=1.0)],1.0)
    @test impossible.loglik == -Inf
    shifted=positive_forward_filter(model,initial,LikelihoodObservation[],3.0;origin=2.0,evaluation_times=[2.5])
    @test positive_coefficient(shifted.query_messages[2.5].message,1) ≈ 2.0
    @test_throws ArgumentError positive_forward_filter(model,initial,LikelihoodObservation[],1.0;origin=2.0)
end
