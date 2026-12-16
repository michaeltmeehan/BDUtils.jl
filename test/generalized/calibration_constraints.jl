using Test, BDUtils
include(joinpath(@__DIR__,"..","..","validation","cumulative_calibration.jl"))

@testset "Calibration population constraints" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.3,[BranchingOutcome(0,0.5),BranchingOutcome(1,0.5)];
            role=ComplementarySampling)],0)
    windows=[CumulativeCountObservation(:sample,0.15,0.7,1),CumulativeCountObservation(:sample,0.45,1.0,0)]
    obs=[LikelihoodObservation(0.5,:count;value=1,detection=0.6,removal_probability=0.3)]
    likelihood=constrained_likelihood(model,obs,windows)
    smooth=analytical_cumulative_smooth(model,positive_forward(positive_monomial(1.0,2)),
        obs,windows,1.0;query_times=[0.3])
    @test likelihood≈smooth.likelihood rtol=1e-8
    for n in 0:4
        p=constrained_likelihood(model,obs,windows,[(0.3,n)])/likelihood
        @test p≈smooth.smoothed[0.3].post.population_probability(n) atol=2e-8
    end
    constraints=[LikelihoodObservation(0.3,:count;value=2,detection=1.0,removal_probability=0.0),
                 LikelihoodObservation(0.6,:count;value=1,detection=1.0,removal_probability=0.0)]
    p=zeros(19); p[3]=1.0
    reference=finite_state_cumulative_smooth(model,p,vcat(obs,constraints),windows,1.0,18)
    @test constrained_likelihood(model,obs,windows,[(0.3,2),(0.6,1)])≈exp(reference.loglik) rtol=2e-7
    @test constrained_likelihood(model,obs,windows,[(0.0,0)])==0
end
