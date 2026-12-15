using Test, BDUtils, LinearAlgebra
@testset "backward observation adjoints" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:event,0.4,[BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)])],0)
    cases=[
        LikelihoodObservation(0.3,:occurrence;mechanism=:event),
        LikelihoodObservation(0.3,:occurrence;mechanism=:event,removal=:removed),
        LikelihoodObservation(0.3,:count;value=2,detection=0.6,removal_probability=0.4),
        LikelihoodObservation(0.3,:count;value=2,detection=0.6,removal_probability=0.4,removed_count=1,removal=:known),
        LikelihoodObservation(0.3,:count;lower=1,upper=3,value=1,detection=0.6,removal_probability=0.4),
        LikelihoodObservation(0.3,:presence;value=true,detection=0.6,removal_probability=0.4),
        LikelihoodObservation(0.3,:absence;detection=0.6,removal_probability=0.4),
        LikelihoodObservation(0.3,:survey;detection=0.6,removal_probability=0.4),
        LikelihoodObservation(0.3,:branching;branching_rate=0.2),
        LikelihoodObservation(0.3,:tip;sampling_rate=0.3,removal_probability=0.4),
        LikelihoodObservation(0.3,:ancestor;sampling_rate=0.3,removal_probability=0.4),
        LikelihoodObservation(0.3,:terminal;sampling_probability=0.7)]
    nmax=12
    for obs in cases, k in (0,2), u in (0.0,0.4,1.0), j in 0:2
        L=backward_basis(u,j)
        back=backward_apply_observation(L,model,obs;k)
        K=observation_operator(model,obs,nmax;k)
        reference=transpose(K)*[backward_value(L,i) for i in 0:nmax]
        # Tip events can increase the hidden population, so exclude the cutoff boundary.
        for i in 0:nmax-1
            @test backward_value(back,i) ≈ reference[i+1] atol=1e-9 rtol=1e-10
        end
    end
    for n in 0:6, i in 0:10
        @test backward_value(backward_fixed_endpoint(n),i) ≈ (n==i ? 1 : 0)
    end
end

@testset "total population endpoints" begin
    @test backward_value(backward_fixed_endpoint(3;k=2),1) ≈ 1
    @test backward_value(backward_fixed_endpoint(3;k=2),3) == 0
    @test backward_logvalue(backward_fixed_endpoint(1;k=2),0) == -Inf
end
