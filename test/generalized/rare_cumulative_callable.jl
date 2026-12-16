using Test, BDUtils, Random

@testset "rare callable cumulative path with removing survey" begin
    epsilon=0.001; p=0.0001; r=0.5; n=2
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,
        t->epsilon*(0.5+t),[BranchingOutcome(1,1.0)];role=ComplementarySampling)],0)
    windows=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    obs=[LikelihoodObservation(0.5,:count;value=1,detection=p,removal_probability=r)]
    A=epsilon*0.375; B=epsilon*0.625
    weights=[binomial(n,1)*p*(1-p)^(n-1)*(d==1 ? r : 1-r)*
        exp(-(n*A+(n-d)*B))*(n*A+(n-d)*B) for d in 0:1]
    likelihood=sum(weights)
    @test 0<likelihood<1e-6
    expected=zeros(2,2)
    for d in 0:1
        rate=n*A+(n-d)*B
        expected[d+1,1]=weights[d+1]/likelihood*(n*A)/rate
        expected[d+1,2]=weights[d+1]/likelihood*((n-d)*B)/rate
    end
    paths=[analytical_cumulative_path_sample(MersenneTwister(93000+i),model,n,windows,1.0;
        observations=obs,time_tolerance=1e-4) for i in 1:40]
    @test all(x->length(x.events)==1 && length(x.latent_outcomes)==1,paths)
    empirical=zeros(2,2)
    for path in paths
        d=only(path.latent_outcomes).outcome.removed
        side=only(path.events).time<0.5 ? 1 : 2
        empirical[d+1,side]+=1/length(paths)
        @test path.loglik≈log(likelihood) atol=2e-6
    end
    # Union Hoeffding bound for the four joint cells at 99% confidence.
    @test maximum(abs.(empirical.-expected))<sqrt(log(800)/(2length(paths)))+1e-4
end
