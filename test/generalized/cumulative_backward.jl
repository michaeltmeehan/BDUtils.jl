using Test, BDUtils, LinearAlgebra

@testset "Marked derivative-basis backward intervals" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.15,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    windows=[CumulativeCountObservation(:birth,0.0,1.0,1),
             CumulativeCountObservation(:sample,0.0,1.0,1)]
    future=Dict((0,0)=>backward_basis(0.65,1,0.7),
                (1,0)=>backward_basis(0.8,0)+(-0.2)*backward_basis(0.5,1))
    for genealogy in (false,true)
        k=genealogy ? 1 : 0
        pulled=backward_marked_interval(future,model,0.0,0.5,windows;genealogy,genealogy_k=k)
        cutoff=22
        Q=cumulative_count_generator(model,0.25,cutoff,windows;genealogy,k)
        K=exp(Matrix(Q)*0.5)
        for r1 in 0:1,r2 in 0:1,i in 0:5
            expected=0.0
            for (remaining,L) in future
                remaining[1]<=r1 && remaining[2]<=r2 || continue
                d1=r1-remaining[1]; d2=r2-remaining[2]
                for n in 0:cutoff
                    row=1+n+(cutoff+1)*(d1+2d2)
                    expected+=K[row,i+1]*backward_value(L,n)
                end
            end
            L=get(pulled,(r1,r2),BackwardLikelihood())
            @test backward_value(L,i)≈expected atol=2e-10
        end
    end
end

@testset "Derivative-basis cumulative smoothing backend" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [BranchingOutcome(1,1.0)];role=ComplementarySampling)],0)
    initial=positive_forward(positive_monomial(1.0,3))
    windows=[CumulativeCountObservation(:sample,0.0,0.7,1),
        CumulativeCountObservation(:sample,0.3,1.0,2)]
    a=analytical_cumulative_smooth(model,initial,LikelihoodObservation[],windows,1.0;
        query_times=[0.5],backward_backend=:derivative)
    b=analytical_cumulative_smooth(model,initial,LikelihoodObservation[],windows,1.0;query_times=[0.5])
    @test cumulative_backward_pair(initial,a.derivative_backward.backward[0.0].pre[()])≈b.likelihood rtol=1e-9
    for t in a.times, phase in (:pre,:post)
        x=getproperty(a.smoothed[t],phase); y=getproperty(b.smoothed[t],phase)
        @test x.population_probability(3)≈y.population_probability(3) rtol=1e-9
    end
end

@testset "Cumulative derivative-basis schedule recursion" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.25,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.2,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    windows=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    observations=[LikelihoodObservation(0.55,:count;value=1,detection=0.6)]
    genealogy=GenealogySchedule([LikelihoodObservation(0.4,:branching;branching_rate=0.25)])
    initial=positive_forward(positive_monomial(1.0,2))
    for gene in (nothing,genealogy)
        k0=gene===nothing ? 0 : 1
        dual=analytical_cumulative_backward(model,observations,windows,1.0;
            genealogy=gene,initial_lineages=k0,query_times=[0.5])
        functional=analytical_cumulative_smooth(model,initial,observations,windows,1.0;
            genealogy=gene,initial_lineages=k0,query_times=[0.5])
        @test cumulative_backward_pair(initial,dual.backward[0.0].pre[()])≈functional.likelihood rtol=2e-8
        for t in [0.0,0.5,1.0], phase in (:pre,:post)
            f=getproperty(functional.backward[t],phase)
            d=getproperty(dual.backward[t],phase)
            for idx in Iterators.product((0:b for b in f.bounds)...), n in 0:2
                accumulated=Tuple(idx)
                remaining=Tuple(f.bounds[j]-accumulated[j] for j in eachindex(f.bounds))
                expected=cumulative_backward_value(f,n,accumulated)
                actual=backward_value(get(d,remaining,BackwardLikelihood()),n)
                @test actual≈expected atol=2e-8 rtol=2e-8
            end
        end
    end
end

@testset "Marked derivative-basis point observations" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)];role=ComplementarySampling)],0)
    windows=[CumulativeCountObservation(:sample,0.0,1.0,1;outcomes=[0]),
             CumulativeCountObservation(:sample,0.0,1.0,1;outcomes=[1])]
    future=Dict((0,0)=>backward_basis(0.7,1),(1,0)=>backward_basis(0.8,0))
    obs=LikelihoodObservation(0.5,:occurrence;mechanism=:sample)
    pulled=backward_marked_observation(future,model,obs,windows;k=1)
    for r1 in 0:1,r2 in 0:1,i in 0:5
        expected=0.0
        if r1>0 && i>0 && haskey(future,(r1-1,r2))
            expected+=i*0.4*0.3*backward_value(future[(r1-1,r2)],i-1)
        end
        if r2>0 && haskey(future,(r1,r2-1))
            expected+=(i+1)*0.4*0.7*backward_value(future[(r1,r2-1)],i)
        end
        @test backward_value(get(pulled,(r1,r2),BackwardLikelihood()),i)≈expected atol=1e-12
    end
    tip=LikelihoodObservation(0.5,:tip;mechanism=:sample,sampling_rate=0.4,removal_probability=0.3)
    tp=backward_marked_observation(future,model,tip,windows;k=1)
    for r1 in 0:1,r2 in 0:1,i in 0:5
        expected=0.0
        r1>0 && haskey(future,(r1-1,r2)) &&
            (expected+=0.4*0.3*backward_value(future[(r1-1,r2)],i))
        r2>0 && haskey(future,(r1,r2-1)) &&
            (expected+=0.4*0.7*backward_value(future[(r1,r2-1)],i+1))
        @test backward_value(get(tp,(r1,r2),BackwardLikelihood()),i)≈expected atol=1e-12
    end
end
