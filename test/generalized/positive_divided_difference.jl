using Test, BDUtils, Random

@testset "positive divided differences" begin
    setprecision(BigFloat,256) do
        @test divided_basis(3,(0,0,0,0))==1
        @test divided_basis(2,(0,0,0,0))==0
        for i in 0:14, j in 0:5, u in (big(0.0),big(0.3),big(1.0))
            expected=i<j ? big(0.0) : binomial(big(i),j)*u^(i-j)
            @test divided_basis(i,ntuple(_->u,j+1)) ≈ expected
        end
        nodes=(big(0.2),big(0.4),big(0.7))
        for i in 0:12
            exact=sum((nodes[l]^i/prod((nodes[l]-nodes[h] for h in eachindex(nodes) if h!=l);init=big(1.0))
                for l in eachindex(nodes));init=big(0.0))
            @test abs(divided_basis(i,nodes)-exact)<big"1e-65"
        end
        for p in (0.0,1e-20,0.3,1.0), r in (0.0,0.4,1.0), y in 0:3, i in 0:7
            a=positive_divided((0.2,0.2,0.8))
            function count_oracle(y)
                y>i && return big(0.0)
                sum((binomial(big(i),y)*BigFloat(p)^y*(1-BigFloat(p))^(i-y)*
                    binomial(big(y),d)*BigFloat(r)^d*(1-BigFloat(r))^(y-d)*divided_value(a,i-d)
                    for d in 0:y);init=big(0.0))
            end
            @test divided_value(divided_count(a,y,p,r),i) ≈ count_oracle(y) atol=big"1e-65"
            @test divided_value(divided_presence(a,p,r),i) ≈ sum((count_oracle(q) for q in 1:i);init=big(0.0)) atol=big"1e-65"
            @test divided_value(divided_absence(a,p),i) ≈ count_oracle(0) atol=big"1e-65"
        end
        tr=LFTransition(big"0.1",big"0.6",big"0.2")
        for u in (big"0.3",big"0.8"), j in 0:4, k in 0:2, i in 0:9
            a=positive_divided(ntuple(_->u,j+1))
            b=backward_basis(u,j,inv(BigFloat(factorial(big(j)))))
            ref=backward_apply_interval(b,tr;genealogy_k=k)
            @test divided_value(divided_interval(a,tr;k),i) ≈ BigFloat(backward_value(ref,i)) rtol=1e-13 atol=1e-15
            for offspring in 0:2
                expected=i==0 ? big(0.0) : i*divided_value(a,i-1+offspring)
                @test divided_value(divided_hidden_event(a,offspring,1),i) ≈ expected atol=big"1e-65"
            end
        end
        @test_throws ArgumentError positive_divided((-0.1,))
        @test_throws ArgumentError divided_interval(positive_divided((0.1,0.2)),tr;max_order=0)
        model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
            [BranchingOutcome(0,0.3),BranchingOutcome(1,0.7)])],0)
        observations=[
            LikelihoodObservation(0.5,:count;value=2,detection=0.4,removal_probability=0.3),
            LikelihoodObservation(0.5,:presence;value=true,detection=0.4,removal_probability=0.3),
            LikelihoodObservation(0.5,:absence;detection=0.4),
            LikelihoodObservation(0.5,:survey;detection=0.4,removal_probability=0.3),
            LikelihoodObservation(0.5,:occurrence;mechanism=:sample),
            LikelihoodObservation(0.5,:branching;branching_rate=0.4),
            LikelihoodObservation(0.5,:tip;sampling_rate=0.4,removal_probability=0.3),
            LikelihoodObservation(0.5,:ancestor;sampling_rate=0.4,removal_probability=0.3),
            LikelihoodObservation(0.5,:terminal;sampling_probability=0.8)]
        for u in (big"0.2",big"0.9"), j in 0:2, k in 0:2, obs in observations, i in 0:5
            a=positive_divided(ntuple(_->u,j+1))
            b=backward_basis(u,j,inv(BigFloat(factorial(big(j)))))
            ref=backward_apply_observation(b,model,obs;k)
            @test divided_value(divided_observation(a,model,obs;k),i) ≈
                BigFloat(backward_value(ref,i)) rtol=1e-13 atol=1e-15
        end
        f=positive_forward(positive_sum(positive_monomial(big"0.3",0),
            positive_monomial(big"0.7",3)))
        a=positive_divided((big"0.2",big"0.2",big"0.8"))
        @test divided_pair(f,a) ≈ big"0.7"*divided_value(a,3)
        @test divided_pair(f,a;z=0.5) ≈ big"0.7"*big"0.5"^3*divided_value(a,3)
        @test all(==(3),[divided_sample(MersenneTwister(s),f,a) for s in 1:10])
        @test_throws ErrorException divided_sample(MersenneTwister(1),f,a;max_population=1)
        @test divided_bffs_sample(MersenneTwister(1),LFTransition(0.0,1.0,0.0),3,a)==3
        @test divided_ffbs_sample(MersenneTwister(1),f,LFTransition(0.0,1.0,0.0),3)==3
        model2=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)])],0)
        initial=positive_forward(positive_monomial(1.0,2))
        obs2=[LikelihoodObservation(0.6,:presence;value=true,detection=0.45,removal_probability=0.2)]
        a2=divided_smooth(model2,initial,obs2,1.0;query_times=[0.25,0.8])
        b2=analytical_smooth(model2,initial,obs2,1.0;query_times=[0.25,0.8])
        @test a2.loglik ≈ b2.loglik atol=1e-12
        for t in a2.times, side in (:pre,:post), n in 0:8
            @test getproperty(a2.smoothed[t],side).probability_hidden(n) ≈
                getproperty(b2.smoothed[t],side).probability_hidden(n) atol=1e-12
        end
    end
end
