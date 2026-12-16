using Test, BDUtils, LinearAlgebra, Random
include(joinpath(@__DIR__,"..","..","validation","closure_bounds.jl"))

@testset "positive matrix realizations" begin
    for u in (0.0,0.3,1.0), p in (0.0,0.25,1.0), r in (0.0,0.6,1.0), k in 0:2
        base=matrix_constant(u)
        pres=matrix_presence(base,p,r;k)
        absn=matrix_absence(base,p;k)
        occ=matrix_occurrence(base,0.7,r;k)
        for i in 0:6
            @test Float64(matrix_value(pres,i)) ≈ (1-p*r)^k*(p*r+(1-p*r)*u)^i -
                (1-p)^k*((1-p)*u)^i atol=2e-14
            @test Float64(matrix_value(absn,i)) ≈ (1-p)^(k+i)*u^i atol=2e-14
            expected=0.7*((1-r)*(k+i)*u^i + (i==0 ? 0 : r*i*u^(i-1)))
            @test Float64(matrix_value(occ,i)) ≈ expected atol=2e-14
        end
        for y in 0:3, i in 0:5
            c=matrix_count(base,y,p,r;k)
            expected=sum((binomial(k,j)*(1-p)^(k-j)*(p*(1-r))^j*
                binomial(i,y-j)*(1-p)^(i-(y-j))*(p*(r+(1-r)*u))^(y-j)*u^(i-(y-j))
                for j in 0:min(k,y) if y-j<=i);init=0.0)
            @test Float64(matrix_value(c,i)) ≈ expected atol=2e-14
        end
    end
    for p in (0.2,0.8,1.0), r in (0.0,0.4,1.0), q in 1:3, i in 0:6
        base=matrix_constant(1)
        got=matrix_value(matrix_threshold(base,q,p,r;k=1),i)
        expected=sum((matrix_value(matrix_count(base,y,p,r;k=1),i) for y in q:i+1);init=big(0.0))
        @test got ≈ expected atol=big"1e-60"
    end
    tr=LFTransition(0.1,0.6,0.2)
    for m in 0:3, k in 0:2, i in 0:8
        @test Float64(matrix_value(matrix_interval(matrix_endpoint(m),tr;k),i)) ≈
            Float64(divided_value(divided_interval(positive_divided(ntuple(_->0,m+1)),tr;k),i)) atol=1e-13
        @test matrix_value(matrix_endpoint(m),i)==(i==m ? 1 : 0)
    end
    A=[big"0.2" big"0.3"; big"0.0" big"0.1"]
    B=[big"0.0" big"0.4"; big"0.2" big"0.0"]
    C=[big"0.3" big"0.0"; big"0.1" big"0.2"]
    lift=matrix_toeplitz([A,B,C])^3
    coeff=A*A*C+A*C*A+C*A*A+A*B*B+B*A*B+B*B*A
    @test lift[1:2,5:6] ≈ coeff
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0,[1])]),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0,[0])])],1)
    for y in 0:2, m in 0:3
        series=transition_marker_series(model,0.0,0.7,[y])
        L=matrix_marked_interval(matrix_endpoint(m),series,y)
        for i in 0:4
            @test Float64(matrix_value(L,i)) ≈ marked_transition_coefficient(model,0.0,0.7,i,m,[y]) atol=2e-10
        end
    end
    timed=GeneralizedBDModel([MarkedBranchingMechanism(:birth,t->0.2+0.1t,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:death,0.25,[BranchingOutcome(0,1.0)])],0)
    for k in 0:2, m in 0:3
        L=matrix_endpoint(m)
        ref=matrix_interval(L,transition_backward(timed,0.0,0.7);k)
        ode=matrix_interval_ode(L,timed,0.0,0.7;k)
        for i in 0:6
            @test Float64(matrix_value(ode,i)) ≈ Float64(matrix_value(ref,i)) atol=2e-10 rtol=2e-8
        end
    end
    U=[1 0;0 1]; V=[0 1;1 0]; alpha=[1,0]; tau=[1,0]
    for i in 0:8
        parity=matrix_report(matrix_constant(),0.4,0,U,V,alpha,tau)
        @test Float64(matrix_value(parity,i)) ≈ (1+0.2^i)/2 atol=1e-14
    end
    f=positive_forward(positive_product(positive_sum(positive_monomial(0.3,2),positive_constant(0.4)),
        positive_resolvent(0.2,0.6)))
    F=matrix_forward(f)
    for i in 0:12
        @test Float64(matrix_value(F,i)) ≈ positive_coefficient(f,i) atol=1e-14
    end
    G=matrix_constant(0.5)
    @test matrix_pair(F,G) ≈ sum((matrix_value(F,i)*big"0.5"^i for i in 0:100);init=big(0.0)) rtol=1e-30
    @test matrix_pair(F,G;z=0.5) ≈ matrix_pair(F,matrix_constant(0.25)) rtol=1e-14
    for y in 0:3, removed in 0:y, i in 0:6
        L=matrix_count(matrix_constant(0.4),y,0.6,0.3;k=2,removed_count=removed)
        model0=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)
        obs=LikelihoodObservation(0.5,:count;value=y,detection=0.6,removal_probability=0.3,
            removal=:known,removed_count=removed)
        ref=backward_apply_observation(backward_basis(0.4,0),model0,obs;k=2)
        @test Float64(matrix_value(L,i)) ≈ backward_value(ref,i) atol=1e-14
    end
    rng=MersenneTwister(42)
    draws=[matrix_phase_sample(rng,matrix_constant(0.4),G) for _ in 1:1500]
    for n in 0:4
        @test abs(count(<=(n),draws)/length(draws)-(1-0.2^(n+1)))<0.05
    end
    @test_throws DomainError matrix_phase_sample(rng,matrix_constant(1),matrix_constant(1))
    @test_throws ArgumentError matrix_presence(G,0.5,0.0;max_dimension=1)
    identitytr=LFTransition(0.0,1.0,0.0)
    @test matrix_ffbs_sample(rng,matrix_endpoint(2),identitytr,2)==2
    @test matrix_bffs_sample(rng,identitytr,2,matrix_endpoint(2))==2
    summary=matrix_smooth_pair(matrix_endpoint(2),matrix_constant(0.5);k=1)
    @test summary.total_pgf(0.5)≈big"0.5"^3
    model0=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)
    obs0=[LikelihoodObservation(0.5,:presence;value=true,detection=0.4)]
    ms=matrix_smooth(model0,positive_forward(positive_monomial(1.0,2)),obs0,1.0;query_times=[0.25])
    ref=analytical_smooth(model0,positive_forward(positive_monomial(1.0,2)),obs0,1.0;query_times=[0.25])
    @test ms.loglik≈ref.loglik atol=1e-13
    for t in ms.times, i in 0:4
        @test ms.smoothed[t].post.probability_hidden(i)≈ref.smoothed[t].post.probability_hidden(i) atol=1e-13
    end
    qs=BigFloat[1//2,1//3,1//5,1//7]
    L=matrix_constant()
    for q in qs; L=matrix_presence(L,1-q,0); end
    @test matrix_diagnostics(L).dimension==16
    @test length(unique([prod((qs[j] for j in 1:4 if (mask>>(j-1))&1==1);init=big(1.0))
        for mask in 0:15]))==16
    for i in 0:15
        @test matrix_value(L,i) ≈ prod((1-q^i for q in qs);init=big(1.0))
    end
    bounds=closure_bounds()
    @test [x.distinct_lower_bound for x in bounds]==[2,4,8,16]
    @test [x.identical_lower_bound for x in bounds]==[2,3,4,5]
end
