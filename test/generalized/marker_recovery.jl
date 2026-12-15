using Test, BDUtils
const B = BDUtils
@testset "marker scales and resolvent coefficients" begin
    f(c,s=0.0) = B.PositiveForwardLikelihood(B.positive_constant(c); logscale=s)
    a = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,)=>f(1,log(2)), (1,)=>f(1,log(3))), (2,), log(5))
    b = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,)=>f(1,log(7)), (1,)=>f(1,log(11))), (2,), log(13))
    c = B.positive_marker_convolve(a,b)
    @test B.positive_marker_value(c,0.4,(1,)) ≈ 65*(2*11+3*7) rtol=1e-14
    d = B._pm_sum(a,b)
    @test B.positive_marker_value(d,0.4,(1,)) ≈ 5*3+13*11 rtol=1e-14
    eta = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((1,)=>f(0.2)), (3,), 0.0)
    h = B.positive_marker_resolvent(eta)
    for j in 0:3
        @test B.positive_marker_value(h,0.4,(j,)) ≈ (0.2*0.4)^j
    end
end


@testset "multivariate marked resolvent" begin
    f(c,s=0.0) = B.PositiveForwardLikelihood(B.positive_constant(c); logscale=s)
    eta = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,0)=>f(0.1,log(2)), (1,0)=>f(0.15,log(2)), (0,1)=>f(0.2,log(2))), (2,2), log(0.5))
    h = B.positive_marker_resolvent(eta)
    z=0.7
    @test B.positive_marker_value(h,z,(0,0)) ≈ 1/(1-0.1z)
    @test B.positive_marker_value(h,z,(1,0)) ≈ 0.15z/(1-0.1z)^2
    @test B.positive_marker_value(h,z,(1,1)) ≈ 2*0.15*0.2*z^2/(1-0.1z)^3
end
@testset "marker population coefficients and scale cancellation" begin
    f(c,s=0.0)=B.PositiveForwardLikelihood(B.positive_constant(c);logscale=s)
    eta=B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((1,)=>f(0.2)),(4,),0.0)
    h=B.positive_marker_resolvent(eta)
    for j in 0:4, n in 0:6
        @test B.positive_coefficient(h.coefficients[(j,)],n)*exp(h.logscale) ≈ (n==j ? 0.2^j : 0.0) atol=1e-15
    end
    a=B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,)=>B.positive_forward(B.positive_monomial(1.0,1))),(0,),0.0)
    b=B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((1-1,)=>f(1.0)),(0,),-1000.0)
    sum=B._pm_sum(a,b)
    @test log(B.positive_marker_value(sum,0.0,(0,))) ≈ -1000.0
end

@testset "marked LF population message composition" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:report,0.4,
        [BranchingOutcome(1,0.5,[0]),BranchingOutcome(2,0.5,[1])])],1)
    s=0.0; t=0.6; tr=transition_matrix(model,s,t)
    initial=positive_marker_message(positive_forward(positive_monomial(1.0,1)),(2,))
    propagated=positive_marker_lf_compose(initial,tr)
    for markcount in 0:2, n in 0:8
        analytical=positive_marker_population_value(propagated,n,(markcount,))
        direct=markcount==0 ? transition_coefficient(tr,1,n) : 0.0
        @test analytical ≈ direct rtol=2e-9 atol=1e-12
    end
    coeffs=positive_marker_population_coefficient(propagated,2)
    @test positive_marker_value(coeffs,0.3,(1,)) ≈ positive_marker_population_value(propagated,2,(1,))
    k=2
    gprop=positive_marker_lf_compose(initial,tr;genealogy_k=k)
    base=positive_marker_lf_compose(initial,tr)
    dpg=positive_lf_derivative_power(positive_monomial(1.0,0),tr,k)
    dcoeff=[positive_coefficient(dpg,j) for j in 0:8]
    for n in 0:8
        a=positive_marker_population_value(gprop,n,(0,))
        direct=sum(dcoeff[j+1]*positive_marker_population_value(base,n-j,(0,)) for j in 0:n)
        @test a ≈ direct rtol=2e-9 atol=1e-12
    end
end
