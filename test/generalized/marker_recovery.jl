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
