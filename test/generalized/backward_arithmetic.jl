using Test, BDUtils
const B = BDUtils
@testset "backward scale and sign" begin
    a = B.BackwardLikelihood(Dict((0.5, 0) => 2.0); logscale=log(3.0))
    b = B.BackwardLikelihood(Dict((0.5, 0) => -1.0); logscale=log(2.0))
    @test B.backward_value(a+b, 0) ≈ 4.0
    @test B.backward_logvalue(B.BackwardLikelihood(), 0) == -Inf
    @test_throws DomainError B.backward_logvalue(b, 0)
end

@testset "backward basis stability" begin
    @test B.backward_value(B.backward_basis(0.0, 4), 4) == 24.0
    @test B.backward_value(B.backward_basis(0.0, 4), 5) == 0.0
    @test B.backward_value(B.backward_basis(1e-3, 200), 400) ≈ Float64(prod(BigFloat(k) for k in 201:400) * BigFloat(1e-3)^200) rtol=1e-13
    @test B.backward_logvalue(B.BackwardLikelihood(Dict((1.0, 0) => 1.0); logscale=1000.0), 0) ≈ 1000.0
    @test B.backward_logvalue(B.backward_basis(1.0, 0) + (-1.0)*B.backward_basis(1.0, 0), 2) == -Inf
end
@testset "backward LF interval adjoint" begin
    tr=B.LFTransition(0.1,0.7,0.2)
    for i in 0:6, j in 0:3, k in 0:2
        L=B.backward_basis(0.4,j)
        back=B.backward_apply_interval(L,tr;genealogy_k=k)
        forward=B.positive_apply_interval(B.positive_forward(B.positive_monomial(1.0,i)),tr;genealogy_k=k)
        expected=sum(B.positive_coefficient(forward,n)*B.backward_value(L,n) for n in 0:25)
        @test B.backward_value(back,i) ≈ expected atol=1e-10 rtol=1e-10
    end
end

@testset "backward likelihood ratios" begin
    L=B.BackwardLikelihood(Dict((0.5,0)=>1.0);logscale=1000.0)
    @test B.backward_ratio(L,1001,1000) ≈ 0.5 rtol=1e-12
    @test B.backward_ratio(L,999,1000) ≈ 2.0 rtol=1e-12
    @test_throws DomainError B.backward_ratio(B.backward_basis(0.0,0),1,1)
end
@testset "extreme backward scales and endpoint" begin
    a=B.BackwardLikelihood(Dict((1.0,0)=>1.0);logscale=0.0)
    b=B.BackwardLikelihood(Dict((0.0,0)=>1.0);logscale=-1000.0)
    summed=a+b
    @test B.backward_logvalue(summed,1) ≈ 0.0
    tiny=B.BackwardLikelihood(Dict((0.0,0)=>1.0);logscale=0.0) +
         B.BackwardLikelihood(Dict((1.0,0)=>1.0);logscale=-1000.0)
    @test B.backward_logvalue(tiny,1) ≈ -1000.0
    @test B.backward_value(B.backward_fixed_endpoint(200),200) ≈ 1.0
    x=B.backward_basis(0.5,0,2)+B.backward_basis(0.25,0,-1)
    @test B.backward_value(x,1) ≈ 0.75
end
@testset "ratios retain large common scales" begin
    L=B.BackwardLikelihood(Dict((0.5,0)=>1.0);logscale=1e200)
    @test B.backward_ratio(L,21,20) == big(0.5)
end
@testset "signed cancellation across extreme scales" begin
    one=B.BackwardLikelihood(Dict((1.0,0)=>1.0))
    tiny=B.BackwardLikelihood(Dict((1.0,0)=>1.0);logscale=-1000.0)
    residual=(one+tiny)+(-1)*one
    @test B.backward_logvalue(residual,1) ≈ -1000.0 atol=1e-12
    residual2=one+(-1)*(one+tiny)
    @test B.backward_logvalue((-1)*residual2,1) ≈ -1000.0 atol=1e-12
    propagated=B.backward_apply_interval(one+tiny,B.LFTransition(0.0,1.0,0.0))
    residual3=propagated+(-1)*one
    @test B.backward_logvalue(residual3,1) ≈ -1000.0 atol=1e-12
    sm=B.analytical_smooth_pair(B.positive_forward(B.positive_monomial(1.0,1)),residual3)
    @test sm.loglik ≈ -1000.0 atol=1e-12
    @test sm.probability_hidden(1) ≈ 1.0
end
