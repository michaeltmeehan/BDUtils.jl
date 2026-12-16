using Test
include(joinpath(@__DIR__,"..","..","validation","temporal_aggregation.jl"))

@testset "Temporal aggregation moments and coupling" begin
    for r in (0.0,0.4,1.0)
        n=3; λ=0.4; μ=0.2; ω=0.5; Δ=0.001
        m=aggregation_moments(n,λ,μ,ω,r,Δ)
        @test abs((m.YS-m.YC)-m.count_second)<2e-10
        @test abs((m.NS-m.NC)-m.population_second)<2e-10
    end
    C,S=aggregation_laws(4,0.0,0.0,0.7,1.0,0.8;nmax=8,ymax=8)
    @test sum(abs,C-S)<2e-10
    @test sum(C)≈1.0 atol=2e-10
    for (λ,μ,ω,r,Δ) in ((0.3,0.2,0.4,0.0,0.3),(0.4,0.2,0.5,0.5,0.6),
                          (0.1,0.5,0.3,1.0,0.5))
        C,S=aggregation_laws(2,λ,μ,ω,r,Δ;nmax=25,ymax=18)
        m=aggregation_moments(2,λ,μ,ω,r,Δ)
        summary=summarize_laws(C,S,m,aggregation_bound(2,λ,μ,ω,Δ))
        @test summary.moment_error<2e-8
        @test summary.tv_lower<=summary.bound+2e-9
        @test summary.missing_C<2e-8 && summary.missing_S<2e-8
    end
    h=aggregation_two_windows(2,0.3,0.2,[(0.4,0.6,0.1,1),(0.6,0.2,0.8,1)];nmax=20)
    @test h.likelihood_C>0 && h.likelihood_S>0 && 0<=h.conditional_tv<=1
end
