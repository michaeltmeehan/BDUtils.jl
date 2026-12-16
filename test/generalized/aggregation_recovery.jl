using Test
include(joinpath(@__DIR__,"..","..","validation","aggregation_recovery.jl"))

@testset "aggregation midpoint and recovery oracle" begin
    n=3; w=0.6; dt=0.8
    C,S=midpoint_joint(n,0.0,0.0,w,1.0,dt;nmax=4,ymax=3)
    early=-expm1(-w*dt/2); late=exp(-w*dt/2)*early; alive=exp(-w*dt)
    for mid in 0:4, y in 0:3
        expected=big(0.0)
        for a in 0:n, b in 0:n-a
            n-a==mid && a+b==y || continue
            expected+=binomial(n,a)*binomial(n-a,b)*early^a*late^b*alive^(n-a-b)
        end
        @test C[mid+1,y+1]≈expected atol=2e-10
        scheduled=mid==n ? binomial(n,y)*(-expm1(-w*dt))^y*exp(-w*dt)^(n-y) : 0.0
        @test S[mid+1,y+1]≈scheduled atol=2e-10
    end
    rng=MersenneTwister(3)
    records=[simulate_aggregation_record(rng,n,0.0,0.0,w,1.0,dt) for _ in 1:100]
    @test all(z->z.mid==n-count(<=(dt/2),z.removals) && z.count==length(z.removals),records)
end
