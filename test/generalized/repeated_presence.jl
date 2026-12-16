using Test, BDUtils

@testset "Compressed repeated presence surveys" begin
    for ps in (Float64[],[0.0],[1.0],[0.3,0.3,0.3],[0.2,0.7,0.2],[0.2,0.4,0.7])
        compressed=matrix_repeated_presence(ps)
        expanded=foldl((L,p)->matrix_presence(L,p,0.0),ps;init=matrix_constant())
        @test matrix_diagnostics(compressed).dimension==prod((count(==(p),ps)+1 for p in unique(ps));init=1)
        for n in 0:15
            expected=prod((1-(1-BigFloat(p))^n for p in ps);init=big(1.0))
            @test matrix_value(compressed,n)≈expected atol=big"1e-65"
            @test matrix_value(compressed,n)≈matrix_value(expanded,n) atol=big"1e-65"
        end
    end
    @test matrix_diagnostics(matrix_repeated_presence(fill(0.3,100))).dimension==101
    @test_throws ArgumentError matrix_repeated_presence([0.2,0.4,0.7];max_dimension=7)
    @test_throws ArgumentError matrix_repeated_presence([1.1])
end
