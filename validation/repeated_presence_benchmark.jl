using BDUtils, LinearAlgebra

function repeated_presence_benchmark()
    # Compile both constructors before measuring warm construction costs.
    matrix_repeated_presence([0.3,0.3])
    matrix_presence(matrix_constant(),0.3,0.0)
    for p in (1,2,4,6,8)
        probs=fill(0.3,p)
        compressed=@timed matrix_repeated_presence(probs)
        expanded=@timed foldl((L,q)->matrix_presence(L,q,0.0),probs;init=matrix_constant())
        function values(L)
            v=copy(L.b); out=BigFloat[]
            for _ in 0:12
                push!(out,dot(L.a,v)); v=L.T*v
            end
            out
        end
        err=maximum(abs.(values(compressed.value).-values(expanded.value)))
        println((reports=p,compressed_dimension=matrix_diagnostics(compressed.value).dimension,
            expanded_dimension=matrix_diagnostics(expanded.value).dimension,
            compressed_seconds=compressed.time,expanded_seconds=expanded.time,
            compressed_allocated=compressed.bytes,expanded_allocated=expanded.bytes,max_error=err))
        err<big"1e-60" || error("compression mismatch")
        GC.gc(true)
    end
    L=matrix_repeated_presence(fill(0.3,100))
    println((reports=100,compressed_dimension=matrix_diagnostics(L).dimension,
        expanded_dimension=big(2)^100))
end

if abspath(PROGRAM_FILE)==@__FILE__
    repeated_presence_benchmark()
end
