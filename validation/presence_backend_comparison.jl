using BDUtils, Printf

length(ARGS)==1 || error("expected backend ID")
backend=(:derivative,:divided,:matrix,:derivative512)[parse(Int,ARGS[1])]
setprecision(BigFloat,backend==:derivative512 ? 512 : 256)
model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)

function build_presence(ps)
    if backend in (:derivative,:derivative512)
        x=backward_basis(1,0)
        for p in ps
            x=backward_apply_observation(x,model,LikelihoodObservation(0.5,:presence;value=true,detection=p))
        end
        return x
    elseif backend==:divided
        x=positive_divided((1,))
        for p in ps; x=divided_presence(x,p,0); end
        return x
    else
        x=matrix_constant()
        for p in ps; x=matrix_presence(x,p,0;max_dimension=64); end
        return x
    end
end

function evaluate(x,i)
    backend in (:derivative,:derivative512) ? backward_value(x,i) :
        backend==:divided ? divided_value(x,i) : matrix_value(x,i)
end

for mode in (:distinct,:identical,:rare), count in (2,4,6)
    ps=mode==:distinct ? [0.03*j for j in 1:count] :
       mode==:identical ? fill(0.2,count) : [1e-12*j for j in 1:count]
    build_presence(ps)
    GC.gc()
    measured=@timed build_presence(ps)
    errors=Float64[]
    for i in (1,4,12,100,1000)
        expected=setprecision(BigFloat,1024) do
            prod(-expm1(BigFloat(i)*log1p(-BigFloat(p))) for p in ps)
        end
        push!(errors,Float64(abs(BigFloat(evaluate(measured.value,i))-expected)/expected))
    end
    mode!=:rare && maximum(errors)>1e-10 && error("ordinary-regime comparison failed")
    @printf("backend=%s mode=%s P=%d seconds=%.6g allocated_bytes=%d max_relative_error=%.6g\n",
        string(backend),string(mode),count,measured.time,measured.bytes,maximum(errors))
end
