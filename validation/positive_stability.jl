using BDUtils, Printf
length(ARGS)==1 || error("usage: positive_stability.jl id")
id=parse(Int,ARGS[1]); 1<=id<=6 || error("invalid scenario")
function stability_case(id)
    setprecision(BigFloat,512) do
        if id==1
            i=1000; j=12; u=big"0.999"
            got=divided_basis(i,ntuple(_->u,j+1))
            expected=BigFloat(binomial(big(i),j))*u^(i-j)
        elseif id==2
            i=45; nodes=[big"0.7"+j*big"1e-16" for j in 0:4]
            got=divided_basis(i,nodes)
            expected=sum((nodes[l]^i/prod((nodes[l]-nodes[h] for h in eachindex(nodes) if h!=l);init=big(1))
                for l in eachindex(nodes));init=big(0))
        elseif id==3
            i=500; p=big"1e-30"
            got=divided_value(divided_presence(positive_divided((1,)),p,0),i)
            expected=1-(1-p)^i
        elseif id==4
            i=80; j=30; u=big"0.8"
            got=divided_value(positive_divided(ntuple(_->u,j+1)),i)
            expected=BigFloat(binomial(big(i),j))*u^(i-j)
        elseif id==5
            i=50; b=big"0.999999"
            base=matrix_constant(b)
            tr=LFTransition(big"0.0",big"0.000001",big"0.999999")
            got=matrix_value(matrix_interval(base,tr),i)
            expected=(tr.ξ+tr.β*b/(1-tr.η*b))^i
        else
            i=50; rho=big(1)
            got=matrix_value(matrix_terminal(rho;k=3),i)
            expected=rho^3*(1-rho)^i
        end
        err=abs(got-expected)
        rel=iszero(expected) ? err : err/abs(expected)
        rel<big"1e-60" || error("stability discrepancy $rel")
        rel
    end
end
cold=@timed stability_case(id)
GC.gc()
warm=@timed stability_case(id)
@printf("id=%d first_seconds=%.6g warm_seconds=%.6g allocated_bytes=%d relative_error=%.3g\n",
    id,cold.time,warm.time,warm.bytes,Float64(warm.value))
