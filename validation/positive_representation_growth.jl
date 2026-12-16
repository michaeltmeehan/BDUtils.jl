using BDUtils, Printf
length(ARGS)==2 || error("usage: positive_representation_growth.jl P distinct|identical")
P=parse(Int,ARGS[1]); mode=Symbol(ARGS[2])
0<=P<=6 && mode in (:distinct,:identical) || error("invalid scenario")
model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)])],0)
ps=[mode==:distinct ? 1-exp(-2.0^(j-1)/16) : 0.2 for j in 1:P]
function build()
    M=matrix_constant(); D=positive_divided((1,)); B=backward_basis(1,0)
    for p in ps
        M=matrix_presence(M,p,0;max_dimension=64)
        D=divided_presence(D,p,0;max_terms=10000)
        B=backward_apply_observation(B,model,LikelihoodObservation(0.5,:presence;value=true,detection=p))
    end
    M,D,B
end
first=@timed build()
GC.gc()
warm=@timed build()
M,D,B=warm.value
err=maximum(abs(Float64(matrix_value(M,i))-Float64(divided_value(D,i))) for i in (0,1,4,12,30))
signederr=maximum(abs(Float64(divided_value(D,i))-backward_value(B,i)) for i in (0,1,4,12,30))
err<1e-12 && signederr<1e-12 || error("representation mismatch")
@printf("P=%d mode=%s matrix_dimension=%d divided_terms=%d derivative_terms=%d first_seconds=%.6g warm_seconds=%.6g warm_allocated_bytes=%d matrix_error=%.3g derivative_error=%.3g\n",
    P,string(mode),matrix_diagnostics(M).dimension,divided_diagnostics(D).terms,backward_diagnostics(B).terms,
    first.time,warm.time,warm.bytes,err,signederr)
