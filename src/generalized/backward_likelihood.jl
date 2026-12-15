"""Finite sum of regular derivative basis functions `∂ᵤʲ uⁱ`.

Terms are stored as `(node, derivative_order) => coefficient`; coefficients may
be signed. `logscale` records a common multiplicative scale independently.
"""
struct BackwardLikelihood
    coefficients::Dict{Tuple{Float64,Int},Float64}
    logscale::Float64
    function BackwardLikelihood(coefficients::AbstractDict; logscale::Real=0.0)
        isfinite(logscale) || throw(ArgumentError("logscale must be finite"))
        d=Dict{Tuple{Float64,Int},Float64}()
        for (key,c) in coefficients
            u,j=key
            isfinite(u) && 0<=u<=1 || throw(ArgumentError("basis nodes must lie in [0,1]"))
            j>=0 || throw(ArgumentError("derivative orders must be nonnegative"))
            isfinite(c) || throw(ArgumentError("basis coefficients must be finite"))
            iszero(c) || (d[(Float64(u),Int(j))]=get(d,(Float64(u),Int(j)),0.0)+Float64(c))
        end
        filter!(p->!iszero(last(p)),d)
        new(d,Float64(logscale))
    end
end
BackwardLikelihood()=BackwardLikelihood(Dict{Tuple{Float64,Int},Float64}())
backward_basis(u::Real,j::Integer,c::Real=1)=BackwardLikelihood(Dict((Float64(u),Int(j))=>Float64(c)))

function _backward_phi(i::Integer,u::Real,j::Integer)
    i<0 && throw(ArgumentError("lineage count must be nonnegative"))
    j<0 && throw(ArgumentError("derivative order must be nonnegative"))
    i<j && return 0.0
    u==0 && return i==j ? Float64(factorial(big(j))) : 0.0
    Float64(factorial(big(i))÷factorial(big(i-j)))*Float64(u)^(i-j)
end
backward_value(L::BackwardLikelihood,i::Integer)=exp(L.logscale)*sum(c*_backward_phi(i,u,j) for ((u,j),c) in L.coefficients;init=0.0)
backward_logvalue(L::BackwardLikelihood,i::Integer)=log(abs(backward_value(L,i)))
Base.:+(a::BackwardLikelihood,b::BackwardLikelihood)=BackwardLikelihood(mergewith(+,a.coefficients,b.coefficients);logscale=0.0)
Base.:*(c::Real,a::BackwardLikelihood)=BackwardLikelihood(Dict(k=>Float64(c)*v for (k,v) in a.coefficients);logscale=a.logscale)
backward_diagnostics(L::BackwardLikelihood)=(terms=length(L.coefficients),max_order=maximum((j for ((u,j),c) in L.coefficients);init=0),logscale=L.logscale)

