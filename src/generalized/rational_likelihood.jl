"""Univariate rational function `numerator(z) / denominator(z)`.

Polynomials use ascending coefficient order. Construction trims exact trailing
zeros and normalizes the denominator's leading coefficient. The type is
intended as a scalar analytical message; it does not claim stable evaluation
near poles or implement matrix arguments.
"""
struct RationalLikelihood{T<:Number}
    numerator::Vector{T}
    denominator::Vector{T}
    function RationalLikelihood(numerator::AbstractVector{<:Number}, denominator::AbstractVector{<:Number})
        isempty(numerator) && throw(ArgumentError("numerator must have at least one coefficient."))
        isempty(denominator) && throw(ArgumentError("denominator must have at least one coefficient."))
        T = promote_type(eltype(numerator), eltype(denominator))
        n, d = T.(numerator), T.(denominator)
        any(x -> !isfinite(x), n) && throw(ArgumentError("numerator coefficients must be finite."))
        any(x -> !isfinite(x), d) && throw(ArgumentError("denominator coefficients must be finite."))
        all(x -> x isa Real,d) || throw(ArgumentError("complex rational denominators are not currently supported."))
        _rl_trim!(n); _rl_trim!(d)
        iszero(d[end]) && throw(ArgumentError("denominator polynomial cannot be zero."))
        # Normalize at the origin for stable Taylor coefficient recurrences.
        scale = iszero(d[1]) ? d[end] : d[1]
        n ./= scale; d ./= scale
        new{T}(n,d)
    end
end

_rl_trim!(a) = (while length(a)>1 && iszero(a[end]); pop!(a); end; a)
rational_likelihood(n::AbstractVector{<:Number},d::AbstractVector{<:Number}) = RationalLikelihood(n,d)
polynomial_likelihood(c::AbstractVector{<:Number}) = RationalLikelihood(c,[one(eltype(c))])
point_mass_likelihood(n::Integer) = n>=0 ? polynomial_likelihood(vcat(zeros(Float64,n),1.0)) : throw(ArgumentError("population size must be non-negative."))

function linear_fractional_likelihood(tr::LFTransition)
    T=typeof(tr.ξ); RationalLikelihood(T[tr.ξ,tr.β-tr.ξ*tr.η],T[1,-tr.η])
end

function likelihood_value(f::RationalLikelihood,z::Number)
    d=evalpoly(z,f.denominator)
    iszero(d) && throw(DomainError(z,"rational likelihood has a pole at the requested argument."))
    return evalpoly(z,f.numerator)/d
end

function _rl_derivative(c::Vector{T}) where T
    length(c)<=1 && return T[zero(T)]
    [j*c[j+1] for j in 1:length(c)-1]
end
function _rl_series(c,z,n)
    T=promote_type(eltype(c),typeof(z)); out=zeros(T,n+1)
    for a in reverse(c)
        for j in n:-1:1; out[j+1]=out[j+1]*z+out[j]; end
        out[1]=out[1]*z+a
    end
    out
end
function likelihood_derivative(f::RationalLikelihood,z::Number,order::Integer=1)
    order>=0 || throw(ArgumentError("derivative order must be non-negative."))
    n=_rl_series(f.numerator,z,order); d=_rl_series(f.denominator,z,order)
    iszero(d[1]) && throw(DomainError(z,"rational likelihood has a pole at the requested argument."))
    q=zeros(promote_type(eltype(n),eltype(d)),order+1)
    for j in 0:order
        q[j+1]=(n[j+1]-sum((d[k+1]*q[j-k+1] for k in 1:j);init=zero(eltype(q))))/d[1]
    end
    return _rl_factorial(order,eltype(q))*q[end]
end

_rl_factorial(n,::Type{Float64}) = Float64(factorial(big(n)))
_rl_factorial(n,::Type{BigFloat}) = factorial(BigFloat(n))
_rl_factorial(n,::Type{T}) where {T<:AbstractFloat} = T(factorial(big(n)))
_rl_factorial(n,::Type{T}) where {T<:Integer} = factorial(big(n))
_rl_factorial(n,::Type{Complex{T}}) where {T<:AbstractFloat} = complex(_rl_factorial(n,T))

"""Differentiate a rational likelihood `order` times, returning a new message."""
function differentiate_likelihood(f::RationalLikelihood,order::Integer=1)
    order>=0 || throw(ArgumentError("derivative order must be non-negative."))
    n,d=f.numerator,f.denominator
    for _ in 1:order
        nd=_rl_conv(_rl_derivative(n),d); dn=_rl_conv(n,_rl_derivative(d))
        length(nd)<length(dn) && append!(nd,zeros(eltype(nd),length(dn)-length(nd)))
        length(dn)<length(nd) && append!(dn,zeros(eltype(dn),length(nd)-length(dn)))
        n=nd.-dn; d=_rl_conv(d,d); _rl_trim!(n); _rl_trim!(d)
    end
    RationalLikelihood(n,d)
end

"""Multiply two rational likelihood messages with exact polynomial convolution."""
function polynomial_multiply(f::RationalLikelihood,g::RationalLikelihood)
    RationalLikelihood(_rl_conv(f.numerator,g.numerator),_rl_conv(f.denominator,g.denominator))
end

function likelihood_coefficient(f::RationalLikelihood,n::Integer)
    n>=0 || throw(ArgumentError("coefficient order must be non-negative."))
    T=eltype(f.numerator); q=zeros(T,n+1)
    for j in 0:n
        a=j<length(f.numerator) ? f.numerator[j+1] : zero(T)
        b=sum((f.denominator[k+1]*q[j-k+1] for k in 1:min(j,length(f.denominator)-1));init=zero(T))
        q[j+1]=(a-b)/f.denominator[1]
    end
    q[end]
end

function likelihood_rescale(f::RationalLikelihood, scale::Number)
    isfinite(scale) || throw(ArgumentError("rescaling factor must be finite."))
    RationalLikelihood(f.numerator .* scale,f.denominator)
end

function Base.:+(f::RationalLikelihood,g::RationalLikelihood)
    a,b=promote(f.numerator,g.denominator); c,d=promote(g.numerator,f.denominator)
    RationalLikelihood(a.*b .+ c.*d, f.denominator .* g.denominator)
end
Base.:+(f::RationalLikelihood,c::Number)=RationalLikelihood(f.numerator .+ c.*f.denominator,f.denominator)
Base.:+(c::Number,f::RationalLikelihood)=f+c
Base.:-(f::RationalLikelihood)=likelihood_rescale(f,-1)
Base.:-(f::RationalLikelihood,g::RationalLikelihood)=f+(-g)
Base.:-(f::RationalLikelihood,c::Number)=f+(-c)
Base.:-(c::Number,f::RationalLikelihood)=c+(-f)

function Base.:*(f::RationalLikelihood,g::RationalLikelihood)
    RationalLikelihood(_rl_conv(f.numerator,g.numerator),_rl_conv(f.denominator,g.denominator))
end
Base.:*(f::RationalLikelihood,c::Number)=likelihood_rescale(f,c)
Base.:*(c::Number,f::RationalLikelihood)=f*c
function _rl_conv(a,b)
    out=zeros(promote_type(eltype(a),eltype(b)),length(a)+length(b)-1)
    for i in eachindex(a),j in eachindex(b); out[i+j-1]+=a[i]*b[j]; end
    out
end

"Compose `f(g(z))` for polynomial or affine inner maps."
function compose_likelihood(f::RationalLikelihood,g::RationalLikelihood)
    length(g.denominator)==1 || throw(ArgumentError("composition currently requires a polynomial inner rational function."))
    n=_rl_substitute(f.numerator,g.numerator ./ g.denominator[1])
    d=_rl_substitute(f.denominator,g.numerator ./ g.denominator[1])
    RationalLikelihood(n,d)
end
function _rl_substitute(a,g)
    out=[zero(promote_type(eltype(a),eltype(g)))]
    for c in reverse(a); out=_rl_conv(out,g); out[1]+=c; end
    out
end

"Multiply a message by an integer power of the derivative of an LF map."
function multiply_lf_derivative(f::RationalLikelihood,tr::LFTransition,k::Integer)
    k>=0 || throw(ArgumentError("derivative power must be non-negative."))
    k==0 && return f
    h=linear_fractional_likelihood(tr)
    # g'(z)=β/(1-ηz)^2.
    RationalLikelihood(_rl_conv(f.numerator,[tr.β^k]),_rl_conv(f.denominator,[one(tr.η),-tr.η]) |> (d -> _rl_poly_pow(d,2k)))
end
function _rl_poly_pow(a,n)
    out=[one(eltype(a))]
    for _ in 1:n; out=_rl_conv(out,a); end
    out
end
