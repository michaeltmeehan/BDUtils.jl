abstract type PositiveLikelihood end
struct PositiveConstant{T<:Real} <: PositiveLikelihood; value::T; end
struct PositiveMonomial{T<:Real} <: PositiveLikelihood; coefficient::T; power::Int; end
struct PositiveResolvent{T<:Real} <: PositiveLikelihood; coefficient::T; pole::T; end
struct PositiveSum <: PositiveLikelihood; terms::Vector{PositiveLikelihood}; end
struct PositiveProduct <: PositiveLikelihood; factors::Vector{PositiveLikelihood}; end

_positive(x::Real)=isfinite(x)&&x>=0 || throw(ArgumentError("positive-expression parameters must be finite and non-negative."))
positive_constant(x::Real) = (_positive(x); PositiveConstant(x))
positive_monomial(c::Real,n::Integer) = (_positive(c); n>=0 || throw(ArgumentError("monomial power must be non-negative.")); PositiveMonomial(c,Int(n)))
positive_resolvent(c::Real) = (_positive(c); c<1 || throw(ArgumentError("resolvent pole must lie in [0,1).")); PositiveResolvent(one(c),c))
positive_resolvent(scale::Real,pole::Real) = (_positive(scale); _positive(pole); pole<1 || throw(ArgumentError("resolvent pole must lie in [0,1).")); T=promote_type(typeof(scale),typeof(pole)); PositiveResolvent(T(scale),T(pole)))

positive_sum(xs::PositiveLikelihood...) = PositiveSum(collect(xs))
positive_product(xs::PositiveLikelihood...) = PositiveProduct(collect(xs))

"""Distinct primary representation for nonnegative forward likelihoods.

`normalized` records whether the expression is a probability PGF. Likelihood
expressions generally are unnormalised and must not be treated as PGFs.
"""
struct PositiveForwardLikelihood
    expression::PositiveLikelihood
    normalized::Bool
    logscale::Float64
    function PositiveForwardLikelihood(expression::PositiveLikelihood; normalized::Bool=false, logscale::Real=0.0)
        isfinite(logscale) || throw(ArgumentError("logscale must be finite."))
        new(expression, normalized, Float64(logscale))
    end
end

positive_forward(f::PositiveLikelihood; normalized::Bool=false) = PositiveForwardLikelihood(f; normalized)
positive_forward(tr::LFTransition; normalized::Bool=false) = positive_forward(
    positive_sum(positive_constant(tr.ξ),positive_product(positive_constant(tr.β),positive_monomial(1.0,1),positive_resolvent(1.0,tr.η))); normalized)
positive_value(f::PositiveForwardLikelihood,z::Number) = positive_value(f.expression,z)*exp(f.logscale)
positive_coefficient(f::PositiveForwardLikelihood,n::Integer) = positive_coefficient(f.expression,n)*exp(f.logscale)
positive_derivative(f::PositiveForwardLikelihood,z::Number,order::Integer=1) = positive_derivative(f.expression,z,order)*exp(f.logscale)

"Rescale explicitly and retain the accumulated natural-log scale."
function positive_rescale(f::PositiveForwardLikelihood, scale::Real)
    isfinite(scale) && scale>0 || throw(ArgumentError("rescaling factor must be finite and positive."))
    return PositiveForwardLikelihood(f.expression; normalized=f.normalized, logscale=f.logscale+log(Float64(scale)))
end

function positive_apply_interval(f::PositiveForwardLikelihood, tr::LFTransition; genealogy_k::Integer=0)
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be non-negative."))
    ex=positive_lf_compose(f.expression,tr)
    genealogy_k>0 && (ex=positive_lf_derivative_power(ex,tr,genealogy_k))
    PositiveForwardLikelihood(ex; normalized=false, logscale=f.logscale)
end

function positive_apply_observation(f::PositiveForwardLikelihood, model::GeneralizedBDModel, obs; k::Integer=0)
    k>=0 || throw(ArgumentError("k must be non-negative."))
    ex=f.expression
    if obs.kind==:occurrence
        mech=_observation_mechanism(model,obs)
        source=get(obs.options,:source,:both); source in (:both,:hidden,:reconstructed) || throw(ArgumentError("unsupported occurrence source."))
        status=get(obs.options,:removal,:unknown); status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status."))
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        rate=mechanism_rate(mech,obs.time)
        # In the complementary occurrence convention, offspring 0 is removal
        # and offspring 1 is retention. These event classes directly encode r
        # and (1-r); offspring 2 is a demographic branching event, not a
        # complementary sampling outcome.
        removed=zero(Float64); retained=zero(Float64)
        for o in mech.outcomes
            mark!==nothing && o.marks[mark]==0 && continue
            o.offspring in (0,1) || throw(ArgumentError("complementary occurrence requires offspring-0 removal and offspring-1 retention outcomes."))
            if o.offspring==0
                _matches_removal(status,true) && (removed += o.probability)
            else
                _matches_removal(status,false) && (retained += o.probability)
            end
        end
        hidden=source in (:both,:hidden) ? positive_product(
            positive_sum(positive_constant(removed),positive_product(positive_constant(retained),positive_monomial(1.0,1))),
            positive_differentiate(ex)) : positive_constant(0.0)
        reconstructed=source in (:both,:reconstructed) ? positive_product(positive_constant(k*retained),ex) : positive_constant(0.0)
        ex=positive_product(positive_constant(rate),positive_sum(hidden,reconstructed))
    elseif obs.kind in (:count,:survey,:unrecorded_survey,:presence,:absence)
        p=Float64(get(obs.options,:detection,1.0)); r=Float64(get(obs.options,:removal_probability,0.0))
        if obs.kind==:presence || obs.kind==:absence
            obs.value isa Bool || throw(ArgumentError("presence/absence requires a Boolean value."))
            present=obs.kind==:presence ? obs.value : !obs.value
            out=PositiveSum(PositiveLikelihood[])
            # Subtraction-free R24 identity currently established for each resolvent factor.
            ex isa PositiveResolvent || throw(ArgumentError("positive presence closure currently requires a single resolvent expression; use the signed rational fallback."))
            out=positive_presence_update(ex,p,r)
            present || throw(ArgumentError("positive absence closure for a general likelihood is not implemented; use the signed rational fallback."))
            ex=out
        elseif obs.kind in (:count,:survey,:unrecorded_survey)
            p==1 || throw(ArgumentError("positive scheduled count closure currently requires perfect detection."))
            lo=get(obs.options,:lower,obs.value); hi=get(obs.options,:upper,obs.value)
            lo isa Integer && hi isa Integer && 0<=lo<=hi || throw(ArgumentError("finite count bounds required."))
            dknown=get(obs.options,:removed_count,nothing)
            get(obs.options,:removal,:unknown)==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count."))
            # Enumerate detected and removed counts from each population coefficient,
            # then rebuild a nonnegative polynomial on the post-survey population.
            degree=max(hi,lo)+(dknown===nothing ? ceil(Int,max(positive_size(ex),1)) : Int(dknown))
            coeff=zeros(Float64,degree+1)
            nmax=degree
            for n in 0:nmax
                a=positive_coefficient(ex,n)
                for y in lo:min(hi,n), d in 0:y
                    dknown!==nothing && d!=dknown && continue
                    prob=binomial(n,y)*(1-r)^y*r^(n-y)*binomial(y,d)*r^d*(1-r)^(y-d)
                    coeff[n-d+1]+=a*prob
                end
            end
            ex=positive_sum((positive_monomial(coeff[j+1],j) for j in eachindex(coeff) if coeff[j+1]>0)...)
        end
    elseif obs.kind in (:branching,:tip,:ancestor,:terminal)
        throw(ArgumentError("genealogical event operators require explicit LF event parameters; apply the finite-state reference operator or a rational fallback."))
    else
        throw(ArgumentError("unsupported observation kind $(obs.kind)."))
    end
    PositiveForwardLikelihood(ex; normalized=false, logscale=f.logscale)
end
Base.:+(x::PositiveLikelihood,y::PositiveLikelihood)=positive_sum(x,y)
Base.:*(x::PositiveLikelihood,y::PositiveLikelihood)=positive_product(x,y)

function positive_value(f::PositiveLikelihood,z::Number)
    f isa PositiveConstant && return f.value
    f isa PositiveMonomial && return f.coefficient*z^f.power
    f isa PositiveResolvent && return f.coefficient/(1-f.pole*z)
    f isa PositiveSum && return sum(positive_value(x,z) for x in f.terms;init=zero(z))
    f isa PositiveProduct && return prod(positive_value(x,z) for x in f.factors;init=one(z))
    error("unknown positive node")
end

function positive_coefficient(f::PositiveLikelihood,n::Integer)
    n>=0 || throw(ArgumentError("coefficient order must be non-negative."))
    f isa PositiveConstant && return n==0 ? f.value : zero(f.value)
    f isa PositiveMonomial && return n==f.power ? f.coefficient : zero(f.coefficient)
    f isa PositiveResolvent && return f.coefficient*f.pole^n
    if f isa PositiveSum; return sum(positive_coefficient(x,n) for x in f.terms;init=0.0); end
    if f isa PositiveProduct
        out=[one(Float64);zeros(Float64,n)]
        for x in f.factors
            b=[positive_coefficient(x,j) for j in 0:n]; c=zeros(Float64,n+1)
            for i in 0:n,j in 0:n-i; c[i+j+1]+=out[i+1]*b[j+1]; end
            out=c
        end
        return out[n+1]
    end
    error("unknown positive node")
end

function positive_derivative(f::PositiveLikelihood,z::Number,order::Integer=1)
    order>=0 || throw(ArgumentError("derivative order must be non-negative."))
    return positive_value(positive_differentiate(f,order),z)
end

function positive_differentiate(f::PositiveLikelihood,order::Integer=1)
    order>=0 || throw(ArgumentError("derivative order must be non-negative."))
    order==0 && return f
    f isa PositiveConstant && return positive_constant(zero(f.value))
    if f isa PositiveMonomial
        order>f.power && return positive_constant(zero(f.coefficient))
        c=f.coefficient*factorial(big(f.power))/factorial(big(f.power-order))
        return positive_monomial(c,f.power-order)
    end
    if f isa PositiveResolvent
        return positive_product(positive_constant(f.coefficient*factorial(big(order))*f.pole^order),
                                _resolvent_power(positive_resolvent(1,f.pole),order+1))
    end
    f isa PositiveSum && return positive_sum((positive_differentiate(x,order) for x in f.terms)...)
    if f isa PositiveProduct
        order==1 && return positive_sum((positive_product(positive_differentiate(f.factors[i]),
                (f.factors[j] for j in eachindex(f.factors) if j!=i)...) for i in eachindex(f.factors))...)
        return positive_differentiate(positive_differentiate(f),order-1)
    end
    error("unknown positive node")
end

function _positive_map(f::PositiveLikelihood,a::Real,b::Real)
    _positive(a); _positive(b)
    f isa PositiveConstant && return positive_constant(f.value)
    if f isa PositiveMonomial
        return positive_sum((positive_monomial(f.coefficient*binomial(f.power,j)*a^(f.power-j)*b^j,j)
                             for j in 0:f.power)...)
    end
    if f isa PositiveResolvent
        den=1-f.pole*a
        den>0 || throw(DomainError(den,"affine composition crosses a resolvent pole."))
        return positive_product(positive_constant(f.coefficient/den),positive_resolvent(f.pole*b/den))
    end
    f isa PositiveSum && return positive_sum((_positive_map(x,a,b) for x in f.terms)...)
    f isa PositiveProduct && return positive_product((_positive_map(x,a,b) for x in f.factors)...)
end

"Compose a positive expression with an affine map `a+b*z`."
positive_affine_compose(f::PositiveLikelihood,a::Real,b::Real)=_positive_map(f,a,b)

"Compose `1/(1-b*g(z))` for an admissible LF PGF using the R24 identity."
function positive_lf_compose(f::PositiveLikelihood,tr::LFTransition)
    tr.ξ>=0 && tr.β>=0 && tr.η>=0 || throw(DomainError(tr,"R24 requires non-negative LF parameters."))
    f isa PositiveConstant && return positive_constant(f.value)
    if f isa PositiveMonomial
        g=positive_sum(positive_constant(tr.ξ),positive_product(positive_constant(tr.β),positive_monomial(1,1),positive_resolvent(1,tr.η)))
        return positive_product(positive_constant(f.coefficient),(positive_lf_compose(g,tr) for _ in 1:f.power)...)
    end
    f isa PositiveSum && return positive_sum((positive_lf_compose(x,tr) for x in f.terms)...)
    f isa PositiveProduct && return positive_product((positive_lf_compose(x,tr) for x in f.factors)...)
    f isa PositiveResolvent || throw(ArgumentError("unsupported positive expression node."))
    b=f.pole; den=1-b*tr.ξ
    den>0 || throw(DomainError(den,"R24 resolvent normalization is not positive."))
    affine=positive_product(positive_constant(1/den),positive_sum(positive_constant(1),
        positive_product(positive_constant(b*tr.β/den),positive_monomial(1,1),
                         positive_resolvent(1,tr.η+b*tr.β/den))))
    positive_product(positive_constant(f.coefficient),affine)
end

"Multiply by `g'(z)^k` while preserving a resolvent factor."
function positive_lf_derivative_power(f::PositiveLikelihood,tr::LFTransition,k::Integer)
    k>=0 || throw(ArgumentError("derivative power must be non-negative."))
    tr.β>=0 && tr.η>=0 || throw(DomainError(tr,"positive derivative requires β,η ≥ 0."))
    positive_product(f,positive_constant(tr.β^k),_resolvent_power(positive_resolvent(1,tr.η),2k))
end
function _resolvent_power(x::PositiveResolvent,k::Int)
    k==0 && return positive_constant(one(x.coefficient))
    positive_product((x for _ in 1:k)...)
end

"Subtraction-free presence update for `cA*H(A)-cB*H(B)` for a positive resolvent."
function positive_presence_update(f::PositiveResolvent,p::Real,r::Real)
    0<=p<=1 && 0<=r<=1 || throw(ArgumentError("detection and removal probabilities must be in [0,1]."))
    A=(p*r,1-p*r); B=(0,1-p)
    ca=1-p*r; cb=1-p
    hA=positive_affine_compose(f,A...); hB=positive_affine_compose(f,B...)
    # cA H(A)-cB H(B)=(cA-cB)H(B)+cA(H(A)-H(B));
    # for H(z)=c/(1-bz), H(A)-H(B)=c*b*(A-B)/((1-bA)(1-bB)).
    delta=positive_sum(positive_constant(A[1]-B[1]),positive_monomial(A[2]-B[2],1))
    positive_sum(positive_product(positive_constant(ca-cb),hB),
                 positive_product(positive_constant(ca*f.coefficient*f.pole),delta,
                                  positive_affine_compose(positive_resolvent(1,f.pole),A...),
                                  positive_affine_compose(positive_resolvent(1,f.pole),B...)))
end

positive_size(f::PositiveConstant)=1
positive_size(f::PositiveMonomial)=1
positive_size(f::PositiveResolvent)=1
positive_size(f::PositiveSum)=1+sum(positive_size,f.terms)
positive_size(f::PositiveProduct)=1+sum(positive_size,f.factors)
