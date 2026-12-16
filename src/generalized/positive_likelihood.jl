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

function positive_sum(xs::PositiveLikelihood...)
    terms=PositiveLikelihood[x for x in xs if !(x isa PositiveConstant && iszero(x.value))]
    isempty(terms) && return positive_constant(0.0)
    length(terms)==1 && return only(terms)
    PositiveSum(terms)
end
function positive_product(xs::PositiveLikelihood...)
    any(x->x isa PositiveConstant && iszero(x.value),xs) && return positive_constant(0.0)
    factors=PositiveLikelihood[x for x in xs if !(x isa PositiveConstant && isone(x.value))]
    isempty(factors) && return positive_constant(1.0)
    length(factors)==1 && return only(factors)
    PositiveProduct(factors)
end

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
_positive_lf_expression(tr::LFTransition)=positive_sum(positive_constant(tr.ξ),
    positive_product(positive_constant(tr.β),positive_monomial(1.0,1),positive_resolvent(1.0,tr.η)))
positive_forward(tr::LFTransition; normalized::Bool=false) = positive_forward(_positive_lf_expression(tr); normalized)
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


function _genealogy_interval_quadratic(model::GeneralizedBDModel,t::Real,genealogy_mechanisms)
    names=isempty(genealogy_mechanisms) ? _genealogy_role_names(model,Symbol[]) : Symbol.(genealogy_mechanisms)
    length(unique(names))==length(names) || throw(ArgumentError("genealogy_mechanisms contains duplicates."))
    all(n->count(m->m.name==n,model.mechanisms)==1,names) || throw(ArgumentError("genealogy_mechanisms contains an unknown or ambiguous mechanism."))
    selected=Set(names); λ=0.0; μ=0.0; γ=0.0
    for mech in model.mechanisms
        a=Float64(mechanism_rate(mech,t)); γ+=a
        mech.name in selected && continue
        λ+=a*sum(Float64(o.probability) for o in mech.outcomes if o.offspring==2;init=0.0)
        μ+=a*sum(Float64(o.probability) for o in mech.outcomes if o.offspring==0;init=0.0)
    end
    return (λ,-γ,μ)
end

function _genealogy_interval_transition(model,s,t,genealogy_mechanisms;reltol=1e-10,abstol=1e-12,kwargs...)
    T=Float64
    t==s && return LFTransition(0.0,1.0,0.0)
    cuts=_rate_cuts(model,Float64(s),Float64(t))
    out=LFTransition(0.0,1.0,0.0)
    for j in 1:length(cuts)-1
        a,b=cuts[j],cuts[j+1]
        constant=all(m->m.rate isa Real,model.mechanisms)
        coeff(time)=_genealogy_interval_quadratic(model,time,genealogy_mechanisms)
        rhs! = (du,u,ctx,time)->begin
            θ₂,θ₁,θ₀=ctx(time); ξ,β,η=u
            du[1]=θ₀*β
            du[2]=(θ₁+2θ₀*η)*β
            du[3]=θ₂+θ₁*η+θ₀*η^2
            nothing
        end
        piece=if constant
            θ₂,θ₁,θ₀=coeff((a+b)/2)
            B=T[θ₁ θ₀;-θ₂ 0.0]
            _lf_from_projective(exp((b-a)*B))
        else
            prob=ODEProblem(rhs!,T[0,1,0],(a,b),coeff)
            sol=solve(prob,Tsit5();reltol,abstol,kwargs...)
            occursin("Success",string(sol.retcode)) || throw(ErrorException("genealogy LF interval solve failed: $(sol.retcode)"))
            all(isfinite,sol.u[end]) || throw(ErrorException("genealogy LF interval solve returned non-finite parameters."))
            LFTransition(sol.u[end]...)
        end
        out=compose_transitions(out,piece)
    end
    return out
end

"""Propagate a positive forward PGF across a model interval.

`genealogy=false` marginalizes all event mechanisms. With `genealogy=true`,
the selected genealogy mechanisms are killed in the interval hazard while
unselected mechanisms supply compatible hidden births/deaths, matching the
independent finite-state interval convention. `genealogy=true,k=0` therefore
means an observed empty genealogy; `genealogy=false,k=0` means missing genealogy.
"""
function positive_apply_interval(f::PositiveForwardLikelihood,model::GeneralizedBDModel,s::Real,t::Real;
        genealogy::Bool=false,genealogy_k::Integer=0,genealogy_mechanisms=Symbol[],reltol=1e-10,abstol=1e-12,kwargs...)
    isfinite(s)&&isfinite(t)&&t>=s || throw(ArgumentError("interval requires finite s ≤ t."))
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be non-negative."))
    !genealogy && genealogy_k!=0 && throw(ArgumentError("positive reconstructed count requires genealogy=true."))
    tr=genealogy ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms;reltol,abstol,kwargs...) :
        transition_piecewise(model,s,t;markers=ones(model.nmarks),reltol,abstol,kwargs...)
    positive_apply_interval(f,tr;genealogy_k=genealogy ? genealogy_k : 0)
end

function positive_apply_observation(f::PositiveForwardLikelihood, model::GeneralizedBDModel, obs; k::Integer=0)
    k>=0 || throw(ArgumentError("k must be non-negative."))
    ex=f.expression
    if obs.kind==:demographic
        weights=_recorded_demographic_weights(model,obs,k)
        derivative=positive_differentiate(ex)
        ex=positive_sum((positive_product(positive_constant(rate),
            positive_monomial(1.0,offspring),derivative) for (offspring,rate) in weights)...)
    elseif obs.kind==:occurrence
        mech=_observation_mechanism(model,obs)
        source=get(obs.options,:source,:both); source in (:both,:hidden,:reconstructed) || throw(ArgumentError("unsupported occurrence source."))
        status=get(obs.options,:removal,:unknown); status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status."))
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("invalid mark index"))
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
    elseif obs.kind==:threshold
        h=get(obs.options,:threshold,obs.value)
        h isa Integer && h>=0 || throw(ArgumentError("threshold must be a nonnegative integer"))
        removal=get(obs.options,:removal,:unknown); d=get(obs.options,:removed_count,nothing)
        removal in (:unknown,:known) && (removal!=:known || d!==nothing) &&
            (d===nothing || (d isa Integer && d>=0)) || throw(ArgumentError("invalid known removal"))
        p=Float64(get(obs.options,:detection,1.0)); r=Float64(get(obs.options,:removal_probability,0.0))
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey probabilities"))
        ex=d===nothing ? _positive_threshold_update(ex,p,r,k,Int(h)) :
            _positive_threshold_known_removal(ex,p,r,k,Int(h),Int(d))
    elseif obs.kind in (:count,:survey,:unrecorded_survey,:presence,:absence)
        p=Float64(get(obs.options,:detection,1.0)); r=Float64(get(obs.options,:removal_probability,0.0))
        isfinite(p) && 0<=p<=1 && isfinite(r) && 0<=r<=1 || throw(ArgumentError("invalid survey detection or removal probability"))
        removal=get(obs.options,:removal,:unknown)
        removal in (:unknown,:known) || throw(ArgumentError("invalid survey removal status"))
        dknown=get(obs.options,:removed_count,nothing)
        dknown!==nothing && (!(dknown isa Integer)||dknown<0) && throw(ArgumentError("removed_count must be non-negative"))
        if obs.kind in (:presence,:absence,:survey,:unrecorded_survey) &&
                (removal==:known || dknown!==nothing)
            removal==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count"))
            ex=_positive_known_removal_update(ex,p,r,k,Int(something(dknown,0)),obs.kind,
                obs.kind==:presence ? Bool(obs.value) : nothing)
            return PositiveForwardLikelihood(ex;normalized=false,logscale=f.logscale)
        elseif obs.kind!=:count && (removal==:known || dknown!==nothing)
            throw(ArgumentError("known removals are supported only for count, presence, absence and unconditional survey observations"))
        end
        if obs.kind==:presence
            ex=Bool(obs.value) ? _positive_presence_update(ex,p,r,k) :
                positive_product(positive_constant((1-p)^k),positive_affine_compose(ex,0.0,1-p))
        elseif obs.kind==:absence
            ex=positive_product(positive_constant((1-p)^k),positive_affine_compose(ex,0.0,1-p))
        elseif obs.kind==:count
            lo=get(obs.options,:lower,obs.value); hi=get(obs.options,:upper,obs.value)
            lo isa Integer && hi isa Integer && 0<=lo<=hi || throw(ArgumentError("finite count bounds required."))
            dknown=get(obs.options,:removed_count,nothing)
            get(obs.options,:removal,:unknown)==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count."))
            dknown!==nothing && (!(dknown isa Integer)||dknown<0) && throw(ArgumentError("removed_count must be non-negative."))
            ex=positive_sum((_positive_count_update(ex,y,p,r,k;removed_count=dknown) for y in lo:hi)...)
        elseif obs.kind in (:survey,:unrecorded_survey)
            ex=positive_product(positive_constant((1-p*r)^k),positive_affine_compose(ex,p*r,1-p*r))
        end
    elseif obs.kind in (:branching,:tip,:ancestor,:terminal)
        ratevalue(key)=begin
            raw=get(obs.options,key,NaN)
            value=raw isa Real ? raw : applicable(raw,obs.time) ? raw(obs.time) : NaN
            isfinite(value)&&value>=0 || throw(ArgumentError("$key must evaluate to a finite non-negative rate."))
            Float64(value)
        end
        if obs.kind==:branching
            k>0 || (ex=positive_constant(0.0))
            k>0 && (ex=positive_product(positive_constant(ratevalue(:branching_rate)),ex))
        elseif obs.kind==:tip
            ψ=ratevalue(:sampling_rate); r=Float64(get(obs.options,:removal_probability,0.0))
            status=get(obs.options,:removal,:unknown)
            0<=r<=1 || throw(ArgumentError("removal_probability must lie in [0,1]."))
            status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid tip removal status."))
            removed=_matches_removal(status,true) ? positive_product(positive_constant(ψ*r),ex) : positive_constant(0.0)
            retained=_matches_removal(status,false) ? positive_product(positive_constant(ψ*(1-r)),positive_monomial(1.0,1),ex) : positive_constant(0.0)
            ex=k==0 ? positive_constant(0.0) : positive_sum(removed,retained)
        elseif obs.kind==:ancestor
            ψ=ratevalue(:sampling_rate); r=Float64(get(obs.options,:removal_probability,0.0))
            0<=r<=1 || throw(ArgumentError("removal_probability must lie in [0,1]."))
            ex=positive_product(positive_constant(k*ψ*(1-r)),ex)
        else
            ρ=Float64(get(obs.options,:sampling_probability,NaN))
            isfinite(ρ)&&0<=ρ<=1 || throw(ArgumentError("sampling_probability must lie in [0,1]."))
            ex=positive_product(positive_constant(ρ^k),positive_affine_compose(ex,0.0,1-ρ))
        end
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
    _positive_taylor(f,0.0,n,IdDict())[n+1]
end

function _positive_taylor(f::PositiveLikelihood,z::Number,n::Integer,cache::IdDict)
    haskey(cache,f) && return cache[f]
    T=typeof(float(z)); out=zeros(T,n+1)
    if f isa PositiveConstant
        out[1]=f.value
    elseif f isa PositiveMonomial
        for j in 0:min(n,f.power)
            out[j+1]=f.coefficient*binomial(big(f.power),j)*z^(f.power-j)
        end
    elseif f isa PositiveResolvent
        d=1-f.pole*z
        iszero(d) && throw(DomainError(d,"positive resolvent pole"))
        for j in 0:n; out[j+1]=f.coefficient*f.pole^j/d^(j+1); end
    elseif f isa PositiveSum
        for term in f.terms; out .+= _positive_taylor(term,z,n,cache); end
    elseif f isa PositiveProduct
        out[1]=one(T)
        for factor in f.factors
            coeff=_positive_taylor(factor,z,n,cache); next=zeros(T,n+1)
            for i in 0:n, j in 0:n-i; next[i+j+1]+=out[i+1]*coeff[j+1]; end
            out=next
        end
    else
        error("unknown positive node")
    end
    cache[f]=out
    out
end
function positive_derivative(f::PositiveLikelihood,z::Number,order::Integer=1)
    order>=0 || throw(ArgumentError("derivative order must be non-negative."))
    _positive_taylor(f,z,order,IdDict())[order+1]*factorial(big(order))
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

function _threshold_convolve(a,b,h)
    out=PositiveLikelihood[positive_constant(0.0) for _ in 0:h]
    for i in 0:h,j in 0:h
        k=min(h,i+j)
        out[k+1]=positive_sum(out[k+1],positive_product(a[i+1],b[j+1]))
    end
    out
end
function _threshold_power(a,n,h)
    out=PositiveLikelihood[positive_constant(i==0 ? 1.0 : 0.0) for i in 0:h]
    base=a
    while n>0
        isodd(n) && (out=_threshold_convolve(out,base,h))
        n>>=1
        n>0 && (base=_threshold_convolve(base,base,h))
    end
    out
end

# Detection-count coefficients with the last bucket saturated at h.
function _threshold_buckets(f::PositiveLikelihood,p,r,h)
    zeroes()=PositiveLikelihood[positive_constant(0.0) for _ in 0:h]
    if f isa PositiveConstant
        out=zeroes(); out[1]=positive_constant(f.value); return out
    elseif f isa PositiveMonomial
        one=zeroes()
        one[1]=positive_monomial(1-p,1)
        detected=positive_sum(positive_constant(p*r),positive_monomial(p*(1-r),1))
        one[min(h,1)+1]=positive_sum(one[min(h,1)+1],detected)
        return PositiveLikelihood[positive_product(positive_constant(f.coefficient),v)
            for v in _threshold_power(one,f.power,h)]
    elseif f isa PositiveResolvent
        b=f.pole
        A=positive_sum(positive_constant(b*p*r),positive_monomial(b*p*(1-r),1))
        D=positive_resolvent(1.0,b*(1-p))
        den=1-b*p*r
        tail=positive_resolvent(inv(den),b*(1-p*r)/den)
        out=zeroes()
        for q in 0:h-1
            out[q+1]=positive_product(positive_constant(f.coefficient),_pm_expr_power(A,q),
                _resolvent_power(D,q+1))
        end
        out[h+1]=positive_product(positive_constant(f.coefficient),_pm_expr_power(A,h),
            _resolvent_power(D,h),tail)
        return out
    elseif f isa PositiveSum
        out=zeroes()
        for term in f.terms
            v=_threshold_buckets(term,p,r,h)
            out=PositiveLikelihood[positive_sum(out[j],v[j]) for j in eachindex(out)]
        end
        return out
    elseif f isa PositiveProduct
        out=zeroes(); out[1]=positive_constant(1.0)
        for factor in f.factors
            out=_threshold_convolve(out,_threshold_buckets(factor,p,r,h),h)
        end
        return out
    end
    error("unknown positive likelihood")
end

function _positive_threshold_update(f,p,r,k,h)
    h==0 && return positive_product(positive_constant((1-p*r)^k),positive_affine_compose(f,p*r,1-p*r))
    rec=PositiveLikelihood[positive_constant(0.0) for _ in 0:h]
    rec[1]=positive_constant(1-p); rec[2]=positive_constant(p*(1-r))
    combined=_threshold_convolve(_threshold_power(rec,k,h),_threshold_buckets(f,p,r,h),h)
    combined[end]
end

function _positive_threshold_known_removal(f,p,r,k,h,d)
    a=p*r; b=1-a
    derivative=positive_differentiate(f,d)
    factor=BigFloat(a)^d/factorial(big(d))
    if b==0
        d>=h || return positive_constant(0.0)
        return positive_constant(factor*positive_value(derivative,big(0.0))*BigFloat(1-p)^k)
    end
    remaining=positive_affine_compose(derivative,0.0,b)
    positive_product(positive_constant(factor*BigFloat(b)^k),
        _positive_threshold_update(remaining,p*(1-r)/b,0.0,k,max(0,h-d)))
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

function _positive_affine_difference(f::PositiveConstant,a,b)
    positive_constant(zero(f.value))
end
function _positive_affine_difference(f::PositiveMonomial,a,b)
    n=f.power
    n==0 && return positive_constant(zero(f.coefficient))
    delta=positive_sum(positive_constant(a[1]-b[1]),positive_monomial(a[2]-b[2],1))
    quotient=positive_sum((positive_product(positive_affine_compose(positive_monomial(1.0,n-1-j),a...),
        positive_affine_compose(positive_monomial(1.0,j),b...)) for j in 0:n-1)...)
    positive_product(positive_constant(f.coefficient),delta,quotient)
end
function _positive_affine_difference(f::PositiveResolvent,a,b)
    delta=positive_sum(positive_constant(a[1]-b[1]),positive_monomial(a[2]-b[2],1))
    positive_product(positive_constant(f.coefficient*f.pole),delta,
        positive_affine_compose(positive_resolvent(1.0,f.pole),a...),
        positive_affine_compose(positive_resolvent(1.0,f.pole),b...))
end
function _positive_affine_difference(f::PositiveSum,a,b)
    positive_sum((_positive_affine_difference(x,a,b) for x in f.terms)...)
end
function _positive_affine_difference(f::PositiveProduct,a,b)
    n=length(f.factors)
    positive_sum((positive_product(_positive_affine_difference(f.factors[i],a,b),
        (_positive_map(f.factors[j],a...) for j in 1:i-1)...,
        (_positive_map(f.factors[j],b...) for j in i+1:n)...) for i in 1:n)...)
end

function _positive_presence_update(f::PositiveLikelihood,p,r,k::Integer=0)
    0<=p<=1 && 0<=r<=1 || throw(ArgumentError("detection and removal probabilities must lie in [0,1]."))
    A=(p*r,1-p*r); B=(0.0,1-p); ca=(1-p*r)^k; cb=(1-p)^k
    positive_sum(positive_product(positive_constant(ca-cb),positive_affine_compose(f,B...)),
        positive_product(positive_constant(ca),_positive_affine_difference(f,A,B)))
end

function _positive_known_removal_update(f::PositiveLikelihood,p::Real,r::Real,k::Integer,d::Integer,
        kind::Symbol,present)
    d>=0 || throw(ArgumentError("removed_count must be non-negative"))
    a=Float64(p*r); b=1-a; b0=1-Float64(p)
    ca=b^k; cb=b0^k
    if kind in (:survey,:unrecorded_survey) || (kind==:presence && present && d>0)
        return positive_product(positive_constant(ca*a^d/factorial(big(d))),
            positive_affine_compose(positive_differentiate(f,d),0.0,b))
    elseif kind==:presence && present && d==0
        return positive_sum(
            positive_product(positive_constant(ca-cb),positive_affine_compose(f,0.0,b0)),
            positive_product(positive_constant(ca),_positive_affine_difference(f,(0.0,b),(0.0,b0))))
    elseif (kind==:absence || (kind==:presence && !present)) && d==0
        return positive_product(positive_constant(cb),positive_affine_compose(f,0.0,b0))
    end
    positive_constant(0.0)
end

function _positive_count_update(f::PositiveLikelihood,y::Integer,p::Real,r::Real,k::Integer;removed_count=nothing)
    y>=0 || throw(ArgumentError("observed count must be non-negative."))
    0<=p<=1 && 0<=r<=1 || throw(ArgumentError("detection and removal probabilities must lie in [0,1]."))
    terms=PositiveLikelihood[]
    for j in 0:min(k,y)
        q=y-j
        rec=binomial(k,j)*(1-p)^(k-j)*(p*(1-r))^j
        dvalues=removed_count===nothing ? (0:q) : (Int(removed_count):Int(removed_count))
        for d in dvalues
            d<=q || continue
            hidden=binomial(q,d)*r^d*(1-r)^(q-d)*p^q
            post=positive_product(positive_monomial(1.0,q-d),
                positive_affine_compose(positive_differentiate(f,q),0.0,1-p),
                positive_constant(rec*hidden/factorial(q)))
            push!(terms,post)
        end
    end
    positive_sum(terms...)
end

"Compose a positive expression with an affine map `a+b*z`."
positive_affine_compose(f::PositiveLikelihood,a::Real,b::Real)=_positive_map(f,a,b)

"Compose `1/(1-b*g(z))` for an admissible LF PGF using the R24 identity."
function positive_lf_compose(f::PositiveLikelihood,tr::LFTransition)
    tr.ξ>=0 && tr.β>=0 && tr.η>=0 || throw(DomainError(tr,"R24 requires non-negative LF parameters."))
    f isa PositiveConstant && return positive_constant(f.value)
    if f isa PositiveMonomial
        g=_positive_lf_expression(tr)
        return positive_product(positive_constant(f.coefficient),(g for _ in 1:f.power)...)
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

function _positive_metrics(f::PositiveLikelihood)
    f isa PositiveConstant && return (nodes=1,depth=1,resolvents=Dict{Any,Int}())
    f isa PositiveMonomial && return (nodes=1,depth=1,resolvents=Dict{Any,Int}())
    if f isa PositiveResolvent
        return (nodes=1,depth=1,resolvents=Dict((f.coefficient,f.pole)=>1))
    end
    children=f isa PositiveSum ? f.terms : f.factors
    metrics=_positive_metrics.(children)
    counts=Dict{Any,Int}()
    for m in metrics, (key,n) in m.resolvents
        counts[key]=get(counts,key,0)+n
    end
    (nodes=1+sum(m.nodes for m in metrics),depth=1+maximum((m.depth for m in metrics);init=0),resolvents=counts)
end

"Expression-graph size, depth, and repeated resolvent multiplicity diagnostics."
function positive_diagnostics(f::PositiveForwardLikelihood)
    m=_positive_metrics(f.expression)
    (expression_nodes=m.nodes,expression_depth=m.depth,
     distinct_resolvent_factors=length(m.resolvents),
     maximum_resolvent_multiplicity=maximum(values(m.resolvents);init=0),
     logscale=f.logscale,normalized=f.normalized)
end

# Finite marker algebra whose coefficients remain rational PGFs in population z.
struct PositiveMarkerMessage
    coefficients::Dict{Tuple,PositiveForwardLikelihood}
    bounds::Tuple
    logscale::Float64
end

function positive_marker_message(f::PositiveForwardLikelihood, bounds::Tuple)
    all(x->x isa Integer && x>=0,bounds) || throw(ArgumentError("marker bounds must be nonnegative integers"))
    PositiveMarkerMessage(Dict(ntuple(_->0,length(bounds))=>f),bounds,0.0)
end

function _marker_add(a::Tuple,b::Tuple,bounds::Tuple)
    c=ntuple(i->a[i]+b[i],length(bounds))
    all(i->c[i]<=bounds[i],eachindex(bounds)) ? c : nothing
end

# Marker coefficients carry their own scales; logscale is a common outer factor.
function _marker_scaled_sum(a::PositiveForwardLikelihood, b::PositiveForwardLikelihood)
    scale=max(a.logscale,b.logscale)
    PositiveForwardLikelihood(positive_sum(
        positive_product(positive_constant(exp(BigFloat(a.logscale)-BigFloat(scale))),a.expression),
        positive_product(positive_constant(exp(BigFloat(b.logscale)-BigFloat(scale))),b.expression)); logscale=scale)
end
_marker_shift(f::PositiveForwardLikelihood, s::Real) = PositiveForwardLikelihood(f.expression; logscale=f.logscale+s)

"Truncated multivariate convolution of rational-PGF marker messages."
function positive_marker_convolve(a::PositiveMarkerMessage,b::PositiveMarkerMessage)
    a.bounds==b.bounds || throw(ArgumentError("marker bounds differ"))
    out=Dict{Tuple,PositiveForwardLikelihood}()
    for (i,x) in a.coefficients,(j,y) in b.coefficients
        k=_marker_add(i,j,a.bounds); k===nothing && continue
        term=PositiveForwardLikelihood(positive_product(x.expression,y.expression);logscale=x.logscale+y.logscale)
        if haskey(out,k)
            out[k]=_marker_scaled_sum(out[k],term)
        else
            out[k]=term
        end
    end
    PositiveMarkerMessage(out,a.bounds,a.logscale+b.logscale)
end

"Extract a reported marker coefficient, eliminating that active marker."
function positive_marker_extract(a::PositiveMarkerMessage, dim::Integer, count::Integer)
    1<=dim<=length(a.bounds) || throw(ArgumentError("invalid marker dimension"))
    0<=count<=a.bounds[dim] || throw(ArgumentError("extracted count is outside marker bounds"))
    out=Dict{Tuple,PositiveForwardLikelihood}()
    for (idx,f) in a.coefficients
        idx[dim]==count || continue
        key=Tuple(idx[j] for j in eachindex(idx) if j!=dim)
        out[key]=haskey(out,key) ? _marker_scaled_sum(out[key],f) : f
    end
    PositiveMarkerMessage(out,Tuple(a.bounds[j] for j in eachindex(a.bounds) if j!=dim),a.logscale)
end

"Activate one bounded count coordinate, initialized at accumulated count zero."
function positive_marker_activate(a::PositiveMarkerMessage,bound::Integer)
    0<=bound<=typemax(Int) || throw(ArgumentError("marker bound must be a nonnegative Int"))
    out=Dict{Tuple,PositiveForwardLikelihood}((index...,0)=>f for (index,f) in a.coefficients)
    PositiveMarkerMessage(out,(a.bounds...,Int(bound)),a.logscale)
end

function positive_marker_value(a::PositiveMarkerMessage,z::Real,idx::Tuple)
    f=get(a.coefficients,idx,nothing)
    f===nothing && return 0.0
    positive_value(f.expression,BigFloat(z))*exp(BigFloat(f.logscale)+BigFloat(a.logscale))
end

positive_marker_activate(f::PositiveForwardLikelihood,bounds::Tuple)=positive_marker_message(f,bounds)

"""Compose each population-PGF marker coefficient with an LF transition.

`genealogy_k` applies the fixed-lineage derivative factor `g'(z)^k` after
composition, matching the unmarked analytical forward interval operation.
Marker truncation is exact in the bounded coefficient algebra.
"""
function positive_marker_lf_compose(message::PositiveMarkerMessage,tr::LFTransition;genealogy_k::Integer=0)
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be nonnegative"))
    coefficients=Dict{Tuple,PositiveForwardLikelihood}()
    for (index,f) in message.coefficients
        # A scalar LFTransition has no marker coordinates. It can propagate
        # population PGFs independently in each existing marker cell, but it
        # cannot create marker increments; those require transition_marker_series.
        expr=positive_lf_compose(f.expression,tr)
        genealogy_k>0 && (expr=positive_lf_derivative_power(expr,tr,genealogy_k))
        coefficients[index]=PositiveForwardLikelihood(expr;logscale=f.logscale)
    end
    PositiveMarkerMessage(coefficients,message.bounds,message.logscale)
end

"""Extract a population coefficient from every marker coefficient."""
function positive_marker_population_coefficient(message::PositiveMarkerMessage,n::Integer)
    n>=0 || throw(ArgumentError("population coefficient index must be nonnegative"))
    PositiveMarkerMessage(Dict(index=>PositiveForwardLikelihood(
        positive_constant(positive_coefficient(f.expression,n));logscale=f.logscale)
        for (index,f) in message.coefficients),message.bounds,message.logscale)
end

"""Return a finite marker PMF coefficient at population index `n`.

The tuple index contains exact counts for all active markers. Missing tuples
have coefficient zero. The outer and per-coefficient scales are both included.
"""
function positive_marker_population_value(message::PositiveMarkerMessage,n::Integer,index::Tuple)
    n>=0 || throw(ArgumentError("population coefficient index must be nonnegative"))
    f=get(message.coefficients,index,nothing)
    f===nothing && return 0.0
    positive_coefficient(f.expression,n)*exp(f.logscale+message.logscale)
end

function _pm_add(a,b,bounds)
    c=ntuple(i->a[i]+b[i],length(bounds)); all(i->c[i]<=bounds[i],eachindex(bounds)) ? c : nothing
end
function _pm_sum(a::PositiveMarkerMessage,b::PositiveMarkerMessage)
    a.bounds==b.bounds || throw(ArgumentError("marker bounds differ"))
    scale=max(a.logscale,b.logscale)
    d=Dict{Tuple,PositiveForwardLikelihood}(k=>_marker_shift(v,a.logscale-scale) for (k,v) in a.coefficients)
    for (k,v) in b.coefficients
        term=_marker_shift(v,b.logscale-scale)
        d[k]=haskey(d,k) ? _marker_scaled_sum(d[k],term) : term
    end
    PositiveMarkerMessage(d,a.bounds,scale)
end
_pm_convolve(a::PositiveMarkerMessage,b::PositiveMarkerMessage) = positive_marker_convolve(a,b)
function _pm_power(a::PositiveMarkerMessage,n::Integer)
    out=positive_marker_message(positive_forward(positive_constant(1.0)),a.bounds); b=a; q=n
    while q>0; isodd(q)&&(out=_pm_convolve(out,b)); q>>=1; q>0&&(b=_pm_convolve(b,b)); end
    out
end

"Exact finite marker expansion of `(1-η(w)z)^(-exponent)` around its constant marker coefficient."
function positive_marker_resolvent(eta::PositiveMarkerMessage; D=sum(eta.bounds),exponent::Integer=1)
    exponent>=1 || throw(ArgumentError("resolvent power must be positive"))
    zeroidx=ntuple(_->0,length(eta.bounds)); η0=get(eta.coefficients,zeroidx,positive_forward(positive_constant(0.0)))
    delta=PositiveMarkerMessage(Dict(k=>v for (k,v) in eta.coefficients if k!=zeroidx),eta.bounds,eta.logscale)
    out=PositiveMarkerMessage(Dict{Tuple,PositiveForwardLikelihood}(),eta.bounds,0.0)
    for j in 0:D
        markerpower=_pm_power(delta,j)
        for (idx,p) in markerpower.coefficients
            η0.expression isa PositiveConstant || throw(ArgumentError("marked resolvent requires scalar constant η₀"))
            pole=BigFloat(η0.expression.value)*exp(BigFloat(η0.logscale)+BigFloat(eta.logscale))
            h=pole==0 ? positive_constant(1.0) : _resolvent_power(positive_resolvent(pole),Int(exponent)+j)
            multiplier=Float64(binomial(big(exponent)+j-1,j))
            term=PositiveForwardLikelihood(positive_product(p.expression,positive_constant(multiplier),positive_monomial(1.0,j),h);logscale=p.logscale+markerpower.logscale)
            out=_pm_sum(out,PositiveMarkerMessage(Dict(idx=>term),eta.bounds,0.0))
        end
    end
    out
end

function _pm_scalar_coefficients(values::AbstractArray{<:Real},bounds::Tuple)
    dims=Tuple(x+1 for x in bounds)
    size(values)==dims || throw(DimensionMismatch("marker coefficient array and bounds disagree"))
    coefficients=Dict{Tuple,PositiveForwardLikelihood}()
    for (linear,index) in enumerate(CartesianIndices(dims))
        value=Float64(values[linear])
        value>=0 && isfinite(value) || throw(ArgumentError("marker LF coefficients must be finite and nonnegative"))
        iszero(value) && continue
        key=Tuple(index[d]-1 for d in eachindex(dims))
        coefficients[key]=positive_forward(positive_constant(value))
    end
    PositiveMarkerMessage(coefficients,bounds,0.0)
end

function _pm_population_multiply(a::PositiveMarkerMessage,f::PositiveLikelihood)
    PositiveMarkerMessage(Dict(k=>PositiveForwardLikelihood(positive_product(v.expression,f);logscale=v.logscale)
        for (k,v) in a.coefficients),a.bounds,a.logscale)
end

function _pm_shift_index(a::PositiveMarkerMessage,shift::Tuple)
    length(shift)==length(a.bounds) || throw(DimensionMismatch("marker shift and bounds disagree"))
    out=Dict{Tuple,PositiveForwardLikelihood}()
    for (index,value) in a.coefficients
        key=_marker_add(index,shift,a.bounds)
        key===nothing && continue
        out[key]=haskey(out,key) ? _marker_scaled_sum(out[key],value) : value
    end
    PositiveMarkerMessage(out,a.bounds,a.logscale)
end

function _pm_expr_power(f::PositiveLikelihood,n::Integer)
    n>=0 || throw(ArgumentError("expression power must be nonnegative"))
    out=positive_constant(1.0); base=f; q=n
    while q>0
        isodd(q) && (out=positive_product(out,base))
        q>>=1
        q>0 && (base=positive_product(base,base))
    end
    out
end

function _pm_compose_expression(f::PositiveLikelihood,g::PositiveMarkerMessage,tr::LFTransition)
    f isa PositiveConstant && return positive_marker_message(positive_forward(f),g.bounds)
    f isa PositiveMonomial && return _pm_power(g,f.power) |>
        x->PositiveMarkerMessage(Dict(k=>PositiveForwardLikelihood(positive_product(v.expression,positive_constant(f.coefficient));logscale=v.logscale)
            for (k,v) in x.coefficients),x.bounds,x.logscale)
    if f isa PositiveResolvent
        zeroidx=ntuple(_->0,length(g.bounds))
        delta=PositiveMarkerMessage(Dict(k=>v for (k,v) in g.coefficients if k!=zeroidx),g.bounds,0.0)
        out=PositiveMarkerMessage(Dict{Tuple,PositiveForwardLikelihood}(),g.bounds,0.0)
        base=positive_lf_compose(positive_resolvent(1.0,f.pole),tr)
        for j in 0:sum(g.bounds)
            power=_pm_power(delta,j)
            isempty(power.coefficients) && continue
            basepower=_pm_expr_power(base,j+1)
            weighted=PositiveMarkerMessage(Dict(k=>PositiveForwardLikelihood(
                positive_product(v.expression,basepower,positive_constant(f.coefficient*f.pole^j));logscale=v.logscale)
                for (k,v) in power.coefficients),g.bounds,power.logscale)
            out=_pm_sum(out,weighted)
        end
        return out
    elseif f isa PositiveSum
        out=PositiveMarkerMessage(Dict{Tuple,PositiveForwardLikelihood}(),g.bounds,0.0)
        for term in f.terms
            out=_pm_sum(out,_pm_compose_expression(term,g,tr))
        end
        return out
    elseif f isa PositiveProduct
        out=positive_marker_message(positive_forward(positive_constant(1.0)),g.bounds)
        for factor in f.factors
            out=_pm_convolve(out,_pm_compose_expression(factor,g,tr))
        end
        return out
    end
    error("unknown positive likelihood node")
end

"""Compose a rational population PGF with a finite marker-series LF transition.

The marker truncation is exact. Each marker coefficient remains a positive
rational population PGF, including for source resolvents, which use the finite
geometric expansion around the marker-zero LF transition.
"""
function positive_marker_lf_compose(message::PositiveMarkerMessage,series;
        genealogy_k::Integer=0)
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be nonnegative"))
    bounds=message.bounds
    ξ=_pm_scalar_coefficients(series.ξ,bounds)
    β=_pm_scalar_coefficients(series.β,bounds)
    η=_pm_scalar_coefficients(series.η,bounds)
    resolvent=positive_marker_resolvent(η)
    g=_pm_sum(ξ,_pm_population_multiply(_pm_convolve(β,resolvent),positive_monomial(1.0,1)))
    zeroidx=ntuple(_->0,length(bounds))
    ξ0=positive_value(get(ξ.coefficients,zeroidx,positive_forward(positive_constant(0.0))).expression,1.0)
    β0=positive_value(get(β.coefficients,zeroidx,positive_forward(positive_constant(0.0))).expression,1.0)
    η0=positive_value(get(η.coefficients,zeroidx,positive_forward(positive_constant(0.0))).expression,1.0)
    tr=LFTransition(ξ0,β0,η0)
    out=PositiveMarkerMessage(Dict{Tuple,PositiveForwardLikelihood}(),bounds,0.0)
    for (index,f) in message.coefficients
        composed=_pm_compose_expression(f.expression,g,tr)
        scaled=PositiveMarkerMessage(composed.coefficients,bounds,composed.logscale+f.logscale)
        out=_pm_sum(out,_pm_shift_index(scaled,index))
    end
    out=PositiveMarkerMessage(out.coefficients,bounds,out.logscale+message.logscale)
    if genealogy_k>0
        derivative=_pm_convolve(β,positive_marker_resolvent(η;exponent=2))
        out=_pm_convolve(out,_pm_power(derivative,genealogy_k))
    end
    out
end

"""Apply a scheduled non-event observation to every marker coefficient.

Marker coordinates are unchanged because a survey likelihood is not itself a
continuous mechanism event. Exact occurrences and genealogy point events must
use outcome-resolved marker operators and are rejected here.
"""
function positive_marker_apply_observation(message::PositiveMarkerMessage,
        model::GeneralizedBDModel,obs::LikelihoodObservation;k::Integer=0)
    obs.kind in (:count,:presence,:absence,:threshold,:survey,:unrecorded_survey) ||
        throw(ArgumentError("marker-wise point application supports scheduled survey observations; event records require outcome-resolved marker operators"))
    coefficients=Dict{Tuple,PositiveForwardLikelihood}()
    for (index,f) in message.coefficients
        ex=positive_apply_observation(f,model,obs;k)
        coefficients[index]=PositiveForwardLikelihood(ex.expression;logscale=ex.logscale)
    end
    PositiveMarkerMessage(coefficients,message.bounds,message.logscale)
end

function _positive_marker_genealogy_increment(obs,offspring,windows,active)
    ntuple(j->begin
        c=windows[j]
        if !active[j] || c.mechanism!=obs.mechanism
            0
        else
            c.outcome_indices===nothing || throw(ArgumentError(
                "outcome_indices are not defined for genealogy point outcomes"))
            c.outcomes===nothing || offspring in c.outcomes ? 1 : 0
        end
    end,length(windows))
end

"""Apply a genealogy point event coefficientwise and increment matching windows."""
function positive_marker_apply_genealogy_observation(message::PositiveMarkerMessage,
        model::GeneralizedBDModel,obs::LikelihoodObservation,windows::AbstractVector;
        active=trues(length(windows)),k::Integer=0)
    obs.kind in (:branching,:tip,:ancestor,:terminal) ||
        throw(ArgumentError("a genealogy point observation is required"))
    length(windows)==length(message.bounds)==length(active) ||
        throw(DimensionMismatch("one window and active flag are required per marker"))
    all(c->c isa CumulativeCountObservation,windows) ||
        throw(ArgumentError("windows must contain CumulativeCountObservation records"))
    _cc_check_mechanisms(model,windows)
    all(j->windows[j].count<=message.bounds[j],eachindex(windows)) ||
        throw(ArgumentError("marker bounds must cover each reported cumulative total"))
    all(x->x isa Bool,active) || throw(ArgumentError("active flags must be Boolean"))
    k>=0 || throw(ArgumentError("lineage count must be nonnegative"))
    coefficients=Dict{Tuple,PositiveForwardLikelihood}()
    if obs.kind==:tip
        k>0 || throw(ArgumentError("genealogical tip occurs with k=0"))
        raw=get(obs.options,:sampling_rate,NaN)
        ψ=raw isa Real ? Float64(raw) : applicable(raw,obs.time) ? Float64(raw(obs.time)) : NaN
        r=Float64(get(obs.options,:removal_probability,0.0))
        status=get(obs.options,:removal,:unknown)
        isfinite(ψ)&&ψ>=0&&0<=r<=1 || throw(ArgumentError("invalid tip rate or removal probability"))
        status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid tip removal status"))
        for (index,f) in message.coefficients, (offspring,q) in ((0,r),(1,1-r))
            _matches_removal(status,offspring==0) || continue
            delta=_positive_marker_genealogy_increment(obs,offspring,windows,active)
            target=_marker_add(index,delta,message.bounds); target===nothing && continue
            expression=positive_product(positive_constant(ψ*q),f.expression)
            offspring==1 && (expression=positive_product(positive_monomial(1.0,1),expression))
            term=PositiveForwardLikelihood(expression;logscale=f.logscale)
            coefficients[target]=haskey(coefficients,target) ?
                _marker_scaled_sum(coefficients[target],term) : term
        end
    else
        offspring=obs.kind==:branching ? 2 : obs.kind==:ancestor ? 1 : 0
        delta=obs.kind==:terminal ? ntuple(_->0,length(windows)) :
            _positive_marker_genealogy_increment(obs,offspring,windows,active)
        for (index,f) in message.coefficients
            target=_marker_add(index,delta,message.bounds); target===nothing && continue
            applied=positive_apply_observation(f,model,obs;k)
            term=PositiveForwardLikelihood(applied.expression;logscale=applied.logscale)
            coefficients[target]=haskey(coefficients,target) ?
                _marker_scaled_sum(coefficients[target],term) : term
        end
    end
    PositiveMarkerMessage(coefficients,message.bounds,message.logscale)
end

"Apply an exact occurrence and increment every matching active count window."
function positive_marker_apply_occurrence(message::PositiveMarkerMessage,
        model::GeneralizedBDModel,obs::LikelihoodObservation,windows::AbstractVector;
        active=nothing,k::Integer=0)
    obs.kind==:occurrence || throw(ArgumentError("an occurrence observation is required"))
    length(windows)==length(message.bounds) ||
        throw(DimensionMismatch("one marker bound is required per cumulative window"))
    all(c->c isa CumulativeCountObservation,windows) ||
        throw(ArgumentError("windows must contain CumulativeCountObservation records"))
    _cc_check_mechanisms(model,windows)
    all(j->windows[j].count<=message.bounds[j],eachindex(windows)) ||
        throw(ArgumentError("marker bounds must cover each reported cumulative total"))
    active===nothing && (active=Bool[c.start<=obs.time<c.stop for c in windows])
    length(active)==length(windows) ||
        throw(DimensionMismatch("one active flag is required per cumulative window"))
    all(x->x isa Bool,active) || throw(ArgumentError("active flags must be Boolean"))
    k>=0 || throw(ArgumentError("lineage count must be nonnegative"))
    mech=_observation_mechanism(model,obs)
    source=get(obs.options,:source,:both)
    source in (:both,:hidden,:reconstructed) || throw(ArgumentError("unsupported occurrence source"))
    status=get(obs.options,:removal,:unknown)
    status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
    mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
    mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("invalid mark index"))
    all(o->mark===nothing || length(o.marks)>=mark,mech.outcomes) ||
        throw(ArgumentError("mechanism lacks selected mark"))
    rate=Float64(mechanism_rate(mech,obs.time))
    coefficients=Dict{Tuple,PositiveForwardLikelihood}()
    for (index,f) in message.coefficients, (oi,outcome) in enumerate(mech.outcomes)
        (mark===nothing || outcome.marks[mark]>0) || continue
        removed=outcome.offspring==0
        _matches_removal(status,removed) || continue
        increment=_cc_increment(mech.name,outcome.offspring,windows,oi)
        target=_marker_add(index,ntuple(j->active[j] ? increment[j] : 0,length(windows)),message.bounds)
        target===nothing && continue
        expression=positive_constant(0.0)
        if source in (:both,:hidden)
            expression=positive_differentiate(f.expression)
            outcome.offspring>0 && (expression=positive_product(
                positive_monomial(1.0,outcome.offspring),expression))
            expression=positive_product(positive_constant(rate*outcome.probability),expression)
        end
        if source in (:both,:reconstructed) && !removed && k>0
            # A retained offspring-1 event leaves the reconstructed lineage
            # unchanged. A birth on a reconstructed lineage has two ordered
            # side-branch assignments and adds one hidden individual.
            sidebranches=outcome.offspring==2 ? 2k : k
            reconstructed=positive_product(positive_constant(sidebranches*rate*outcome.probability),
                outcome.offspring==2 ? positive_product(positive_monomial(1.0,1),f.expression) : f.expression)
            expression=positive_sum(expression,reconstructed)
        end
        term=PositiveForwardLikelihood(expression;logscale=f.logscale)
        coefficients[target]=haskey(coefficients,target) ? _marker_scaled_sum(coefficients[target],term) : term
    end
    PositiveMarkerMessage(coefficients,message.bounds,message.logscale)
end

"""Propagate a marker PGF over an interval with selected cumulative windows active.

`windows` fixes marker-coordinate order for the full calculation. `active[j]`
indicates whether coordinate `j` counts events on `[s,t)`; callers split at all
window boundaries and retain closed coordinates until their exact count is
selected. Outcome-index and offspring-class selectors are honored. A fixed
`genealogy_k` multiplies the compatible fixed-lineage derivative factor over
the interval.
"""
function positive_marker_apply_interval(message::PositiveMarkerMessage,
        model::GeneralizedBDModel,s::Real,t::Real,
        windows::AbstractVector;
        active=trues(length(windows)),genealogy_k::Integer=0,
        reltol=1e-10,abstol=1e-12,kwargs...)
    isfinite(s)&&isfinite(t)&&s<=t || throw(ArgumentError("interval requires finite s ≤ t"))
    length(windows)==length(message.bounds)==length(active) ||
        throw(DimensionMismatch("one marker bound and active flag are required per cumulative window"))
    all(c->c isa CumulativeCountObservation,windows) ||
        throw(ArgumentError("windows must contain CumulativeCountObservation records"))
    all(j->windows[j].count<=message.bounds[j],eachindex(windows)) ||
        throw(ArgumentError("marker bounds must cover each reported cumulative total"))
    all(x->x isa Bool,active) || throw(ArgumentError("active flags must be Boolean"))
    _cc_check_mechanisms(model,windows)
    all(j->!active[j] || (windows[j].start<=s && t<=windows[j].stop),eachindex(windows)) ||
        throw(ArgumentError("active cumulative windows must contain the full propagation interval"))
    marked_mechanisms=MarkedBranchingMechanism[]
    for mechanism in model.mechanisms
        outcomes=BranchingOutcome[]
        for (oi,outcome) in enumerate(mechanism.outcomes)
            increments=_cc_increment(mechanism.name,outcome.offspring,windows,oi)
            marks=Int[active[j] ? increments[j] : 0 for j in eachindex(windows)]
            push!(outcomes,BranchingOutcome(outcome.offspring,outcome.probability,marks))
        end
        push!(marked_mechanisms,MarkedBranchingMechanism(mechanism.name,mechanism.rate,outcomes))
    end
    marked_model=GeneralizedBDModel(marked_mechanisms,length(windows))
    series=transition_marker_series(marked_model,s,t,collect(message.bounds);reltol,abstol,kwargs...)
    positive_marker_lf_compose(message,series;genealogy_k)
end

"Retain only a reported marker count while keeping its coordinate in the message."
function positive_marker_select(message::PositiveMarkerMessage,dim::Integer,count::Integer)
    1<=dim<=length(message.bounds) || throw(ArgumentError("invalid marker dimension"))
    0<=count<=message.bounds[dim] || throw(ArgumentError("selected count is outside marker bounds"))
    coefficients=Dict(index=>f for (index,f) in message.coefficients if index[dim]==count)
    PositiveMarkerMessage(coefficients,message.bounds,message.logscale)
end

"""Run a positive analytical forward filter for cumulative windows and surveys.

Continuous mechanism outcomes are counted exactly by finite marker support;
recorded occurrence outcomes 0/1/2 increment matching active windows and use
the corresponding hidden-population shift, and scheduled
count/presence/absence/survey records apply coefficientwise. Marker
coordinates are activated at window starts and extracted at window stops.
Genealogy point operators update the lineage count, and a fixed `genealogy_k`
sets the initial count before the schedule starts.
"""
function positive_cumulative_forward_filter(model::GeneralizedBDModel,
        initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},
        windows::AbstractVector,horizon::Real;
        origin::Real=0.0,genealogy_k::Integer=0,genealogy=nothing,
        reltol=1e-10,abstol=1e-12,kwargs...)
    isfinite(origin)&&isfinite(horizon)&&origin<=horizon ||
        throw(ArgumentError("require finite origin ≤ horizon"))
    isempty(windows) && throw(ArgumentError("at least one cumulative window is required"))
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be nonnegative"))
    all(c->c isa CumulativeCountObservation,windows) ||
        throw(ArgumentError("windows must contain CumulativeCountObservation records"))
    all(c->origin<=c.start<c.stop<=horizon,windows) ||
        throw(ArgumentError("cumulative window outside process interval"))
    _cc_check_mechanisms(model,windows)
    genealogy_events=genealogy===nothing ? LikelihoodObservation[] :
        genealogy isa GenealogySchedule ? genealogy.events :
            throw(ArgumentError("genealogy must be nothing or a GenealogySchedule"))
    events=vcat(collect(observations),collect(genealogy_events))
    all(o->o isa LikelihoodObservation && origin<=o.time<=horizon,events) ||
        throw(ArgumentError("scheduled observation outside process interval"))
    all(o->o.kind in (:count,:presence,:absence,:threshold,:survey,:unrecorded_survey,:occurrence,
            :branching,:tip,:ancestor,:terminal),events) ||
        throw(ArgumentError("unsupported scheduled event in cumulative forward driver"))
    for obs in events
        obs.mechanism===nothing && continue
        count(m->m.name==obs.mechanism,model.mechanisms)==1 ||
            throw(ArgumentError("observation mechanism $(obs.mechanism) is unknown or ambiguous"))
    end
    any(o->o.kind!=:occurrence && any(c->o.time==c.start||o.time==c.stop,windows),events) &&
        throw(ArgumentError("scheduled observation tied to a cumulative boundary is ambiguous under [start, stop)"))
    for t in unique(o.time for o in events)
        same=[o for o in events if o.time==t]
        length(same)<=1 && continue
        point=any(o->o.kind in (:occurrence,:branching,:tip,:ancestor,:terminal),same)
        removing=any(o->Float64(get(o.options,:removal_probability,0.0))>0,same)
        (point||removing) && throw(ArgumentError(
            "coincident point events or removing observations have ambiguous order at t=$t"))
    end
    bounds=Tuple(c.count for c in windows)
    message=positive_marker_message(initial,())
    times=sort!(unique!(vcat(Float64(origin),Float64(horizon),
        [c.start for c in windows],[c.stop for c in windows],[o.time for o in events])))
    history=Dict{Float64,PositiveMarkerMessage}()
    history_active_windows=Dict{Float64,Vector{Int}}()
    active_indices=Int[]
    current=Float64(origin); k=Int(genealogy_k)
    for t in times
        t>current && begin
            interval_windows=[windows[j] for j in active_indices]
            if isempty(interval_windows)
                tr=transition_piecewise(model,current,t;markers=ones(model.nmarks),
                    reltol,abstol,kwargs...)
                message=positive_marker_lf_compose(message,tr;genealogy_k=k)
            else
                message=positive_marker_apply_interval(message,model,current,t,interval_windows;
                    active=trues(length(interval_windows)),genealogy_k=k,reltol,abstol,kwargs...)
            end
        end
        for j in eachindex(windows)
            windows[j].start==t || continue
            j in active_indices && throw(ArgumentError("cumulative window activated more than once"))
            message=positive_marker_activate(message,windows[j].count)
            push!(active_indices,j)
        end
        tracked_windows=[windows[j] for j in active_indices]
        for obs in events
            obs.time==t || continue
            if obs.kind==:occurrence
                active=Bool[c.start<=t<c.stop for c in tracked_windows]
                message=positive_marker_apply_occurrence(message,model,obs,tracked_windows;active,k)
            elseif obs.kind in (:branching,:tip,:ancestor,:terminal)
                active=Bool[c.start<=t<c.stop for c in tracked_windows]
                message=positive_marker_apply_genealogy_observation(message,model,obs,tracked_windows;active,k)
                obs.kind==:branching && (k+=1)
                obs.kind==:tip && (k-=1)
                k>=0 || throw(ArgumentError("genealogy produces a negative lineage count"))
            else
                message=positive_marker_apply_observation(message,model,obs;k)
            end
        end
        closing_positions=findall(pos->windows[active_indices[pos]].stop==t,eachindex(active_indices))
        for pos in reverse(closing_positions)
            j=active_indices[pos]
            message=positive_marker_extract(message,pos,windows[j].count)
            deleteat!(active_indices,pos)
        end
        history[t]=message
        history_active_windows[t]=copy(active_indices)
        current=t
    end
    finalindex=Tuple(c.count for c in windows)
    isempty(active_indices) || error("all cumulative windows must be closed by the horizon")
    compact_message=message
    final_coefficients=Dict{Tuple,PositiveForwardLikelihood}()
    isempty(compact_message.coefficients) || (final_coefficients[finalindex]=only(values(compact_message.coefficients)))
    message=PositiveMarkerMessage(final_coefficients,bounds,compact_message.logscale)
    mass=positive_marker_value(message,1.0,finalindex)
    loglik=mass>0 ? Float64(log(mass)) : -Inf
    (loglik=loglik,likelihood=mass,impossible=!(mass>0),message,times,history,
     history_active_windows,compact_message,marker_bounds=bounds,exact_count_index=finalindex)
end

"Propagate a rational population PGF through a scheduled/density observation."
function positive_filter_observation(f::PositiveForwardLikelihood,model::GeneralizedBDModel,obs::LikelihoodObservation;k::Integer=0)
    ex=positive_apply_observation(f,model,obs;k)
    mass=positive_value(ex.expression,big(1.0))
    mass>0 || return (message=ex,loglik=-Inf,increment=-Inf)
    previous=positive_value(f.expression,big(1.0))
    increment=previous>0 ? log(mass)-log(previous) : -Inf
    return (message=ex,loglik=ex.logscale+log(mass),increment=increment)
end

# Push a scale into leaves so later compositions cannot underflow an inner leaf.
_positive_scale(f::PositiveConstant,c::Real)=positive_constant(c*f.value)
_positive_scale(f::PositiveMonomial,c::Real)=positive_monomial(c*f.coefficient,f.power)
_positive_scale(f::PositiveResolvent,c::Real)=positive_resolvent(c*f.coefficient,f.pole)
_positive_scale(f::PositiveSum,c::Real)=positive_sum((_positive_scale(x,c) for x in f.terms)...)
function _positive_scale(f::PositiveProduct,c::Real)
    positive_product(_positive_scale(first(f.factors),c),f.factors[2:end]...)
end

# Rescale only when needed, keeping the represented absolute message unchanged.
function _forward_stabilize(f::PositiveForwardLikelihood)
    mass=positive_value(f.expression,big(1.0))
    iszero(mass) && return f
    isfinite(mass) && mass>0 || throw(DomainError(mass,"invalid forward message mass"))
    1e-60 <= mass <= 1e60 && return f
    PositiveForwardLikelihood(_positive_scale(f.expression,inv(mass));
        normalized=false,logscale=f.logscale+Float64(log(mass)))
end

"Filter an analytical rational-PGF message over an observation schedule."
function positive_forward_filter(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,evaluation_times=Float64[],genealogy_mechanisms=Symbol[],
        origin::Real=0.0, initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        cumulative_counts=nothing)
    cumulative_counts===nothing || isempty(cumulative_counts) || throw(ArgumentError("cumulative-count windows are not supported by the analytical filter"))
    isfinite(origin) && isfinite(horizon) && horizon>=origin || throw(ArgumentError("invalid process interval"))
    initial_lineages>=0 || throw(ArgumentError("initial lineages must be nonnegative"))
    events=LikelihoodObservation[observations...]
    if genealogy!==nothing
        genealogy isa GenealogySchedule || throw(ArgumentError("genealogy must be a GenealogySchedule"))
        append!(events,genealogy.events)
    end
    all(o->isfinite(o.time) && origin<=o.time<=horizon,events) || throw(ArgumentError("observation outside horizon"))
    queries=sort!(unique!(Float64.(evaluation_times)))
    all(t->isfinite(t) && origin<=t<=horizon,queries) || throw(ArgumentError("evaluation time outside horizon"))
    times=sort!(unique!(vcat(Float64(origin),Float64(horizon),queries,[Float64(o.time) for o in events])))
    genealogy_mechanisms=_recorded_demographic_names(model,events,genealogy,initial_lineages,genealogy_mechanisms)
    genealogy_observed=genealogy!==nothing || initial_lineages>0 || any(_is_genealogy_event,events) ||
        any(o->o.kind==:demographic,events)
    f=_forward_stabilize(initial); history=NamedTuple[]; k=initial_lineages
    forward=Dict{Float64,NamedTuple}(); query_messages=Dict{Float64,NamedTuple}()
    for i in eachindex(times)
        t=times[i]; pretime=(message=f,k=k)
        for (order,o) in enumerate(filter(x->x.time==t,events))
            o.kind==:tip && k<=0 && throw(ArgumentError("genealogical tip occurs with k=0"))
            pre=f; kpre=k
            r=positive_filter_observation(f,model,o;k)
            f=_forward_stabilize(r.message)
            k=_next_k(k,o)
            k>=0 || throw(ArgumentError("genealogy produces a negative lineage count"))
            push!(history,(time=t,order=order,observation=o,kind=o.kind,pre=pre,post=f,loglik=r.loglik,k=k,k_pre=kpre,k_post=k))
        end
        posttime=(message=f,k=k)
        forward[t]=(pre=pretime,post=posttime)
        t in queries && (query_messages[t]=posttime)
        if i<length(times)
            f=_forward_stabilize(positive_apply_interval(f,model,t,times[i+1];genealogy=genealogy_observed,genealogy_k=k,genealogy_mechanisms))
        end
    end
    mass=positive_value(f.expression,big(1.0))
    mass >= 0 || throw(DomainError(mass, "forward likelihood is negative"))
    loglik=iszero(mass) ? -Inf : log(mass)+f.logscale
    (message=f,likelihood=exp(BigFloat(loglik)),loglik=loglik,history=history,forward=forward,times=times,
     evaluation_times=queries,query_messages=query_messages,diagnostics=positive_diagnostics(f),active_markers=(),
     genealogy_observed=genealogy_observed,origin=Float64(origin),horizon=Float64(horizon),
     population=analytical_forward_summary(f;k=k))
end
