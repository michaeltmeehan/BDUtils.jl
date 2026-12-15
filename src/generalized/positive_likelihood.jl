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
            ex=positive_sum(removed,retained)
        elseif obs.kind==:ancestor
            ψ=ratevalue(:sampling_rate); r=Float64(get(obs.options,:removal_probability,0.0))
            0<=r<=1 || throw(ArgumentError("removal_probability must lie in [0,1]."))
            ex=positive_product(positive_constant(k*ψ*(1-r)),ex)
        else
            ρ=Float64(get(obs.options,:sampling_probability,NaN))
            isfinite(ρ)&&0<=ρ<=1 || throw(ArgumentError("sampling_probability must lie in [0,1]."))
            ex=positive_constant(positive_value(ex,1-ρ)*ρ^k)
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

"Truncated multivariate convolution of rational-PGF marker messages."
function positive_marker_convolve(a::PositiveMarkerMessage,b::PositiveMarkerMessage)
    a.bounds==b.bounds || throw(ArgumentError("marker bounds differ"))
    out=Dict{Tuple,PositiveForwardLikelihood}()
    for (i,x) in a.coefficients,(j,y) in b.coefficients
        k=_marker_add(i,j,a.bounds); k===nothing && continue
        term=PositiveForwardLikelihood(positive_product(x.expression,y.expression);logscale=x.logscale+y.logscale)
        if haskey(out,k)
            old=out[k]; out[k]=PositiveForwardLikelihood(positive_sum(old.expression,term.expression);logscale=max(old.logscale,term.logscale))
        else
            out[k]=term
        end
    end
    PositiveMarkerMessage(out,a.bounds,a.logscale+b.logscale)
end

"Extract a reported marker coefficient, eliminating that active marker."
function positive_marker_extract(a::PositiveMarkerMessage, dim::Integer, count::Integer)
    1<=dim<=length(a.bounds) || throw(ArgumentError("invalid marker dimension"))
    out=Dict{Tuple,PositiveForwardLikelihood}()
    for (idx,f) in a.coefficients
        idx[dim]==count || continue
        key=Tuple(idx[j] for j in eachindex(idx) if j!=dim)
        out[key]=haskey(out,key) ? PositiveForwardLikelihood(positive_sum(out[key].expression,f.expression);logscale=max(out[key].logscale,f.logscale)) : f
    end
    PositiveMarkerMessage(out,Tuple(a.bounds[j] for j in eachindex(a.bounds) if j!=dim),a.logscale)
end

positive_marker_value(a::PositiveMarkerMessage,z::Real,idx::Tuple)=positive_value(get(a.coefficients,idx,positive_forward(positive_constant(0.0))),z)

positive_marker_activate(f::PositiveForwardLikelihood,bounds::Tuple)=positive_marker_message(f,bounds)
function _pm_add(a,b,bounds)
    c=ntuple(i->a[i]+b[i],length(bounds)); all(i->c[i]<=bounds[i],eachindex(bounds)) ? c : nothing
end
function _pm_sum(a::PositiveMarkerMessage,b::PositiveMarkerMessage)
    a.bounds==b.bounds || throw(ArgumentError("marker bounds differ")); d=copy(a.coefficients)
    for (k,v) in b.coefficients
        d[k]=haskey(d,k) ? PositiveForwardLikelihood(positive_sum(d[k].expression,v.expression);logscale=max(d[k].logscale,v.logscale)) : v
    end
    PositiveMarkerMessage(d,a.bounds,max(a.logscale,b.logscale))
end
function _pm_convolve(a::PositiveMarkerMessage,b::PositiveMarkerMessage)
    a.bounds==b.bounds || throw(ArgumentError("marker bounds differ")); d=Dict{Tuple,PositiveForwardLikelihood}()
    for (i,x) in a.coefficients,(j,y) in b.coefficients
        k=_pm_add(i,j,a.bounds); k===nothing && continue
        v=PositiveForwardLikelihood(positive_product(x.expression,y.expression);logscale=x.logscale+y.logscale)
        d[k]=haskey(d,k) ? PositiveForwardLikelihood(positive_sum(d[k].expression,v.expression);logscale=max(d[k].logscale,v.logscale)) : v
    end
    PositiveMarkerMessage(d,a.bounds,a.logscale+b.logscale)
end
function _pm_power(a::PositiveMarkerMessage,n::Integer)
    out=positive_marker_message(positive_forward(positive_constant(1.0)),a.bounds); b=a; q=n
    while q>0; isodd(q)&&(out=_pm_convolve(out,b)); q>>=1; q>0&&(b=_pm_convolve(b,b)); end
    out
end

"Exact finite marker expansion of `1/(1-η(w)z)` around its constant marker coefficient."
function positive_marker_resolvent(eta::PositiveMarkerMessage; D=sum(eta.bounds))
    zeroidx=ntuple(_->0,length(eta.bounds)); η0=get(eta.coefficients,zeroidx,positive_forward(positive_constant(0.0)))
    delta=PositiveMarkerMessage(Dict(k=>v for (k,v) in eta.coefficients if k!=zeroidx),eta.bounds,eta.logscale)
    out=PositiveMarkerMessage(Dict{Tuple,PositiveForwardLikelihood}(),eta.bounds,0.0)
    for j in 0:D
        power=_pm_power(delta,j)
        for (idx,p) in power.coefficients
            η0.expression isa PositiveConstant || throw(ArgumentError("marked resolvent requires scalar constant η₀"))
            pole=Float64(η0.expression.value)
            h=pole==0 ? positive_constant(1.0) : _resolvent_power(positive_resolvent(pole),j+1)
            term=PositiveForwardLikelihood(positive_product(p.expression,h);logscale=p.logscale)
            out=_pm_sum(out,PositiveMarkerMessage(Dict(idx=>term),eta.bounds,0.0))
        end
    end
    out
end

"Propagate a rational population PGF through a scheduled/density observation."
function positive_filter_observation(f::PositiveForwardLikelihood,model::GeneralizedBDModel,obs::LikelihoodObservation;k::Integer=0)
    ex=positive_apply_observation(f,model,obs;k)
    mass=positive_value(ex,1.0)
    mass>0 || return (message=ex,loglik=-Inf,increment=-Inf)
    return (message=ex,loglik=f.logscale+log(mass),increment=log(mass))
end

"Filter an analytical rational-PGF message over an observation schedule."
function positive_forward_filter(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,evaluation_times=Float64[],genealogy_mechanisms=Symbol[])
    horizon>=0 || throw(ArgumentError("horizon must be nonnegative"))
    events=copy(observations)
    if genealogy!==nothing
        schedule=genealogy isa GenealogySchedule ? genealogy : throw(ArgumentError("genealogy must be a GenealogySchedule"))
        append!(events,schedule.events)
    end
    all(o->0<=o.time<=horizon,events) || throw(ArgumentError("observation outside horizon"))
    queries=sort!(unique!(Float64.(evaluation_times)))
    all(t->0<=t<=horizon,queries) || throw(ArgumentError("evaluation time outside horizon"))
    times=sort!(unique!(vcat(0.0,horizon,queries,[Float64(o.time) for o in events])))
    f=initial; loglik=initial.logscale; history=NamedTuple[]; k=genealogy===nothing ? 0 : 1
    for i in 1:length(times)
        t=times[i]
        for o in filter(x->x.time==t,events)
            r=positive_filter_observation(f,model,o;k)
            f=r.message; loglik+=r.increment
            o.kind==:branching && (k+=1); o.kind==:tip && (k-=1)
            push!(history,(time=t,kind=o.kind,pre=history===[] ? nothing : nothing,post=f,loglik=loglik,k=k))
        end
        if i<length(times)
            f=positive_apply_interval(f,model,t,times[i+1];genealogy=genealogy!==nothing,genealogy_k=k,genealogy_mechanisms)
        end
    end
    (message=f,loglik=loglik+log(max(positive_value(f.expression,1.0),floatmin(Float64)))+f.logscale,history=history,
     evaluation_times=queries,diagnostics=positive_diagnostics(f),active_markers=())
end
