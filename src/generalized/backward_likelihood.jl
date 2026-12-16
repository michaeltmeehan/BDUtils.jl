"""Finite sum of regular derivative basis functions `∂ᵤʲ uⁱ`.

Terms are stored as `(node, derivative_order) => coefficient`; coefficients may
be signed. `logscale` records a common multiplicative scale independently.
"""
struct BackwardLikelihood
    coefficients::Dict{Tuple{BigFloat,Int},BigFloat}
    logscale::Float64
    function BackwardLikelihood(coefficients::AbstractDict; logscale::Real=0.0)
        isfinite(logscale) || throw(ArgumentError("logscale must be finite"))
        d=Dict{Tuple{BigFloat,Int},BigFloat}()
        for (key,c) in coefficients
            u,j=key
            isfinite(u) && 0<=u<=1 || throw(ArgumentError("basis nodes must lie in [0,1]"))
            j>=0 || throw(ArgumentError("derivative orders must be nonnegative"))
            isfinite(c) || throw(ArgumentError("basis coefficients must be finite"))
            iszero(c) || (d[(BigFloat(u),Int(j))]=get(d,(BigFloat(u),Int(j)),big(0.0))+BigFloat(c))
        end
        filter!(p->!iszero(last(p)),d)
        new(d,Float64(logscale))
    end
end
BackwardLikelihood()=BackwardLikelihood(Dict{Tuple{BigFloat,Int},BigFloat}())
backward_basis(u::Real,j::Integer,c::Real=1)=BackwardLikelihood(Dict((BigFloat(u),Int(j))=>BigFloat(c)))

"""Exact backward likelihood for `count` state-preserving Poisson events.

Each of `population` individuals experiences events at constant rate `rate`;
condition on exactly `count` events over `duration`. The resulting function
of population is represented in the derivative basis without a population
cutoff. This covers the offspring-1 cumulative-count subcase, not a general
population-changing marked interval.
"""
function backward_linear_event_count(rate::Real,duration::Real,count::Integer)
    isfinite(rate) && rate>=0 || throw(ArgumentError("rate must be finite and nonnegative"))
    isfinite(duration) && duration>=0 || throw(ArgumentError("duration must be finite and nonnegative"))
    0<=count<=typemax(Int) || throw(ArgumentError("count must be a nonnegative Int"))
    x=BigFloat(rate)*BigFloat(duration)
    if count>0 && iszero(x)
        return BackwardLikelihood()
    end
    node=exp(-x)
    count==0 && return backward_basis(node,0)
    n=Int(count)
    # Stirling numbers of the second kind expand population^count into falling
    # factorials, which are exactly the derivative-basis population factors.
    stirling=zeros(BigInt,n+1,n+1)
    stirling[1,1]=1 # S(0,0)
    for r in 1:n, j in 1:r
        stirling[r+1,j+1]=stirling[r,j]+j*stirling[r,j+1]
    end
    common=x^n/factorial(big(n))
    coefficients=Dict{Tuple{BigFloat,Int},BigFloat}()
    for j in 1:n
        s=stirling[n+1,j+1]
        iszero(s) && continue
        coefficients[(node,j)]=BigFloat(s)*common*node^j
    end
    BackwardLikelihood(coefficients)
end

function _backward_phi(i::Integer,u::Real,j::Integer)
    i < 0 && throw(ArgumentError("lineage count must be nonnegative"))
    j < 0 && throw(ArgumentError("derivative order must be nonnegative"))
    i < j && return 0.0
    value = setprecision(BigFloat, max(256, 2i + 64)) do
        prod((BigFloat(i-k) for k in 0:j-1); init=big(1.0)) * BigFloat(u)^(i-j)
    end
    Float64(value)
end
function backward_value(L::BackwardLikelihood,i::Integer)
    i < 0 && throw(ArgumentError("lineage count must be nonnegative"))
    value = setprecision(BigFloat, max(256, 2i + 64, maximum((precision(v) for v in values(L.coefficients));init=0))) do
        sum((BigFloat(c) * (i < j ? big(0) : prod((BigFloat(i-k) for k in 0:j-1); init=big(1.0)) * BigFloat(u)^(i-j))
             for ((u,j),c) in L.coefficients); init=big(0.0)) * exp(BigFloat(L.logscale))
    end
    Float64(value)
end
function backward_logvalue(L::BackwardLikelihood,i::Integer)
    i < 0 && throw(ArgumentError("lineage count must be nonnegative"))
    value = setprecision(BigFloat, max(256, 2i + 64, maximum((precision(v) for v in values(L.coefficients));init=0))) do
        sum((BigFloat(c) * (i < j ? big(0) : prod((BigFloat(i - k) for k in 0:j-1); init=big(1.0)) * BigFloat(u)^(i-j))
             for ((u,j),c) in L.coefficients); init=big(0.0))
    end
    value < 0 && throw(DomainError(value, "backward likelihood is negative"))
    iszero(value) && return -Inf
    Float64(log(value) + L.logscale)
end
function Base.:+(a::BackwardLikelihood,b::BackwardLikelihood)
    isempty(a.coefficients) && return b
    isempty(b.coefficients) && return a
    s=max(a.logscale,b.logscale)
    overlap=any(k->haskey(b.coefficients,k),keys(a.coefficients))
    separation=overlap ? abs(BigFloat(a.logscale)-BigFloat(b.logscale)) : big(0.0)
    separation<=1_000_000 || throw(ArgumentError("scale separation is too large for exact signed addition"))
    bits=max(256,ceil(Int,separation/log(big(2)))+128,
             maximum((precision(v) for v in values(a.coefficients));init=0),
             maximum((precision(v) for v in values(b.coefficients));init=0))
    setprecision(BigFloat,bits) do
        d=Dict(k => exp(BigFloat(a.logscale)-BigFloat(s))*v for (k,v) in a.coefficients)
        for (k,v) in b.coefficients
            d[k]=get(d,k,big(0.0))+exp(BigFloat(b.logscale)-BigFloat(s))*v
        end
        BackwardLikelihood(d; logscale=s)
    end
end
function Base.:*(c::Real,a::BackwardLikelihood)
    bits=max(256,maximum((precision(v) for v in values(a.coefficients));init=0))
    setprecision(BigFloat,bits) do
        BackwardLikelihood(Dict(k=>BigFloat(c)*v for (k,v) in a.coefficients);logscale=a.logscale)
    end
end
backward_diagnostics(L::BackwardLikelihood)=(terms=length(L.coefficients),max_order=maximum((j for ((u,j),c) in L.coefficients);init=0),logscale=L.logscale)


# Truncated Taylor coefficient convolution, with entries indexed by degree + 1.
function _backward_jet_product(a,b,n)
    [sum((a[q+1]*b[d-q+1] for q in 0:d);init=big(0.0)) for d in 0:n]
end

"""Propagate a backward derivative-basis message through an LF interval.

`genealogy_k` is the fixed reconstructed lineage count over the interval.
"""
function backward_apply_interval(L::BackwardLikelihood,tr::LFTransition;genealogy_k::Integer=0)
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be nonnegative"))
    result=Dict{Tuple{BigFloat,Int},BigFloat}()
    for ((u,j),coefficient) in L.coefficients
        terms=setprecision(BigFloat,max(256,2j+64,precision(coefficient),precision(u))) do
            ξ,β,η,x=BigFloat(tr.ξ),BigFloat(tr.β),BigFloat(tr.η),BigFloat(u)
            den=1-η*x
            den>0 || throw(DomainError(den,"transition pole at backward basis node"))
            node=ξ+β*x/den
            -1e-12<=node<=1+1e-12 || throw(DomainError(node,"transition maps backward node outside [0,1]"))
            node=clamp(node,big(0.0),big(1.0))
            delta=[n==0 ? big(0.0) : β*η^(n-1)/den^(n+1) for n in 0:j]
            gp=[BigFloat(n+1)*β*η^n/den^(n+2) for n in 0:j]
            pref=[n==0 ? big(1.0) : big(0.0) for n in 0:j]
            for _ in 1:genealogy_k
                pref=_backward_jet_product(pref,gp,j)
            end
            power=[n==0 ? big(1.0) : big(0.0) for n in 0:j]
            vals=BigFloat[]
            for l in 0:j
                l>0 && (power=_backward_jet_product(power,delta,j))
                push!(vals,BigFloat(coefficient)*factorial(big(j))*_backward_jet_product(pref,power,j)[j+1]/factorial(big(l)))
            end
            (node, vals)
        end
        node,values=terms
        for l in 0:j
            v=values[l+1]; iszero(v) && continue
            key=(node,l)
            previous=get(result,key,big(0.0))
            result[key]=setprecision(BigFloat,max(precision(v),precision(previous))) do
                previous+v
            end
        end
    end
    bits=max(256,maximum((precision(v) for v in values(result));init=0))
    setprecision(BigFloat,bits) do
        BackwardLikelihood(result;logscale=L.logscale)
    end
end
function backward_apply_interval(L::BackwardLikelihood,model::GeneralizedBDModel,s::Real,t::Real;
        genealogy::Bool=false,genealogy_k::Integer=0,genealogy_mechanisms=Symbol[],reltol=1e-10,abstol=1e-12,kwargs...)
    isfinite(s) && isfinite(t) && t>=s || throw(ArgumentError("interval requires finite s ≤ t"))
    genealogy_k>=0 || throw(ArgumentError("genealogy_k must be nonnegative"))
    !genealogy && genealogy_k!=0 && throw(ArgumentError("positive reconstructed count requires genealogy=true"))
    tr=genealogy ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms;reltol,abstol,kwargs...) :
        transition_piecewise(model,s,t;markers=ones(model.nmarks),reltol,abstol,kwargs...)
    backward_apply_interval(L,tr;genealogy_k=genealogy_k)
end
"""Return `L[numerator]/L[denominator]`, using log evaluations to avoid overflow."""
function backward_ratio(L::BackwardLikelihood,numerator::Integer,denominator::Integer)
    numerator>=0 && denominator>=0 || throw(ArgumentError("lineage count must be nonnegative"))
    setprecision(BigFloat,max(256,2max(numerator,denominator)+64,maximum((precision(v) for v in values(L.coefficients));init=0))) do
        function value(i)
            sum((c*(i<j ? big(0.0) : prod((BigFloat(i-k) for k in 0:j-1);init=big(1.0))*u^(i-j))
                 for ((u,j),c) in L.coefficients);init=big(0.0))
        end
        a=value(numerator); b=value(denominator)
        a>=0 || throw(DomainError(a,"backward likelihood is negative"))
        b>0 || throw(DomainError(b,"backward ratio denominator is not positive"))
        a/b
    end
end

# Apply ∂ᵤʲ to p(u) φ_h(i; a*u+b), expanding by the product rule.
function _backward_emit!(out, u, j, h, a, b, polynomial)
    x=BigFloat(u); a=BigFloat(a); b=BigFloat(b)
    node=a*x+b
    0<=node<=1 || throw(DomainError(node,"observation maps backward node outside [0,1]"))
    for t in 0:j
        d=j-t
        derivative=sum((BigFloat(polynomial[q+1])*prod((BigFloat(q-v) for v in 0:d-1);init=big(1.0))*x^(q-d)
                        for q in d:length(polynomial)-1);init=big(0.0))
        value=BigFloat(binomial(big(j),t))*derivative*a^t
        iszero(value) && continue
        key=(node,h+t)
        out[key]=get(out,key,big(0.0))+value
    end
    out
end

"""Apply the adjoint of a supported observation to a backward likelihood.

The reconstructed count `k` is the count immediately before the observation.
No population-state truncation is used.
"""
function _backward_apply_observation(L::BackwardLikelihood,model::GeneralizedBDModel,obs::LikelihoodObservation;k::Integer=0)
    k>=0 || throw(ArgumentError("k must be nonnegative"))
    result=Dict{Tuple{BigFloat,Int},BigFloat}()
    kind=obs.kind
    for ((u,j),c) in L.coefficients
        emit(h,a,b,p)=_backward_emit!(result,u,j,h,a,b,BigFloat(c).*p)
        if kind==:demographic
            for (offspring,rate) in _recorded_demographic_weights(model,obs,k)
                for h in 0:min(j,offspring)
                    falling=prod((BigFloat(offspring-v) for v in 0:h-1);init=big(1.0))
                    value=BigFloat(c)*BigFloat(rate)*BigFloat(binomial(big(j),h))*falling*BigFloat(u)^(offspring-h)
                    key=(u,j-h+1)
                    result[key]=get(result,key,big(0.0))+value
                end
            end
        elseif kind==:occurrence
            mech=_observation_mechanism(model,obs)
            rate=BigFloat(mechanism_rate(mech,obs.time))
            source=get(obs.options,:source,:both); source in (:both,:hidden,:reconstructed) || throw(ArgumentError("invalid occurrence source"))
            status=get(obs.options,:removal,:unknown); status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
            mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
            mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("invalid mark index"))
            removed=big(0.0); retained=big(0.0)
            for outcome in mech.outcomes
                mark!==nothing && outcome.marks[mark]==0 && continue
                outcome.offspring in (0,1) || throw(ArgumentError("complementary occurrence requires offspring 0 or 1"))
                outcome.offspring==0 && _matches_removal(status,true) && (removed+=BigFloat(outcome.probability))
                outcome.offspring==1 && _matches_removal(status,false) && (retained+=BigFloat(outcome.probability))
            end
            source in (:both,:hidden) && emit(1,1,0,rate.*[removed,retained])
            source in (:both,:reconstructed) && emit(0,1,0,[rate*k*retained])
        elseif kind in (:count,:survey,:unrecorded_survey,:presence,:absence)
            p=BigFloat(get(obs.options,:detection,1.0)); r=BigFloat(get(obs.options,:removal_probability,0.0))
            0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey detection or removal probability"))
            removal=get(obs.options,:removal,:unknown)
            removal in (:unknown,:known) || throw(ArgumentError("invalid survey removal status"))
            dknown=get(obs.options,:removed_count,nothing)
            if kind in (:presence,:absence,:survey,:unrecorded_survey) &&
                    (removal==:known || dknown!==nothing)
                removal==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count"))
                dknown isa Integer && 0<=dknown<=typemax(Int) || throw(ArgumentError("invalid removed_count"))
                d=Int(dknown); a=p*r; b=1-a; b0=1-p; ca=b^k; cb=b0^k
                function add_basis(node,order,value)
                    key=(BigFloat(node),Int(order))
                    result[key]=get(result,key,big(0.0))+BigFloat(value)
                end
                if kind in (:survey,:unrecorded_survey)
                    add_basis(u*b,j+d,BigFloat(c)*ca*a^d*b^j/factorial(big(d)))
                elseif kind==:presence && Bool(obs.value)
                    if d==0
                        add_basis(u*b,j,BigFloat(c)*ca*b^j)
                        add_basis(u*b0,j,-BigFloat(c)*cb*b0^j)
                    else
                        add_basis(u*b,j+d,BigFloat(c)*ca*a^d*b^j/factorial(big(d)))
                    end
                elseif d==0
                    add_basis(u*b0,j,BigFloat(c)*cb*b0^j)
                end
                continue
            elseif kind!=:count && (removal==:known || dknown!==nothing)
                throw(ArgumentError("known removals are supported only for count, presence, absence and unconditional survey observations"))
            end
            if kind==:count
                lo=get(obs.options,:lower,obs.value); hi=get(obs.options,:upper,obs.value)
                lo isa Integer && hi isa Integer && 0<=lo<=hi || throw(ArgumentError("finite count bounds required"))
                get(obs.options,:removal,:unknown) in (:known,:unknown) || throw(ArgumentError("invalid removal status"))
                get(obs.options,:removal,:unknown)==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count"))
                dknown===nothing || (dknown isa Integer && dknown>=0) || throw(ArgumentError("invalid removed_count"))
                for y in lo:hi, rec in 0:min(k,y)
                    h=y-rec
                    factor=BigFloat(binomial(big(k),rec))*(1-p)^(k-rec)*(p*(1-r))^rec/BigFloat(factorial(big(h)))
                    polynomial=zeros(BigFloat,h+1)
                    for d in 0:h
                        dknown!==nothing && d!=dknown && continue
                        polynomial[h-d+1]+=factor*BigFloat(binomial(big(h),d))*(p*r)^d*(p*(1-r))^(h-d)
                    end
                    emit(h,1-p,0,polynomial)
                end
            elseif kind in (:survey,:unrecorded_survey)
                emit(0,1-p*r,p*r,[(1-p*r)^k])
            else
                absence=kind==:absence || (kind==:presence && !Bool(obs.value))
                if !absence
                    emit(0,1-p*r,p*r,[(1-p*r)^k])
                end
                emit(0,1-p,0,[(absence ? 1 : -1)*(1-p)^k])
            end
        elseif kind in (:branching,:tip,:ancestor,:terminal)
            rate(key)=begin
                raw=get(obs.options,key,NaN); x=raw isa Real ? raw : applicable(raw,obs.time) ? raw(obs.time) : NaN
                isfinite(x) && x>=0 || throw(ArgumentError("invalid $key")); BigFloat(x)
            end
            if kind==:branching
                k>0 && emit(0,1,0,[rate(:branching_rate)])
            elseif kind==:tip
                ψ=rate(:sampling_rate); r=BigFloat(get(obs.options,:removal_probability,0.0)); 0<=r<=1 || throw(ArgumentError("invalid removal probability"))
                status=get(obs.options,:removal,:unknown); status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
                k>0 && emit(0,1,0,[ψ*(_matches_removal(status,true) ? r : 0),ψ*(_matches_removal(status,false) ? 1-r : 0)])
            elseif kind==:ancestor
                ψ=rate(:sampling_rate); r=BigFloat(get(obs.options,:removal_probability,0.0)); 0<=r<=1 || throw(ArgumentError("invalid removal probability"))
                emit(0,1,0,[k*ψ*(1-r)])
            else
                ρ=BigFloat(get(obs.options,:sampling_probability,NaN)); isfinite(ρ) && 0<=ρ<=1 || throw(ArgumentError("invalid sampling probability"))
                emit(0,1-ρ,0,[ρ^k])
            end
        else
            throw(ArgumentError("unsupported analytical observation kind $kind"))
        end
    end
    # Validate observation kinds even for the zero message.
    kind in (:demographic,:occurrence,:count,:survey,:unrecorded_survey,:presence,:absence,:branching,:tip,:ancestor,:terminal) || throw(ArgumentError("unsupported analytical observation kind $kind"))
    BackwardLikelihood(result;logscale=L.logscale)
end

function backward_apply_observation(L::BackwardLikelihood,model::GeneralizedBDModel,obs::LikelihoodObservation;k::Integer=0)
    if obs.kind==:threshold
        h=get(obs.options,:threshold,obs.value)
        h isa Integer && h>=0 || throw(ArgumentError("threshold must be a nonnegative integer"))
        removal=get(obs.options,:removal,:unknown); d=get(obs.options,:removed_count,nothing)
        removal in (:unknown,:known) && (removal!=:known || d!==nothing) &&
            (d===nothing || (d isa Integer && d>=0)) || throw(ArgumentError("invalid known removal"))
        p=Float64(get(obs.options,:detection,1.0)); r=Float64(get(obs.options,:removal_probability,0.0))
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey probabilities"))
        bits=max(256,maximum((precision(v) for v in values(L.coefficients));init=0),
            128+(0<p<1 ? ceil(Int,-h*log2(min(p,1-p))) : 0))
        bits<=1_000_000 || throw(ArgumentError("threshold precision requirement is too large"))
        return setprecision(BigFloat,bits) do
            survey=d===nothing ? LikelihoodObservation(obs.time,:survey;detection=p,removal_probability=r) :
                LikelihoodObservation(obs.time,:survey;detection=p,removal_probability=r,
                    removal=:known,removed_count=d)
            result=_backward_apply_observation(L,model,survey;k)
            for y in 0:h-1
                count=d===nothing ? LikelihoodObservation(obs.time,:count;value=y,detection=p,removal_probability=r) :
                    LikelihoodObservation(obs.time,:count;value=y,detection=p,removal_probability=r,
                        removal=:known,removed_count=d)
                result=result+(-1)*_backward_apply_observation(L,model,count;k)
            end
            result
        end
    end
    bits=max(256,maximum((precision(v) for v in values(L.coefficients));init=0),
             maximum((precision(u) for ((u,j),v) in L.coefficients);init=0))
    setprecision(BigFloat,bits) do
        if isempty(L.coefficients)
            # Validate the observation even when no basis terms remain.
            _backward_apply_observation(backward_basis(1.0,0),model,obs;k)
            return L
        end
        _backward_apply_observation(L,model,obs;k)
    end
end

"""Terminal likelihood for total population `n`, with `k` reconstructed lineages."""
function backward_fixed_endpoint(n::Integer;k::Integer=0)
    n>=0 && k>=0 || throw(ArgumentError("endpoint and lineage count must be nonnegative"))
    n<k && return BackwardLikelihood()
    hidden=n-k
    backward_basis(0.0,hidden,inv(BigFloat(factorial(big(hidden)))))
end
"""Ratio of absolute basis contributions to their signed sum at state `i`."""
function backward_cancellation(L::BackwardLikelihood,i::Integer)
    i>=0 || throw(ArgumentError("lineage count must be nonnegative"))
    terms=[c*(i<j ? big(0.0) : prod((BigFloat(i-k) for k in 0:j-1);init=big(1.0))*u^(i-j))
           for ((u,j),c) in L.coefficients]
    signed=sum(terms;init=big(0.0)); magnitude=sum(abs,terms;init=big(0.0))
    iszero(signed) ? (iszero(magnitude) ? big(1.0) : BigFloat(Inf)) : magnitude/abs(signed)
end
