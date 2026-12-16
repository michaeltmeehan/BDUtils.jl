const _LIKELIHOOD_OBSERVATION_KINDS = (:occurrence, :count, :presence, :branching, :tip, :ancestor, :terminal)

"""A finite-state representation of one observation in a single-type record.

`kind` is one of `:occurrence`, `:count`, `:presence`, `:branching`, `:tip`,
`:ancestor`, or `:terminal`. `value` and `options` describe the recorded outcome.
Times refer to the post-propagation observation boundary. `missing` genealogy
is represented by `nothing`; an observed empty genealogy is `GenealogySchedule([])`.
"""
struct LikelihoodObservation{T,V,O}
    time::T
    kind::Symbol
    mechanism::Union{Nothing,Symbol}
    value::V
    options::O
end

function LikelihoodObservation(time::Real, kind::Symbol; mechanism=nothing, value=nothing, kwargs...)
    isfinite(time) || throw(ArgumentError("observation time must be finite."))
    kind in (_LIKELIHOOD_OBSERVATION_KINDS..., :survey, :unrecorded_survey, :threshold, :absence, :demographic) ||
        throw(ArgumentError("unsupported observation kind: $kind"))
    opts = (; kwargs...)
    return LikelihoodObservation(float(time), kind, mechanism, value, opts)
end

"""A reconstructed genealogy event schedule; empty means observed no events."""
struct GenealogySchedule{T<:AbstractFloat}
    events::Vector{LikelihoodObservation{T}}
    function GenealogySchedule(events::AbstractVector{<:LikelihoodObservation})
        all(e -> e.kind in (:branching, :tip, :ancestor, :terminal), events) ||
            throw(ArgumentError("genealogy schedules accept genealogy observations only."))
        T = promote_type(Float64, map(e -> typeof(e.time), events)...)
        es = LikelihoodObservation{T}[]
        append!(es, (LikelihoodObservation(T(e.time), e.kind; mechanism=e.mechanism,
                                           value=e.value, e.options...) for e in events))
        sort!(es; by=e -> e.time)
        new{T}(es)
    end
end

"Build the population CTMC generator directly from event offspring outcomes." 
function population_generator(model::GeneralizedBDModel, t::Real, nmax::Integer;
                              mechanisms=nothing)
    nmax >= 0 || throw(ArgumentError("nmax must be non-negative."))
    allowed = mechanisms === nothing ? nothing : Set(Symbol.(mechanisms))
    rows = Int[]; cols = Int[]; vals = Float64[]
    for n in 0:nmax
        exit = 0.0
        for mech in model.mechanisms
            allowed !== nothing && !(mech.name in allowed) && continue
            rate = Float64(mechanism_rate(mech, t)) * n
            rate == 0 && continue
            for out in mech.outcomes
                q = rate * Float64(out.probability)
                dest = n - 1 + out.offspring
                dest < 0 && throw(ArgumentError("offspring outcome creates a negative population."))
                if dest != n
                    exit += q
                    if dest <= nmax
                        push!(rows, n+1); push!(cols, dest+1); push!(vals, q)
                    end
                end
            end
        end
        push!(rows, n+1); push!(cols, n+1); push!(vals, -exit)
    end
    return sparse(rows, cols, vals, nmax+1, nmax+1)
end

"Genealogy-compatible interval operator for fixed reconstructed lineage count k." 
function genealogy_generator(λ::Real, μ::Real, γ::Real, k::Integer, imax::Integer)
    λ >= 0 && μ >= 0 && γ >= 0 || throw(ArgumentError("rates must be non-negative."))
    k >= 0 && imax >= 0 || throw(ArgumentError("state bounds must be non-negative."))
    rows=Int[]; cols=Int[]; vals=Float64[]
    for i in 0:imax
        push!(rows,i+1); push!(cols,i+1); push!(vals,-Float64(γ)*(k+i))
        if i < imax
            push!(rows,i+1); push!(cols,i+2); push!(vals,Float64(λ)*(2k+i))
        end
        if i > 0
            push!(rows,i+1); push!(cols,i); push!(vals,Float64(μ)*i)
        end
    end
    sparse(rows,cols,vals,imax+1,imax+1)
end

"Constant-rate finite-state propagator using a matrix exponential." 
function finite_state_propagator(Q::AbstractMatrix, Δt::Real)
    Δt >= 0 && isfinite(Δt) || throw(ArgumentError("elapsed time must be finite and non-negative."))
    size(Q,1) == size(Q,2) || throw(DimensionMismatch("generator must be square."))
    return exp(Matrix(Q)' * Δt)
end

"Likelihood weight for one direct observation, indexed by pre-observation population n." 
function observation_weights(model::GeneralizedBDModel, obs::LikelihoodObservation, nmax::Integer)
    0 <= nmax || throw(ArgumentError("nmax must be non-negative."))
    w=zeros(Float64,nmax+1)
    if obs.kind == :count
        detected=Float64(get(obs.options,:detection,1.0))
        0 <= detected <= 1 || throw(ArgumentError("detection must lie in [0,1]."))
        lower=get(obs.options,:lower,obs.value); upper=get(obs.options,:upper,obs.value)
        lower isa Integer && upper isa Integer && 0 <= lower <= upper ||
            throw(ArgumentError("count observation needs integer bounds 0 ≤ lower ≤ upper."))
        removal=get(obs.options,:removal,nothing)
        removal_probability=Float64(get(obs.options,:removal_probability,0.0))
        0 <= removal_probability <= 1 || throw(ArgumentError("removal_probability must lie in [0,1]."))
        for n in 0:nmax
            total=0.0
            for r in 0:n
                lower <= r <= upper || continue
                p=binomial(n,r)*detected^r*(1-detected)^(n-r)
                if removal !== nothing
                    removal in (:known,:unknown) || throw(ArgumentError("removal must be :known or :unknown."))
                    # The count records detected individuals; removal count is integrated
                    # unless `removed_count` is supplied.
                    removed=get(obs.options,:removed_count,nothing)
                    if removed !== nothing
                        0 <= removed <= r || continue
                        p *= binomial(r,removed)*removal_probability^removed*(1-removal_probability)^(r-removed)
                    end
                end
                total += p
            end
            w[n+1]=total
        end
        return w
    end
    if obs.kind == :occurrence
        obs.mechanism === nothing && throw(ArgumentError("occurrence requires mechanism."))
        mech=findfirst(m -> m.name == obs.mechanism, model.mechanisms)
        mech === nothing && throw(ArgumentError("unknown mechanism $(obs.mechanism)."))
        m=model.mechanisms[mech]
        outcome= get(obs.options, :removal, :unknown)
        markidx=get(obs.options, :mark_index, 1)
        1 <= markidx <= model.nmarks || throw(ArgumentError("invalid mark_index."))
        all(o -> length(o.marks) >= markidx, m.outcomes) ||
            throw(ArgumentError("selected mechanism does not carry the requested mark."))
        for n in 0:nmax
            w[n+1]=n*Float64(mechanism_rate(m,obs.time))*sum(Float64(o.probability) for o in m.outcomes
                if o.marks[markidx] > 0 && (outcome == :unknown || (outcome == :removed && o.offspring==0) ||
                    (outcome == :retained && o.offspring>0)))
        end
    elseif obs.kind == :presence
        present=Bool(obs.value)
        pdet=get(obs.options,:detection,1.0)
        prem=get(obs.options,:removal_probability,0.0)
        0 <= pdet <= 1 && 0 <= prem <= 1 || throw(ArgumentError("survey probabilities must lie in [0,1]."))
        for n in 0:nmax
            pabs=(1-pdet)^n
            w[n+1]=present ? 1-pabs : pabs
            if get(obs.options,:removing, false) && present
                w[n+1] *= (1-prem)^n
            end
        end
    elseif obs.kind in (:branching, :tip, :ancestor, :terminal)
        # Genealogical point-event kernels are supplied by genealogy_event_weights below.
        return genealogy_event_weights(model, obs, nmax)
    else
        throw(ArgumentError("unsupported observation kind $(obs.kind)."))
    end
    return w
end

function genealogy_event_weights(model::GeneralizedBDModel, obs::LikelihoodObservation, nmax::Integer)
    λ=get(obs.options,:branching_rate, nothing)
    λ === nothing && throw(ArgumentError("genealogical event requires branching_rate."))
    kind=obs.kind
    return [kind == :branching ? Float64(λ)*n*(n-1) :
            kind == :tip ? Float64(get(obs.options,:sampling_rate,0.0))*n :
            kind == :ancestor ? Float64(get(obs.options,:sampling_rate,0.0))*n :
            Float64(get(obs.options,:terminal_probability,0.0))^n for n in 0:nmax]
end

"""Compare finite-state results across increasing population cutoffs.

Diagnostics are empirical comparisons, not rigorous approximation bounds.
Impossible results (`loglik == -Inf`) are retained in the report and do not
count as a successful comparison. Conditional PMFs are compared after
zero-extending the smaller support. `truncation_diagnostics(run, cutoffs)`
retains the historical generic runner interface.
"""
function truncation_diagnostics(results::AbstractVector; cutoffs=nothing,
        loglik_atol=1e-6, pmf_tv_tol=1e-5, mean_atol=1e-4, mean_rtol=1e-4,
        variance_atol=1e-3, variance_rtol=1e-4, quantile_atol=0.0,
        quantiles=(0.05,0.5,0.95), boundary_tol=1e-4)
    length(results)>=2 || throw(ArgumentError("at least two cutoff results are required."))
    ns=cutoffs===nothing ? (all(r->hasproperty(r,:population_cutoff),results) ?
        [getproperty(r,:population_cutoff) for r in results] : collect(1:length(results))) : collect(cutoffs)
    length(ns)==length(results) && issorted(ns) && all(diff(ns).>0) ||
        throw(ArgumentError("cutoffs must be strictly increasing and match results."))
    for x in (loglik_atol,pmf_tv_tol,mean_atol,mean_rtol,variance_atol,variance_rtol,quantile_atol,boundary_tol)
        isfinite(x)&&x>=0 || throw(ArgumentError("convergence tolerances must be finite and non-negative."))
    end
    all(q->0<=q<=1,quantiles) || throw(ArgumentError("quantiles must lie in [0,1]."))
    _pmf(x,which)=x===nothing ? nothing : hasproperty(x,which) ? getproperty(x,which) : nothing
    _stats(x,which)=x===nothing ? nothing : getproperty(x,which)
    _quantile(x,q,which)=Float64(getproperty(x,which)(q))
    _rel(a,b)=abs(a-b)/max(abs(a),abs(b),eps(Float64))
    compare(a,b)=begin
        if a===nothing || b===nothing
            return (available=false, tv=Inf, metrics=nothing)
        end
        names=(:hidden_pmf,:total_pmf)
        summaries=Dict{Symbol,Any}()
        for name in names
            pa=_pmf(a,name); pb=_pmf(b,name)
            n=max(length(pa),length(pb)); xa=zeros(n); xb=zeros(n)
            xa[1:length(pa)].=pa; xb[1:length(pb)].=pb
            tv=0.5sum(abs.(xa.-xb))
            mk=name==:hidden_pmf ? :mean_hidden : :mean_total
            vk=name==:hidden_pmf ? :variance_hidden : :variance_total
            ma=_stats(a,mk); mb=_stats(b,mk); va=_stats(a,vk); vb=_stats(b,vk)
            qs=[(probability=q,absolute=abs(_quantile(a,q,name==:hidden_pmf ? :quantile_hidden : :quantile_total)-
                    _quantile(b,q,name==:hidden_pmf ? :quantile_hidden : :quantile_total))) for q in quantiles]
            summaries[name]=(tv=tv,mean_absolute=abs(ma-mb),mean_relative=_rel(ma,mb),
                variance_absolute=abs(va-vb),variance_relative=_rel(va,vb),
                quantiles=qs,boundary_a=pa[end],boundary_b=pb[end])
        end
        return (available=true,tv=max(summaries[:hidden_pmf].tv,summaries[:total_pmf].tv),metrics=summaries)
    end
    pairs=NamedTuple[]
    for j in 2:length(results)
        a=results[j-1]; b=results[j]
        da=hasproperty(a,:loglik) ? a.loglik : NaN; db=hasproperty(b,:loglik) ? b.loglik : NaN
        bothfinite=isfinite(da)&&isfinite(db)
        ld=bothfinite ? abs(da-db) : (da==db ? 0.0 : Inf)
        (hasproperty(a,:smoothed) && hasproperty(b,:smoothed)) ||
            throw(ArgumentError("results must contain smoothed summaries; use the generic legacy runner for likelihood-only records."))
        keys=intersect(collect(Base.keys(a.smoothed)),collect(Base.keys(b.smoothed)))
        at=Dict{Any,Any}()
        for t in keys
            for side in (:pre,:post)
                x=getproperty(a.smoothed[t],side); y=getproperty(b.smoothed[t],side)
                at[(t,side)]=compare(x,y)
            end
        end
        available=all(v->v.available,values(at)) && !isempty(at)
        diagnostics_ok=available && all(v->begin
            m=v.metrics
            all(s->s.tv<=pmf_tv_tol && s.mean_absolute<=mean_atol && s.mean_relative<=mean_rtol &&
                s.variance_absolute<=variance_atol && s.variance_relative<=variance_rtol &&
                all(q->q.absolute<=quantile_atol,s.quantiles) &&
                s.boundary_a<=boundary_tol && s.boundary_b<=boundary_tol, values(m))
        end,values(at))
        push!(pairs,(lower=ns[j-1],upper=ns[j],loglik_difference=ld,
            summaries=at,impossible_lower=da==-Inf,impossible_upper=db==-Inf,
            success=ld<=loglik_atol && diagnostics_ok && da!=-Inf && db!=-Inf))
    end
    return (cutoffs=Int.(ns),results=results,pairs=pairs,success=last(pairs).success,
        successive_loglik_differences=[x.loglik_difference for x in pairs],
        tolerances=(loglik_atol=loglik_atol,pmf_tv_tol=pmf_tv_tol,mean_atol=mean_atol,
          mean_rtol=mean_rtol,variance_atol=variance_atol,variance_rtol=variance_rtol,
          quantile_atol=quantile_atol,quantiles=collect(quantiles),boundary_tol=boundary_tol),
        rigorous_bound=false,interpretation=:empirical_cutoff_comparison)
end

function truncation_diagnostics(run::Function, cutoffs::AbstractVector{<:Integer}; tol=1e-6, kwargs...)
    length(cutoffs)>=2 || throw(ArgumentError("at least two cutoffs are required."))
    issorted(cutoffs) && all(diff(cutoffs).>0) || throw(ArgumentError("cutoffs must increase."))
    results=[run(n) for n in cutoffs]
    if all(r->hasproperty(r,:smoothed),results)
        return truncation_diagnostics(results;cutoffs,loglik_atol=tol,kwargs...)
    end
    errors=[abs(results[i].loglik-results[i-1].loglik) for i in 2:length(results)]
    return (cutoffs=collect(cutoffs),results=results,success=isfinite(last(errors))&&last(errors)<=tol,
        successive_loglik_differences=errors,criterion=tol,rigorous_bound=false,
        interpretation=:empirical_cutoff_comparison)
end

"Run a population smoother with empirical adaptive cutoff comparisons."
function adaptive_finite_state_smooth(run::Function; initial_cutoff::Integer,
        max_cutoff::Integer, growth=2.0, consecutive::Integer=2,
        max_states::Integer=2_000_000,max_matrix_entries::Integer=25_000_000,
        loglik_atol=1e-6,pmf_tv_tol=1e-5,mean_atol=1e-4,mean_rtol=1e-4,
        variance_atol=1e-3,variance_rtol=1e-4,quantile_atol=0.0,
        quantiles=(0.05,0.5,0.95),boundary_tol=1e-4,
        kwargs...)
    0<=initial_cutoff<=max_cutoff || throw(ArgumentError("require 0 ≤ initial_cutoff ≤ max_cutoff."))
    consecutive>=1 || throw(ArgumentError("consecutive must be positive."))
    max_states>0 && max_matrix_entries>0 || throw(ArgumentError("computational limits must be positive."))
    growth isa Function || (growth isa Real && isfinite(growth) && growth>1) ||
        throw(ArgumentError("growth must be a function or a real factor greater than one."))
    cuts=Int[]; results=Any[]; status=:max_cutoff_reached; streak=0; lastdiag=nothing
    n=Int(initial_cutoff)
    while n<=max_cutoff
        estimated=n+1
        states=estimated
        if haskey(kwargs,:counts)
            states *= prod((c.count+1 for c in kwargs[:counts]);init=1)
        end
        states<=max_states || (status=:max_states_reached; break)
        (haskey(kwargs,:counts) ? length(cuts)+1 : 1)*states^2<=max_matrix_entries ||
            (status=:max_matrix_entries_reached; break)
        limits=haskey(kwargs,:counts) ? (;max_states,max_matrix_entries) : NamedTuple()
        result=try run(n;limits...,kwargs...) catch e
            if e isa ArgumentError && (occursin("max_states",sprint(showerror,e)) || occursin("max_matrix_entries",sprint(showerror,e)))
                status=occursin("max_states",sprint(showerror,e)) ? :max_states_reached : :max_matrix_entries_reached
                break
            end
            rethrow()
        end
        push!(cuts,n); push!(results,result)
        if length(results)>=2
            lastdiag=truncation_diagnostics(results[end-1:end];cutoffs=cuts[end-1:end],
                loglik_atol,pmf_tv_tol,mean_atol,mean_rtol,variance_atol,variance_rtol,
                quantile_atol,quantiles,boundary_tol)
            if lastdiag.success
                streak+=1
                if streak>=consecutive; status=:converged; break; end
            else
                streak=0
            end
        end
        n2=growth isa Function ? Int(growth(n)) : round(Int,n*growth)
        n2=max(n+1,n2)
        n=n2>max_cutoff ? max_cutoff+1 : n2
    end
    return (result=isempty(results) ? nothing : last(results),cutoffs=cuts,results=results,
        diagnostics=lastdiag,status=status,converged=status==:converged,
        reason=status==:converged ? :tolerances_met : status,
        rigorous_bound=false,max_states=Int(max_states),max_matrix_entries=Int(max_matrix_entries))
end
