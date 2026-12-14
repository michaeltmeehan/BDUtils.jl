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
    kind in (_LIKELIHOOD_OBSERVATION_KINDS..., :survey, :unrecorded_survey, :threshold, :absence) ||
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

"Empirical cutoff convergence by doubling the hidden population cutoff." 
function truncation_diagnostics(run::Function, cutoffs::AbstractVector{<:Integer}; tol=1e-6)
    length(cutoffs)>=2 || throw(ArgumentError("at least two cutoffs are required."))
    issorted(cutoffs) && all(diff(cutoffs).>0) || throw(ArgumentError("cutoffs must increase."))
    results=[run(n) for n in cutoffs]
    errors=[abs(results[i].loglik-results[i-1].loglik) for i in 2:length(results)]
    return (cutoffs=collect(cutoffs),results=results,success=last(errors)<=tol,
            successive_loglik_differences=errors,criterion=tol,rigorous_bound=false)
end
