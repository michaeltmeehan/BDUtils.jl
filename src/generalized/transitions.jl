using OrdinaryDiffEq
using OrdinaryDiffEq: ODEProblem, solve, Tsit5

"""Coefficients of `ξ + β*z/(1-η*z)` for one marked transition."""
struct LFTransition{T<:AbstractFloat}
    ξ::T
    β::T
    η::T
end

function evaluate(tr::LFTransition, z::Number)
    d = 1 - tr.η*z
    iszero(d) && throw(DomainError(d, "PGF pole at requested z."))
    return tr.ξ + tr.β*z/d
end

function derivative_z(tr::LFTransition, z::Number)
    d = 1 - tr.η*z
    iszero(d) && throw(DomainError(d, "PGF derivative has a pole at requested z."))
    return tr.β / d^2
end

function _logchoose(n::Integer, k::Integer, ::Type{T}) where {T<:AbstractFloat}
    (k < 0 || k > n) && return -T(Inf)
    k = min(k, n-k)
    acc = zero(T)
    for j in 1:k
        acc += log(T(n-k+j)) - log(T(j))
    end
    return acc
end

@inline _logpower(x::T, n::Integer) where {T<:AbstractFloat} = n == 0 ? zero(T) : (x > 0 ? n*log(x) : -T(Inf))

"""Coefficient `[z^n]G(z)^a`; for unmarked transitions this is a probability."""
function transition_coefficient(tr::LFTransition, a::Integer, n::Integer; admissibility::Symbol=:auto)
    a >= 0 && n >= 0 || throw(ArgumentError("population sizes must be non-negative."))
    admissibility in (:auto,:probability,:subprobability,:weighted) || throw(ArgumentError("admissibility must be :auto, :probability, :subprobability, or :weighted."))
    if admissibility != :weighted
        all(isfinite,(tr.ξ,tr.β,tr.η)) || throw(DomainError(tr,"PGF parameters must be finite."))
        tr.ξ >= 0 && tr.β >= 0 && tr.η >= 0 || throw(DomainError(tr,"nonnegative PGF parameters are required."))
        tr.η < 1 || throw(DomainError(tr,"population PGF requires η < 1."))
        admissibility == :probability && !isapprox(tr.ξ+tr.β/(1-tr.η),1;rtol=1e-10,atol=1e-12) &&
            throw(DomainError(tr,"probability PGF must normalize to one at z=1."))
        admissibility in (:subprobability,:auto) && tr.ξ+tr.β/(1-tr.η) > 1+1e-12 &&
            throw(DomainError(tr,"subprobability PGF must have mass at most one."))
    else
        all(isfinite,(tr.ξ,tr.β,tr.η)) || throw(DomainError(tr,"weighted LF parameters must be finite."))
    end
    T = promote_type(typeof(tr.ξ), typeof(tr.β), typeof(tr.η), Float64)
    ξ, β, η = T(tr.ξ), T(tr.β), T(tr.η)
    a == 0 && return n == 0 ? one(T) : zero(T)
    n == 0 && return ξ^a
    if admissibility == :weighted
        acc=zero(T)
        for j in 1:min(a,n)
            acc += exp(_logchoose(a,j,T)+_logchoose(n-1,j-1,T))*ξ^(a-j)*β^j*η^(n-j)
        end
        return acc
    end
    vals = T[]
    for j in 1:min(a,n)
        v = _logchoose(a,j,T) + _logchoose(n-1,j-1,T) +
            _logpower(ξ,a-j) + _logpower(β,j) + _logpower(η,n-j)
        push!(vals,v)
    end
    isempty(vals) && return zero(T)
    m = maximum(vals)
    return exp(m) * sum(exp(v-m) for v in vals)
end

"""Compute the marked quadratic coefficients directly from event outcomes."""
function marked_quadratic(model::GeneralizedBDModel, t::Real, markers::AbstractVector{<:Real}=ones(model.nmarks))
    length(markers) == model.nmarks || throw(ArgumentError("marker count must equal model.nmarks."))
    all(isfinite, markers) || throw(ArgumentError("markers must be finite."))
    T = promote_type(map(typeof, markers)..., Float64)
    θ = zeros(T, 3)
    for mech in model.mechanisms
        a = T(mechanism_rate(mech, t))
        θ[2] -= a
        for out in mech.outcomes
            weight = T(out.probability)
            @inbounds for j in eachindex(markers)
                weight *= T(markers[j])^out.marks[j]
            end
            θ[out.offspring + 1] += a * weight
        end
    end
    return (θ[3], θ[2], θ[1]) # θ₂, θ₁, θ₀
end

function _lf_from_projective(Φ::AbstractMatrix{T}) where {T<:AbstractFloat}
    A, B0, C, D = Φ[1,1], Φ[1,2], Φ[2,1], Φ[2,2]
    abs(D) > eps(T) * max(abs(A), abs(B0), abs(C), one(T)) ||
        throw(DomainError(D, "linear-fractional normalization is singular at z=0."))
    return LFTransition(B0/D, (A*D-B0*C)/D^2, -C/D)
end

"""Constant-rate transition by the fundamental matrix exponential."""
function transition_matrix(model::GeneralizedBDModel, s::Real, t::Real;
                           markers::AbstractVector{<:Real}=ones(model.nmarks))
    t >= s || throw(ArgumentError("transition requires s ≤ t."))
    isfinite(s) && isfinite(t) || throw(ArgumentError("transition times must be finite."))
    T = promote_type(typeof(float(s)), typeof(float(t)), Float64)
    t == s && return LFTransition(zero(T), one(T), zero(T))
    θ₂, θ₁, θ₀ = marked_quadratic(model, (s+t)/2, markers)
    # Constant-rate evaluator is intentionally only valid for scalar rates.
    all(mech -> mech.rate isa Real, model.mechanisms) ||
        throw(ArgumentError("transition_matrix requires constant-rate mechanisms."))
    B = T[θ₁ θ₀; -θ₂ 0]
    return _lf_from_projective(exp((t-s)*B))
end

function _lf_rhs!(du, u, ctx, t)
    model, markers = ctx
    θ₂, θ₁, θ₀ = marked_quadratic(model, t, markers)
    ξ, β, η = u
    du[1] = θ₀*β
    du[2] = (θ₁ + 2θ₀*η)*β
    du[3] = θ₂ + θ₁*η + θ₀*η^2
    return nothing
end

"""Integrate the forward LF parameter equations for deterministic rates."""
function transition_ode(model::GeneralizedBDModel, s::Real, t::Real;
                        markers::AbstractVector{<:Real}=ones(model.nmarks),
                        alg=Tsit5(), reltol=1e-10, abstol=1e-12, kwargs...)
    t >= s || throw(ArgumentError("transition requires s ≤ t."))
    isfinite(s) && isfinite(t) || throw(ArgumentError("transition times must be finite."))
    T = promote_type(typeof(float(s)), typeof(float(t)), Float64)
    t == s && return LFTransition(zero(T), one(T), zero(T))
    prob = ODEProblem(_lf_rhs!, T[0, 1, 0], (T(s), T(t)), (model, T.(markers)))
    sol = solve(prob, alg; reltol, abstol, kwargs...)
    occursin("Success", string(sol.retcode)) || throw(ErrorException("transition ODE failed: $(sol.retcode)"))
    u = sol.u[end]
    all(isfinite, u) || throw(ErrorException("transition ODE returned non-finite coefficients."))
    return LFTransition(u[1], u[2], u[3])
end

function _lf_backward_rhs!(du, u, ctx, age)
    model, markers, terminal_time = ctx
    t = terminal_time - age
    θ₂, θ₁, θ₀ = marked_quadratic(model, t, markers)
    ξ, β, η = u
    du[1] = θ₂*ξ^2 + θ₁*ξ + θ₀
    du[2] = (θ₁ + 2θ₂*ξ)*β
    du[3] = θ₂*β
    return nothing
end

"""Integrate the backward-in-start-time LF equations from terminal time `t`."""
function transition_backward(model::GeneralizedBDModel, s::Real, t::Real;
                             markers=ones(model.nmarks), alg=Tsit5(), reltol=1e-10,
                             abstol=1e-12, kwargs...)
    t >= s || throw(ArgumentError("transition requires s ≤ t."))
    isfinite(s) && isfinite(t) || throw(ArgumentError("transition times must be finite."))
    T = promote_type(typeof(float(s)), typeof(float(t)), Float64)
    t == s && return LFTransition(zero(T), one(T), zero(T))
    prob = ODEProblem(_lf_backward_rhs!, T[0, 1, 0], (zero(T), T(t-s)),
                      (model, T.(markers), T(t)))
    sol = solve(prob, alg; reltol, abstol, kwargs...)
    occursin("Success", string(sol.retcode)) || throw(ErrorException("backward transition ODE failed: $(sol.retcode)"))
    u = sol.u[end]
    all(isfinite, u) || throw(ErrorException("backward transition ODE returned non-finite coefficients."))
    return LFTransition(u[1], u[2], u[3])
end

"""Compose chronological transition maps, applying `first` then `second`."""
function compose_transitions(first::LFTransition, second::LFTransition)
    T=promote_type(typeof(first.ξ),typeof(second.ξ))
    first=LFTransition(T(first.ξ),T(first.β),T(first.η)); second=LFTransition(T(second.ξ),T(second.β),T(second.η))
    d = one(T) - first.η*second.ξ
    abs(d) > eps(T) || throw(DomainError(d, "singular linear-fractional composition."))
    return LFTransition(first.ξ + first.β*second.ξ/d,
                        first.β*second.β/d^2,
                        second.η + first.η*second.β/d)
end

function transition_piecewise(model::GeneralizedBDModel, s::Real, t::Real;
                              markers=ones(model.nmarks), kwargs...)
    t >= s || throw(ArgumentError("transition requires s ≤ t."))
    cuts = sort(unique(vcat([s, t], [b for mech in model.mechanisms if mech.rate isa PiecewiseConstantRate
                                      for b in mech.rate.breakpoints if s < b < t])))
    T = promote_type(typeof(float(s)), typeof(float(t)), Float64,
        map(m -> m.rate isa Real ? typeof(m.rate) : Float64, model.mechanisms)...,
        map(typeof, markers)...)
    out = LFTransition(zero(T), one(T), zero(T))
    for j in 1:length(cuts)-1
        piece = transition_ode(model, cuts[j], cuts[j+1]; markers, kwargs...)
        piece = LFTransition(T(piece.ξ), T(piece.β), T(piece.η))
        out = compose_transitions(out, piece)
    end
    return out
end
