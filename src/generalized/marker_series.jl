function _marker_product(a::AbstractVector{T}, b::AbstractVector{T}, dims::Tuple) where {T<:AbstractFloat}
    length(a) == length(b) == prod(dims) || throw(DimensionMismatch("marker-series dimensions disagree."))
    out = zeros(T, length(a))
    ci, li = CartesianIndices(dims), LinearIndices(dims)
    for i in eachindex(a), j in eachindex(b)
        ai, bj = Tuple(ci[i]), Tuple(ci[j])
        valid = true
        for d in eachindex(dims)
            if ai[d] + bj[d] - 2 >= dims[d]
                valid = false
                break
            end
        end
        valid || continue
        k = li[CartesianIndex(ntuple(d -> ai[d] + bj[d] - 1, length(dims)))]
        out[k] += a[i] * b[j]
    end
    return out
end

function _marker_power(a::Vector{T}, p::Integer, dims::Tuple) where {T<:AbstractFloat}
    p >= 0 || throw(ArgumentError("series powers must be non-negative."))
    out = zeros(T, length(a)); out[1] = one(T)
    base = copy(a); q = p
    while q > 0
        isodd(q) && (out = _marker_product(out, base, dims))
        q >>= 1
        q > 0 && (base = _marker_product(base, base, dims))
    end
    return out
end

function _marker_theta(model::GeneralizedBDModel, t, orders::Vector{Int}, ::Type{T}) where {T<:AbstractFloat}
    dims = Tuple(orders .+ 1)
    θ₂, θ₁, θ₀ = zeros(T, prod(dims)), zeros(T, prod(dims)), zeros(T, prod(dims))
    ci, li = CartesianIndices(dims), LinearIndices(dims)
    for mech in model.mechanisms
        rate = T(mechanism_rate(mech, t))
        θ₁[1] -= rate
        for outcome in mech.outcomes
            all(outcome.marks .<= orders) || continue
            idx = CartesianIndex(ntuple(d -> outcome.marks[d] + 1, length(orders)))
            k = li[idx]
            coeff = rate * T(outcome.probability)
            outcome.offspring == 2 && (θ₂[k] += coeff)
            outcome.offspring == 1 && (θ₁[k] += coeff)
            outcome.offspring == 0 && (θ₀[k] += coeff)
        end
    end
    return θ₂, θ₁, θ₀, dims
end

function _marker_lf_rhs!(du, u, ctx, t)
    model, orders, T = ctx
    θ₂, θ₁, θ₀, dims = _marker_theta(model, t, orders, T)
    L = length(θ₀)
    ξ, β, η = view(u, 1:L), view(u, L+1:2L), view(u, 2L+1:3L)
    dξ, dβ, dη = view(du, 1:L), view(du, L+1:2L), view(du, 2L+1:3L)
    copyto!(dξ, _marker_product(θ₀, β, dims))
    copyto!(dβ, _marker_product(θ₁, β, dims) .+ 2 .* _marker_product(_marker_product(θ₀, η, dims), β, dims))
    η² = _marker_product(η, η, dims)
    copyto!(dη, θ₂ .+ _marker_product(θ₁, η, dims) .+ _marker_product(θ₀, η², dims))
    return nothing
end

"""Integrate LF parameters as truncated multivariate marker power series."""
function transition_marker_series(model::GeneralizedBDModel, s::Real, t::Real,
                                  orders::AbstractVector{<:Integer};
                                  alg=Tsit5(), reltol=1e-10, abstol=1e-12,
                                  rate_change_times=Float64[],kwargs...)
    t >= s || throw(ArgumentError("transition requires s ≤ t."))
    isfinite(s) && isfinite(t) || throw(ArgumentError("transition times must be finite."))
    length(orders) == model.nmarks || throw(ArgumentError("one truncation order is required per marker."))
    all(>=(0), orders) || throw(ArgumentError("marker truncation orders must be non-negative."))
    model.nmarks > 0 || throw(ArgumentError("marker-series extraction requires at least one marker."))
    T = promote_type(typeof(float(s)), typeof(float(t)), Float64)
    o = Int.(orders); dims = Tuple(o .+ 1); L = prod(dims)
    u0 = zeros(T, 3L); u0[L+1] = one(T)
    t == s && return (ξ=reshape(copy(u0[1:L]), dims), β=reshape(copy(u0[L+1:2L]), dims), η=reshape(copy(u0[2L+1:3L]), dims))
    cuts=_rate_cuts(model,T(s),T(t),rate_change_times)
    u=u0
    for j in 1:length(cuts)-1
        a,b=cuts[j],cuts[j+1]
        prob = ODEProblem(_marker_lf_rhs!, u, (T(a), T(b)), (model, o, T))
        sol = solve(prob, alg; reltol, abstol, kwargs...)
        occursin("Success", string(sol.retcode)) || throw(ErrorException("marker-series ODE failed: $(sol.retcode)"))
        u=sol.u[end]
    end
    all(isfinite, u) || throw(ErrorException("marker-series ODE returned non-finite coefficients."))
    return (ξ=reshape(copy(u[1:L]), dims), β=reshape(copy(u[L+1:2L]), dims), η=reshape(copy(u[2L+1:3L]), dims))
end

"""Extract `[w^counts z^n]G(z,w)^a` for finite labelled marker counts."""
function marked_transition_coefficient(model::GeneralizedBDModel, s::Real, t::Real,
                                       a::Integer, n::Integer, counts::AbstractVector{<:Integer}; kwargs...)
    a >= 0 && n >= 0 || throw(ArgumentError("population sizes must be non-negative."))
    length(counts) == model.nmarks || throw(ArgumentError("one count is required per marker."))
    all(>=(0), counts) || throw(ArgumentError("marker counts must be non-negative."))
    series = transition_marker_series(model, s, t, counts; kwargs...)
    dims = Tuple(Int.(counts) .+ 1)
    ξ, β, η = vec(series.ξ), vec(series.β), vec(series.η)
    T = eltype(ξ)
    coeff = zeros(T, length(ξ))
    if a == 0
        coeff[1] = n == 0 ? one(T) : zero(T)
    elseif n == 0
        coeff .= _marker_power(ξ, a, dims)
    else
        for j in 1:min(a,n)
            factor = exp(_logchoose(a,j,T) + _logchoose(n-1,j-1,T))
            term = _marker_product(_marker_power(ξ,a-j,dims), _marker_power(β,j,dims), dims)
            term = _marker_product(term, _marker_power(η,n-j,dims), dims)
            coeff .+= factor .* term
        end
    end
    idx = CartesianIndex(ntuple(d -> Int(counts[d])+1, length(counts)))
    return coeff[LinearIndices(dims)[idx]]
end
