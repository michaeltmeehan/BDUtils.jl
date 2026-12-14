"""One possible binary-replacement outcome of an event mechanism."""
struct BranchingOutcome{T<:AbstractFloat}
    offspring::Int
    probability::T
    marks::Vector{Int}
end

function BranchingOutcome(offspring::Integer, probability::Real, marks::AbstractVector{<:Integer}=Int[])
    0 <= offspring <= 2 || throw(ArgumentError("binary replacement offspring must be 0, 1, or 2."))
    T = promote_type(typeof(probability), Float64)
    p = T(probability)
    isfinite(p) && 0 <= p <= 1 || throw(ArgumentError("outcome probability must be in [0, 1]."))
    all(>=(0), marks) || throw(ArgumentError("mark counts must be non-negative."))
    return BranchingOutcome{T}(Int(offspring), p, Int.(marks))
end

"""Biological role of a mechanism, independent of observation/reporting status."""
@enum MechanismRole GenealogicalSampling ComplementarySampling DemographicEvent

"""A per-capita event mechanism with deterministic time-varying rate."""
struct MarkedBranchingMechanism{F,O<:AbstractVector{<:BranchingOutcome}}
    name::Symbol
    rate::F
    outcomes::O
    role::MechanismRole
    function MarkedBranchingMechanism(name::Symbol, rate, outcomes::AbstractVector{<:BranchingOutcome}; role::MechanismRole=ComplementarySampling)
        isempty(outcomes) && throw(ArgumentError("a mechanism needs at least one outcome."))
        T = promote_type(map(x -> typeof(x.probability), outcomes)...)
        isapprox(sum(x.probability for x in outcomes), one(T); rtol=0, atol=100eps(T)) ||
            throw(ArgumentError("outcome probabilities must sum to one."))
        nmarks = length(first(outcomes).marks)
        all(x -> length(x.marks) == nmarks, outcomes) ||
            throw(ArgumentError("all outcomes in a mechanism must have the same number of marks."))
        _validate_rate_value(rate isa Real ? rate : nothing)
        collected = collect(outcomes)
        return new{typeof(rate),typeof(collected)}(name, rate, collected, role)
    end
end

_validate_rate_value(::Nothing) = nothing
function _validate_rate_value(x::Real)
    isfinite(x) && x >= 0 || throw(ArgumentError("event rates must be finite and non-negative."))
    return nothing
end

@inline function mechanism_rate(mech::MarkedBranchingMechanism, t::Real)
    a = mech.rate isa Real ? mech.rate : mech.rate(t)
    _validate_rate_value(a)
    return a
end

"""General single-type model for binary marked branching events."""
struct GeneralizedBDModel{M<:AbstractVector{<:MarkedBranchingMechanism}}
    mechanisms::M
    nmarks::Int
    function GeneralizedBDModel(mechanisms::AbstractVector{<:MarkedBranchingMechanism}, nmarks::Integer)
        nmarks >= 0 || throw(ArgumentError("nmarks must be non-negative."))
        all(mech -> all(length(out.marks) == nmarks for out in mech.outcomes), mechanisms) ||
            throw(ArgumentError("each outcome must provide exactly nmarks mark counts."))
        new{typeof(collect(mechanisms))}(collect(mechanisms), Int(nmarks))
    end
end

_genealogy_role_names(model::GeneralizedBDModel, names) =
    isempty(names) ? Symbol[m.name for m in model.mechanisms if m.role == GenealogicalSampling] : Symbol.(names)

"""Construct a right-continuous piecewise-constant scalar schedule."""
struct PiecewiseConstantRate{T<:AbstractFloat}
    breakpoints::Vector{T}
    values::Vector{T}
    function PiecewiseConstantRate(breakpoints::AbstractVector{<:Real}, values::AbstractVector{<:Real})
        length(values) == length(breakpoints) + 1 || throw(ArgumentError("provide one more value than breakpoints."))
        T = promote_type(eltype(float.(breakpoints)), eltype(float.(values)), Float64)
        b = T.(breakpoints); v = T.(values)
        all(isfinite, b) && issorted(b) && all(diff(b) .> 0) ||
            throw(ArgumentError("breakpoints must be finite and strictly increasing."))
        all(x -> isfinite(x) && x >= 0, v) || throw(ArgumentError("rates must be finite and non-negative."))
        new{T}(b, v)
    end
end

function (schedule::PiecewiseConstantRate)(t::Real)
    isfinite(t) || throw(ArgumentError("time must be finite."))
    return schedule.values[searchsortedlast(schedule.breakpoints, t) + 1]
end
