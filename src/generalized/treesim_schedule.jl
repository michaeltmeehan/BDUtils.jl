"""Convert a supported single-root TreeSim tree to a genealogy schedule.

`origin` and `horizon` are explicit because a pruned tree does not encode either
the process start or the observation cutoff. Rates are supplied by node kind;
TreeSim does not store them. A terminal mass sample is added only when
`terminal_sampling_probability` is explicitly supplied.
"""
function treesim_genealogy_schedule(tree::TreeSim.Tree; origin::Real,
        horizon::Real, branching_rate, sampling_rate,
        removal_probability::Real, terminal_sampling_probability=nothing)
    isfinite(origin) && isfinite(horizon) && origin < horizon ||
        throw(ArgumentError("require finite origin < horizon."))
    0 <= removal_probability <= 1 || throw(ArgumentError("removal_probability must lie in [0,1]."))
    _check_constant_likelihood_tree(tree)
    root = TreeSim.root(tree)
    tree.time[root] == origin || throw(ArgumentError("TreeSim root time must equal the explicit process origin."))
    all(t -> origin <= t <= horizon, tree.time) || throw(ArgumentError("tree node lies outside [origin,horizon]."))
    point_rate(x,t) = begin
        y=x isa Real ? x : x(t)
        isfinite(y) && y >= 0 || throw(ArgumentError("TreeSim event rates must be finite and non-negative."))
        Float64(y)
    end
    event_pairs=Tuple{Int,LikelihoodObservation}[]
    for i in eachindex(tree)
        kind=tree.kind[i]; t=tree.time[i]
        kind==TreeSim.Root && continue
        if kind==TreeSim.Binary
            push!(event_pairs,(i,LikelihoodObservation(t,:branching;branching_rate=point_rate(branching_rate,t))))
        elseif kind==TreeSim.SampledLeaf
            push!(event_pairs,(i,LikelihoodObservation(t,:tip;sampling_rate=point_rate(sampling_rate,t),
                removal_probability=Float64(removal_probability),removal=:unknown)))
        elseif kind==TreeSim.SampledUnary
            push!(event_pairs,(i,LikelihoodObservation(t,:ancestor;sampling_rate=point_rate(sampling_rate,t),
                removal_probability=Float64(removal_probability))))
        end
    end
    sort!(event_pairs;by=x->(x[2].time,x[1]))
    events=LikelihoodObservation[last(x) for x in event_pairs]
    if terminal_sampling_probability !== nothing
        0 <= terminal_sampling_probability <= 1 || throw(ArgumentError("terminal sampling probability must lie in [0,1]."))
        push!(events,LikelihoodObservation(horizon,:terminal;sampling_probability=Float64(terminal_sampling_probability)))
    end
    schedule=GenealogySchedule(events)
    k=1; counts=Int[k]; trajectory=NamedTuple[]
    for e in schedule.events
        pre=k
        e.kind==:branching && (k+=1)
        e.kind==:tip && (k-=1)
        k>=0 || throw(ArgumentError("tree events imply a negative reconstructed lineage count."))
        push!(counts,k)
        push!(trajectory,(time=Float64(e.time),kind=e.kind,k_pre=pre,k_post=k))
    end
    return (origin=Float64(origin),horizon=Float64(horizon),k0=1,
        schedule=schedule,lineage_event_counts=counts,
        lineage_event_times=Float64[e.time for e in schedule.events],
        lineage_trajectory=trajectory)
end
