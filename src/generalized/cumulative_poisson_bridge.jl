"""Sample a homogeneous Poisson event path conditioned on cumulative windows.

This is the static-population, self-event bridge used as an elementary
conditional-trajectory law. All windows must observe the same Poisson event
process. Overlapping windows are handled by exact enumeration of the
disjoint-segment event-count allocations. Event times are conditionally
uniform within each segment.
"""
function homogeneous_poisson_cumulative_bridge_sample(rng::AbstractRNG,
        windows::AbstractVector{<:CumulativeCountObservation};
        rate::Real,origin=nothing,horizon=nothing,
        max_allocations::Integer=1_000_000)
    isempty(windows) && throw(ArgumentError("at least one cumulative window is required"))
    isfinite(rate)&&rate>=0 || throw(ArgumentError("rate must be finite and nonnegative"))
    origin=origin===nothing ? minimum(c.start for c in windows) : Float64(origin)
    horizon=horizon===nothing ? maximum(c.stop for c in windows) : Float64(horizon)
    isfinite(origin)&&isfinite(horizon)&&origin<horizon ||
        throw(ArgumentError("require finite origin < horizon"))
    max_allocations>0 || throw(ArgumentError("max_allocations must be positive"))
    mechanism=first(windows).mechanism
    all(c->c.mechanism==mechanism,windows) ||
        throw(ArgumentError("all windows must observe the same Poisson event process"))
    all(c->origin<=c.start<c.stop<=horizon&&c.count>=0,windows) ||
        throw(ArgumentError("invalid cumulative window or count"))

    boundaries=sort!(unique!(vcat(Float64(origin),Float64(horizon),
        [Float64(c.start) for c in windows],[Float64(c.stop) for c in windows])))
    segments=[(left=boundaries[i],right=boundaries[i+1],
        active=findall(j->windows[j].start<=boundaries[i]&&boundaries[i+1]<=windows[j].stop,
            eachindex(windows))) for i in 1:length(boundaries)-1]
    targets=Int[c.count for c in windows]
    accumulated=zeros(Int,length(windows)); allocation=zeros(Int,length(segments))
    allocations=Vector{Vector{Int}}(); weights=BigFloat[]; visited=Ref(0)
    function enumerate_allocations(i::Int,weight::BigFloat)
        if i>length(segments)
            visited[]+=1
            visited[]<=max_allocations || throw(ArgumentError(
                "cumulative count allocation enumeration exceeds max_allocations=$max_allocations"))
            accumulated==targets || return
            push!(allocations,copy(allocation)); push!(weights,weight)
            return
        end
        segment=segments[i]
        if isempty(segment.active)
            allocation[i]=0
            enumerate_allocations(i+1,weight)
            return
        end
        max_count=minimum(targets[j]-accumulated[j] for j in segment.active)
        max_count<0 && return
        θ=BigFloat(rate)*BigFloat(segment.right-segment.left)
        for n in 0:max_count
            (iszero(θ)&&n>0) && continue
            w=iszero(θ) ? one(BigFloat) : θ^n/BigFloat(factorial(big(n)))
            allocation[i]=n
            for j in segment.active; accumulated[j]+=n; end
            enumerate_allocations(i+1,weight*w)
            for j in segment.active; accumulated[j]-=n; end
        end
    end
    enumerate_allocations(1,one(BigFloat))
    isempty(allocations) && throw(ArgumentError("cumulative count record has zero Poisson probability"))
    total=sum(weights)
    target=BigFloat(rand(rng))*total; running=zero(BigFloat); selected=lastindex(weights)
    for i in eachindex(weights)
        running+=weights[i]
        if target<running
            selected=i; break
        end
    end
    chosen=allocations[selected]
    event_times=Float64[]; segment_counts=copy(chosen)
    covered_duration=0.0
    for (i,segment) in enumerate(segments)
        duration=segment.right-segment.left
        if isempty(segment.active)
            covered_duration+=0.0
            rate>0 || continue
            t=segment.left
            while true
                t+=randexp(rng)/rate
                t<segment.right || break
                push!(event_times,t); segment_counts[i]+=1
            end
        else
            covered_duration+=duration
            for _ in 1:chosen[i]
                push!(event_times,segment.left+duration*rand(rng))
            end
        end
    end
    sort!(event_times)
    loglikelihood=-Float64(rate)*covered_duration+Float64(log(total))
    (event_times=event_times,segment_counts=segment_counts,
     segments=[(s.left,s.right,s.active) for s in segments],
     loglikelihood=loglikelihood,allocations=length(allocations),
     mechanism,rate=Float64(rate),origin=Float64(origin),horizon=Float64(horizon))
end
