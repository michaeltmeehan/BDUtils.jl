"""Directly enumerated finite-state observation kernels.

Rows are post-observation hidden populations and columns are pre-observation
hidden populations. `k` is the number of continuing reconstructed lineages.
Reconstructed individuals cannot be removed before their future genealogical
event.
"""

function _observation_mechanism(model, obs)
    obs.mechanism === nothing && throw(ArgumentError("occurrence requires a mechanism."))
    j=findfirst(m -> m.name==obs.mechanism,model.mechanisms)
    j===nothing && throw(ArgumentError("unknown mechanism $(obs.mechanism)."))
    return model.mechanisms[j]
end

# Fully recorded demographic mechanisms are supported for population-only
# schedules of unmarked binary birth and death events.
function _recorded_demographic_weights(model,obs,k)
    k==0 || throw(ArgumentError("recorded demographic events require a population-only schedule"))
    mech=_observation_mechanism(model,obs)
    mech.role==DemographicEvent || throw(ArgumentError("expected a demographic mechanism"))
    all(o->o.offspring in (0,2),mech.outcomes) ||
        throw(ArgumentError("recorded demographic outcomes must have zero or two offspring"))
    obs.value===nothing || obs.value in (0,2) || throw(ArgumentError("offspring value must be 0 or 2"))
    rate=Float64(mechanism_rate(mech,obs.time))
    [(o.offspring,rate*Float64(o.probability)) for o in mech.outcomes
     if obs.value===nothing || o.offspring==obs.value]
end

function _recorded_demographic_names(model,events,genealogy,k,names)
    records=filter(o->o.kind==:demographic,events)
    isempty(records) && return names
    genealogy===nothing && k==0 && !any(_is_genealogy_event,events) ||
        throw(ArgumentError("recorded demographic events cannot be combined with genealogy"))
    model.nmarks==0 && all(m->m.role==DemographicEvent &&
        all(o->o.offspring in (0,2) && o.probability>=0,m.outcomes),model.mechanisms) ||
        throw(ArgumentError("recorded demographic schedules require unmarked binary demographic mechanisms"))
    for o in records; _recorded_demographic_weights(model,o,0); end
    selected=unique(Symbol[o.mechanism for o in records])
    isempty(names) || Set(names)==Set(selected) ||
        throw(ArgumentError("genealogy_mechanisms must match the fully recorded demographic mechanisms"))
    selected
end

function _matches_removal(status, removed)
    status in (:unknown,nothing) && return true
    status==:removed && return removed
    status==:retained && return !removed
    throw(ArgumentError("removal must be :removed, :retained, or :unknown."))
end

function _survey_reported(obs,y)
    kind=obs.kind
    kind in (:survey,:unrecorded_survey) && return true
    if kind==:count
        lo=get(obs.options,:lower,obs.value); hi=get(obs.options,:upper,obs.value)
        lo isa Integer && hi isa Integer && 0<=lo<=hi || throw(ArgumentError("count bounds must be integers 0 ≤ lower ≤ upper."))
        return lo<=y<=hi
    elseif kind==:threshold
        a=get(obs.options,:threshold,obs.value)
        a isa Integer && a>=0 || throw(ArgumentError("threshold must be a non-negative integer."))
        return y>=a
    elseif kind==:presence
        return Bool(obs.value)==(y>0)
    elseif kind==:absence
        return y==0
    end
    throw(ArgumentError("not a scheduled survey observation."))
end

"Construct a scheduled survey kernel by direct detection/removal enumeration."
function _scheduled_observation_operator(obs,nmax,k)
    p=Float64(get(obs.options,:detection,1.0)); r=Float64(get(obs.options,:removal_probability,0.0))
    isfinite(p) && 0<=p<=1 || throw(ArgumentError("detection must lie in [0,1]."))
    isfinite(r) && 0<=r<=1 || throw(ArgumentError("removal_probability must lie in [0,1]."))
    dknown=get(obs.options,:removed_count,nothing)
    dknown!==nothing && (!(dknown isa Integer) || dknown<0) && throw(ArgumentError("removed_count must be a non-negative integer."))
    get(obs.options,:removal,:unknown) in (:unknown,:known) || throw(ArgumentError("removal must be :known or :unknown."))
    get(obs.options,:removal,:unknown)==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count."))
    U=zeros(Float64,nmax+1,nmax+1)
    for i in 0:nmax, jrec in 0:k, qhidden in 0:i
        y=jrec+qhidden
        _survey_reported(obs,y) || continue
        # Removed reconstructed detections are incompatible and excluded.
        prec=exp(_logchoose(k,jrec,Float64))*(1-p)^(k-jrec)*(p*(1-r))^jrec
        for d in 0:qhidden
            dknown!==nothing && d!=dknown && continue
            ph=exp(_logchoose(i,qhidden,Float64))*p^qhidden*(1-p)^(i-qhidden)*
                exp(_logchoose(qhidden,d,Float64))*r^d*(1-r)^(qhidden-d)
            U[i-d+1,i+1]+=prec*ph
        end
    end
    return sparse(U)
end

function _occurrence_observation_operator(model,obs,nmax,k)
    mech=_observation_mechanism(model,obs); rate=Float64(mechanism_rate(mech,obs.time))
    source=get(obs.options,:source,:both)
    source in (:both,:hidden,:reconstructed) || throw(ArgumentError("source must be :hidden, :reconstructed, or :both."))
    status=get(obs.options,:removal,:unknown)
    status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status."))
    mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
    mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("mark_index is outside model.nmarks."))
    mark===nothing || all(o->length(o.marks)>=mark,mech.outcomes) || throw(ArgumentError("mechanism lacks requested observation mark."))
    J=zeros(Float64,nmax+1,nmax+1)
    for i in 0:nmax
        if source in (:both,:hidden)
            for out in mech.outcomes
                (mark===nothing || out.marks[mark]>0) && _matches_removal(status,out.offspring==0) || continue
                j=i-1+out.offspring
                0<=j<=nmax && (J[j+1,i+1]+=i*rate*Float64(out.probability))
            end
        end
        if source in (:both,:reconstructed) && status!=:removed
            for out in mech.outcomes
                (mark===nothing || out.marks[mark]>0) && out.offspring>=1 || continue
                j=i+out.offspring-1
                j<=nmax && (J[j+1,i+1]+=k*rate*Float64(out.probability))
            end
        end
    end
    return sparse(J)
end

function _genealogical_observation_operator(obs,nmax,k)
    kind=obs.kind
    J=zeros(Float64,nmax+1,nmax+1)
    point_rate(key)=begin
        raw=get(obs.options,key,NaN)
        v=raw isa Real ? raw : applicable(raw,obs.time) ? raw(obs.time) : NaN
        isfinite(v) && v>=0 || throw(ArgumentError("$key must evaluate to a finite non-negative rate."))
        Float64(v)
    end
    if kind==:branching
        λ=point_rate(:branching_rate)
        if k>0
            for i in 0:nmax; J[i+1,i+1]=λ; end
        end
    elseif kind==:tip
        ψ=point_rate(:sampling_rate); r=Float64(get(obs.options,:removal_probability,0.0))
        isfinite(ψ) && ψ>=0 && 0<=r<=1 || throw(ArgumentError("invalid tip rate or removal probability."))
        status=get(obs.options,:removal,:unknown); status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid tip removal status."))
        for i in 0:nmax
            k>0 && _matches_removal(status,true) && (J[i+1,i+1]=ψ*r)
            k>0 && i<nmax && _matches_removal(status,false) && (J[i+2,i+1]=ψ*(1-r))
        end
    elseif kind==:ancestor
        ψ=point_rate(:sampling_rate); r=Float64(get(obs.options,:removal_probability,0.0))
        isfinite(ψ) && ψ>=0 && 0<=r<=1 || throw(ArgumentError("invalid ancestor rate or removal probability."))
        for i in 0:nmax; J[i+1,i+1]=k*ψ*(1-r); end
    elseif kind==:terminal
        ρ=Float64(get(obs.options,:sampling_probability,NaN))
        isfinite(ρ) && 0<=ρ<=1 || throw(ArgumentError("sampling_probability must lie in [0,1]."))
        for i in 0:nmax; J[i+1,i+1]=ρ^k*(1-ρ)^i; end
    else
        throw(ArgumentError("unsupported genealogy event kind."))
    end
    return sparse(J)
end

"""Build an observation matrix directly from event probabilities/intensities.

Rows index post-observation hidden population; columns index pre-observation
hidden population. Scheduled observations are probability kernels. Continuous
occurrences and genealogical events are time-density kernels. The adjoint is
the matrix transpose.
"""
function observation_operator(model::GeneralizedBDModel,obs::LikelihoodObservation,nmax::Integer;k::Integer=0)
    nmax>=0 && k>=0 || throw(ArgumentError("nmax and k must be non-negative."))
    if obs.kind in (:count,:threshold,:presence,:absence,:survey,:unrecorded_survey)
        return _scheduled_observation_operator(obs,nmax,k)
    elseif obs.kind==:occurrence
        return _occurrence_observation_operator(model,obs,nmax,k)
    elseif obs.kind==:demographic
        weights=_recorded_demographic_weights(model,obs,k)
        J=zeros(Float64,nmax+1,nmax+1)
        for i in 1:nmax, (offspring,rate) in weights
            j=i-1+offspring
            0<=j<=nmax && (J[j+1,i+1]+=i*rate)
        end
        return sparse(J)
    elseif obs.kind in (:branching,:tip,:ancestor,:terminal)
        return _genealogical_observation_operator(obs,nmax,k)
    end
    throw(ArgumentError("unsupported observation kind $(obs.kind)."))
end

"Apply an observation matrix to a forward column message." 
apply_observation_forward(K::AbstractMatrix,f::AbstractVector)=K*f
"Apply the adjoint matrix to a backward column likelihood." 
apply_observation_backward(K::AbstractMatrix,b::AbstractVector)=K'*b
