# Expand [w^d x^j] G_z(u+x,w)^k G(u+x,w)^i in the derivative
# basis (i)_l a^(i-l), with a=G(u,0). The constant-free remainder is
# nilpotent in the joint marker/x algebra, so the binomial expansion terminates.
function _marked_backward_basis(series,u,j,k)
    marker_dims=size(series.ξ)
    dims=(marker_dims...,j+1); m=prod(marker_dims); n=prod(dims)
    ξ=zeros(BigFloat,n); β=similar(ξ); η=similar(ξ)
    fill!(β,0); fill!(η,0)
    ξ[1:m].=vec(series.ξ); β[1:m].=vec(series.β); η[1:m].=vec(series.η)
    z=zeros(BigFloat,n); z[1]=u
    j>0 && (z[m+1]=1)
    mul(a,b)=_marker_product(a,b,dims)
    unit=zeros(BigFloat,n); unit[1]=1
    eta_z=mul(η,z); den=1-eta_z[1]
    den>0 || throw(DomainError(den,"marked backward pole"))
    delta=eta_z/den; delta[1]=0
    invden=copy(unit); power=copy(unit)
    order=sum(d-1 for d in dims)
    for _ in 1:order
        power=mul(power,delta); invden .+= power
    end
    invden ./= den
    g=ξ+mul(mul(β,z),invden)
    node=g[1]
    -big"1e-12"<=node<=1+big"1e-12" || throw(DomainError(node,"invalid backward node"))
    node=clamp(node,big(0.0),big(1.0)) # LF roundoff at the unit boundary
    gp=mul(β,mul(invden,invden))
    pref=_marker_power(gp,k,dims)
    dg=copy(g); dg[1]=0
    power=copy(unit); coeff=zeros(BigFloat,m,order+1)
    offset=j*m
    for l in 0:order
        v=mul(pref,power)
        coeff[:,l+1].=v[offset+1:offset+m].*(BigFloat(factorial(big(j)))/factorial(big(l)))
        power=mul(power,dg)
    end
    node,coeff
end

"""Pull back remaining-count derivative-basis likelihoods across a marked interval.

Keys of `future` are remaining budgets at the right endpoint. The returned
keys are remaining budgets at the left endpoint. Only increments within the
provided window bounds are represented. Genealogy mode uses the same
compatible generator convention as the cumulative smoother.
"""
function backward_marked_interval(future::AbstractDict,model::GeneralizedBDModel,
        s::Real,t::Real,windows::AbstractVector{<:CumulativeCountObservation};
        genealogy::Bool=false,genealogy_k::Integer=0,genealogy_mechanisms=Symbol[],
        reltol=1e-10,abstol=1e-12)
    isfinite(s)&&isfinite(t)&&s<=t && genealogy_k>=0 && (genealogy || genealogy_k==0) ||
        throw(ArgumentError("invalid marked backward interval"))
    !isempty(windows) && all(w->w.start<=s<=t<=w.stop,windows) ||
        throw(ArgumentError("windows must cover the interval"))
    _cc_check_mechanisms(model,windows)
    bounds=Tuple(w.count for w in windows); dims=Tuple(b+1 for b in bounds)
    for (idx,L) in future
        idx isa Tuple && length(idx)==length(bounds) &&
            all(j->idx[j] isa Integer && 0<=idx[j]<=bounds[j],eachindex(bounds)) &&
            L isa BackwardLikelihood || throw(ArgumentError("invalid future count likelihood"))
    end
    series=_cumulative_marked_series(model,s,t,windows;genealogy,genealogy_mechanisms,reltol,abstol)
    cache=Dict{Tuple,Any}(); out=Dict{Tuple,BackwardLikelihood}()
    for ri in CartesianIndices(dims)
        r=Tuple(ri).-1; terms=Dict{Tuple{BigFloat,Int},BigFloat}()
        for (remaining,L) in future
            all(j->remaining[j]<=r[j],eachindex(bounds)) || continue
            d=Tuple(r[j]-remaining[j] for j in eachindex(bounds))
            di=LinearIndices(dims)[CartesianIndex(d .+ 1)]
            scale=exp(BigFloat(L.logscale))
            for ((u,j),c) in L.coefficients
                node,coeff=get!(cache,(u,j)) do
                    _marked_backward_basis(series,u,j,Int(genealogy_k))
                end
                for l in 0:size(coeff,2)-1
                    value=c*scale*coeff[di,l+1]
                    iszero(value) && continue
                    key=(node,l); terms[key]=get(terms,key,big(0.0))+value
                end
            end
        end
        isempty(terms) || (out[r]=BackwardLikelihood(terms))
    end
    out
end

function _backward_point_polynomial(L::BackwardLikelihood,h,polynomial)
    out=Dict{Tuple{BigFloat,Int},BigFloat}()
    for ((u,j),c) in L.coefficients
        _backward_emit!(out,u,j,h,1,0,BigFloat(c).*BigFloat.(polynomial))
    end
    BackwardLikelihood(out;logscale=L.logscale)
end

"""Apply a point observation to remaining-count derivative-basis messages.

Outcome-specific increments are applied before combining likelihoods.
`k` is the reconstructed lineage count just before the observation.
"""
function backward_marked_observation(future::AbstractDict,model::GeneralizedBDModel,
        obs::LikelihoodObservation,windows::AbstractVector{<:CumulativeCountObservation};
        k::Integer=0,active=Bool[w.start<=obs.time<w.stop for w in windows])
    k>=0 && length(active)==length(windows) && all(x->x isa Bool,active) ||
        throw(ArgumentError("invalid lineage count or active flags"))
    _cc_check_mechanisms(model,windows)
    bounds=Tuple(w.count for w in windows)
    for (idx,L) in future
        idx isa Tuple && length(idx)==length(bounds) &&
            all(j->idx[j] isa Integer && 0<=idx[j]<=bounds[j],eachindex(bounds)) &&
            L isa BackwardLikelihood || throw(ArgumentError("invalid future count likelihood"))
    end
    out=Dict{Tuple,BackwardLikelihood}()
    function emit(delta,transform)
        for (remaining,L) in future
            r=Tuple(remaining[j]+(active[j] ? delta[j] : 0) for j in eachindex(bounds))
            all(j->r[j]<=bounds[j],eachindex(bounds)) || continue
            term=transform(L)
            isempty(term.coefficients) && continue
            out[r]=haskey(out,r) ? out[r]+term : term
        end
    end
    zero_delta=ntuple(_->0,length(bounds))
    if obs.kind==:occurrence
        mech=_observation_mechanism(model,obs)
        source=get(obs.options,:source,:both); source in (:both,:hidden,:reconstructed) ||
            throw(ArgumentError("invalid occurrence source"))
        status=get(obs.options,:removal,:unknown)
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        rate=BigFloat(mechanism_rate(mech,obs.time))
        for (oi,outcome) in enumerate(mech.outcomes)
            (mark===nothing || outcome.marks[mark]>0) &&
                _matches_removal(status,outcome.offspring==0) || continue
            d=_cc_increment(mech.name,outcome.offspring,windows,oi)
            a=rate*BigFloat(outcome.probability)
            if source in (:both,:hidden)
                poly=zeros(BigFloat,outcome.offspring+1); poly[end]=a
                emit(d,L->_backward_point_polynomial(L,1,poly))
            end
            if source in (:both,:reconstructed) && outcome.offspring>0 && k>0
                poly=zeros(BigFloat,outcome.offspring)
                poly[end]=a*(outcome.offspring==2 ? 2k : k)
                emit(d,L->_backward_point_polynomial(L,0,poly))
            end
        end
    elseif obs.kind==:tip
        k>0 || return out
        raw=get(obs.options,:sampling_rate,NaN); rate=BigFloat(raw isa Real ? raw : raw(obs.time))
        r=BigFloat(get(obs.options,:removal_probability,0.0)); status=get(obs.options,:removal,:unknown)
        for (removed,offspring,p) in ((true,0,r),(false,1,1-r))
            _matches_removal(status,removed) || continue
            d=_positive_marker_genealogy_increment(obs,offspring,windows,active)
            poly=zeros(BigFloat,offspring+1); poly[end]=rate*p
            emit(d,L->_backward_point_polynomial(L,0,poly))
        end
    elseif obs.kind in (:branching,:ancestor)
        d=_positive_marker_genealogy_increment(obs,obs.kind==:branching ? 2 : 1,windows,active)
        emit(d,L->backward_apply_observation(L,model,obs;k))
    else
        emit(zero_delta,L->backward_apply_observation(L,model,obs;k))
    end
    out
end

"""Run a cumulative backward recursion in the derivative basis.

Messages are dictionaries keyed by remaining counts in the active window
order. At a window stop its remaining coordinate must be zero; at its start
the preceding message selects the full reported budget. No population cutoff
is used. The return value contains pre/post messages and active-window order.
"""
function analytical_cumulative_backward(model::GeneralizedBDModel,
        observations::AbstractVector{<:LikelihoodObservation},
        windows::AbstractVector{<:CumulativeCountObservation},horizon::Real;
        origin::Real=0.0,query_times=Float64[],terminal_z::Real=1.0,
        genealogy=nothing,initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        genealogy_mechanisms=Symbol[],reltol=1e-10,abstol=1e-12)
    isfinite(origin)&&isfinite(horizon)&&origin<=horizon &&
        isfinite(terminal_z)&&0<=terminal_z<=1 && initial_lineages>=0 ||
        throw(ArgumentError("invalid cumulative backward interval or terminal weight"))
    !isempty(windows) && all(w->origin<=w.start<w.stop<=horizon,windows) ||
        throw(ArgumentError("invalid cumulative windows"))
    _cc_check_mechanisms(model,windows)
    gevents=genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ?
        genealogy.events : throw(ArgumentError("invalid genealogy schedule"))
    obs=vcat(collect(observations),collect(gevents))
    genealogy_on=genealogy!==nothing || initial_lineages>0
    all(o->origin<=o.time<=horizon && o.kind in (:count,:survey,:unrecorded_survey,:presence,:absence,:threshold,
        :occurrence,:branching,:tip,:ancestor,:terminal),obs) || throw(ArgumentError("invalid observation"))
    all(o->!(o.kind in (:branching,:tip,:ancestor,:terminal)) || genealogy_on,obs) ||
        throw(ArgumentError("genealogy observation without observed genealogy"))
    all(t->isfinite(t)&&origin<=t<=horizon,query_times) || throw(ArgumentError("invalid query time"))
    any(o->o.kind!=:occurrence && any(w->o.time==w.start||o.time==w.stop,windows),obs) &&
        throw(ArgumentError("scheduled observation tied to a window boundary"))
    for t in unique(o.time for o in obs)
        same=[o for o in obs if o.time==t]
        length(same)<=1 && continue
        any(o->o.kind in (:occurrence,:branching,:tip,:ancestor,:terminal) ||
            Float64(get(o.options,:removal_probability,0.0))>0,same) &&
            throw(ArgumentError("ambiguous coincident observations"))
    end
    times=sort!(unique!(Float64[origin,horizon,query_times...,
        (w.start for w in windows)...,(w.stop for w in windows)...,(o.time for o in obs)...]))
    active=Int[]; k=Int(initial_lineages); stages=Dict{Float64,Any}()
    for t in times
        before=copy(active); kbefore=k
        append!(active,(j for j in eachindex(windows) if windows[j].start==t))
        full=copy(active); events=NamedTuple[]
        for o in obs
            o.time==t || continue
            push!(events,(observation=o,k=k))
            k=_next_k(k,o); k>=0 || throw(ArgumentError("negative reconstructed lineage count"))
        end
        filter!(j->windows[j].stop!=t,active)
        stages[t]=(pre=before,full=full,post=copy(active),events=events,kpre=kbefore,kpost=k)
    end
    b=Dict{Tuple,BackwardLikelihood}(()=>backward_basis(terminal_z,0))
    result=Dict{Float64,Any}()
    for j in length(times):-1:1
        t=times[j]; stage=stages[t]; post=b
        # Reverse the extraction of closed windows: only zero remaining
        # budget is compatible at the instant a window closes.
        full=Dict{Tuple,BackwardLikelihood}()
        for (idx,L) in b
            expanded=Tuple(begin
                p=findfirst(==(w),stage.post)
                p===nothing ? 0 : idx[p]
            end for w in stage.full)
            full[expanded]=L
        end
        tracked=windows[stage.full]
        flags=Bool[w.start<=t<w.stop for w in tracked]
        for event in reverse(stage.events)
            full=backward_marked_observation(full,model,event.observation,tracked;k=event.k,active=flags)
        end
        # Reverse activation: before the start the entire reported budget
        # remains, and the newly activated coordinate is removed.
        pre=Dict{Tuple,BackwardLikelihood}()
        for (idx,L) in full
            all(p->stage.full[p] in stage.pre || idx[p]==windows[stage.full[p]].count,
                eachindex(stage.full)) || continue
            reduced=Tuple(idx[findfirst(==(w),stage.full)] for w in stage.pre)
            pre[reduced]=L
        end
        result[t]=(pre=pre,post=post,active_pre=stage.pre,active_post=stage.post,
            k_pre=stage.kpre,k_post=stage.kpost)
        j==1 && break
        s=times[j-1]; tracked=windows[stage.pre]
        if isempty(tracked)
            b=Dict(idx=>backward_apply_interval(L,model,s,t;genealogy=genealogy_on,
                genealogy_k=stage.kpre,genealogy_mechanisms,reltol,abstol) for (idx,L) in pre)
        else
            b=backward_marked_interval(pre,model,s,t,tracked;genealogy=genealogy_on,
                genealogy_k=stage.kpre,genealogy_mechanisms,reltol,abstol)
        end
    end
    (times=times,backward=result)
end

"""Pair a derivative-basis backward likelihood with a positive population PGF."""
function cumulative_backward_pair(initial::PositiveForwardLikelihood,L::BackwardLikelihood)
    sum((c*positive_derivative(initial.expression,u,j) for ((u,j),c) in L.coefficients);
        init=big(0.0))*exp(BigFloat(initial.logscale)+BigFloat(L.logscale))
end
