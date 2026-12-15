"""A cumulative count window for one labelled event mechanism.

The window is `[start, stop)`: an event at `start` is included and one at
`stop` is excluded. `outcomes` optionally selects contributing offspring
classes. Alternatively, `outcome_indices` selects individual entries from the
mechanism's outcome vector, including cases where outcomes share offspring
number. Without either selector, each event of the named mechanism contributes
one.
"""
struct CumulativeCountObservation{T<:Real}
    mechanism::Symbol
    start::T
    stop::T
    count::Int
    outcomes::Union{Nothing,Vector{Int}}
    outcome_indices::Union{Nothing,Vector{Int}}
    function CumulativeCountObservation(mechanism::Symbol, start::Real, stop::Real,
                                       count::Integer; outcomes=nothing,outcome_indices=nothing)
        isfinite(start) && isfinite(stop) && start < stop ||
            throw(ArgumentError("cumulative count requires finite start < stop."))
        count >= 0 || throw(ArgumentError("cumulative count must be non-negative."))
        selected = outcomes === nothing ? nothing : Int.(collect(outcomes))
        selected_indices=outcome_indices===nothing ? nothing : Int.(collect(outcome_indices))
        selected===nothing || selected_indices===nothing || throw(ArgumentError("choose either outcomes or outcome_indices, not both."))
        selected === nothing || all(x -> 0 <= x <= 2, selected) ||
            throw(ArgumentError("contributing offspring outcomes must be 0, 1, or 2."))
        selected===nothing || sort!(selected)
        selected_indices===nothing || all(>(0),selected_indices) || throw(ArgumentError("outcome_indices must be positive."))
        selected_indices===nothing || sort!(selected_indices)
        length(unique(something(selected, Int[]))) == length(something(selected, Int[])) ||
            throw(ArgumentError("count window repeats an offspring outcome selector."))
        length(unique(something(selected_indices,Int[])))==length(something(selected_indices,Int[])) ||
            throw(ArgumentError("count window repeats an outcome index selector."))
        new{Float64}(mechanism, Float64(start), Float64(stop), Int(count), selected, selected_indices)
    end
end

function _cc_bounds(active)
    Tuple(c.count for c in active)
end

function _cc_dimension(nmax, active)
    d = (Int(nmax) + 1) * prod((c.count + 1 for c in active); init=1)
    d
end

function _cc_state_index(pop::Int, counts::Tuple, nmax::Int, bounds::Tuple)
    idx = pop
    stride = nmax + 1
    for j in eachindex(bounds)
        idx += stride * counts[j]
        stride *= bounds[j] + 1
    end
    idx + 1
end

function _cc_decode(idx::Int, nmax::Int, bounds::Tuple)
    z = idx - 1
    pop = z % (nmax + 1)
    z ÷= nmax + 1
    counts = Int[]
    for bound in bounds
        push!(counts, z % (bound + 1))
        z ÷= bound + 1
    end
    pop, Tuple(counts)
end

function _cc_check_mechanisms(model, windows)
    for c in windows
        matches=count(m->m.name==c.mechanism,model.mechanisms)
        matches==1 || throw(ArgumentError(matches==0 ?
            "cumulative-count window names an unknown mechanism." :
            "cumulative-count mechanism identifier is ambiguous because model names are duplicated."))
    end
    for c in windows
        mech = only(filter(m -> m.name == c.mechanism, model.mechanisms))
        if c.outcomes !== nothing
            allowed = Set(o.offspring for o in mech.outcomes)
            all(x -> x in allowed, c.outcomes) ||
                throw(ArgumentError("count window selects an offspring outcome absent from its mechanism."))
        elseif c.outcome_indices !== nothing
            all(x->1<=x<=length(mech.outcomes),c.outcome_indices) ||
                throw(ArgumentError("count window selects an outcome index absent from its mechanism."))
        end
    end
    nothing
end

function _cc_increment(mechname, offspring, windows, outcome_index=nothing)
    ntuple(j -> begin
        c = windows[j]
        selected=c.outcome_indices===nothing ? (c.outcomes===nothing || offspring in c.outcomes) :
            (outcome_index!==nothing && outcome_index in c.outcome_indices)
        c.mechanism == mechname && selected ? 1 : 0
    end, length(windows))
end

"""Direct finite generator on `(hidden population, accumulated counters)`.

Rows are destination states and columns are source states. In genealogy mode,
`genealogy_mechanisms` identifies sampling channels whose hazards compete with
the observed genealogy. Compatible events are split by offspring outcome;
reconstructed removals are omitted. This is independent event enumeration and
does not call the C1 marked PGF implementation.
"""
function cumulative_count_generator(model::GeneralizedBDModel, t::Real,
        nmax::Integer, active::AbstractVector{<:CumulativeCountObservation};
        genealogy::Bool=false, k::Integer=0, genealogy_mechanisms=Symbol[],
        max_states::Integer=2_000_000)
    nmax >= 0 && k >= 0 || throw(ArgumentError("state bounds must be non-negative."))
    all(c -> isfinite(c.start) && c.start < c.stop, active) ||
        throw(ArgumentError("invalid active cumulative interval."))
    _cc_check_mechanisms(model, active)
    genea = Set(_genealogy_role_names(model,genealogy_mechanisms))
    all(x -> count(m -> m.name == x, model.mechanisms)==1, genea) ||
        throw(ArgumentError("genealogy_mechanisms contains an unknown or ambiguous mechanism."))
    bounds = _cc_bounds(active)
    d = _cc_dimension(nmax, active)
    d <= max_states || throw(ArgumentError("augmented state dimension $d exceeds max_states=$max_states."))
    rows=Int[]; cols=Int[]; vals=Float64[]
    for source in 1:d
        i, counts = _cc_decode(source, Int(nmax), bounds)
        if !genealogy
            # Ordinary population CTMC. A self-event with a count increment is
            # an off-diagonal augmented transition; an unrecorded self-event
            # leaves the generator unchanged.
            for mech in model.mechanisms, (oi,out) in enumerate(mech.outcomes)
                q = i * Float64(mechanism_rate(mech,t)) * Float64(out.probability)
                q == 0 && continue
                dest = i - 1 + out.offspring
                delta = _cc_increment(mech.name, out.offspring, active, oi)
                feasible = all(counts[j] + delta[j] <= bounds[j] for j in eachindex(bounds))
                if !feasible || dest > nmax
                    push!(rows,source); push!(cols,source); push!(vals,-q)
                elseif dest != i || any(>(0),delta)
                    target=_cc_state_index(dest,ntuple(j->counts[j]+delta[j],length(bounds)),Int(nmax),bounds)
                    push!(rows,target); push!(cols,source); push!(vals,q)
                    push!(rows,source); push!(cols,source); push!(vals,-q)
                end
            end
        else
            # Genealogy-compatible weight operator. The diagonal contains the
            # full competing-event hazard γ(k+i), including events incompatible
            # with the observed genealogy. Compatible off-diagonal rates are
            # accumulated separately and may therefore yield positive row sums.
            gamma = sum(Float64(mechanism_rate(m,t)) for m in model.mechanisms)
            push!(rows,source); push!(cols,source); push!(vals,-gamma*(k+i))
            for mech in model.mechanisms, (oi,out) in enumerate(mech.outcomes)
                # A sampling channel tied to the observed genealogy is a
                # competing hazard outside an active cumulative window. Once
                # its count window is active, enumerate its compatible latent
                # outcomes and apply each window's outcome selector.
                if mech.name in genea && !any(c->c.mechanism==mech.name,active)
                    continue
                end
                a = Float64(mechanism_rate(mech,t)) * Float64(out.probability)
                a == 0 && continue
                # Compatible hidden and reconstructed contributions. A hidden
                # birth has rate iλ; side-branch assignments have rate 2kλ.
                # Retained events increment the count without changing i;
                # removing events are possible only on hidden individuals.
                q = out.offspring == 2 ? a*(i+2k) :
                    out.offspring == 1 ? a*(i+k) : a*i
                q == 0 && continue
                dest = out.offspring == 2 ? i+1 : out.offspring == 0 ? i-1 : i
                delta = _cc_increment(mech.name,out.offspring,active,oi)
                if any(counts[j]+delta[j]>bounds[j] for j in eachindex(bounds)) || dest>nmax
                    # Competing hazard is already present on the diagonal.
                    continue
                end
                target=_cc_state_index(dest,ntuple(j->counts[j]+delta[j],length(bounds)),Int(nmax),bounds)
                if target != source
                    push!(rows,target); push!(cols,source); push!(vals,q)
                end
            end
        end
    end
    sparse(rows,cols,vals,d,d)
end

function _cc_propagator(model,s,t,nmax,active;kwargs...)
    d=_cc_dimension(nmax,active)
    d<=get(kwargs,:max_states,2_000_000) ||
        throw(ArgumentError("augmented state dimension $d exceeds configured max_states."))
    s==t && return Matrix{Float64}(I,d,d)
    cuts=_rate_cuts(model,s,t,get(kwargs,:rate_change_times,Float64[]))
    if all(m->m.rate isa Union{Real,PiecewiseConstantRate},model.mechanisms)
        K=Matrix{Float64}(I,d,d)
        for j in 1:length(cuts)-1
            a,b=cuts[j],cuts[j+1]
            G=cumulative_count_generator(model,(a+b)/2,nmax,active;
                genealogy=get(kwargs,:genealogy,false),k=get(kwargs,:k,0),
                genealogy_mechanisms=get(kwargs,:genealogy_mechanisms,Symbol[]),
                max_states=get(kwargs,:max_states,2_000_000))
            K=exp(Matrix(G)*(b-a))*K
        end
        return K
    end
    rhs! = (du,u,ctx,time) -> begin
        G=cumulative_count_generator(model,time,nmax,active;genealogy=ctx.genealogy,
            k=ctx.k,genealogy_mechanisms=ctx.genealogy_mechanisms,max_states=ctx.max_states)
        mul!(reshape(du,d,d),Matrix(G),reshape(u,d,d))
        nothing
    end
    ctx=(genealogy=get(kwargs,:genealogy,false),k=get(kwargs,:k,0),
         genealogy_mechanisms=get(kwargs,:genealogy_mechanisms,Symbol[]),
         max_states=get(kwargs,:max_states,2_000_000))
    prob=ODEProblem(rhs!,vec(Matrix{Float64}(I,d,d)),(s,t),ctx)
    sol=solve(prob,Tsit5();reltol=get(kwargs,:reltol,1e-9),abstol=get(kwargs,:abstol,1e-11))
    occursin("Success",string(sol.retcode)) || error("augmented generator solve failed: $(sol.retcode)")
    reshape(copy(sol.u[end]),d,d)
end

function _cc_apply!(f, logscale, K, timeline, label)
    raw=K*f
    fn,scale,_=_checked_rescale(raw,logscale;label)
    fn===nothing && return (nothing,-Inf)
    push!(timeline,K)
    fn,scale
end

function _cc_lift_operator(K,nmax,active)
    bounds=_cc_bounds(active); d=_cc_dimension(nmax,active)
    out=zeros(Float64,d,d)
    for a in 0:prod((b+1 for b in bounds);init=1)-1, col in 0:nmax, row in 0:nmax
        cc=_cc_decode(a*(nmax+1)+col+1,nmax,bounds)[2]
        out[_cc_state_index(row,cc,nmax,bounds),_cc_state_index(col,cc,nmax,bounds)] = K[row+1,col+1]
    end
    out
end

function _cc_occurrence_components(model,o,nmax,k)
    mech=_observation_mechanism(model,o)
    rate=Float64(mechanism_rate(mech,o.time))
    source=get(o.options,:source,:both)
    source in (:both,:hidden,:reconstructed) || throw(ArgumentError("source must be :both, :hidden, :reconstructed, or :hidden."))
    status=get(o.options,:removal,:unknown)
    status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status."))
    mark=get(o.options,:mark_index,model.nmarks==0 ? nothing : 1)
    mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("invalid mark_index."))
    all(x->mark===nothing || length(x.marks)>=mark,mech.outcomes) || throw(ArgumentError("mechanism lacks selected mark."))
    terms=Tuple{Int,Int,Matrix{Float64}}[]
    for (oi,out) in enumerate(mech.outcomes)
        (mark===nothing || out.marks[mark]>0) || continue
        M=zeros(Float64,nmax+1,nmax+1)
        removed=out.offspring==0
        if source in (:both,:hidden) && _matches_removal(status,removed)
            for i in 1:nmax+1
                i0=i-1; q=i0*rate*Float64(out.probability); dest=i0-1+out.offspring
                0<=dest<=nmax && (M[dest+1,i]+=q)
            end
        end
        if source in (:both,:reconstructed) && !removed && _matches_removal(status,false)
            for i in 0:nmax
                dest=i+out.offspring-1
                sidebranches=out.offspring==2 ? 2k : k
                dest<=nmax && (M[dest+1,i+1]+=sidebranches*rate*Float64(out.probability))
            end
        end
        push!(terms,(oi,out.offspring,M))
    end
    terms
end

function _cc_lift_occurrence(model,o,nmax,k,active)
    bounds=_cc_bounds(active); d=_cc_dimension(nmax,active); out=zeros(Float64,d,d)
    for (oi,offspring,M) in _cc_occurrence_components(model,o,nmax,k)
        delta=_cc_increment(o.mechanism,offspring,active,oi)
        for a in 0:prod((b+1 for b in bounds);init=1)-1, col in 0:nmax, row in 0:nmax
            q=M[row+1,col+1]; q==0 && continue
            cc=_cc_decode(a*(nmax+1)+col+1,nmax,bounds)[2]
            any(cc[j]+delta[j]>bounds[j] for j in eachindex(bounds)) && continue
            nc=ntuple(j->cc[j]+delta[j],length(bounds))
            out[_cc_state_index(row,nc,nmax,bounds),_cc_state_index(col,cc,nmax,bounds)] += q
        end
    end
    out
end

function _cc_lift_tip(model,o,nmax,k,active)
    bounds=_cc_bounds(active); d=_cc_dimension(nmax,active); out=zeros(Float64,d,d)
    ψraw=get(o.options,:sampling_rate,NaN); ψ=ψraw isa Real ? Float64(ψraw) : applicable(ψraw,o.time) ? Float64(ψraw(o.time)) : NaN
    r=Float64(get(o.options,:removal_probability,0.0)); status=get(o.options,:removal,:unknown)
    isfinite(ψ)&&ψ>=0&&0<=r<=1 || throw(ArgumentError("invalid tip rate or removal probability."))
    status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid tip removal status."))
    for (offspring,qfactor) in ((0,r),(1,1-r))
        _matches_removal(status,offspring==0) || continue
        delta=_cc_increment(o.mechanism,offspring,active)
        for a in 0:prod((b+1 for b in bounds);init=1)-1, col in 0:nmax
            i,colcc=_cc_decode(a*(nmax+1)+col+1,nmax,bounds)
            dest=offspring==0 ? i : i+1
            dest<=nmax || continue
            any(colcc[j]+delta[j]>bounds[j] for j in eachindex(bounds)) && continue
            nc=ntuple(j->colcc[j]+delta[j],length(bounds))
            out[_cc_state_index(dest,nc,nmax,bounds),_cc_state_index(i,colcc,nmax,bounds)] += ψ*qfactor
        end
    end
    out
end

function _cc_lift_marked_scalar(o,nmax,k,active; offspring, rate)
    bounds=_cc_bounds(active); d=_cc_dimension(nmax,active); out=zeros(Float64,d,d)
    delta=_cc_increment(o.mechanism,offspring,active)
    for a in 0:prod((b+1 for b in bounds);init=1)-1,i in 0:nmax
        cc=_cc_decode(a*(nmax+1)+i+1,nmax,bounds)[2]
        any(cc[j]+delta[j]>bounds[j] for j in eachindex(bounds)) && continue
        nc=ntuple(j->cc[j]+delta[j],length(bounds))
        ix=_cc_state_index(i,nc,nmax,bounds)
        out[ix,_cc_state_index(i,cc,nmax,bounds)] += rate
    end
    out
end

function _cc_lift_point(model,o,nmax,k,active)
    if o.kind in (:tip,:branching,:ancestor) && any(c->c.mechanism==o.mechanism && c.outcome_indices!==nothing,active)
        throw(ArgumentError("outcome_indices apply to continuous mechanism outcomes, not genealogy point operators."))
    end
    if o.kind==:occurrence && any(c->c.mechanism==o.mechanism,active)
        return _cc_lift_occurrence(model,o,nmax,k,active)
    elseif o.kind==:tip && any(c->c.mechanism==o.mechanism,active)
        return _cc_lift_tip(model,o,nmax,k,active)
    elseif o.kind==:branching && any(c->c.mechanism==o.mechanism,active)
        rate=get(o.options,:branching_rate,NaN); rate=rate isa Real ? Float64(rate) : applicable(rate,o.time) ? Float64(rate(o.time)) : NaN
        isfinite(rate)&&rate>=0 || throw(ArgumentError("branching_rate must evaluate to a finite non-negative rate."))
        return _cc_lift_marked_scalar(o,nmax,k,active;offspring=2,rate=rate)
    elseif o.kind==:ancestor && any(c->c.mechanism==o.mechanism,active)
        rate=get(o.options,:sampling_rate,NaN); rate=rate isa Real ? Float64(rate) : applicable(rate,o.time) ? Float64(rate(o.time)) : NaN
        r=Float64(get(o.options,:removal_probability,0.0))
        isfinite(rate)&&rate>=0&&0<=r<=1 || throw(ArgumentError("invalid ancestor rate or removal probability."))
        return _cc_lift_marked_scalar(o,nmax,k,active;offspring=1,rate=k*rate*(1-r))
    end
    _cc_lift_operator(observation_operator(model,o,nmax;k),nmax,active)
end

function _cc_summary(joint,nmax,active,k)
    z=sum(joint); z>0 || return nothing
    jp=joint./z; bounds=_cc_bounds(active); marginal=zeros(Float64,nmax+1)
    for idx in eachindex(jp)
        pop,_=_cc_decode(idx,nmax,bounds); marginal[pop+1]+=jp[idx]
    end
    s=_summary(marginal,k)
    shape=(nmax+1,Tuple(b+1 for b in bounds)...)
    return merge(s,(joint=jp,joint_pmf=reshape(copy(jp),shape),active_counts=copy(active),population_pmf=marginal))
end

"""Filter and smooth cumulative windows with population and genealogy events.

Counts use exact accumulated support and windows are `[start, stop)`. The
result's `smoothed[t].pre/post` contains the normalized joint population/count
PMF plus C2b population summaries and conditional moments/quantiles. Observed
event/window-boundary ties are rejected.
"""
function finite_state_cumulative_smooth(model::GeneralizedBDModel,initial::AbstractVector,
        observations::AbstractVector{<:LikelihoodObservation},counts::AbstractVector{<:CumulativeCountObservation},
        horizon::Real,nmax::Integer;origin::Real=0.0,k0::Integer=0,query_times=Float64[],
        terminal_likelihood=ones(nmax+1),max_states::Integer=2_000_000,
        max_matrix_entries::Integer=25_000_000,
        genealogy=nothing,genealogy_mechanisms=Symbol[],rate_change_times=Float64[],
        reltol=1e-9,abstol=1e-11)
    isfinite(origin)&&isfinite(horizon)&&origin<=horizon || throw(ArgumentError("require finite origin ≤ horizon."))
    nmax>=0&&k0>=0 || throw(ArgumentError("nmax and k0 must be non-negative."))
    length(initial)==nmax+1 || throw(DimensionMismatch("initial must have nmax+1 population entries."))
    length(terminal_likelihood)==nmax+1 || throw(DimensionMismatch("terminal likelihood length mismatch."))
    all(c->origin<=c.start<c.stop<=horizon,counts) || throw(ArgumentError("count window outside horizon."))
    all(o->origin<=o.time<=horizon,observations) || throw(ArgumentError("observation outside horizon."))
    length(unique((c.mechanism,c.start,c.stop,Tuple(something(c.outcomes,Int[])),Tuple(something(c.outcome_indices,Int[]))) for c in counts))==length(counts) ||
        throw(ArgumentError("duplicate cumulative count interval for one mechanism is ambiguous."))
    _cc_check_mechanisms(model,counts)
    genealogy_mechanisms=_genealogy_role_names(model,genealogy_mechanisms)
    genea_names=Set(Symbol.(genealogy_mechanisms))
    all(x->count(m->m.name==x,model.mechanisms)==1,genea_names) ||
        throw(ArgumentError("genealogy_mechanisms contains an unknown or ambiguous mechanism."))
    gevents=genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ? genealogy.events :
        throw(ArgumentError("genealogy must be nothing or a GenealogySchedule."))
    obs=vcat(collect(observations),collect(gevents))
    for o in obs
        o.mechanism===nothing && continue
        count(m->m.name==o.mechanism,model.mechanisms)==1 ||
            throw(ArgumentError("observation mechanism $(o.mechanism) is unknown or ambiguous."))
    end
    any(o->any(c->o.time==c.start||o.time==c.stop,counts),obs) &&
        throw(ArgumentError("observation tied to cumulative boundary is ambiguous under [start, stop)."))
    for t in unique(Float64(o.time) for o in obs)
        same=[o for o in obs if o.time==t]
        length(same)<=1 && continue
        point=any(o->o.kind in (:occurrence,:branching,:tip,:ancestor,:terminal),same)
        removing=any(o->Float64(get(o.options,:removal_probability,0.0))>0,same)
        (point||removing) && throw(ArgumentError("coincident point events or removing observations have ambiguous ordering at time $t."))
    end
    qs=Float64.(query_times); all(t->isfinite(t)&&origin<=t<=horizon,qs) || throw(ArgumentError("query time outside horizon."))
    rc=Float64.(rate_change_times); all(t->isfinite(t)&&origin<=t<=horizon,rc) || throw(ArgumentError("rate-change time outside horizon."))
    append!(rc,(Float64(b) for m in model.mechanisms if m.rate isa PiecewiseConstantRate for b in m.rate.breakpoints if origin<=b<=horizon)); unique!(rc)
    cuts=Float64[origin,horizon]; append!(cuts,qs); append!(cuts,(c.start for c in counts)); append!(cuts,(c.stop for c in counts)); append!(cuts,(o.time for o in obs)); append!(cuts,rc)
    times=sort!(unique!(cuts)); events=Dict(t=>LikelihoodObservation[] for t in times)
    for o in obs; push!(events[Float64(o.time)],o); end

    # Estimate all dense interval, observation, and rectangular boundary
    # operators before allocating any. The cap is total stored matrix entries.
    max_states>0 && max_matrix_entries>0 || throw(ArgumentError("computational limits must be positive."))
    estimate=0; peak_states=Int(nmax)+1; planned_active=CumulativeCountObservation[]; prev=Float64(origin)
    peak_states<=max_states || throw(ArgumentError("population state dimension $peak_states exceeds max_states=$max_states."))
    for t in times
        if t>prev
            mid=(prev+t)/2; ai=[c for c in counts if c.start<=mid<c.stop]
            d=_cc_dimension(nmax,ai); peak_states=max(peak_states,d)
            d<=max_states || throw(ArgumentError("augmented state dimension $d exceeds max_states=$max_states."))
            estimate+=d*d
        end
        d=_cc_dimension(nmax,planned_active)
        estimate+=length(events[t])*d*d
        for c in counts
            c.start==t || continue
            new=vcat(planned_active,[c]); dn=_cc_dimension(nmax,new); peak_states=max(peak_states,dn)
            dn<=max_states || throw(ArgumentError("augmented state dimension $dn exceeds max_states=$max_states."))
            estimate+=dn*d; planned_active=new; d=dn
        end
        for c in copy(planned_active)
            c.stop==t || continue
            new=filter(!=(c),planned_active); dn=_cc_dimension(nmax,new)
            estimate+=dn*_cc_dimension(nmax,planned_active); planned_active=new
        end
        estimate<=max_matrix_entries || throw(ArgumentError("planned dense operator storage $estimate entries exceeds max_matrix_entries=$max_matrix_entries."))
        prev=t
    end

    active=CumulativeCountObservation[]; k=Int(k0); genealogy_on=genealogy!==nothing||k0>0
    f,fs,_=_checked_rescale(Float64.(initial),0.0;label="initial augmented forward message")
    f===nothing && throw(ArgumentError("initial state has zero mass."))
    forward=Dict{Float64,Any}(); timeline=Dict{Float64,Vector{Matrix{Float64}}}(); split=Dict{Float64,Int}()
    impossible=false; current=Float64(origin)
    for t in times
        timeline[t]=Matrix{Float64}[]
        if t>current
            K=_cc_propagator(model,current,t,nmax,active;max_states,reltol,abstol,rate_change_times=rc,
                genealogy=genealogy_on,k,genealogy_mechanisms)
            f,fs=_cc_apply!(f,fs,K,timeline[t],"augmented interval")
            if f===nothing; impossible=true; break; end
        end
        split[t]=length(timeline[t])
        fpre=copy(f); active_pre=copy(active); kpre=k; fpre_scale=fs
        for o in events[t]
            o.kind==:tip && k<=0 && throw(ArgumentError("genealogical tip occurs with k=0."))
            K=_cc_lift_point(model,o,nmax,k,active)
            f,fs=_cc_apply!(f,fs,K,timeline[t],"augmented $(o.kind) observation")
            if f===nothing; impossible=true; break; end
            o.kind==:branching && (k+=1); o.kind==:tip && (k-=1)
        end
        impossible && break
        for c in counts
            c.start==t || continue
            old=copy(active); new=vcat(old,[c]); R=zeros(_cc_dimension(nmax,new),length(f))
            for a in 0:prod((x.count+1 for x in old);init=1)-1,n in 0:nmax
                oc=_cc_decode(a*(nmax+1)+n+1,nmax,_cc_bounds(old))[2]
                R[_cc_state_index(n,Tuple(vcat(collect(oc),[0])),nmax,_cc_bounds(new)),_cc_state_index(n,oc,nmax,_cc_bounds(old))]=1
            end
            f,fs=_cc_apply!(f,fs,R,timeline[t],"counter activation")
            if f===nothing; impossible=true; break; end
            active=new
        end
        impossible && break
        for c in copy(active)
            c.stop==t || continue
            q=findfirst(==(c),active); old=copy(active); new=filter(!=(c),old); R=zeros(_cc_dimension(nmax,new),length(f))
            for a in 0:prod((x.count+1 for x in old);init=1)-1,n in 0:nmax
                oc=_cc_decode(a*(nmax+1)+n+1,nmax,_cc_bounds(old))[2]
                oc[q]==c.count || continue
                nc=Tuple(oc[j] for j in eachindex(oc) if j!=q)
                R[_cc_state_index(n,nc,nmax,_cc_bounds(new)),_cc_state_index(n,oc,nmax,_cc_bounds(old))]=1
            end
            f,fs=_cc_apply!(f,fs,R,timeline[t],"counter extraction")
            if f===nothing; impossible=true; break; end
            active=new
        end
        impossible && break
        forward[t]=(pre=fpre,post=copy(f),pre_scale=fpre_scale,post_scale=fs,
            active_pre=active_pre,active_post=copy(active),k_pre=kpre,k_post=k)
        current=t
    end
    impossible && return (loglik=-Inf,impossible=true,forward=forward,backward=Dict(),smoothed=Dict(),
        dimensions=Dict(t=>length(v.post) for (t,v) in forward),population_cutoff=Int(nmax),
        active_count_bounds=[c.count for c in counts],max_states=Int(max_states),
        planned_matrix_entries=estimate,max_matrix_entries=Int(max_matrix_entries),identity_error=Inf)
    isempty(active) || throw(ArgumentError("all cumulative windows must close by the horizon."))
    term=Float64.(terminal_likelihood); all(x->isfinite(x)&&x>=0,term) || throw(ArgumentError("terminal likelihood must be finite and non-negative."))
    tf=dot(f,term); loglik=tf>0 ? fs+log(tf) : -Inf
    b,bscale,_=_checked_rescale(term,0.0;label="terminal backward message")
    b===nothing && (b=zeros(length(term)))
    backward=Dict{Float64,Any}(); smoothed=Dict{Float64,Any}(); identity=Dict{Float64,Any}()
    for t in reverse(times)
        haskey(forward,t) || continue
        state=forward[t]
        bpost=copy(b); bpost_scale=bscale
        spos=_cc_summary(state.post.*bpost,nmax,state.active_post,state.k_post)
        # Reverse all post-propagation operators, including event updates and
        # rectangular counter activation/extraction adjoints.
        for K in reverse(timeline[t][split[t]+1:end])
            raw=K'*b; bnew,bnewscale,_=_checked_rescale(raw,bscale;label="augmented backward observation")
            b=bnew===nothing ? zeros(length(raw)) : bnew; bscale=bnewscale
        end
        bpre=copy(b); bpre_scale=bscale
        spre=_cc_summary(state.pre.*bpre,nmax,state.active_pre,state.k_pre)
        smoothed[t]=(pre=spre,post=spos)
        backward[t]=(pre=bpre,post=bpost,pre_scale=bpre_scale,post_scale=bpost_scale)
        lp=dot(state.pre,bpre); lq=dot(state.post,bpost)
        identity[t]=(pre_error=loglik==-Inf||lp<=0 ? Inf : abs(state.pre_scale+bpre_scale+log(lp)-loglik),
                     post_error=loglik==-Inf||lq<=0 ? Inf : abs(state.post_scale+bpost_scale+log(lq)-loglik))
        for K in reverse(timeline[t][1:split[t]])
            raw=K'*b; bnew,bnewscale,_=_checked_rescale(raw,bscale;label="augmented backward interval")
            b=bnew===nothing ? zeros(length(raw)) : bnew; bscale=bnewscale
        end
    end
    # Identity values from the normalized forward/backward PMFs are invariant;
    # the final likelihood itself is authoritative and independently scaled.
    return (loglik=loglik,impossible=loglik==-Inf,forward=forward,backward=backward,
        smoothed=smoothed,identity_by_time=identity,
        identity_error=maximum((max(x.pre_error,x.post_error) for x in values(identity));init=0.0),
        forward_logscale=fs,dimensions=Dict(t=>length(v.post) for (t,v) in forward),
        population_cutoff=Int(nmax),active_count_bounds=[c.count for c in counts],max_states=Int(max_states),
        max_augmented_dimension=peak_states,planned_matrix_entries=estimate,max_matrix_entries=Int(max_matrix_entries),
        genealogy_observed=genealogy_on,origin=Float64(origin),horizon=Float64(horizon))
end
