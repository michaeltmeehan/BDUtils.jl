"""A backward likelihood represented by its action on marked population PGFs.

The coordinates are accumulated counts. Evaluation at a population and
accumulation is equivalent to a remaining-budget likelihood with budget
`window.count - accumulated`. This dual representation retains the full
population support; it can be costly for long schedules.
"""
struct CumulativeBackwardFunctional
    bounds::Tuple
    action::Function
    cache::Dict{Tuple,BigFloat}
end
CumulativeBackwardFunctional(bounds::Tuple,action::Function)=
    CumulativeBackwardFunctional(bounds,action,Dict{Tuple,BigFloat}())

"""Evaluate a cumulative backward message at a hidden population and counts."""
function cumulative_backward_value(b::CumulativeBackwardFunctional, population::Integer,
        accumulated::Tuple=())
    population>=0 || throw(ArgumentError("population must be nonnegative"))
    length(accumulated)==length(b.bounds) &&
        all(j->accumulated[j] isa Integer && 0<=accumulated[j]<=b.bounds[j],eachindex(b.bounds)) ||
        throw(ArgumentError("accumulated counts must lie within the active bounds"))
    get!(b.cache,(population,accumulated)) do
        seed=positive_marker_message(positive_forward(positive_monomial(1.0,population)),b.bounds)
        BigFloat(b.action(_pm_shift_index(seed,accumulated)))
    end
end

# The adjoint is defined by B_pre(M) = B_post(A M). Keeping the operator
# composition avoids a population cutoff and preserves its common scale.
_cumulative_adjoint(b::Function,op::Function)=let b=b,op=op
    m->b(op(m))
end

function _cumulative_interval_operator(model,s,t,windows;k=0,genealogy=false,
        genealogy_mechanisms=Symbol[],reltol,abstol)
    if isempty(windows)
        tr=genealogy ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms;reltol,abstol) :
            transition_piecewise(model,s,t;reltol,abstol)
        return m->positive_marker_lf_compose(m,tr;genealogy_k=k)
    end
    selected=Set(_genealogy_role_names(model,genealogy_mechanisms))
    mechanisms=MarkedBranchingMechanism[]
    for mech in model.mechanisms
        outcomes=BranchingOutcome[]
        for (oi,out) in enumerate(mech.outcomes)
            marks=collect(_cc_increment(mech.name,out.offspring,windows,oi))
            if genealogy
                # A final coordinate of bound zero kills incompatible events
                # while retaining their hazard in the LF equation.
                forbidden=(mech.name in selected && !any(w->w.mechanism==mech.name,windows)) ||
                    (out.offspring==1 && all(iszero,marks))
                push!(marks,forbidden ? 1 : 0)
            end
            push!(outcomes,BranchingOutcome(out.offspring,out.probability,marks))
        end
        push!(mechanisms,MarkedBranchingMechanism(mech.name,mech.rate,outcomes;role=mech.role))
    end
    marked=GeneralizedBDModel(mechanisms,length(windows)+(genealogy ? 1 : 0))
    bounds=Int[w.count for w in windows]
    genealogy && push!(bounds,0)
    raw=transition_marker_series(marked,s,t,bounds;reltol,abstol)
    series=genealogy ? (ξ=Array(selectdim(raw.ξ,ndims(raw.ξ),1)),
        β=Array(selectdim(raw.β,ndims(raw.β),1)),η=Array(selectdim(raw.η,ndims(raw.η),1))) : raw
    m->positive_marker_lf_compose(m,series;genealogy_k=k)
end

"""Analytical cumulative smoothing using duals of exact marked PGF operators.

Supports overlapping windows, outcome selectors, scheduled surveys, exact
occurrences and reconstructed genealogy schedules. No population cutoff is
used. The backward representation is an operator functional rather than a
compact derivative basis. `terminal_z` weights the terminal population by
`terminal_z^n`. Returned count coordinates are accumulated counts.
"""
function analytical_cumulative_smooth(model::GeneralizedBDModel,
        initial::PositiveForwardLikelihood, observations::AbstractVector{<:LikelihoodObservation},
        windows::AbstractVector{<:CumulativeCountObservation}, horizon::Real;
        origin::Real=0.0,query_times=Float64[],terminal_z::Real=1.0,
        genealogy=nothing,initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        genealogy_mechanisms=Symbol[],
        reltol=1e-10,abstol=1e-12)
    isfinite(origin)&&isfinite(horizon)&&origin<=horizon || throw(ArgumentError("invalid interval"))
    isfinite(terminal_z)&&0<=terminal_z<=1 || throw(ArgumentError("terminal_z must lie in [0,1]"))
    !isempty(windows) || throw(ArgumentError("at least one count window is required"))
    all(w->origin<=w.start<w.stop<=horizon,windows) || throw(ArgumentError("window outside interval"))
    initial_lineages>=0 || throw(ArgumentError("negative initial lineage count"))
    gevents=genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ? genealogy.events :
        throw(ArgumentError("genealogy must be a GenealogySchedule"))
    observations=vcat(collect(observations),collect(gevents))
    all(o->origin<=o.time<=horizon && o.kind in (:count,:survey,:unrecorded_survey,:presence,:absence,:occurrence,
        :branching,:tip,:ancestor,:terminal),
        observations) || throw(ArgumentError("unsupported observation or time"))
    genealogy_on=genealogy!==nothing || initial_lineages>0
    all(o->!(o.kind in (:branching,:tip,:ancestor,:terminal)) || genealogy_on,observations) ||
        throw(ArgumentError("genealogy events require an observed genealogy"))
    names=_genealogy_role_names(model,genealogy_mechanisms)
    all(n->count(m->m.name==n,model.mechanisms)==1,names) || throw(ArgumentError("invalid genealogy mechanisms"))
    all(t->isfinite(t)&&origin<=t<=horizon,query_times) || throw(ArgumentError("query outside interval"))
    _cc_check_mechanisms(model,windows)
    any(o->o.kind!=:occurrence && any(w->o.time==w.start||o.time==w.stop,windows),observations) &&
        throw(ArgumentError("scheduled observation tied to a window boundary"))
    for t in unique(o.time for o in observations)
        same=[o for o in observations if o.time==t]
        length(same)<=1 && continue
        any(o->o.kind in (:occurrence,:branching,:tip,:ancestor,:terminal) || Float64(get(o.options,:removal_probability,0.0))>0,same) &&
            throw(ArgumentError("ambiguous coincident observations"))
    end
    times=sort!(unique!(Float64[origin,horizon,query_times...,
        (w.start for w in windows)...,(w.stop for w in windows)...,(o.time for o in observations)...]))
    ops=Function[]
    messages=PositiveMarkerMessage[positive_marker_message(initial,())]
    active=Int[]; k=Int(initial_lineages)
    checkpoints=Dict{Float64,Any}()
    function apply!(op)
        push!(ops,op)
        push!(messages,op(messages[end]))
    end
    prev=Float64(origin)
    for t in times
        if t>prev
            apply!(_cumulative_interval_operator(model,prev,t,windows[active];k,genealogy=genealogy_on,
                genealogy_mechanisms=names,reltol,abstol))
        end
        pre=length(ops); active_pre=copy(active); kpre=k
        for j in eachindex(windows)
            windows[j].start==t || continue
            bound=windows[j].count
            apply!(m->positive_marker_activate(m,bound)); push!(active,j)
        end
        for obs in observations
            obs.time==t || continue
            tracked=windows[active]
            flags=Bool[w.start<=t<w.stop for w in tracked]
            if obs.kind==:occurrence
                let current_k=k
                    apply!(m->positive_marker_apply_occurrence(m,model,obs,tracked;active=flags,k=current_k))
                end
            elseif obs.kind in (:branching,:tip,:ancestor,:terminal)
                let current_k=k
                    apply!(m->positive_marker_apply_genealogy_observation(m,model,obs,tracked;active=flags,k=current_k))
                end
                k=_next_k(k,obs)
                k>=0 || throw(ArgumentError("genealogy produces negative lineage count"))
            else
                let current_k=k
                    apply!(m->positive_marker_apply_observation(m,model,obs;k=current_k))
                end
            end
        end
        for pos in reverse(findall(p->windows[active[p]].stop==t,eachindex(active)))
            count=windows[active[pos]].count
            apply!(m->positive_marker_extract(m,pos,count)); deleteat!(active,pos)
        end
        checkpoints[t]=(pre=pre,post=length(ops),active_pre=active_pre,active_post=copy(active),k_pre=kpre,k_post=k)
        prev=t
    end
    terminal=m->positive_marker_value(m,terminal_z,())
    backward=Vector{Function}(undef,length(ops)+1); backward[end]=terminal
    for j in length(ops):-1:1
        backward[j]=_cumulative_adjoint(backward[j+1],ops[j])
    end
    likelihood=terminal(messages[end])
    forward=Dict{Float64,Any}(); back=Dict{Float64,Any}(); smooth=Dict{Float64,Any}()
    for t in times
        c=checkpoints[t]
        fp=messages[c.pre+1]; fq=messages[c.post+1]
        bp=CumulativeBackwardFunctional(fp.bounds,backward[c.pre+1])
        bq=CumulativeBackwardFunctional(fq.bounds,backward[c.post+1])
        forward[t]=(pre=fp,post=fq,active_pre=c.active_pre,active_post=c.active_post,k_pre=c.k_pre,k_post=c.k_post)
        back[t]=(pre=bp,post=bq)
        function summary(f,b)
            function allocation_probability(idx::Tuple)
                length(idx)==length(f.bounds) || throw(DimensionMismatch("wrong count dimension"))
                likelihood>0 || return big(0.0)
                cell=get(f.coefficients,idx,nothing)
                cell===nothing && return big(0.0)
                b.action(PositiveMarkerMessage(Dict(idx=>cell),f.bounds,f.logscale))/likelihood
            end
            function joint_probability(n::Integer,idx::Tuple=())
                n>=0 || throw(ArgumentError("population must be nonnegative"))
                likelihood>0 || return big(0.0)
                cell=get(f.coefficients,idx,nothing)
                cell===nothing && return big(0.0)
                coeff=_positive_taylor(cell.expression,big(0.0),n,IdDict())[n+1]*
                    exp(BigFloat(cell.logscale)+BigFloat(f.logscale))
                coeff*cumulative_backward_value(b,n,idx)/likelihood
            end
            population_probability=n->sum((joint_probability(n,idx) for idx in keys(f.coefficients));init=big(0.0))
            (allocation_probability=allocation_probability,joint_probability=joint_probability,
             population_probability=population_probability,
             probabilities=nmax->[population_probability(n) for n in 0:nmax])
        end
        smooth[t]=(pre=summary(fp,bp),post=summary(fq,bq))
    end
    (likelihood=likelihood,loglik=likelihood>0 ? Float64(log(likelihood)) : -Inf,
     impossible=!(likelihood>0),times=times,forward=forward,backward=back,smoothed=smooth,
     operators=ops,checkpoints=checkpoints,sampling_cache=Dict{Tuple,Any}())
end

"""Sample a cumulative population/count skeleton from an analytical smoother.

The returned counts are active accumulated counts at each post boundary.
Window totals are enforced by the extraction operators. Infinite population
support requires explicit approximation permission when the extracted tail is
nonzero. This samples boundary states, not individual event times.
"""
function analytical_cumulative_bffs_sample(rng::AbstractRNG,result;
        max_population::Integer=100,max_tail::Real=1e-10,allow_approximation::Bool=false)
    max_population>=0 && 0<=max_tail<1 || throw(ArgumentError("invalid extraction controls"))
    result.impossible && throw(ArgumentError("cannot sample an impossible record"))
    firsttime=first(result.times)
    initial=result.forward[firsttime].pre
    # Draw the origin population from its smoothed law, including random PGF starts.
    origin_b=result.backward[firsttime].pre
    function distribution(m,b)
            total=BigFloat(b.action(m)); total>0 || throw(ArgumentError("impossible conditional state"))
            support=Tuple{Int,Tuple}[]; weights=BigFloat[]; finite=true
            for (idx,cell) in m.coefficients
                degree=_analytical_degree(cell.expression)
                finite &= degree!==nothing && degree<=max_population
                limit=degree===nothing ? max_population : min(degree,max_population)
                coeffs=_positive_taylor(cell.expression,big(0.0),limit,IdDict())
                scale=exp(BigFloat(cell.logscale)+BigFloat(m.logscale))
                for n in 0:limit
                    coeffs[n+1]==0 && continue
                    w=coeffs[n+1]*scale*cumulative_backward_value(b,n,idx)
                    w>0 || continue
                    push!(support,(n,idx)); push!(weights,w)
                end
            end
            mass=sum(weights;init=big(0.0))
            mass>0 || throw(ArgumentError("no extracted conditional support"))
            mass<=total*(1+big"1e-8") || throw(ErrorException("extracted mass exceeds analytical mass"))
            tail=finite ? big(0.0) : max(big(0.0),1-mass/total)
            (states=support,weights=weights,mass=mass,tail=tail)
    end
    function draw(d)
        d.tail<=max_tail || throw(ArgumentError("population extraction omits mass $(d.tail)"))
        d.tail==0 || allow_approximation || throw(ArgumentError("population extraction requires approximation opt-in"))
        u=BigFloat(rand(rng))*d.mass; acc=big(0.0)
        for j in eachindex(d.weights)
            acc+=d.weights[j]
            u<acc && return d.states[j]
        end
        last(d.states)
    end
    origin_dist=get!(result.sampling_cache,(:origin,Int(max_population))) do
        distribution(initial,origin_b)
    end
    n,counts=draw(origin_dist)
    states=NamedTuple[]; diagnostics=NamedTuple[]
    push!(diagnostics,(time=firsttime,tail_bound=Float64(origin_dist.tail)))
    previous_stage=0; bounds=initial.bounds
    for t in result.times
        stage=result.checkpoints[t].post
        key=(:step,previous_stage,stage,n,counts,Int(max_population))
        d=get!(result.sampling_cache,key) do
            m=positive_marker_message(positive_forward(positive_monomial(1.0,n)),bounds)
            m=_pm_shift_index(m,counts)
            for j in previous_stage+1:stage
                m=result.operators[j](m)
            end
            distribution(m,result.backward[t].post)
        end
        n,counts=draw(d)
        k=result.forward[t].k_post
        push!(states,(time=t,hidden=n,k=k,total=n+k,counts=counts,
            active_windows=copy(result.forward[t].active_post)))
        push!(diagnostics,(time=t,tail_bound=Float64(d.tail)))
        previous_stage=stage; bounds=result.forward[t].post.bounds
    end
    (states=states,diagnostics=diagnostics,loglik=result.loglik,
     approximate=any(d->d.tail_bound>0,diagnostics))
end

function _cumulative_rate_integral(model,weights,a,b;reltol,abstol)
    b<=a && return 0.0
    rate(t)=sum(weights[j]*Float64(mechanism_rate(model.mechanisms[j],t))
        for j in eachindex(weights))
    cuts=_rate_cuts(model,a,b)
    total=0.0
    for j in 1:length(cuts)-1
        s,t=cuts[j],cuts[j+1]
        if all(m->m.rate isa Union{Real,PiecewiseConstantRate},model.mechanisms)
            total+=(t-s)*rate((s+t)/2)
        else
            rhs! = (du,u,p,x)->(du[1]=rate(x))
            sol=solve(ODEProblem(rhs!,[0.0],(s,t)),Tsit5();reltol,abstol)
            occursin("Success",string(sol.retcode)) || throw(ErrorException("hazard integration failed"))
            total+=sol.u[end][1]
        end
    end
    total
end

function _cumulative_point_candidates(model,obs,n,counts,tracked)
    candidates=NamedTuple[]
    if obs.kind==:occurrence
        mech=_observation_mechanism(model,obs)
        source=get(obs.options,:source,:both)
        source in (:both,:hidden,:reconstructed) || throw(ArgumentError("invalid occurrence source"))
        source==:reconstructed && return candidates
        status=get(obs.options,:removal,:unknown)
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        flags=Bool[w.start<=obs.time<w.stop for w in tracked]
        for (oi,out) in enumerate(mech.outcomes)
            (mark===nothing || out.marks[mark]>0) && _matches_removal(status,out.offspring==0) || continue
            n>0 || continue
            delta=_cc_increment(mech.name,out.offspring,tracked,oi)
            idx=_marker_add(counts,ntuple(j->flags[j] ? delta[j] : 0,length(delta)),
                Tuple(w.count for w in tracked))
            idx===nothing && continue
            weight=BigFloat(n)*BigFloat(mechanism_rate(mech,obs.time))*BigFloat(out.probability)
            push!(candidates,(population=n-1+out.offspring,counts=idx,weight=weight,
                outcome=(kind=:occurrence,outcome_index=oi,offspring=out.offspring)))
        end
    else
        p=BigFloat(get(obs.options,:detection,1.0)); r=BigFloat(get(obs.options,:removal_probability,0.0))
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey probabilities"))
        known=get(obs.options,:removed_count,nothing)
        for q in 0:n
            _survey_reported(obs,q) || continue
            for d in 0:q
                known===nothing || d==known || continue
                weight=BigFloat(binomial(big(n),q))*p^q*(1-p)^(n-q)*
                    BigFloat(binomial(big(q),d))*r^d*(1-r)^(q-d)
                push!(candidates,(population=n-d,counts=counts,weight=weight,
                    outcome=(kind=obs.kind,detected=q,removed=d)))
            end
        end
    end
    candidates
end

"""Sample a continuous cumulative bridge with optional scheduled observations.

This first implementation supports fixed initial populations, ordinary
single-type mechanisms and overlapping count windows. Events that change
neither population nor an active count are marginalized. Returned events include
count-only jumps. Reconstructed genealogy is not yet supported by this path sampler.
"""
function analytical_cumulative_path_sample(rng::AbstractRNG,model::GeneralizedBDModel,
        initial::Integer,windows::AbstractVector{<:CumulativeCountObservation},horizon::Real;
        origin::Real=0.0,query_times=Float64[],observations=LikelihoodObservation[],time_tolerance::Real=1e-8,
        max_bisections::Integer=100,max_events::Integer=100000,reltol=1e-10,abstol=1e-12)
    initial>=0 && 0<time_tolerance<1 && max_bisections>0 && max_events>=0 ||
        throw(ArgumentError("invalid bridge controls"))
    start=positive_forward(positive_monomial(1.0,initial))
    result=analytical_cumulative_smooth(model,start,observations,windows,horizon;
        origin,query_times,reltol,abstol)
    result.impossible && throw(ArgumentError("cannot sample an impossible record"))
    n=Int(initial); counts=(); active=Int[]
    events=NamedTuple[]; states=NamedTuple[]; latent=NamedTuple[]; max_width=0.0
    function boundary!(t)
        stage=result.checkpoints[t].pre
        for j in eachindex(windows)
            windows[j].start==t || continue
            push!(active,j); counts=(counts...,0); stage+=1
        end
        for obs in observations
            obs.time==t || continue
            stage+=1
            point_tracked=windows[active]
            point_candidates=_cumulative_point_candidates(model,obs,n,counts,point_tracked)
            point_weights=BigFloat[]
            for candidate in point_candidates
                seed=positive_marker_message(positive_forward(positive_monomial(1.0,candidate.population)),
                    Tuple(w.count for w in point_tracked))
                seed=_pm_shift_index(seed,candidate.counts)
                for j in stage+1:result.checkpoints[t].post
                    seed=result.operators[j](seed)
                end
                push!(point_weights,candidate.weight*result.backward[t].post.action(seed))
            end
            point_total=sum(point_weights;init=big(0.0))
            point_total>0 || throw(ErrorException("no compatible scheduled outcome"))
            point_u=BigFloat(rand(rng))*point_total; point_acc=big(0.0); point_index=lastindex(point_weights)
            for j in eachindex(point_weights)
                point_acc+=point_weights[j]
                if point_u<point_acc; point_index=j; break; end
            end
            chosen=point_candidates[point_index]; n=chosen.population; counts=chosen.counts
            push!(latent,(time=t,observation=obs,outcome=chosen.outcome))
        end
        next=result.forward[t].active_post
        old=Dict(active[j]=>counts[j] for j in eachindex(active))
        for j in active
            j in next || old[j]==windows[j].count || throw(ErrorException("unfulfilled count window"))
        end
        active=copy(next)
        counts=Tuple(get(old,j,0) for j in active)
        push!(states,(time=t,population=n,counts=counts,active_windows=copy(active)))
    end
    boundary!(first(result.times))
    for h in 2:length(result.times)
        left,right=result.times[h-1],result.times[h]
        time=left; tracked=windows[active]
        function L(t,pop,idx)
            pop<0 && return big(0.0)
            if t==right
                return cumulative_backward_value(result.backward[right].pre,pop,idx)
            elseif t==left
                return cumulative_backward_value(result.backward[left].post,pop,idx)
            end
            op=_cumulative_interval_operator(model,t,right,tracked;reltol,abstol)
            seed=positive_marker_message(positive_forward(positive_monomial(1.0,pop)),Tuple(w.count for w in tracked))
            result.backward[right].pre.action(op(_pm_shift_index(seed,idx)))
        end
        while time<right
            choices=NamedTuple[]; hazard_weights=zeros(Float64,length(model.mechanisms))
            for (mi,mech) in enumerate(model.mechanisms), (oi,out) in enumerate(mech.outcomes)
                delta=_cc_increment(mech.name,out.offspring,tracked,oi)
                dest=n-1+out.offspring
                dest==n && all(iszero,delta) && continue
                hazard_weights[mi]+=n*Float64(out.probability)
                nextcounts=_marker_add(counts,delta,Tuple(w.count for w in tracked))
                (dest<0 || nextcounts===nothing || out.probability==0 || n==0) && continue
                push!(choices,(mechanism=mi,outcome=oi,population=dest,counts=nextcounts,
                    increment=delta,probability=out.probability))
            end
            current=L(time,n,counts); current>0 || throw(ErrorException("zero bridge likelihood"))
            survival(t)=exp(-BigFloat(_cumulative_rate_integral(model,hazard_weights,time,t;reltol,abstol)))*
                L(t,n,counts)/current
            tail=survival(right)
            tail<=1+big"1e-7" || throw(ErrorException("conditional survival exceeds one"))
            u=BigFloat(rand(rng))
            u<=min(big(1.0),tail) && break
            lo=time; hi=right
            for _ in 1:max_bisections
                mid=lo+(hi-lo)/2
                (mid==lo || mid==hi) && break
                if survival(mid)>u; lo=mid; else; hi=mid; end
                hi-lo<=time_tolerance*max(1.0,Float64(horizon-origin)) && break
            end
            hi-lo<=time_tolerance*max(1.0,Float64(horizon-origin)) ||
                throw(ErrorException("conditional waiting-time inversion failed"))
            event_time=lo+(hi-lo)/2
            time<event_time<right || throw(ErrorException("event outside time resolution"))
            weights=BigFloat[BigFloat(n)*BigFloat(mechanism_rate(model.mechanisms[c.mechanism],event_time))*
                BigFloat(c.probability)*L(event_time,c.population,c.counts) for c in choices]
            total=sum(weights;init=big(0.0)); total>0 || throw(ErrorException("no compatible jump"))
            length(events)<max_events || throw(ErrorException("cumulative bridge exceeded max_events"))
            v=BigFloat(rand(rng))*total; acc=big(0.0); selected=lastindex(choices)
            for j in eachindex(weights)
                acc+=weights[j]
                if v<acc; selected=j; break; end
            end
            c=choices[selected]; n=c.population; counts=c.counts
            max_width=max(max_width,hi-lo)
            push!(events,(time=event_time,mechanism=model.mechanisms[c.mechanism].name,
                outcome_index=c.outcome,population=n,increment=c.increment,active_windows=copy(active),counts=counts))
            time=event_time
        end
        boundary!(right)
    end
    (events=events,states=states,latent_outcomes=latent,loglik=result.loglik,max_bracket_width=max_width)
end
