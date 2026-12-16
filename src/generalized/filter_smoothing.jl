"Forward column generator for population or fixed-k genealogy-compatible intervals."
function finite_state_interval_generator(model::GeneralizedBDModel,t::Real,nmax::Integer;k::Integer=0,
        genealogy::Bool=false,genealogy_mechanisms=Symbol[])
    nmax>=0 && k>=0 || throw(ArgumentError("nmax and k must be non-negative."))
    if !genealogy
        k==0 || throw(ArgumentError("nonzero reconstructed count requires genealogy=true."))
        return sparse(transpose(population_generator(model,t,nmax)))
    end
    λ=0.0; μ=0.0; γ=0.0
    genea=Set(_genealogy_role_names(model,genealogy_mechanisms))
    for mech in model.mechanisms
        a=Float64(mechanism_rate(mech,t)); γ+=a
        mech.name in genea && continue
        λ+=a*sum((Float64(o.probability) for o in mech.outcomes if o.offspring==2);init=0.0)
        μ+=a*sum((Float64(o.probability) for o in mech.outcomes if o.offspring==0);init=0.0)
    end
    return sparse(transpose(genealogy_generator(λ,μ,γ,k,nmax)))
end

function _rate_cuts(model,s,t,extra=Float64[])
    cuts=Float64[s,t]
    for mech in model.mechanisms
        rate=mech.rate
        rate isa PiecewiseConstantRate && append!(cuts,(Float64(b) for b in rate.breakpoints if s<b<t))
    end
    append!(cuts,(Float64(x) for x in extra if s<x<t))
    sort!(unique!(cuts))
    return cuts
end

function _fundamental_matrix(model,s,t,nmax,k,genealogy;genealogy_mechanisms=Symbol[],rate_change_times=Float64[],reltol=1e-9,abstol=1e-11,kwargs...)
    d=nmax+1
    t==s && return Matrix{Float64}(I,d,d)
    all(mech->mech.rate isa Union{Real,PiecewiseConstantRate},model.mechanisms) && begin
        cuts=_rate_cuts(model,s,t,rate_change_times); K=Matrix{Float64}(I,d,d)
        for j in 1:length(cuts)-1
            a,b=cuts[j],cuts[j+1]
            F=finite_state_interval_generator(model,(a+b)/2,nmax;k,genealogy,genealogy_mechanisms)
            K=exp(Matrix(F)*(b-a))*K
        end
        return K
    end
    rhs! = (du,u,ctx,time) -> begin
        U=reshape(u,d,d)
        F=finite_state_interval_generator(model,time,nmax;k,genealogy,genealogy_mechanisms)
        copyto!(du,vec(Matrix(F)*U))
        nothing
    end
    cuts=_rate_cuts(model,s,t,rate_change_times)
    K=Matrix{Float64}(I,d,d)
    for j in 1:length(cuts)-1
        a,b=cuts[j],cuts[j+1]
        prob=ODEProblem(rhs!,vec(K),(a,b),(model,nmax,k,genealogy))
        sol=solve(prob,Tsit5();reltol,abstol,kwargs...)
        occursin("Success",string(sol.retcode)) || throw(ErrorException("finite-state interval solve failed: $(sol.retcode)"))
        K=reshape(copy(sol.u[end]),d,d)
        all(isfinite,K) || throw(ErrorException("finite-state interval solve returned non-finite values."))
    end
    return K
end

"Finite-state transition matrix from origin time `s` to `t`, including rate changes."
function finite_state_interval_propagator(model::GeneralizedBDModel,s::Real,t::Real,nmax::Integer;
        k::Integer=0,genealogy::Bool=false,genealogy_mechanisms=Symbol[],rate_change_times=Float64[],reltol=1e-9,abstol=1e-11,kwargs...)
    isfinite(s)&&isfinite(t)&&t>=s || throw(ArgumentError("finite interval requires finite s ≤ t."))
    all(x->isfinite(x)&&s<=x<=t,rate_change_times) || throw(ArgumentError("rate-change time outside interval."))
    return _fundamental_matrix(model,Float64(s),Float64(t),nmax,k,genealogy;genealogy_mechanisms,rate_change_times,reltol,abstol,kwargs...)
end

function _checked_rescale(x,logscale;label="message")
    all(isfinite,x) || throw(ErrorException("$label contains non-finite values."))
    any(<(0),x) && throw(ErrorException("$label contains negative values; refusing to clip numerical instability."))
    z=sum(x)
    z>0 && isfinite(z) || return (nothing,-Inf,-Inf)
    return (x./z,logscale+log(z),log(z))
end

_is_genealogy_event(o)=o.kind in (:branching,:tip,:ancestor,:terminal)
_next_k(k,o)=o.kind==:branching ? k+1 : o.kind==:tip ? k-1 : k

function _summary(pmf,k)
    pmf===nothing && return nothing
    any(<(0),pmf) && throw(ErrorException("conditional PMF contains negative values."))
    z=sum(pmf); abs(z-1)<=1e-10 || throw(ErrorException("conditional PMF is not normalized (sum=$z)."))
    hidden=collect(0:length(pmf)-1); total=hidden .+ k
    meanI=sum(hidden .* pmf); meanN=meanI+k
    varI=sum((hidden .- meanI).^2 .* pmf)
    q(p)=begin
        0<=p<=1 || throw(ArgumentError("quantile probability must lie in [0,1]."))
        p==0 && return first(findall(>(0),pmf))-1+k
        c=0.0
        for (i,v) in enumerate(pmf); c+=v; c>=p && return i-1+k; end
        last(total)
    end
    return (hidden_pmf=copy(pmf),total_pmf=begin
        out=zeros(Float64,k+length(pmf)); out[k+1:end].=pmf; out
    end,mean_hidden=meanI,variance_hidden=varI,mean_total=meanN,variance_total=varI,
      quantile_hidden=p->q(p)-k,quantile_total=q,
      credible_interval_hidden=level->(q((1-level)/2)-k,q(1-(1-level)/2)-k),
      credible_interval_total=level->(q((1-level)/2),q(1-(1-level)/2)))
end

"Summarize a conditional hidden-population PMF and its total-population shift."
conditional_population_summary(pmf::AbstractVector;k::Integer=0)=begin
    k>=0 || throw(ArgumentError("k must be non-negative."))
    _summary(Float64.(pmf),k)
end

function _smooth_pair(f,b,k)
    (f===nothing || b===nothing) && return nothing
    w=f.*b; z=sum(w)
    z>0 && isfinite(z) || return nothing
    return _summary(w./z,k)
end

"""Forward/backward finite-state messages and smoothed conditional summaries.

`origin` is the time represented by `initial`; `horizon` is the final
observation boundary. Pass `genealogy=nothing` when genealogy is missing. Pass
`GenealogySchedule([])` for an observed empty schedule. `k0` is the initial
reconstructed lineage count. Same-time observations are applied in input
order, with vector observations preceding events appended from `genealogy`.
"""
function finite_state_smooth(model::GeneralizedBDModel,initial::AbstractVector,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real,nmax::Integer;
        origin::Real=0.0,k0::Integer=0,genealogy=nothing,query_times=Float64[],
        terminal_likelihood=ones(nmax+1),genealogy_mechanisms=Symbol[],
        rate_change_times=Float64[],reltol=1e-9,abstol=1e-11,solver_kwargs...)
    isfinite(origin)&&isfinite(horizon)&&origin<=horizon || throw(ArgumentError("require finite origin ≤ horizon."))
    k0>=0 || throw(ArgumentError("k0 must be non-negative."))
    length(initial)==nmax+1 || throw(DimensionMismatch("initial vector must have nmax+1 entries."))
    length(terminal_likelihood)==nmax+1 || throw(DimensionMismatch("terminal likelihood must have nmax+1 entries."))
    all(o->origin<=o.time<=horizon,observations) || throw(ArgumentError("observation is outside [origin,horizon]."))
    gevents = genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ? genealogy.events :
        throw(ArgumentError("genealogy must be nothing or a GenealogySchedule."))
    obs=vcat(collect(observations),collect(gevents))
    order=sortperm(eachindex(obs);by=j->obs[j].time,alg=Base.Sort.MergeSort)
    obs=obs[order]
    genealogy_mechanisms=_recorded_demographic_names(model,obs,genealogy,k0,genealogy_mechanisms)
    genealogy_observed = genealogy!==nothing || k0>0 || any(_is_genealogy_event,obs) ||
        any(o->o.kind==:demographic,obs)
    qs=Float64.(collect(query_times))
    all(t->isfinite(t)&&origin<=t<=horizon,qs) || throw(ArgumentError("query time is outside [origin,horizon]."))
    rc=Float64.(collect(rate_change_times))
    all(t->isfinite(t)&&origin<=t<=horizon,rc) || throw(ArgumentError("rate-change time is outside [origin,horizon]."))
    append!(rc,(Float64(b) for mech in model.mechanisms if mech.rate isa PiecewiseConstantRate
                for b in mech.rate.breakpoints if origin<=b<=horizon))
    unique!(rc)
    times=sort!(unique!(vcat(Float64(origin),Float64(horizon),qs,rc,[Float64(o.time) for o in obs])))
    events_at=Dict(t=>LikelihoodObservation[] for t in times)
    for o in obs; push!(events_at[Float64(o.time)],o); end

    f0=Float64.(initial); fscale0=0.0
    f,flog,fincr=_checked_rescale(f0,fscale0;label="initial forward vector")
    f===nothing && throw(ArgumentError("initial state has zero mass."))
    initial_logscale=flog
    k=k0; current=Float64(origin); forward=Dict{Float64,Any}(); interval_mats=Dict{Tuple{Float64,Float64},Matrix{Float64}}()
    f_events=NamedTuple[]; f_intervals=NamedTuple[]; impossible=false
    for t in times
        if t>current
            K=_fundamental_matrix(model,current,t,nmax,k,genealogy_observed;
                genealogy_mechanisms,rate_change_times=rc,reltol,abstol,solver_kwargs...)
            interval_mats[(current,t)]=K
            raw=K*f; fn,newscale,inc=_checked_rescale(raw,flog;label="forward interval message")
            if fn===nothing
                impossible=true; f=raw; flog=-Inf; break
            end
            push!(f_intervals,(start=current,stop=t,k=k,loglik_contribution=inc,logscale=newscale))
            f=fn; flog=newscale
        end
        pre_time=(vector=copy(f),logscale=flog,k=k)
        pre=pre_time
        for (j,o) in enumerate(events_at[t])
            kpre=k
            o.kind==:tip && k<=0 && throw(ArgumentError("genealogical tip occurs with k=0."))
            K=observation_operator(model,o,nmax;k=k)
            size(K,2)==length(f) || throw(DimensionMismatch("observation input dimension mismatch."))
            raw=K*f; fn,newscale,inc=_checked_rescale(raw,flog;label="forward $(o.kind) message")
            if fn===nothing
                impossible=true
                f=raw; flog=-Inf
                push!(f_events,(time=t,kind=o.kind,k_pre=k,k_post=k,pre=copy(pre.vector),post=copy(f),
                    logscale_pre=pre.logscale,logscale_post=-Inf,loglik_contribution=-Inf,operator=K,order=j))
                break
            end
            f=fn; flog=newscale
            knew=_next_k(k,o)
            knew>=0 || throw(ArgumentError("genealogical tip occurs with k=0."))
            push!(f_events,(time=t,kind=o.kind,k_pre=k,k_post=knew,pre=copy(pre.vector),post=copy(f),
                event_pre=copy(raw),logscale_pre=flog-inc,logscale_post=flog,
                loglik_contribution=inc,operator=K,order=j))
            k=knew; pre=(vector=copy(f),logscale=flog,k=k)
        end
        post=(vector=copy(f),logscale=flog,k=k)
        forward[t]=(pre=pre_time,post=post)
        current=t
        impossible && break
    end
    finalf=copy(f); final_flog=flog; finalk=k
    term=Float64.(terminal_likelihood)
    all(isfinite,term)&&all(>=(0),term) || throw(ArgumentError("terminal likelihood must be finite and non-negative."))
    terminal_factor=dot(finalf,term)
    loglik=impossible || terminal_factor<=0 ? -Inf : final_flog+log(terminal_factor)

    # Backward messages use the exact transpose of each stored finite operator.
    braw=term; b,blog,binc=_checked_rescale(braw,0.0;label="terminal backward vector")
    backward=Dict{Float64,Any}(); b_events=Dict{Tuple{Float64,Int},Any}(); b_intervals=Dict{Tuple{Float64,Float64},Any}()
    if b===nothing || impossible
        backward_impossible=true
    else
        backward_impossible=false
        backward[Float64(horizon)]=(pre=(vector=copy(b),logscale=blog,k=finalk),post=(vector=copy(b),logscale=blog,k=finalk))
        for ti in reverse(eachindex(times))
            t=times[ti]
            current_events=events_at[t]
            b_after_time=(vector=copy(b),logscale=blog)
            for j in reverse(eachindex(current_events))
                o=current_events[j]
                # Recover the matching forward operator in stable event order.
                match=findfirst(e->e.time==t&&e.order==j,f_events)
                match===nothing && throw(ErrorException("missing stored forward observation operator."))
                K=f_events[match].operator
                bpost=(vector=copy(b),logscale=blog)
                bn,bnew,inc=_checked_rescale(K'*b,blog;label="backward $(o.kind) message")
                if bn===nothing; backward_impossible=true; break; end
                b=bn; blog=bnew
                b_events[(t,j)]=(pre=(vector=copy(b),logscale=blog),post=bpost,loglik_contribution=inc)
            end
            backward_impossible && break
            kkpre=forward[t].pre.k; kkpost=forward[t].post.k
            backward[t]=(pre=(vector=copy(b),logscale=blog,k=kkpre),post=(vector=copy(b_after_time.vector),logscale=b_after_time.logscale,k=kkpost))
            if ti>1
                s=times[ti-1]; K=interval_mats[(s,t)]
                bn,bnew,inc=_checked_rescale(K'*b,blog;label="backward interval message")
                if bn===nothing; backward_impossible=true; break; end
                b_intervals[(s,t)]=(loglik_contribution=inc,logscale=bnew)
                b=bn; blog=bnew
                backward[s]=(pre=(vector=copy(b),logscale=blog,k=forward[s].pre.k),post=(vector=copy(b),logscale=blog,k=forward[s].post.k))
            end
        end
    end
    smooth=Dict{Float64,Any}()
    if !impossible && terminal_factor>0 && !backward_impossible
        for t in times
            haskey(forward,t)&&haskey(backward,t) || continue
            fp=forward[t].pre; fq=forward[t].post
            bp=backward[t].pre; bq=backward[t].post
            smooth[t]=(pre=_smooth_pair(fp.vector,bp.vector,fp.k),post=_smooth_pair(fq.vector,bq.vector,fq.k))
        end
    end
    identity_loglik = if haskey(forward,Float64(origin)) && haskey(backward,Float64(origin))
        fp=forward[Float64(origin)].pre; bp=backward[Float64(origin)].pre
        d=dot(fp.vector,bp.vector)
        d>0 ? fp.logscale+bp.logscale+log(d) : -Inf
    else
        -Inf
    end
    identity_by_time=Dict{Float64,Any}()
    for t in times
        haskey(forward,t)&&haskey(backward,t) || continue
        pair=(pre=(forward[t].pre,backward[t].pre),post=(forward[t].post,backward[t].post))
        vals=map((x,y)->begin
            d=dot(x.vector,y.vector)
            d>0 ? x.logscale+y.logscale+log(d) : -Inf
        end,(pair.pre[1],pair.post[1]),(pair.pre[2],pair.post[2]))
        identity_by_time[t]=(pre=vals[1],post=vals[2],
            pre_error=loglik==-Inf ? Inf : abs(vals[1]-loglik),
            post_error=loglik==-Inf ? Inf : abs(vals[2]-loglik))
    end
    history=[(time=e.time,kind=e.kind,k_pre=e.k_pre,k_post=e.k_post,
              forward_pre=e.pre,forward_post=e.post,forward_logscale_pre=e.logscale_pre,
              forward_logscale_post=e.logscale_post,loglik_contribution=e.loglik_contribution,
              backward_pre=get(b_events,(e.time,e.order),(pre=nothing,)).pre,
              backward_post=get(b_events,(e.time,e.order),(post=nothing,)).post) for e in f_events]
    return (loglik=loglik,filter=finalf,history=history,impossible=impossible||terminal_factor<=0,
        forward=forward,backward=backward,smoothed=smooth,forward_intervals=f_intervals,
        backward_intervals=b_intervals,forward_logscale=final_flog,identity_loglik=identity_loglik,
        identity_by_time=identity_by_time,
        identity_error=loglik==-Inf||identity_loglik==-Inf ? Inf : abs(loglik-identity_loglik),
        genealogy_observed=genealogy_observed,origin=Float64(origin),horizon=Float64(horizon),
        initial_logscale=initial_logscale,terminal_likelihood=term,backward_impossible=backward_impossible,
        population_cutoff=Int(nmax))
end

"""Consolidated forward filter; fields retain C2a compatibility and add messages."""
function finite_state_filter(model::GeneralizedBDModel,initial::AbstractVector,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real,nmax::Integer;
        cuts=Float64[],record_history=true,kwargs...)
    query=record_history ? cuts : Float64[]
    r=finite_state_smooth(model,initial,observations,horizon,nmax;query_times=query,kwargs...)
    legacy_history=record_history ? [(time=h.time,kind=h.kind,filter=h.forward_post,
        loglik=h.forward_logscale_post) for h in r.history] : NamedTuple[]
    return merge(r,(history=legacy_history,observation_history=record_history ? r.history : NamedTuple[]))
end
