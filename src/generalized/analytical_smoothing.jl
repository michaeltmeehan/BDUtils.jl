# Upper support bound of a positive expression, or nothing for an infinite tail.
_analytical_degree(f::PositiveConstant)=0
_analytical_degree(f::PositiveMonomial)=f.power
_analytical_degree(f::PositiveResolvent)=iszero(f.pole) ? 0 : nothing
function _analytical_degree(f::PositiveSum)
    degrees=map(_analytical_degree,f.terms)
    any(isnothing,degrees) ? nothing : maximum(degrees;init=0)
end
function _analytical_degree(f::PositiveProduct)
    degrees=map(_analytical_degree,f.factors)
    any(isnothing,degrees) ? nothing : sum(degrees;init=0)
end

"""Sample the exact Yule-process path conditioned on its terminal population.

For a process starting with `initial_population` individuals and per-capita
birth rate `rate`, conditioned on population `terminal_population` at
`horizon`, its `terminal_population-initial_population` birth times are the
order statistics of iid draws with CDF
`(exp(rate*t)-1)/(exp(rate*horizon)-1)`. This implements the pure-birth R17
bridge without time discretization.
"""
function yule_endpoint_bridge_sample(rng::AbstractRNG,rate::Real,horizon::Real,
        terminal_population::Integer;initial_population::Integer=1)
    isfinite(rate) && rate>=0 || throw(ArgumentError("rate must be finite and nonnegative"))
    isfinite(horizon) && horizon>=0 || throw(ArgumentError("horizon must be finite and nonnegative"))
    0<=initial_population<=terminal_population<=typemax(Int) ||
        throw(ArgumentError("population endpoints must satisfy 0 ≤ initial ≤ terminal ≤ typemax(Int)"))
    T64=Float64(horizon)
    isfinite(T64) || throw(ArgumentError("horizon is outside Float64 time resolution"))
    n0=Int(initial_population); nT=Int(terminal_population); births=nT-n0
    x=BigFloat(rate)*BigFloat(horizon)
    births==0 && return (event_times=Float64[],
        states=[(time=0.0,population=n0),(time=T64,population=nT)],
        terminal_population=nT)
    (rate>0 && horizon>0) || throw(ArgumentError("conditioned terminal population is impossible at zero birth rate or horizon"))
    x<BigFloat(700) || throw(ArgumentError("rate times horizon is too large for stable Float64 birth-time inversion"))
    r64=Float64(rate); x64=Float64(x)
    all(isfinite,(r64,T64,x64)) && r64>0 && T64>0 && x64>0 ||
        throw(ArgumentError("rate and horizon are outside Float64 birth-time resolution"))
    ex=expm1(x64)
    n0>0 || throw(ArgumentError("a zero Yule population cannot reach a positive terminal population"))
    times=sort!([log1p(rand(rng)*ex)/r64 for _ in 1:births])
    states=NamedTuple[(time=0.0,population=n0)]
    for (j,t) in enumerate(times)
        push!(states,(time=t,population=n0+j))
    end
    push!(states,(time=T64,population=nT))
    (event_times=times,states=states,terminal_population=nT)
end

"""Sample an exact linear pure-death path conditioned on its endpoint.

Starting from `initial_population`, condition on `terminal_population` at time
`horizon`. The `initial_population-terminal_population` death times are the
order statistics of iid exponential lifetimes conditioned to end before the
horizon, with CDF `(1-exp(-rate*t))/(1-exp(-rate*horizon))`.
"""
function pure_death_endpoint_bridge_sample(rng::AbstractRNG,rate::Real,horizon::Real,
        initial_population::Integer,terminal_population::Integer)
    isfinite(rate) && rate>=0 || throw(ArgumentError("rate must be finite and nonnegative"))
    isfinite(horizon) && horizon>=0 || throw(ArgumentError("horizon must be finite and nonnegative"))
    0<=terminal_population<=initial_population<=typemax(Int) ||
        throw(ArgumentError("population endpoints must satisfy 0 ≤ terminal ≤ initial ≤ typemax(Int)"))
    T64=Float64(horizon)
    isfinite(T64) || throw(ArgumentError("horizon is outside Float64 time resolution"))
    n0=Int(initial_population); nT=Int(terminal_population)
    ndeaths=n0-nT
    if ndeaths==0
        return (event_times=Float64[],
            states=[(time=0.0,population=n0),(time=T64,population=nT)],
            terminal_population=nT)
    end
    rate>0 && horizon>0 || throw(ArgumentError("conditioned terminal population is impossible at zero death rate or horizon"))
    μ=Float64(rate); x=BigFloat(rate)*BigFloat(horizon)
    isfinite(μ) && μ>0 || throw(ArgumentError("rate is outside Float64 death-time resolution"))
    x64=Float64(x)
    x64>0 || throw(ArgumentError("rate times horizon is outside Float64 death-time resolution"))
    cdf_limit=x>BigFloat(745) ? 1.0 : -expm1(-x64)
    cdf_limit>0 || throw(ArgumentError("rate times horizon is outside Float64 death-time resolution"))
    times=sort!([-log1p(-rand(rng)*cdf_limit)/μ for _ in 1:ndeaths])
    states=NamedTuple[(time=0.0,population=n0)]
    for (j,t) in enumerate(times)
        push!(states,(time=t,population=n0-j))
    end
    push!(states,(time=T64,population=nT))
    (event_times=times,states=states,terminal_population=nT)
end

"""Sample a linear birth-death path conditioned on its endpoint.

The bridge uses the analytical LF transition probabilities for the Doob
likelihood ratios. Conditional no-jump survival is inverted by bisection from
`exp(-qᵢ(v-t)) Lᵢ(v)/Lᵢ(t)`, where `qᵢ=(birth_rate+death_rate)i`. At each jump,
birth and death intensities are weighted by the subsequent endpoint
likelihood. Constant and piecewise-constant rates integrate the exit hazard
exactly; callable rates use adaptive ODE integration. The bridge is conditioned
on a fixed terminal population; scheduled observations are not included.
"""
function birth_death_endpoint_bridge_sample(rng::AbstractRNG,birth_rate,
        death_rate,horizon::Real,initial_population::Integer,
        terminal_population::Integer;time_tolerance::Real=1e-10,
        max_bisections::Integer=128,max_events::Integer=100000)
    isfinite(horizon)&&horizon>=0 || throw(ArgumentError("horizon must be finite and nonnegative"))
    0<=initial_population<=typemax(Int) && 0<=terminal_population<=typemax(Int) ||
        throw(ArgumentError("population endpoints must fit nonnegative Int values"))
    tol=Float64(time_tolerance)
    isfinite(tol) && 0<tol<1 && max_bisections>0 && max_events>=0 ||
        throw(ArgumentError("invalid inversion or event limits"))
    T=Float64(horizon)
    isfinite(T) || throw(ArgumentError("horizon is outside Float64 time resolution"))
    horizon==0 || T>0 || throw(ArgumentError("horizon is outside Float64 time resolution"))
    max_bisections<=typemax(Int) && max_events<=typemax(Int) || throw(ArgumentError("inversion limits must fit Int values"))
    n=Int(initial_population); target=Int(terminal_population)
    rate_at(rate,t)=begin
        value=rate isa Real ? rate : applicable(rate,t) ? rate(t) : NaN
        value isa Real && isfinite(value) && value>=0 || throw(ArgumentError("rates must evaluate to finite nonnegative values"))
        Float64(value)
    end
    rate_at(birth_rate,0.0); rate_at(death_rate,0.0)
    rate_at(birth_rate,T); rate_at(death_rate,T)
    mechanisms=MarkedBranchingMechanism[
        MarkedBranchingMechanism(:birth,birth_rate,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,death_rate,[BranchingOutcome(0,1.0)];role=DemographicEvent)]
    model=GeneralizedBDModel(mechanisms,0)
    function integrated_exit_rate(a,b)
        b<=a && return big(0.0)
        if birth_rate isa Union{Real,PiecewiseConstantRate} && death_rate isa Union{Real,PiecewiseConstantRate}
            cuts=Float64[a,b]
            birth_rate isa PiecewiseConstantRate && append!(cuts,(x for x in birth_rate.breakpoints if a<x<b))
            death_rate isa PiecewiseConstantRate && append!(cuts,(x for x in death_rate.breakpoints if a<x<b))
            sort!(unique!(cuts))
            return BigFloat(n)*sum((BigFloat(rate_at(birth_rate,(cuts[j]+cuts[j+1])/2))+
                BigFloat(rate_at(death_rate,(cuts[j]+cuts[j+1])/2)))*BigFloat(cuts[j+1]-cuts[j])
                for j in 1:length(cuts)-1;init=big(0.0))
        end
        rhs! = (du,u,p,t) -> begin
            value=rate_at(birth_rate,t)+rate_at(death_rate,t)
            isfinite(value) || throw(ArgumentError("combined event rate exceeds Float64 range"))
            du[1]=value
        end
        problem=ODEProblem(rhs!,[0.0],(a,b))
        sol=solve(problem,Tsit5();reltol=min(1e-8,tol/10),abstol=min(1e-10,tol/100))
        occursin("Success",string(sol.retcode)) && isfinite(sol.u[end][1]) && sol.u[end][1]>=0 ||
            throw(ErrorException("integrated conditional exit hazard solve failed: $(sol.retcode)"))
        BigFloat(n)*BigFloat(sol.u[end][1])
    end
    function likelihood(time,population)
        population<0 && return big(0.0)
        time>=T && return population==target ? big(1.0) : big(0.0)
        tr=transition_piecewise(model,time,T;reltol=min(1e-12,tol/100),abstol=min(1e-14,tol/1000))
        trbig=LFTransition(BigFloat(tr.ξ),BigFloat(tr.β),BigFloat(tr.η))
        BigFloat(transition_coefficient(trbig,population,target;admissibility=:probability))
    end
    initial_likelihood=likelihood(0.0,n)
    initial_likelihood>0 || throw(ArgumentError("terminal population has zero probability from the initial state"))
    states=NamedTuple[(time=0.0,population=n,event=:initial)]
    events=Symbol[]; time=0.0; steps=0; bisection_steps=0; max_bracket_width=0.0; max_survival_excess=0.0
    while time<T
        steps+=1
        exit_now=rate_at(birth_rate,time)+rate_at(death_rate,time)
        isfinite(exit_now) || throw(ArgumentError("combined event rate exceeds Float64 range"))
        local_exit=BigFloat(exit_now)*n
        if iszero(local_exit) && integrated_exit_rate(time,T)==0
            n==target || throw(ErrorException("zero conditional exit rate before a required endpoint change"))
            break
        end
        current_likelihood=likelihood(time,n)
        current_likelihood>0 || throw(ErrorException("conditional bridge reached a state with zero endpoint likelihood"))
        function survival(v)
            lv=likelihood(v,n)
            exp(-integrated_exit_rate(time,v))*lv/current_likelihood
        end
        tail=survival(T)
        if tail>1
            excess=tail-1
            excess<=big"1e-10" || throw(ErrorException("conditional no-jump survival exceeds one: $tail"))
            max_survival_excess=max(max_survival_excess,Float64(excess))
            tail=big(1.0)
        end
        u=BigFloat(rand(rng))
        if u<=tail
            time=T
            break
        end
        lo=time; hi=T
        for _ in 1:max_bisections
            bisection_steps+=1
            mid=lo+(hi-lo)/2
            (mid==lo || mid==hi) && break
            if survival(mid)>u
                lo=mid
            else
                hi=mid
            end
            hi-lo<=tol*max(1.0,T) && break
        end
        hi-lo<=tol*max(1.0,T) || throw(ErrorException("waiting-time bisection did not meet time_tolerance=$tol"))
        max_bracket_width=max(max_bracket_width,hi-lo)
        event_time=lo+(hi-lo)/2
        event_time>time && event_time<T || throw(ErrorException("conditional waiting time is below Float64 time resolution"))
        birth_weight=n==typemax(Int) ? big(0.0) : BigFloat(rate_at(birth_rate,event_time))*n*likelihood(event_time,n+1)
        death_weight=BigFloat(rate_at(death_rate,event_time))*n*likelihood(event_time,n-1)
        total=birth_weight+death_weight
        total>0 || throw(ErrorException("no endpoint-compatible birth or death event at sampled time"))
        length(events)<max_events || throw(ErrorException("conditional bridge exceeded max_events=$max_events"))
        if BigFloat(rand(rng))*total<birth_weight
            n+=1; push!(events,:birth); push!(states,(time=event_time,population=n,event=:birth))
        else
            n-=1; push!(events,:death); push!(states,(time=event_time,population=n,event=:death))
        end
        time=event_time
    end
    n==target || throw(ErrorException("conditional bridge ended at population $n instead of $target"))
    push!(states,(time=T,population=target,event=:terminal))
    (events=events,event_times=[x.time for x in states[2:end-1]],states=states,
     terminal_population=target,steps=steps,
     diagnostics=(time_tolerance=tol,max_bracket_width=max_bracket_width,
        bisection_steps=bisection_steps,max_bisections=Int(max_bisections),
        max_survival_excess=max_survival_excess,
        rate_kinds=(birth=typeof(birth_rate),death=typeof(death_rate))))
end

"""Coefficient of z^target in g'(z)^k g(z)^population."""
function _fixed_lineage_endpoint_likelihood(tr::LFTransition,k::Integer,population::Integer,target::Integer)
    k>=0 && population>=0 && target>=0 || return big(0.0)
    ξ,β,η=BigFloat(tr.ξ),BigFloat(tr.β),BigFloat(tr.η)
    all(x->isfinite(x)&&x>=0,(ξ,β,η)) || throw(DomainError(tr,"invalid genealogy transition"))
    if k==0
        target==0 && return ξ^population
        return sum((binomial(big(population),j)*ξ^(population-j)*β^j*
            binomial(big(target-1),j-1)*η^(target-j)
            for j in 1:min(population,target));init=big(0.0))
    end
    sum((binomial(big(population),j)*ξ^(population-j)*β^(k+j)*
        binomial(2*big(k)+target-1,target-j)*η^(target-j)
        for j in 0:min(population,target));init=big(0.0))
end

# A fixed-lineage interval has a weighted generator: its diagonal is
# -gamma(t)*(k+i), and its off-diagonals are lambda(t)*(2k+i) and mu(t)*i.
# Invert its no-change survival using the same endpoint likelihood on both
# sides of the proposed waiting time. This differs from an ordinary BD bridge.
function _genealogy_endpoint_bridge_sample(rng,model,left,right,k,initial,target;
        genealogy_mechanisms=Symbol[],time_tolerance=1e-10,max_bisections=128,max_events=100000)
    tol=Float64(time_tolerance)
    isfinite(tol)&&0<tol<1 && max_bisections>0 && max_events>=0 ||
        throw(ArgumentError("invalid genealogy bridge inversion or event limits"))
    k>=0 && initial>=0 && target>=0 && left<=right || throw(ArgumentError("invalid fixed-lineage bridge"))
    birth=model.mechanisms[1]; death=model.mechanisms[2]
    gamma(t)=sum((BigFloat(mechanism_rate(m,t)) for m in model.mechanisms);init=big(0.0))
    function integrated_gamma(a,b)
        b<=a && return big(0.0)
        if all(m->m.rate isa Union{Real,PiecewiseConstantRate},model.mechanisms)
            cuts=_rate_cuts(model,a,b)
            return sum((gamma((cuts[j]+cuts[j+1])/2)*BigFloat(cuts[j+1]-cuts[j])
                for j in 1:length(cuts)-1);init=big(0.0))
        end
        rhs! = (du,u,p,t) -> begin
            value=Float64(gamma(t))
            isfinite(value) || throw(ArgumentError("combined event rate exceeds Float64 range"))
            du[1]=value
        end
        sol=solve(ODEProblem(rhs!,[0.0],(a,b)),Tsit5();reltol=min(1e-8,tol/10),abstol=min(1e-10,tol/100))
        occursin("Success",string(sol.retcode)) && isfinite(sol.u[end][1]) && sol.u[end][1]>=0 ||
            throw(ErrorException("integrated genealogy hazard solve failed: $(sol.retcode)"))
        BigFloat(sol.u[end][1])
    end
    function likelihood(t,n)
        n<0 && return big(0.0)
        t>=right && return n==target ? big(1.0) : big(0.0)
        tr=_genealogy_interval_transition(model,t,right,genealogy_mechanisms;
            reltol=min(1e-12,tol/100),abstol=min(1e-14,tol/1000))
        _fixed_lineage_endpoint_likelihood(tr,k,n,target)
    end
    n=Int(initial); time=Float64(left); stop=Float64(right)
    states=NamedTuple[(time=0.0,population=n,event=:initial)]; events=Symbol[]
    bisections=0; max_width=0.0; max_excess=0.0
    likelihood(time,n)>0 || throw(ArgumentError("fixed-lineage endpoint has zero probability"))
    while time<stop
        current=likelihood(time,n)
        current>0 || throw(ErrorException("fixed-lineage bridge reached an impossible state"))
        survival(v)=exp(-BigFloat(k+n)*integrated_gamma(time,v))*likelihood(v,n)/current
        tail=survival(stop)
        if tail>1
            excess=tail-1
            excess<=big"1e-10" || throw(ErrorException("fixed-lineage no-change survival exceeds one: $tail"))
            max_excess=max(max_excess,Float64(excess)); tail=big(1.0)
        end
        u=BigFloat(rand(rng))
        if u<=tail
            time=stop; break
        end
        lo=time; hi=stop
        for _ in 1:max_bisections
            bisections+=1; mid=lo+(hi-lo)/2
            (mid==lo || mid==hi) && break
            if survival(mid)>u; lo=mid; else; hi=mid; end
            hi-lo<=tol*max(1.0,stop-Float64(left)) && break
        end
        hi-lo<=tol*max(1.0,stop-Float64(left)) || throw(ErrorException("fixed-lineage waiting-time inversion failed"))
        max_width=max(max_width,hi-lo); event_time=lo+(hi-lo)/2
        time<event_time<stop || throw(ErrorException("fixed-lineage waiting time is outside Float64 resolution"))
        λ=BigFloat(mechanism_rate(birth,event_time)); μ=BigFloat(mechanism_rate(death,event_time))
        bw=λ*(2*big(k)+n)*likelihood(event_time,n+1)
        dw=μ*n*likelihood(event_time,n-1)
        bw+dw>0 || throw(ErrorException("no compatible fixed-lineage jump"))
        length(events)<max_events || throw(ErrorException("fixed-lineage bridge exceeded max_events=$max_events"))
        if BigFloat(rand(rng))*(bw+dw)<bw
            side=k>0 && BigFloat(rand(rng))*(2*big(k)+n)<2*big(k)
            n+=1; event=side ? :side_branch : :birth
        else
            n-=1; event=:death
        end
        push!(events,event); push!(states,(time=event_time-Float64(left),population=n,event=event))
        time=event_time
    end
    n==target || throw(ErrorException("fixed-lineage bridge ended at $n instead of $target"))
    push!(states,(time=stop-Float64(left),population=n,event=:terminal))
    (events=events,states=states,diagnostics=(time_tolerance=tol,max_bracket_width=max_width,
        bisection_steps=bisections,max_bisections=Int(max_bisections),max_survival_excess=max_excess,lineages=k))
end

function _localize_birth_death_rate(rate,left,right)
    rate isa Real && return rate
    if rate isa PiecewiseConstantRate
        breaks=Float64[x-left for x in rate.breakpoints if left<x<right]
        values=Float64[rate(left)]
        append!(values,(rate(left+x) for x in breaks))
        return PiecewiseConstantRate(breaks,values)
    end
    applicable(rate,left) || throw(ArgumentError("rate must be constant, piecewise-constant, or callable"))
    t->rate(left+t)
end

"""Sample a continuous birth-death path with scheduled survey observations.

The initial state may be fixed or supplied as a `PositiveForwardLikelihood`
population PGF. In the latter case, the initial state is sampled from its
smoothed origin distribution, subject to `max_population`, `tail_tolerance`
and `allow_approximation`. Analytical BFFS draws hidden populations at later
observation or query boundaries conditional on the later record, and
continuous-time Doob bridges fill each interval. Supported scheduled observations are finite count, survey,
unrecorded survey, presence, absence and threshold records. Genealogy and exact
continuous occurrence observations are supported only when their supplied
`occurrence_mechanisms` have offspring-one (state-preserving) outcomes.
Fixed reconstructed lineages and `GenealogySchedule` records are supported
using the corresponding weighted generator, including side branches.
Complementary mechanisms supplied here are monitored throughout the interval:
their unrecorded events are excluded, including when no genealogy is supplied.
Their outcomes may remove or retain a lineage. Recorded occurrences are sampled
from the compatible outcomes.
"""
function analytical_birth_death_trajectory_sample(rng::AbstractRNG,birth_rate,
        death_rate,initial_population::Union{Integer,PositiveForwardLikelihood},observations::AbstractVector{<:LikelihoodObservation},
        horizon::Real;origin::Real=0.0,genealogy=nothing,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),query_times=Float64[],
        terminal_likelihood::BackwardLikelihood=backward_basis(1.0,0),
        max_next::Integer=10000,tail_tolerance::Real=1e-10,
        allow_approximation::Bool=false,max_initial_population::Integer=max_next,
        occurrence_mechanisms::AbstractVector{<:MarkedBranchingMechanism}=MarkedBranchingMechanism[],
        time_tolerance::Real=1e-10,
        max_bisections::Integer=128,max_events::Integer=100000)
    isfinite(origin)&&isfinite(horizon)&&origin<=horizon || throw(ArgumentError("invalid trajectory interval"))
    if initial_population isa Integer
        0<=initial_population<=typemax(Int) || throw(ArgumentError("initial population must fit nonnegative Int"))
    end
    0<=initial_lineages<=typemax(Int) || throw(ArgumentError("initial lineage count must fit nonnegative Int"))
    supported=(:count,:survey,:unrecorded_survey,:presence,:absence,:threshold,:occurrence)
    genealogy===nothing || genealogy isa GenealogySchedule || throw(ArgumentError("genealogy must be a GenealogySchedule"))
    all(o->o.kind in supported,observations) ||
        throw(ArgumentError("continuous trajectories support scheduled surveys and state-preserving occurrence observations only"))
    all(m->all(o->o.offspring in (0,1) && isempty(o.marks),m.outcomes),occurrence_mechanisms) ||
        throw(ArgumentError("continuous trajectory occurrence mechanisms must have only unmarked offspring-zero/one outcomes"))
    mechanisms=MarkedBranchingMechanism[
        MarkedBranchingMechanism(:birth,birth_rate,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,death_rate,[BranchingOutcome(0,1.0)];role=DemographicEvent)]
    length(Set(m.name for m in occurrence_mechanisms))==length(occurrence_mechanisms) &&
        all(m->m.role==ComplementarySampling && !(m.name in (:birth,:death)),occurrence_mechanisms) ||
        throw(ArgumentError("occurrence mechanisms must use ComplementarySampling role and unique non-demographic names"))
    append!(mechanisms,occurrence_mechanisms)
    model=GeneralizedBDModel(mechanisms,0)
    initial=initial_population isa PositiveForwardLikelihood ? initial_population :
        positive_forward(positive_monomial(1.0,initial_population))
    surveillance=genealogy===nothing && !isempty(occurrence_mechanisms) ? GenealogySchedule(LikelihoodObservation[]) : genealogy
    monitored=Symbol[m.name for m in occurrence_mechanisms]
    result=analytical_smooth(model,initial,observations,horizon;origin,query_times,initial_lineages,genealogy=surveillance,
        genealogy_mechanisms=monitored,
        terminal_likelihood)
    result.impossible && throw(ArgumentError("cannot sample a path for an impossible record"))
    k=Int(initial_lineages)
    initial_draw=if initial_population isa Integer
        (value=Int(initial_population),tail_bound=0.0,approximate=false,max_population=Int(initial_population))
    else
        _analytical_sample_pmf(rng,result.smoothed[Float64(origin)].pre;
            max_population=max_initial_population,tail_tolerance,allow_approximation)
    end
    hidden=initial_draw.value
    times=result.times; states=NamedTuple[]; latent=NamedTuple[]; diagnostics=NamedTuple[]
    push!(diagnostics,(start=Float64(origin),stop=Float64(origin),stage=:initial,
        endpoint_tail_bound=initial_draw.tail_bound,endpoint_approximate=initial_draw.approximate,
        max_population=initial_draw.max_population))
    function sample_observations_at!(t)
        for e in filter(x->x.event.time==t,result.history)
            obs=e.event.observation
            outcome=analytical_sample_observation_outcome(rng,model,obs,hidden,k,e.backward_post)
            hidden=outcome.post_hidden
            k=hasproperty(outcome,:k_post) ? outcome.k_post : k
            push!(latent,(time=t,observation=obs,outcome=outcome))
            event=obs.kind in (:branching,:tip,:ancestor,:terminal) ? obs.kind : :observation
            push!(states,(time=t,hidden=hidden,k=k,total=hidden+k,event=event))
        end
        nothing
    end
    push!(states,(time=Float64(origin),hidden=hidden,k=k,total=hidden+k,event=:initial))
    sample_observations_at!(Float64(origin))
    for j in 2:length(times)
        left=times[j-1]; right=times[j]
        genealogy_observed=result.forward_result.genealogy_observed
        tr=genealogy_observed ? _genealogy_interval_transition(model,left,right,monitored) :
            transition_piecewise(model,left,right)
        backward_right=result.backward[right].pre.message
        endpoint=analytical_bffs_sample(rng,tr,k,hidden,backward_right;max_next,tail_tolerance,
            allow_approximation,return_diagnostics=true)
        bridge=if genealogy_observed
            _genealogy_endpoint_bridge_sample(rng,model,left,right,k,hidden,endpoint.value;
                genealogy_mechanisms=monitored,time_tolerance,max_bisections,max_events)
        else
            local_birth=_localize_birth_death_rate(birth_rate,left,right)
            local_death=_localize_birth_death_rate(death_rate,left,right)
            birth_death_endpoint_bridge_sample(rng,local_birth,local_death,right-left,
                hidden,endpoint.value;time_tolerance,max_bisections,max_events)
        end
        for state in bridge.states[2:end]
            push!(states,(time=left+state.time,hidden=state.population,k=k,
                total=state.population+k,event=state.event))
        end
        push!(diagnostics,(start=left,stop=right,endpoint_tail_bound=endpoint.tail_bound,
            endpoint_approximate=endpoint.approximate,bridge=bridge.diagnostics))
        hidden=endpoint.value
        sample_observations_at!(right)
    end
    if isempty(states) || states[end].time!=Float64(horizon) || states[end].event!=:terminal
        push!(states,(time=Float64(horizon),hidden=hidden,k=k,total=hidden+k,event=:terminal))
    end
    (states=states,latent_outcomes=latent,diagnostics=diagnostics,loglik=result.loglik,
        approximate=any(x->x.endpoint_approximate,diagnostics),
        max_tail_bound=maximum((x.endpoint_tail_bound for x in diagnostics);init=0.0),
        analytical_result=result)
end

"""Pair analytical forward and backward messages without truncating the population.

The returned probability and quantile functions extract individual coefficients;
`hidden_pgf` and `total_pgf` evaluate the full analytical distribution.
"""
function _analytical_smooth_pair(f::PositiveForwardLikelihood,b::BackwardLikelihood,k::Integer=0)
    k>=0 || throw(ArgumentError("k must be nonnegative"))
    bits=max(256,maximum((precision(c) for c in values(b.coefficients));init=0))
    function unscaled(z, derivative_order=0)
        setprecision(BigFloat,bits) do
            zz=BigFloat(z)
            sum((BigFloat(c)*zz^j*positive_derivative(f.expression,BigFloat(u)*zz,j)
                 for ((u,j),c) in b.coefficients);init=big(0.0))
        end
    end
    denominator=unscaled(1)
    denominator<0 && throw(DomainError(denominator,"negative forward-backward likelihood"))
    iszero(denominator) && return nothing
    loglik=Float64(log(denominator)+f.logscale+b.logscale)
    hidden_pgf=z->Float64(unscaled(z)/denominator)
    total_pgf=z->Float64(BigFloat(z)^k*unscaled(z)/denominator)
    function probability(n::Integer)
        n<0 && return 0.0
        setprecision(BigFloat,bits) do
            basis=sum((BigFloat(c)*(n<j ? big(0.0) : prod((BigFloat(n-r) for r in 0:j-1);init=big(1.0))*BigFloat(u)^(n-j))
                       for ((u,j),c) in b.coefficients);init=big(0.0))
            Float64(_positive_taylor(f.expression,big(0.0),n,IdDict())[n+1]*basis/denominator)
        end
    end
    function probabilities(nmax::Integer)
        nmax>=0 || throw(ArgumentError("maximum population must be nonnegative"))
        setprecision(BigFloat,bits) do
            coeffs=_positive_taylor(f.expression,big(0.0),nmax,IdDict())
            [begin
                basis=sum((c*(n<j ? big(0.0) : prod((BigFloat(n-r) for r in 0:j-1);init=big(1.0))*u^(n-j))
                           for ((u,j),c) in b.coefficients);init=big(0.0))
                Float64(coeffs[n+1]*basis/denominator)
             end for n in 0:nmax]
        end
    end
    first=sum((BigFloat(c)*(BigFloat(u)*positive_derivative(f.expression,BigFloat(u),j+1)+j*positive_derivative(f.expression,BigFloat(u),j))
               for ((u,j),c) in b.coefficients);init=big(0.0))/denominator
    factorial2=sum((BigFloat(c)*(BigFloat(u)^2*positive_derivative(f.expression,BigFloat(u),j+2)+
                 2*j*BigFloat(u)*positive_derivative(f.expression,BigFloat(u),j+1)+j*(j-1)*positive_derivative(f.expression,BigFloat(u),j))
                 for ((u,j),c) in b.coefficients);init=big(0.0))/denominator
    variance=factorial2+first-first^2
    function quantile(p::Real;max_terms::Integer=100000)
        0<=p<=1 || throw(ArgumentError("quantile probability must lie in [0,1]"))
        if p==1
            bound=_analytical_degree(f.expression)
            all(iszero(u) for ((u,j),c) in b.coefficients) &&
                (bound=minimum((bound===nothing ? typemax(Int) : bound,maximum((j for ((u,j),c) in b.coefficients);init=0))))
            bound===nothing && return Inf
            bound<max_terms || throw(ErrorException("support exceeds extraction limit"))
            for n in bound:-1:0
                probability(n)>0 && return n
            end
            throw(ErrorException("conditional distribution has no positive support"))
        end
        cumulative=0.0
        for n in 0:max_terms-1
            v=probability(n)
            v<0 && throw(DomainError(v,"negative conditional probability"))
            cumulative+=v
            cumulative>=p && (p>0 || v>0) && return n
        end
        throw(ErrorException("quantile not reached within extraction limit"))
    end
    (loglik=loglik,likelihood=exp(BigFloat(loglik)),hidden_pgf=hidden_pgf,total_pgf=total_pgf,
     probability_hidden=probability,probabilities_hidden=probabilities,
     probability_total=n->n<k ? 0.0 : probability(n-k),
     mean_hidden=Float64(first),mean_total=Float64(first)+k,
     variance_hidden=Float64(variance),variance_total=Float64(variance),
     quantile_hidden=quantile,quantile_total=p->quantile(p)+k,k=k)
end

function analytical_smooth_pair(f::PositiveForwardLikelihood,b::BackwardLikelihood,k::Integer=0)
    bits=max(256,maximum((precision(c) for c in values(b.coefficients));init=0))
    setprecision(BigFloat,bits) do
        _analytical_smooth_pair(f,b,k)
    end
end

"""Analytical forward–backward filtering and smoothing of non-cumulative records."""
function analytical_smooth(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,query_times=Float64[],origin::Real=0.0,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        terminal_likelihood::BackwardLikelihood=backward_basis(1.0,0),
        genealogy_mechanisms=Symbol[],cumulative_counts=nothing)
    forward=positive_forward_filter(model,initial,observations,horizon;genealogy,
        evaluation_times=query_times,origin,initial_lineages,genealogy_mechanisms,cumulative_counts)
    backward=analytical_backward_filter(model,observations,horizon;genealogy,
        evaluation_times=query_times,origin,initial_lineages,terminal_likelihood,
        genealogy_mechanisms,cumulative_counts)
    backwards=backward.backward
    bevents=Dict((e.time,e.order)=>(pre=e.pre,post=e.post) for e in backward.history)
    smoothed=Dict{Float64,NamedTuple}(); identity_by_time=Dict{Float64,NamedTuple}()
    for t in forward.times
        f=forward.forward[t]; r=backwards[t]
        a=analytical_smooth_pair(f.pre.message,r.pre.message,f.pre.k)
        z=analytical_smooth_pair(f.post.message,r.post.message,f.post.k)
        smoothed[t]=(pre=a,post=z)
        identity_by_time[t]=(pre=a===nothing ? -Inf : a.loglik,post=z===nothing ? -Inf : z.loglik)
    end
    event_history=[(event=e,backward_pre=bevents[(e.time,e.order)].pre,
        backward_post=bevents[(e.time,e.order)].post,
        smooth_pre=analytical_smooth_pair(e.pre,bevents[(e.time,e.order)].pre,e.k_pre),
        smooth_post=analytical_smooth_pair(e.post,bevents[(e.time,e.order)].post,e.k_post)) for e in forward.history]
    final=smoothed[Float64(horizon)].post
    loglik=final===nothing ? -Inf : final.loglik
    (loglik=loglik,likelihood=exp(BigFloat(loglik)),impossible=loglik == -Inf,forward=forward.forward,
     backward=backwards,smoothed=smoothed,history=event_history,identity_by_time=identity_by_time,
     times=forward.times,forward_result=forward,terminal_likelihood=terminal_likelihood)
end
"""Propagate a non-cumulative observation schedule backwards from a terminal likelihood.

At equal times vector observations precede genealogy schedule events, preserving
input order. Messages are indexed on both sides of each boundary.
"""
function analytical_backward_filter(model::GeneralizedBDModel,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,evaluation_times=Float64[],origin::Real=0.0,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        terminal_likelihood::BackwardLikelihood=backward_basis(1.0,0),
        genealogy_mechanisms=Symbol[],cumulative_counts=nothing)
    cumulative_counts===nothing || isempty(cumulative_counts) || throw(ArgumentError("cumulative-count windows are not supported by the analytical filter"))
    isfinite(origin) && isfinite(horizon) && origin<=horizon || throw(ArgumentError("invalid process interval"))
    initial_lineages>=0 || throw(ArgumentError("initial lineages must be nonnegative"))
    events=LikelihoodObservation[observations...]
    if genealogy!==nothing
        genealogy isa GenealogySchedule || throw(ArgumentError("genealogy must be a GenealogySchedule"))
        append!(events,genealogy.events)
    end
    all(o->isfinite(o.time) && origin<=o.time<=horizon,events) || throw(ArgumentError("observation outside horizon"))
    queries=sort!(unique!(Float64.(evaluation_times)))
    all(t->isfinite(t) && origin<=t<=horizon,queries) || throw(ArgumentError("evaluation time outside horizon"))
    times=sort!(unique!(vcat(Float64(origin),Float64(horizon),queries,[Float64(o.time) for o in events])))
    genealogy_mechanisms=_recorded_demographic_names(model,events,genealogy,initial_lineages,genealogy_mechanisms)
    genealogy_observed=genealogy!==nothing || initial_lineages>0 || any(_is_genealogy_event,events) ||
        any(o->o.kind==:demographic,events)
    trajectory=Dict{Float64,NamedTuple}(); event_info=NamedTuple[]; k=initial_lineages
    for t in times
        kpre=k
        for (order,o) in enumerate(filter(x->x.time==t,events))
            o.kind==:tip && k<=0 && throw(ArgumentError("genealogical tip occurs with k=0"))
            before=k; k=_next_k(k,o)
            k>=0 || throw(ArgumentError("genealogy produces a negative lineage count"))
            push!(event_info,(time=t,order=order,observation=o,k_pre=before,k_post=k))
        end
        trajectory[t]=(pre=kpre,post=k)
    end
    b=terminal_likelihood; messages=Dict{Float64,NamedTuple}(); event_messages=Dict{Tuple{Float64,Int},NamedTuple}()
    for ti in reverse(eachindex(times))
        t=times[ti]; post=(message=b,k=trajectory[t].post)
        for event in reverse(filter(e->e.time==t,event_info))
            bpost=b
            b=backward_apply_observation(b,model,event.observation;k=event.k_pre)
            event_messages[(t,event.order)]=(pre=b,post=bpost)
        end
        messages[t]=(pre=(message=b,k=trajectory[t].pre),post=post)
        if ti>1
            s=times[ti-1]
            b=backward_apply_interval(b,model,s,t;genealogy=genealogy_observed,
                genealogy_k=trajectory[s].post,genealogy_mechanisms)
        end
    end
    history=[merge(event,event_messages[(event.time,event.order)]) for event in event_info]
    (message=b,backward=messages,history=history,times=times,evaluation_times=queries,
     query_messages=Dict(t=>messages[t].post for t in queries),genealogy_observed=genealogy_observed,
     diagnostics=Dict(t=>(pre=backward_diagnostics(messages[t].pre.message),
                           post=backward_diagnostics(messages[t].post.message)) for t in times))
end

"""Conditional population summary for a forward message, before future observations."""
analytical_forward_summary(f::PositiveForwardLikelihood;k::Integer=0) = analytical_smooth_pair(f,backward_basis(1.0,0),k)

"""Sample an FFBS previous hidden population using analytical kernel coefficients.

For infinite support, omitted conditional mass is computed from the complete
forward PGF coefficient. Approximation requires explicit opt-in and diagnostics.
"""
function analytical_ffbs_sample(rng::AbstractRNG, tr::LFTransition, k::Integer,
        next::Integer, forward::PositiveForwardLikelihood;
        max_previous::Integer=10000, tail_tolerance::Real=1e-12,
        allow_approximation::Bool=false,return_diagnostics::Bool=false)
    k >= 0 && next >= 0 && max_previous >= 0 || throw(ArgumentError("population bounds must be nonnegative"))
    0 <= tail_tolerance < 1 || throw(ArgumentError("tail_tolerance must lie in [0,1)"))
    setprecision(BigFloat,256) do
        weights=BigFloat[]
        upper=max_previous
        forward_coeffs=_positive_taylor(forward.expression,big(0.0),upper,IdDict())
        joint_expr=positive_lf_derivative_power(positive_lf_compose(forward.expression,tr),tr,k)
        joint_coeff=BigFloat(_positive_taylor(joint_expr,big(0.0),next,IdDict())[next+1])
        for i in 0:max_previous
            fi=BigFloat(forward_coeffs[i+1])
            propagated=positive_lf_derivative_power(positive_lf_compose(positive_monomial(1.0,i),tr),tr,k)
            push!(weights,fi*BigFloat(positive_coefficient(propagated,next)))
        end
        total=sum(weights)
        total>0 || throw(ArgumentError("conditional transition has no positive support"))
        # The conditional numerator is computed from the PGF coefficient
        # of the forward mixture, so this is also a direct normalization oracle.
        residual=max(BigFloat(0),joint_coeff-total)
        total-joint_coeff > BigFloat("1e-12")*abs(joint_coeff) &&
            throw(ErrorException("FFBS extracted weights exceed the analytical joint coefficient"))
        residual<=BigFloat("1e-50")*max(abs(joint_coeff),BigFloat(1)) && (residual=0)
        tail_bound=joint_coeff>0 ? residual/joint_coeff : BigFloat(0)
        tail_bound<=BigFloat(tail_tolerance) || throw(ErrorException("FFBS extraction omits conditional mass at most $tail_bound; increase max_previous"))
        residual>0 && !allow_approximation && throw(ErrorException("FFBS prefix is approximate with omitted mass $tail_bound; explicitly enable approximation and diagnostics"))
        residual>0 && !return_diagnostics && throw(ArgumentError("approximate FFBS sampling requires return_diagnostics=true"))
        target=BigFloat(rand(rng))*total; acc=BigFloat(0)
        for (i,w) in enumerate(weights)
            acc+=w
            if target<acc
                value=i-1
                return return_diagnostics ? (value=value,tail_bound=Float64(tail_bound),approximate=residual>0,
                    max_previous=Int(max_previous),tail_tolerance=Float64(tail_tolerance)) : value
            end
        end
        value=findlast(>(0),weights)-1
        return return_diagnostics ? (value=value,tail_bound=Float64(tail_bound),approximate=residual>0,
            max_previous=Int(max_previous),tail_tolerance=Float64(tail_tolerance)) : value
    end
end

"""Sample a BFFS next hidden population from a propagated state PGF and backward message.

Infinite support uses the analytically propagated backward likelihood to bound
omitted weighted mass. Approximation requires explicit opt-in and diagnostics.
"""
function analytical_bffs_sample(rng::AbstractRNG, tr::LFTransition, k::Integer,
        previous::Integer, backward::BackwardLikelihood;
        max_next::Integer=10000, tail_tolerance::Real=1e-12,
        allow_approximation::Bool=false,return_diagnostics::Bool=false)
    k >= 0 && previous >= 0 && max_next >= 0 || throw(ArgumentError("population bounds must be nonnegative"))
    0 <= tail_tolerance < 1 || throw(ArgumentError("tail_tolerance must lie in [0,1)"))
    setprecision(BigFloat,256) do
        propagated=positive_lf_derivative_power(positive_lf_compose(positive_monomial(1.0,previous),tr),tr,k)
        weight(j,coeffs)=begin
            l=_backward_value_big(backward,j)
            l<0 && throw(DomainError(l,"negative backward likelihood"))
            BigFloat(coeffs[j+1])*l
        end
        support_bound=_analytical_degree(propagated)
        limit=support_bound===nothing ? max_next : min(max_next,support_bound)
        propagated_coeffs=_positive_taylor(propagated,big(0.0),limit,IdDict())
        weights=[weight(j,propagated_coeffs) for j in 0:limit]
        total=sum(weights); total>0 || throw(ArgumentError("conditional transition has no positive support"))
        support_bound===nothing || limit==support_bound ||
            throw(ErrorException("BFFS extraction limit is below finite support $support_bound"))
        full=BigFloat(_backward_value_big(backward_apply_interval(backward,tr;genealogy_k=k),previous))
        residual=max(BigFloat(0),full-total)
        total-full > BigFloat("1e-12")*abs(full) &&
            throw(ErrorException("BFFS extracted weights exceed the analytically propagated backward likelihood"))
        residual<=BigFloat("1e-50")*max(abs(full),BigFloat(1)) && (residual=0)
        tail_bound=full>0 ? residual/full : BigFloat(0)
        tail_bound<=BigFloat(tail_tolerance) || throw(ErrorException("BFFS extraction omits conditional mass at most $tail_bound; increase max_next"))
        residual>0 && !allow_approximation && throw(ErrorException("BFFS prefix is approximate with omitted mass $tail_bound; explicitly enable approximation and diagnostics"))
        residual>0 && !return_diagnostics && throw(ArgumentError("approximate BFFS sampling requires return_diagnostics=true"))
        target=BigFloat(rand(rng))*total; acc=BigFloat(0)
        for (j,w) in enumerate(weights)
            acc+=w
            if target<acc
                value=j-1
                return return_diagnostics ? (value=value,tail_bound=Float64(tail_bound),approximate=residual>0,
                    max_next=Int(max_next),tail_tolerance=Float64(tail_tolerance)) : value
            end
        end
        value=findlast(>(0),weights)-1
        return return_diagnostics ? (value=value,tail_bound=Float64(tail_bound),approximate=residual>0,
            max_next=Int(max_next),tail_tolerance=Float64(tail_tolerance)) : value
    end
end

function _backward_value_big(L::BackwardLikelihood,i::Integer)
    setprecision(BigFloat,max(256,2i+64,maximum((precision(v) for v in values(L.coefficients));init=0))) do
        value=sum((BigFloat(c)*(i<j ? big(0.0) : prod((BigFloat(i-r) for r in 0:j-1);init=big(1.0))*BigFloat(u)^(i-j))
                   for ((u,j),c) in L.coefficients);init=big(0.0))
        value>=0 || throw(DomainError(value,"negative backward likelihood"))
        value*exp(BigFloat(L.logscale))
    end
end

"""Return the analytical FFBS conditional PMF for an LF transition.

The returned vector indexes previous hidden population from zero. It is
available only when the supplied forward message has finite support (or when
its exact extracted tail is zero); the routine never renormalises a cutoff.
"""
function analytical_ffbs_pmf(tr::LFTransition,k::Integer,next::Integer,
        forward::PositiveForwardLikelihood;max_previous::Integer=10000)
    k>=0 && next>=0 && max_previous>=0 || throw(ArgumentError("population bounds must be nonnegative"))
    extracted=_positive_taylor(forward.expression,0.0,max_previous,IdDict())
    mass=positive_value(forward.expression,1.0)
    tail=max(0.0,mass-sum(extracted))
    iszero(tail) || throw(ErrorException("FFBS extraction limit leaves forward mass $tail"))
    weights=BigFloat[]
    for i in 0:max_previous
        fi=BigFloat(extracted[i+1])
        pgi=positive_lf_derivative_power(positive_lf_compose(positive_monomial(1.0,i),tr),tr,k)
        push!(weights,fi*BigFloat(positive_coefficient(pgi,next)))
    end
    total=sum(weights); total>0 || throw(ArgumentError("conditional transition has no positive support"))
    Float64.(weights./total)
end

"""Return the analytical BFFS conditional PMF for an LF transition.

Infinite propagated support is rejected unless a finite support bound follows
from the PGF expression.
"""
function analytical_bffs_pmf(tr::LFTransition,k::Integer,previous::Integer,
        backward::BackwardLikelihood;max_next::Integer=10000)
    k>=0 && previous>=0 && max_next>=0 || throw(ArgumentError("population bounds must be nonnegative"))
    pg=positive_lf_derivative_power(positive_lf_compose(positive_monomial(1.0,previous),tr),tr,k)
    bound=_analytical_degree(pg)
    bound===nothing && throw(ErrorException("BFFS propagated support is infinite; finite-support PMF is unavailable"))
    bound<=max_next || throw(ErrorException("BFFS extraction limit is below finite support $bound"))
    coeffs=_positive_taylor(pg,0.0,bound,IdDict())
    weights=BigFloat[]
    for j in 0:bound
        l=BigFloat(backward_value(backward,j)); l>=0 || throw(DomainError(l,"negative backward likelihood"))
        push!(weights,BigFloat(coeffs[j+1])*l)
    end
    total=sum(weights); total>0 || throw(ArgumentError("conditional transition has no positive support"))
    Float64.(weights./total)
end

"""Sample one latent outcome for a supported instantaneous observation.

The outcome probabilities are multiplied by the supplied subsequent
backward likelihood. Supported kinds are finite-count/survey outcomes,
complementary occurrences and genealogical events. The result includes the
latent detections/removals or mechanism outcome and post-event hidden state.
"""
function analytical_sample_observation_outcome(rng::AbstractRNG,model::GeneralizedBDModel,
        obs::LikelihoodObservation,hidden::Integer,k::Integer,backward_after::BackwardLikelihood)
    hidden>=0 && k>=0 || throw(ArgumentError("population sizes must be nonnegative"))
    candidates=NamedTuple[]; weights=BigFloat[]
    add(outcome,biological_weight,post)=begin
        biological_weight<=0 && return
        likelihood=BigFloat(backward_value(backward_after,post))
        likelihood<0 && throw(DomainError(likelihood,"negative subsequent backward likelihood"))
        w=BigFloat(biological_weight)*likelihood
        w>0 || return
        push!(candidates,outcome); push!(weights,w)
    end
    if obs.kind in (:count,:survey,:unrecorded_survey,:presence,:absence,:threshold)
        p=Float64(get(obs.options,:detection,1.0)); r=Float64(get(obs.options,:removal_probability,0.0))
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey probabilities"))
        lo,hi = obs.kind==:count ? (get(obs.options,:lower,obs.value),get(obs.options,:upper,obs.value)) :
            obs.kind==:presence ? (Bool(obs.value) ? 1 : 0,Bool(obs.value) ? typemax(Int) : 0) :
            obs.kind==:absence ? (0,0) : obs.kind==:threshold ? (Int(get(obs.options,:threshold,obs.value)),typemax(Int)) : (0,typemax(Int))
        lo isa Integer && hi isa Integer && lo>=0 && hi>=lo || throw(ArgumentError("invalid observed count bounds"))
        dknown=get(obs.options,:removed_count,nothing)
        removal=get(obs.options,:removal,:unknown)
        removal in (:unknown,:known) || throw(ArgumentError("removal must be :known or :unknown"))
        removal==:known && dknown===nothing && throw(ArgumentError("known removal requires removed_count"))
        dknown===nothing || (dknown isa Integer && dknown>=0) || throw(ArgumentError("invalid removed_count"))
        hidden_range=0:hidden
        if obs.kind==:presence && Bool(obs.value)
            hidden_range=0:hidden
        end
        for rec in 0:k
            prec=BigFloat(binomial(big(k),rec))*BigFloat(1-p)^(k-rec)*BigFloat(p*(1-r))^rec
            for q in hidden_range
                y=rec+q; lo<=y<=hi || continue
                obs.kind==:presence && Bool(obs.value) && y==0 && continue
                ph=BigFloat(binomial(big(hidden),q))*BigFloat(p)^q*BigFloat(1-p)^(hidden-q)
                for d in 0:q
                    dknown!==nothing && d!=dknown && continue
                    w=prec*ph*BigFloat(binomial(big(q),d))*BigFloat(r)^d*BigFloat(1-r)^(q-d)
                    add((kind=obs.kind,reconstructed_detected=rec,hidden_detected=q,hidden_removed=d,
                         recorded_count=y,post_hidden=hidden-d),w,hidden-d)
                end
            end
        end
    elseif obs.kind==:occurrence
        mech=_observation_mechanism(model,obs); rate=BigFloat(mechanism_rate(mech,obs.time))
        source=get(obs.options,:source,:both); source in (:both,:hidden,:reconstructed) || throw(ArgumentError("invalid occurrence source"))
        status=get(obs.options,:removal,:unknown); status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("invalid mark_index"))
        for (oi,out) in enumerate(mech.outcomes)
            mark!==nothing && out.marks[mark]==0 && continue
            removed=out.offspring==0
            _matches_removal(status,removed) || continue
            if source in (:both,:hidden)
                dest=hidden-1+out.offspring
                hidden>0 && dest>=0 && add((kind=:occurrence,source=:hidden,outcome_index=oi,
                    offspring=out.offspring,post_hidden=dest),BigFloat(hidden)*rate*BigFloat(out.probability),dest)
            end
            if source in (:both,:reconstructed) && !removed && k>0
                dest=hidden+out.offspring-1
                add((kind=:occurrence,source=:reconstructed,outcome_index=oi,
                    offspring=out.offspring,post_hidden=dest),BigFloat(k)*rate*BigFloat(out.probability),dest)
            end
        end
    elseif obs.kind==:tip
        k>0 || throw(ArgumentError("a genealogical tip requires k>0"))
        ψ=BigFloat(get(obs.options,:sampling_rate,NaN)); r=BigFloat(get(obs.options,:removal_probability,0.0))
        isfinite(ψ)&&ψ>=0&&0<=r<=1 || throw(ArgumentError("invalid tip rate or removal probability"))
        status=get(obs.options,:removal,:unknown)
        for (removed,dest,q) in ((true,hidden,r),(false,hidden+1,1-r))
            _matches_removal(status,removed) || continue
            add((kind=:tip,removed=removed,post_hidden=dest,k_post=k-1),ψ*q,dest)
        end
    elseif obs.kind==:branching
        raw=get(obs.options,:branching_rate,NaN)
        λ=raw isa Real ? BigFloat(raw) : applicable(raw,obs.time) ? BigFloat(raw(obs.time)) : BigFloat(NaN)
        isfinite(λ) && λ>=0 || throw(ArgumentError("invalid branching rate"))
        k>0 || throw(ArgumentError("a genealogical branching event requires k>0"))
        add((kind=:branching,post_hidden=hidden,k_post=k+1),λ,hidden)
    elseif obs.kind==:ancestor
        raw=get(obs.options,:sampling_rate,NaN)
        ψ=raw isa Real ? BigFloat(raw) : applicable(raw,obs.time) ? BigFloat(raw(obs.time)) : BigFloat(NaN)
        r=BigFloat(get(obs.options,:removal_probability,0.0))
        isfinite(ψ) && ψ>=0 && 0<=r<=1 || throw(ArgumentError("invalid ancestor rate or removal probability"))
        add((kind=:ancestor,post_hidden=hidden,k_post=k),BigFloat(k)*ψ*(1-r),hidden)
    elseif obs.kind==:terminal
        ρ=BigFloat(get(obs.options,:sampling_probability,NaN))
        isfinite(ρ) && 0<=ρ<=1 || throw(ArgumentError("sampling_probability must lie in [0,1]"))
        add((kind=:terminal,post_hidden=hidden,k_post=k),ρ^k*(1-ρ)^hidden,hidden)
    else
        throw(ArgumentError("latent outcome sampling is not implemented for $(obs.kind)"))
    end
    total=sum(weights); total>0 || throw(ArgumentError("observation outcome has no positive conditional support"))
    target=BigFloat(rand(rng))*total; acc=BigFloat(0)
    for i in eachindex(weights)
        acc+=weights[i]
        target<acc && return merge(candidates[i],(conditional_probability=Float64(weights[i]/total),))
    end
    merge(candidates[end],(conditional_probability=Float64(weights[end]/total),))
end

function _analytical_sample_pmf(rng,summary;max_population::Integer,tail_tolerance::Real,
        allow_approximation::Bool)
    max_population>=0 && 0<=tail_tolerance<1 || throw(ArgumentError("invalid population extraction controls"))
    pmf=summary.probabilities_hidden(max_population)
    any(x->x < -1e-12,pmf) && throw(DomainError(minimum(pmf),"negative smoothed population probability"))
    prefix=sum(max(0.0,x) for x in pmf)
    tail=max(0.0,1-prefix)
    tail<=tail_tolerance || throw(ErrorException("population extraction omits posterior mass at most $tail; increase max_population"))
    tail>0 && !allow_approximation && throw(ErrorException("population extraction is approximate with omitted mass $tail; explicitly enable approximation"))
    total=prefix; total>0 || throw(ArgumentError("conditional population has no extracted support"))
    u=rand(rng)*total; acc=0.0
    for (i,p) in enumerate(pmf)
        acc+=max(0.0,p)
        u<acc && return (value=i-1,tail_bound=tail,approximate=tail>0,max_population=Int(max_population))
    end
    i=findlast(>(0),pmf)
    i===nothing && throw(ArgumentError("conditional population has no positive support"))
    (value=i-1,tail_bound=tail,approximate=tail>0,max_population=Int(max_population))
end

"""Sample a pre-state and latent observation outcome conditioned on a fixed post-state."""
function analytical_ffbs_observation_outcome(rng::AbstractRNG,model::GeneralizedBDModel,
        obs::LikelihoodObservation,post_hidden::Integer,k_post::Integer,
        forward_pre::PositiveForwardLikelihood;k_pre::Integer=k_post,
        max_previous::Integer=10000,tail_tolerance::Real=1e-10,
        allow_approximation::Bool=false)
    post_hidden>=0 && k_pre>=0 && k_post>=0 && max_previous>=0 || throw(ArgumentError("invalid conditional state bound"))
    0<=tail_tolerance<1 || throw(ArgumentError("tail_tolerance must lie in [0,1)"))
    supported=(:count,:survey,:unrecorded_survey,:presence,:absence,:threshold,:occurrence,:tip,:branching,:ancestor,:terminal)
    obs.kind in supported || throw(ArgumentError("unsupported FFBS observation kind $(obs.kind)"))
    exact=positive_apply_observation(forward_pre,model,obs;k=k_pre)
    full=BigFloat(positive_coefficient(exact.expression,post_hidden))
    full>0 || throw(ArgumentError("observation has no conditional pre-state support"))
    coeffs=_positive_taylor(forward_pre.expression,big(0.0),max_previous,IdDict())
    candidates=NamedTuple[]; weights=BigFloat[]
    add(i,outcome,bio,kout=k_post)=begin
        bio<=0 && return
        α=BigFloat(coeffs[i+1]); w=α*BigFloat(bio)
        w>0 || return
        push!(candidates,merge((pre_hidden=i,post_hidden=post_hidden,k_pre=k_pre,k_post=kout),outcome))
        push!(weights,w)
    end
    if obs.kind in (:count,:survey,:unrecorded_survey,:presence,:absence,:threshold)
        p=BigFloat(get(obs.options,:detection,1.0)); r=BigFloat(get(obs.options,:removal_probability,0.0))
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey probabilities"))
        lo,hi=obs.kind==:count ? (get(obs.options,:lower,obs.value),get(obs.options,:upper,obs.value)) :
            obs.kind==:presence ? (Bool(obs.value) ? 1 : 0,Bool(obs.value) ? typemax(Int) : 0) :
            obs.kind==:absence ? (0,0) : obs.kind==:threshold ?
                (Int(get(obs.options,:threshold,obs.value)),typemax(Int)) : (0,typemax(Int))
        dknown=get(obs.options,:removed_count,nothing)
        for i in 0:max_previous, rec in 0:k_pre, q in 0:i
            y=rec+q; lo<=y<=hi || continue
            obs.kind==:presence && Bool(obs.value) && y==0 && continue
            pres=BigFloat(binomial(big(k_pre),rec))*(1-p)^(k_pre-rec)*(p*(1-r))^rec
            ph=BigFloat(binomial(big(i),q))*p^q*(1-p)^(i-q)
            for d in 0:q
                dknown!==nothing && d!=dknown && continue
                i-d==post_hidden || continue
                bio=pres*ph*BigFloat(binomial(big(q),d))*r^d*(1-r)^(q-d)
                add(i,(kind=obs.kind,reconstructed_detected=rec,hidden_detected=q,
                    hidden_removed=d,recorded_count=y),bio)
            end
        end
    elseif obs.kind==:occurrence
        mech=_observation_mechanism(model,obs); rate=BigFloat(mechanism_rate(mech,obs.time))
        source=get(obs.options,:source,:both); status=get(obs.options,:removal,:unknown)
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        source in (:both,:hidden,:reconstructed) || throw(ArgumentError("invalid occurrence source"))
        mark===nothing || (mark isa Integer && 1<=mark<=model.nmarks) || throw(ArgumentError("invalid mark_index"))
        for i in 0:max_previous, (oi,out) in enumerate(mech.outcomes)
            mark!==nothing && out.marks[mark]==0 && continue
            removed=out.offspring==0; _matches_removal(status,removed) || continue
            if source in (:both,:hidden) && i>0 && i-1+out.offspring==post_hidden
                add(i,(kind=:occurrence,source=:hidden,outcome_index=oi,offspring=out.offspring),
                    BigFloat(i)*rate*BigFloat(out.probability))
            end
            if source in (:both,:reconstructed) && !removed && k_pre>0 && i+out.offspring-1==post_hidden
                add(i,(kind=:occurrence,source=:reconstructed,outcome_index=oi,offspring=out.offspring),
                    BigFloat(k_pre)*rate*BigFloat(out.probability))
            end
        end
    elseif obs.kind==:tip
        ψ=BigFloat(get(obs.options,:sampling_rate,NaN)); r=BigFloat(get(obs.options,:removal_probability,0.0))
        status=get(obs.options,:removal,:unknown)
        for (removed,dest,q) in ((true,post_hidden,r),(false,post_hidden-1,1-r))
            dest<0 && continue
            _matches_removal(status,removed) || continue
            k_pre==k_post+1 || throw(ArgumentError("tip lineage shift is inconsistent"))
            add(dest,(kind=:tip,removed=removed),ψ*q)
        end
    elseif obs.kind==:branching
        rate=get(obs.options,:branching_rate,NaN); rate=rate isa Real ? BigFloat(rate) : BigFloat(rate(obs.time))
        k_pre==k_post-1 || throw(ArgumentError("branching lineage shift is inconsistent"))
        for i in 0:max_previous; i==post_hidden && add(i,(kind=:branching,),rate); end
    elseif obs.kind==:ancestor
        raw=get(obs.options,:sampling_rate,NaN); ψ=raw isa Real ? BigFloat(raw) : BigFloat(raw(obs.time))
        r=BigFloat(get(obs.options,:removal_probability,0.0)); k_pre==k_post || throw(ArgumentError("ancestor lineage shift is inconsistent"))
        for i in 0:max_previous; i==post_hidden && add(i,(kind=:ancestor,),BigFloat(k_pre)*ψ*(1-r)); end
    elseif obs.kind==:terminal
        ρ=BigFloat(get(obs.options,:sampling_probability,NaN)); k_pre==k_post || throw(ArgumentError("terminal lineage count changes unexpectedly"))
        for i in 0:max_previous
            i==post_hidden && add(i,(kind=:terminal,),ρ^k_pre*(1-ρ)^i)
        end
    end
    total=sum(weights); total>0 || throw(ArgumentError("fixed post-state has no compatible pre-state outcome"))
    total-full > BigFloat("1e-12")*abs(full) && throw(ErrorException("FFBS event weights exceed analytical forward coefficient"))
    residual=max(BigFloat(0),full-total); residual<=BigFloat("1e-50")*abs(full) && (residual=0)
    tail=residual/full
    tail<=tail_tolerance || throw(ErrorException("FFBS event extraction omits conditional mass at most $tail"))
    residual>0 && !allow_approximation && throw(ErrorException("FFBS event prefix is approximate; explicitly enable approximation"))
    target=BigFloat(rand(rng))*total; acc=BigFloat(0)
    for j in eachindex(weights)
        acc+=weights[j]
        target<acc && return merge(candidates[j],(tail_bound=Float64(tail),approximate=residual>0,
            max_previous=Int(max_previous)))
    end
    merge(candidates[end],(tail_bound=Float64(tail),approximate=residual>0,max_previous=Int(max_previous)))
end

"""Sample an analytical BFFS population trajectory over a non-cumulative record.

The initial state is drawn from the smoothed origin message. Each interval is
sampled using its analytical LF transition and right-end backward message;
latent outcomes at supported observation times are sampled conditionally. The
returned record includes states, latent events, and all tail/approximation
diagnostics. Infinite supports require explicit tolerance-controlled
approximation opt-in.
"""
function analytical_bffs_trajectory_sample(rng::AbstractRNG,model::GeneralizedBDModel,
        initial::PositiveForwardLikelihood,observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,origin::Real=0.0,initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        terminal_likelihood::BackwardLikelihood=backward_basis(1.0,0),
        genealogy_mechanisms=Symbol[],query_times=Float64[],max_population::Integer=10000,
        max_next::Integer=10000,tail_tolerance::Real=1e-10,allow_approximation::Bool=false)
    supported=(:count,:survey,:unrecorded_survey,:presence,:absence,:threshold,:occurrence,:tip,:branching,:ancestor,:terminal)
    gevents=genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ? genealogy.events :
        throw(ArgumentError("genealogy must be a GenealogySchedule"))
    all(o->o.kind in supported,vcat(collect(observations),gevents)) ||
        throw(ArgumentError("trajectory outcome sampler does not support every requested observation kind"))
    result=analytical_smooth(model,initial,observations,horizon;genealogy,origin,initial_lineages,
        terminal_likelihood,genealogy_mechanisms,query_times)
    result.impossible && throw(ArgumentError("cannot sample a trajectory for an impossible record"))
    summary=result.smoothed[Float64(origin)].pre
    initial_draw=_analytical_sample_pmf(rng,summary;max_population,tail_tolerance,allow_approximation)
    hidden=initial_draw.value; k=initial_lineages; previous=Float64(origin)
    grid=result.times; states=NamedTuple[]; latent=NamedTuple[]; diagnostics=NamedTuple[]
    push!(diagnostics,(stage=:initial,tail_bound=initial_draw.tail_bound,approximate=initial_draw.approximate,
        max_population=initial_draw.max_population))
    for t in grid
        if t>previous
            target=result.backward[t].pre.message
            genealogy_observed=result.forward_result.genealogy_observed
            tr=genealogy_observed ? _genealogy_interval_transition(model,previous,t,genealogy_mechanisms) :
                transition_piecewise(model,previous,t)
            draw=analytical_bffs_sample(rng,tr,k,hidden,target;max_next,tail_tolerance,
                allow_approximation,return_diagnostics=true)
            hidden=draw.value
            push!(diagnostics,(stage=:interval,start=previous,stop=t,tail_bound=draw.tail_bound,
                approximate=draw.approximate,max_next=draw.max_next))
            push!(states,(time=t,phase=:pre,hidden=hidden,k=k,total=hidden+k))
        else
            push!(states,(time=t,phase=:pre,hidden=hidden,k=k,total=hidden+k))
        end
        events=filter(e->e.event.time==t,result.history)
        for e in events
            obs=e.event.observation
            outcome=analytical_sample_observation_outcome(rng,model,obs,hidden,k,e.backward_post)
            hidden=outcome.post_hidden
            k=obs.kind==:tip ? outcome.k_post : _next_k(k,obs)
            push!(latent,(time=t,observation=obs,outcome=outcome,k_post=k))
            push!(states,(time=t,phase=:event_post,hidden=hidden,k=k,total=hidden+k))
        end
        push!(states,(time=t,phase=:post,hidden=hidden,k=k,total=hidden+k))
        previous=t
    end
    (states=states,latent_outcomes=latent,diagnostics=diagnostics,loglik=result.loglik,
     approximate=any(d->d.approximate,diagnostics),max_tail_bound=maximum((d.tail_bound for d in diagnostics);init=0.0),
     analytical_result=result)
end

"""Sample an event-free analytical FFBS skeleton at requested times.

The method samples the terminal hidden population from its smoothed law, then
uses exact analytical FFBS conditional kernels backwards through each LF
interval and samples instantaneous event outcomes jointly with the pre-state.
"""
function analytical_ffbs_trajectory_sample(rng::AbstractRNG,model::GeneralizedBDModel,
        initial::PositiveForwardLikelihood,horizon::Real;
        observations=LikelihoodObservation[],genealogy=nothing,origin::Real=0.0,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        terminal_likelihood::BackwardLikelihood=backward_basis(1.0,0),
        genealogy_mechanisms=Symbol[],query_times=Float64[],max_population::Integer=10000,
        max_previous::Integer=10000,tail_tolerance::Real=1e-10,allow_approximation::Bool=false)
    gevents=genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ? genealogy.events :
        throw(ArgumentError("genealogy must be a GenealogySchedule"))
    supported=(:count,:survey,:unrecorded_survey,:presence,:absence,:threshold,:occurrence,:tip,:branching,:ancestor,:terminal)
    all(o->o.kind in supported,vcat(collect(observations),gevents)) ||
        throw(ArgumentError("FFBS outcome sampler does not support every observation kind"))
    result=analytical_smooth(model,initial,observations,horizon;genealogy,origin,initial_lineages,
        terminal_likelihood,genealogy_mechanisms,query_times)
    result.impossible && throw(ArgumentError("cannot sample a trajectory for an impossible endpoint"))
    last_state=_analytical_sample_pmf(rng,result.smoothed[Float64(horizon)].post;
        max_population,tail_tolerance,allow_approximation)
    hidden=last_state.value; k=result.forward_result.forward[Float64(horizon)].post.k
    timeline=Dict{Float64,NamedTuple}(); latent=NamedTuple[]
    diagnostics=NamedTuple[(time=Float64(horizon),tail_bound=last_state.tail_bound,
        approximate=last_state.approximate,max_population=last_state.max_population)]
    for j in length(result.times):-1:2
        t=result.times[j]
        post_hidden=hidden; k_post=k
        events=filter(e->e.event.time==t,result.history)
        for e in reverse(events)
            draw=analytical_ffbs_observation_outcome(rng,model,e.event.observation,hidden,k,
                e.event.pre;k_pre=e.event.k_pre,max_previous,tail_tolerance,allow_approximation)
            hidden=draw.pre_hidden; k=draw.k_pre
            push!(latent,(time=t,observation=e.event.observation,outcome=draw))
            push!(diagnostics,(time=t,stage=:observation,tail_bound=draw.tail_bound,
                approximate=draw.approximate,max_previous=draw.max_previous))
        end
        timeline[t]=(pre=(hidden=hidden,k=k,total=hidden+k),
            post=(hidden=post_hidden,k=k_post,total=post_hidden+k_post))
        s=result.times[j-1]
        f=result.forward_result.forward[s].post.message
        tr=result.forward_result.genealogy_observed ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms) :
            transition_piecewise(model,s,t)
        draw=analytical_ffbs_sample(rng,tr,k,hidden,f;max_previous,tail_tolerance,
            allow_approximation,return_diagnostics=true)
        hidden=draw.value
        timeline[s]=(pre=(hidden=hidden,k=k,total=hidden+k),post=(hidden=hidden,k=k,total=hidden+k))
        push!(diagnostics,(time=s,tail_bound=draw.tail_bound,approximate=draw.approximate,
            max_previous=draw.max_previous))
    end
    t0=Float64(origin); post0=(hidden=hidden,k=k,total=hidden+k)
    events0=filter(e->e.event.time==t0,result.history)
    for e in reverse(events0)
        draw=analytical_ffbs_observation_outcome(rng,model,e.event.observation,hidden,k,
            e.event.pre;k_pre=e.event.k_pre,max_previous,tail_tolerance,allow_approximation)
        hidden=draw.pre_hidden; k=draw.k_pre
        push!(latent,(time=t0,observation=e.event.observation,outcome=draw))
        push!(diagnostics,(time=t0,stage=:observation,tail_bound=draw.tail_bound,
            approximate=draw.approximate,max_previous=draw.max_previous))
    end
    timeline[t0]=(pre=(hidden=hidden,k=k,total=hidden+k),post=post0)
    reverse_states=[(time=t,pre=timeline[t].pre,post=timeline[t].post) for t in sort!(collect(keys(timeline)))]
    reverse!(latent)
    sort!(diagnostics;by=x->x.time)
    (states=reverse_states,latent_outcomes=latent,diagnostics=diagnostics,loglik=result.loglik,
     approximate=any(d->d.approximate,diagnostics),
     max_tail_bound=maximum((d.tail_bound for d in diagnostics);init=0.0),analytical_result=result)
end
# Reject mixed/cumulative records explicitly instead of accepting or dropping them.
function positive_forward_filter(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector,horizon::Real;kwargs...)
    all(x->x isa LikelihoodObservation,observations) || throw(ArgumentError("analytical observations must be non-cumulative LikelihoodObservation records"))
    positive_forward_filter(model,initial,LikelihoodObservation[observations...],horizon;kwargs...)
end
function analytical_backward_filter(model::GeneralizedBDModel,observations::AbstractVector,horizon::Real;kwargs...)
    all(x->x isa LikelihoodObservation,observations) || throw(ArgumentError("analytical observations must be non-cumulative LikelihoodObservation records"))
    analytical_backward_filter(model,LikelihoodObservation[observations...],horizon;kwargs...)
end
function analytical_smooth(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,observations::AbstractVector,horizon::Real;kwargs...)
    all(x->x isa LikelihoodObservation,observations) || throw(ArgumentError("analytical observations must be non-cumulative LikelihoodObservation records"))
    analytical_smooth(model,initial,LikelihoodObservation[observations...],horizon;kwargs...)
end
