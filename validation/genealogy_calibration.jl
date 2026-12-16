using BDUtils, Random, Statistics

"""Simulate an oriented Yule tree, then independently sample extant tips.

Return the pruned branching times and the true hidden populations at queries.
The recursion tracks individual lifetimes before pruning.
"""
function simulate_pruned_yule(rng, rate, horizon, rho, queries)
    total=zeros(Int,length(queries)); reconstructed=zeros(Int,length(queries))
    branches=Float64[]
    function descend(born)
        split=rate==0 ? Inf : born+randexp(rng)/rate
        stop=min(split,horizon)
        if split<horizon
            left=descend(split); right=descend(split)
            retained=left || right
            left && right && push!(branches,split)
        else
            retained=rand(rng)<rho
        end
        for (j,t) in enumerate(queries)
            if born<=t<stop
                total[j]+=1
                reconstructed[j]+=retained
            end
        end
        retained
    end
    retained=descend(0.0)
    sort!(branches)
    (retained=retained,branches=branches,hidden=total.-reconstructed,
     total=total,reconstructed=reconstructed)
end

"""Simulate individual birth, death and serial sampling histories, then prune.

Serial samples are removed with probability `removal`. A retained sample
becomes an ancestor when its continuation has a future sample, and a tip
otherwise. The terminal survey independently samples each surviving lineage.
"""
function simulate_pruned_birth_death(rng, λ, μ, ψ, removal, horizon, rho, queries)
    total=zeros(Int,length(queries)); reconstructed=zeros(Int,length(queries))
    events=LikelihoodObservation[]
    rate=λ+μ+ψ
    function descend(born)
        next=rate==0 ? Inf : born+randexp(rng)/rate
        stop=min(next,horizon)
        if next>=horizon
            retained=rand(rng)<rho
        else
            event=rand(rng)*rate
            if event<λ
                left=descend(next); right=descend(next)
                retained=left || right
                left && right && push!(events,LikelihoodObservation(next,:branching;branching_rate=λ))
            elseif event<λ+μ
                retained=false
            elseif rand(rng)<removal
                retained=true
                push!(events,LikelihoodObservation(next,:tip;sampling_rate=ψ,removal_probability=removal))
            else
                continuation=descend(next)
                retained=true
                kind=continuation ? :ancestor : :tip
                push!(events,LikelihoodObservation(next,kind;sampling_rate=ψ,removal_probability=removal))
            end
        end
        for (j,t) in enumerate(queries)
            if born<=t<stop
                total[j]+=1
                reconstructed[j]+=retained
            end
        end
        retained
    end
    retained=descend(0.0)
    sort!(events;by=e->e.time)
    push!(events,LikelihoodObservation(horizon,:terminal;sampling_probability=rho))
    (retained=retained,events=events,hidden=total.-reconstructed,total=total)
end

function mixed_genealogy_calibration(; replicates=200, seed=20261217, λ=0.65,
        μ=0.25, ψ=0.45, removal=0.4, horizon=1.0, rho=0.45, queries=[0.35,0.7])
    rng=MersenneTwister(seed)
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,ψ,[BranchingOutcome(0,removal),BranchingOutcome(1,1-removal)];
            role=GenealogicalSampling)],0)
    ranks=[Float64[] for _ in queries]; differences=Float64[]
    coverage=zeros(Int,length(queries)); event_counts=Dict{Symbol,Int}(); max_tail=0.0
    for _ in 1:replicates
        truth=simulate_pruned_birth_death(rng,λ,μ,ψ,removal,horizon,rho,queries)
        for e in truth.events
            event_counts[e.kind]=get(event_counts,e.kind,0)+1
        end
        k0=Int(truth.retained); genealogy=GenealogySchedule(truth.events)
        initial=positive_forward(positive_monomial(1.0,1-k0))
        result=analytical_smooth(model,initial,LikelihoodObservation[],horizon;
            genealogy,initial_lineages=k0,query_times=queries)
        result.impossible && error("simulated mixed genealogy has zero likelihood")
        for (j,t) in enumerate(queries)
            summary=result.smoothed[t].post; n=truth.hidden[j]
            lower=sum((summary.probability_hidden(i) for i in 0:n-1);init=0.0)
            push!(ranks[j],clamp(Float64(lower+rand(rng)*summary.probability_hidden(n)),0,1))
            coverage[j]+=summary.quantile_hidden(0.025)<=n<=summary.quantile_hidden(0.975)
        end
        draw=analytical_bffs_trajectory_sample(rng,model,initial,LikelihoodObservation[],horizon;
            genealogy,initial_lineages=k0,query_times=queries,max_population=50,
            max_next=50,tail_tolerance=1e-10,allow_approximation=true)
        max_tail=max(max_tail,draw.max_tail_bound)
        sampled=[only(s for s in draw.states if s.time==t && s.phase==:post).hidden for t in queries]
        joint(h)=h[1]<=1 && h[2]<=2
        push!(differences,Int(joint(truth.hidden))-Int(joint(sampled)))
    end
    ks(u)=maximum(max(i/length(u)-x,x-(i-1)/length(u)) for (i,x) in enumerate(sort(u)))
    (replicates=replicates,seed=seed,rank_ks=ks.(ranks),rank_mean=mean.(ranks),
     coverage=coverage./replicates,joint_difference=mean(differences),
     event_counts=event_counts,max_tail_bound=max_tail)
end

function genealogy_calibration(; replicates=200, seed=20261216, rate=0.8,
        horizon=1.0, rho=0.45, queries=[0.35,0.7])
    rng=MersenneTwister(seed)
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,rate,
        [BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    ranks=[Float64[] for _ in queries]
    joint_differences=Float64[]; sizes=Int[]; coverage=zeros(Int,length(queries))
    max_tail=0.0
    for _ in 1:replicates
        truth=simulate_pruned_yule(rng,rate,horizon,rho,queries)
        events=LikelihoodObservation[LikelihoodObservation(t,:branching;branching_rate=rate) for t in truth.branches]
        push!(events,LikelihoodObservation(horizon,:terminal;sampling_probability=rho))
        genealogy=GenealogySchedule(events)
        k0=Int(truth.retained)
        initial=positive_forward(positive_monomial(1.0,1-k0))
        result=analytical_smooth(model,initial,LikelihoodObservation[],horizon;
            genealogy,initial_lineages=k0,query_times=queries)
        result.impossible && error("simulated genealogy has zero likelihood")
        push!(sizes,truth.retained ? length(truth.branches)+1 : 0)
        for (j,t) in enumerate(queries)
            summary=result.smoothed[t].post; n=truth.hidden[j]
            lower=sum((summary.probability_hidden(i) for i in 0:n-1);init=0.0)
            push!(ranks[j],clamp(Float64(lower+rand(rng)*summary.probability_hidden(n)),0,1))
            coverage[j]+=summary.quantile_hidden(0.025)<=n<=summary.quantile_hidden(0.975)
        end
        draw=analytical_bffs_trajectory_sample(rng,model,initial,LikelihoodObservation[],horizon;
            genealogy,initial_lineages=k0,query_times=queries,max_population=40,
            max_next=40,tail_tolerance=1e-10,allow_approximation=true)
        max_tail=max(max_tail,draw.max_tail_bound)
        sampled=[only(s for s in draw.states if s.time==t && s.phase==:post).hidden for t in queries]
        # A joint path event, evaluated on the generated history and one posterior draw.
        joint(h)=h[1]<=1 && h[2]<=2
        push!(joint_differences,Int(joint(truth.hidden))-Int(joint(sampled)))
    end
    ks(u)=maximum(max(i/length(u)-x,x-(i-1)/length(u)) for (i,x) in enumerate(sort(u)))
    p0=(1-rho)*exp(-rate*horizon)/(1-(1-rho)*(-expm1(-rate*horizon)))
    (replicates=replicates,seed=seed,rate=rate,rho=rho,
     rank_ks=ks.(ranks),rank_mean=mean.(ranks),coverage=coverage./replicates,
     joint_difference=mean(joint_differences),empty_frequency=count(iszero,sizes)/replicates,
     empty_probability=p0,max_tail_bound=max_tail)
end

if abspath(PROGRAM_FILE)==@__FILE__
    n=isempty(ARGS) ? 200 : parse(Int,ARGS[1])
    result=genealogy_calibration(;replicates=n)
    println(result)
    # DKW at alpha=0.001 per query and Hoeffding for bounded paired differences.
    rank_limit=sqrt(log(2000)/(2n))
    joint_limit=sqrt(2log(2000)/n)
    abs(result.empty_frequency-result.empty_probability)<rank_limit || error("empty-tree calibration")
    maximum(result.rank_ks)<rank_limit || error("posterior rank calibration")
    abs(result.joint_difference)<joint_limit || error("joint path calibration")
    println((rank_limit=rank_limit,joint_limit=joint_limit))
    mixed=mixed_genealogy_calibration(;replicates=n)
    println(mixed)
    maximum(mixed.rank_ks)<rank_limit || error("mixed posterior rank calibration")
    abs(mixed.joint_difference)<joint_limit || error("mixed joint path calibration")
end
