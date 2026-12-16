using BDUtils, Random, Statistics

"""Generate complete individual-event records independently of the PGF code.

The survey is binomial per live individual and removals occur immediately.
Only complementary samples within each half-open window contribute to it.
"""
function simulate_cumulative_history(rng; n0=2, λ=0.3, μ=0.2, ψ=0.3,
        removal=0.5, survey_time=0.5, detection=0.6, survey_removal=0.3,
        windows=[(0.15,0.7),(0.45,1.0)], queries=[0.3,0.6,0.85], horizon=1.0)
    n=n0; t=0.0; surveyed=false; counts=zeros(Int,length(windows))
    truth=zeros(Int,length(queries)); pending=trues(length(queries)); survey_count=0
    while t<horizon
        event_time=n==0 || λ+μ+ψ==0 ? Inf : t+randexp(rng)/(n*(λ+μ+ψ))
        boundary=surveyed ? horizon : survey_time
        next=min(event_time,boundary,horizon)
        for j in eachindex(queries)
            if pending[j] && queries[j]<next
                truth[j]=n; pending[j]=false
            end
        end
        t=next
        t>=horizon && break
        if t==boundary && !surveyed
            surveyed=true
            for _ in 1:n
                if rand(rng)<detection
                    survey_count+=1
                    rand(rng)<survey_removal && (n-=1)
                end
            end
        else
            u=rand(rng)*(λ+μ+ψ)
            if u<λ
                n+=1
            elseif u<λ+μ
                n-=1
            else
                for (j,(a,b)) in enumerate(windows)
                    a<=t<b && (counts[j]+=1)
                end
                rand(rng)<removal && (n-=1)
            end
        end
    end
    (counts=counts,survey_count=survey_count,hidden=truth)
end

"""Evaluate a record with optional exact population constraints.

A perfect non-removing survey of size n has kernel 1{N=n}. The derivative
backward recursion evaluates the resulting joint likelihood without a forward
expression or a population cutoff.
"""
function constrained_likelihood(model,obs,windows,constraints=Tuple[])
    augmented=LikelihoodObservation[obs...]
    for (t,n) in constraints
        push!(augmented,LikelihoodObservation(t,:count;value=n,detection=1.0,removal_probability=0.0))
    end
    b=analytical_cumulative_backward(model,augmented,windows,1.0)
    L=get(b.backward[0.0].pre,(),nothing)
    L===nothing ? 0.0 : backward_value(L,2)
end

function cumulative_calibration(; replicates=40,seed=20261218)
    rng=MersenneTwister(seed); queries=[0.3,0.6,0.85]; intervals=[(0.15,0.7),(0.45,1.0)]
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.3,[BranchingOutcome(0,0.5),BranchingOutcome(1,0.5)];
            role=ComplementarySampling)],0)
    ranks=[Float64[] for _ in queries]; differences=Float64[]
    # Identical observed records share one analytical smoother and sampling cache.
    # Grouping changes evaluation order only. Histories remain independent draws.
    groups=Dict{Tuple,Vector{Vector{Int}}}()
    for _ in 1:replicates
        truth=simulate_cumulative_history(rng)
        key=(truth.counts...,truth.survey_count)
        push!(get!(groups,key,Vector{Int}[]),truth.hidden)
    end
    function evaluate_group!(key)
        windows=[CumulativeCountObservation(:sample,a,b,y) for ((a,b),y) in
            zip(intervals,key[1:2])]
        obs=[LikelihoodObservation(0.5,:count;value=key[3],detection=0.6,removal_probability=0.3)]
        likelihood=constrained_likelihood(model,obs,windows)
        likelihood>0 || error("simulated cumulative record has zero likelihood")
        cache=Dict{Tuple,Float64}()
        function probability(constraints)
            get!(cache,Tuple(constraints)) do
                Float64(constrained_likelihood(model,obs,windows,constraints)/likelihood)
            end
        end
        predicted=sum(probability([(queries[1],a),(queries[2],b),(queries[3],c)])
            for a in 0:1, b in 0:2, c in 0:2)
        0<=predicted<=1+1e-8 || error("invalid joint probability")
        for hidden in groups[key]
            for (j,t) in enumerate(queries)
                n=hidden[j]
                lower=sum((probability([(t,i)]) for i in 0:n-1);init=0.0)
                push!(ranks[j],clamp(lower+rand(rng)*probability([(t,n)]),0,1))
            end
            joint(h)=h[1]<=1 && h[2]<=2 && h[3]<=2
            push!(differences,Int(joint(hidden))-Float64(predicted))
        end
    end
    for key in sort!(collect(keys(groups)))
        trace=get(ENV,"BDUTILS_CALIBRATION_TRACE","")
        isempty(trace) || open(io->println(io,"starting ",key),trace,"a")
        evaluate_group!(key)
        GC.gc(true)
        isempty(trace) || open(io->println(io,"finished ",key),trace,"a")
    end
    ks(u)=maximum(max(i/length(u)-x,x-(i-1)/length(u)) for (i,x) in enumerate(sort(u)))
    (replicates=replicates,seed=seed,rank_ks=ks.(ranks),rank_mean=mean.(ranks),
     joint_difference=mean(differences))
end

if abspath(PROGRAM_FILE)==@__FILE__
    n=isempty(ARGS) ? 40 : parse(Int,ARGS[1])
    result=cumulative_calibration(;replicates=n)
    println(result)
    rank_limit=sqrt(log(2000)/(2n)); joint_limit=sqrt(2log(2000)/n)
    maximum(result.rank_ks)<rank_limit || error("cumulative posterior rank calibration")
    abs(result.joint_difference)<joint_limit || error("cumulative joint path calibration")
    println((rank_limit=rank_limit,joint_limit=joint_limit))
end
