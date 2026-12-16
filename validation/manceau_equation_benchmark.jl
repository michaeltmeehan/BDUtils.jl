using BDUtils, LinearAlgebra

"""Independent finite-state transcription of Manceau et al. (2021), §4.

Calendar time runs from origin to horizon. The event densities use specified
daughter assignments and the stem convention. The omitted state above the
cutoff is checked by repeating the calculation at a larger cutoff.
"""
function manceau_reference(r,cutoff,queries)
    λ=0.4; μ=0.2; ψ=0.25; ω=0.3; ρ=0.6
    events=[(0.2,:branch),(0.35,:removed),(0.65,:tip),(1.0,:terminal)]
    if r<1
        append!(events,[(0.5,:ancestor),(0.8,:retained)])
    end
    sort!(events;by=first)
    times=sort!(unique([0.0,queries...,(t for (t,_) in events)...]))
    d=cutoff+1; ops=Matrix{Float64}[]; query_stage=Dict{Float64,Int}()
    k=1; previous=0.0; γ=λ+μ+ψ+ω
    for t in times
        if t>previous
            A=zeros(d,d)
            for i in 0:cutoff
                A[i+1,i+1]=-γ*(k+i)
                i<cutoff && (A[i+2,i+1]=λ*(2k+i))
                i>0 && (A[i,i+1]=μ*i)
            end
            push!(ops,exp((t-previous)*A))
        end
        t in queries && (query_stage[t]=length(ops))
        for (_,kind) in filter(e->e[1]==t,events)
            J=zeros(d,d)
            for i in 0:cutoff
                if kind==:branch
                    J[i+1,i+1]=λ
                elseif kind==:removed
                    i>0 && (J[i,i+1]=ω*r*i)
                elseif kind==:retained
                    J[i+1,i+1]=ω*(1-r)*(k+i)
                elseif kind==:ancestor
                    J[i+1,i+1]=k*ψ*(1-r)
                elseif kind==:tip
                    J[i+1,i+1]=ψ*r
                    i<cutoff && (J[i+2,i+1]=ψ*(1-r))
                elseif kind==:terminal
                    J[i+1,i+1]=ρ^k*(1-ρ)^i
                end
            end
            push!(ops,J)
            kind==:branch && (k+=1)
            kind==:tip && (k-=1)
        end
        previous=t
    end
    forward=Vector{Vector{Float64}}([zeros(d)]); forward[1][1]=1
    for A in ops; push!(forward,A*last(forward)); end
    backward=Vector{Vector{Float64}}(undef,length(ops)+1); backward[end]=ones(d)
    for j in length(ops):-1:1; backward[j]=transpose(ops[j])*backward[j+1]; end
    likelihood=sum(last(forward))
    pmf=Dict(t=>forward[j+1].*backward[j+1]./likelihood for (t,j) in query_stage)
    (likelihood=likelihood,pmf=pmf)
end

function compare_manceau(r)
    λ=0.4; μ=0.2; ψ=0.25; ω=0.3; ρ=0.6
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:genealogy,ψ,[BranchingOutcome(0,r),BranchingOutcome(1,1-r)];role=GenealogicalSampling),
        MarkedBranchingMechanism(:occurrence,ω,[BranchingOutcome(0,r),BranchingOutcome(1,1-r)];role=ComplementarySampling)],0)
    ge=LikelihoodObservation[LikelihoodObservation(0.2,:branching;branching_rate=λ),
        LikelihoodObservation(0.65,:tip;sampling_rate=ψ,removal_probability=r),
        LikelihoodObservation(1.0,:terminal;sampling_probability=ρ)]
    obs=LikelihoodObservation[LikelihoodObservation(0.35,:occurrence;mechanism=:occurrence,source=:hidden,removal=:removed)]
    if r<1
        push!(ge,LikelihoodObservation(0.5,:ancestor;sampling_rate=ψ,removal_probability=r))
        push!(obs,LikelihoodObservation(0.8,:occurrence;mechanism=:occurrence,source=:both,removal=:retained))
    end
    sort!(ge;by=e->e.time); sort!(obs;by=e->e.time)
    queries=[0.1,0.3,0.55,0.75,0.9]
    run(extra=LikelihoodObservation[])=analytical_backward_filter(model,vcat(obs,extra),1.0;
        genealogy=GenealogySchedule(ge),initial_lineages=1,
        genealogy_mechanisms=[:genealogy,:occurrence])
    run() # warm compilation
    measured=@timed run()
    lo=manceau_reference(r,30,queries); hi=manceau_reference(r,50,queries)
    cutoff_error=maximum(sum(abs.(lo.pmf[t].-hi.pmf[t][1:31])) for t in queries)
    log_error=abs(log(backward_value(measured.value.message,0))-log(hi.likelihood))
    # A perfect non-removing survey at a query constrains the total count.
    # Its likelihood divided by the original gives the hidden-count PMF.
    loglik=log(backward_value(measured.value.message,0))
    pmf_error=maximum(begin
        k=t<0.2 ? 1 : t<0.65 ? 2 : 1
        constraint=LikelihoodObservation(t,:count;value=n+k,detection=1.0,removal_probability=0.0)
        constrained=backward_value(run([constraint]).message,0)
        abs(exp(log(constrained)-loglik)-hi.pmf[t][n+1])
    end for t in queries for n in 0:4)
    cutoff_error<1e-9 && log_error<2e-8 && pmf_error<2e-8 ||
        error("Manceau comparison failed: r=$r cutoff=$cutoff_error log=$log_error pmf=$pmf_error")
    (removal=r,cutoff_l1=cutoff_error,log_error=log_error,pmf_error=pmf_error,
     analytical_seconds=measured.time,analytical_allocated=measured.bytes)
end

if abspath(PROGRAM_FILE)==@__FILE__
    for r in (1.0,0.4); println(compare_manceau(r)); end
end
