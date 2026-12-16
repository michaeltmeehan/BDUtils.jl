using BDUtils, OrdinaryDiffEq, LinearAlgebra, SparseArrays, Random, Statistics

# Constant-rate models in R26. Columns are source states throughout.
function aggregation_moments(n,λ,μ,ω,r,Δ)
    a=λ-μ; g=a-r*ω; p=-expm1(-ω*Δ)
    integral=iszero(g) ? Δ : expm1(g*Δ)/g
    (YC=n*ω*integral,YS=n*p*exp(a*Δ),NC=n*exp(g*Δ),
     NS=n*exp(a*Δ)*(1-r*p),p=p,
     count_second=n*ω/2*(a-(1-r)*ω)*Δ^2,
     population_second=n*r*(1-r)*ω^2/2*Δ^2)
end

function aggregation_bound(n,λ,μ,ω,Δ)
    min(1.0,n*((ω*Δ)^2/2+ω*Δ*(exp(λ*Δ)-exp(-(λ+μ)*Δ))))
end

function _aggregation_propagate(Q,v,Δ)
    Δ==0 && return copy(v)
    rhs! = (du,u,p,t)->mul!(du,Q,u)
    sol=solve(ODEProblem(rhs!,v,(0.0,Float64(Δ))),Tsit5();
        reltol=2e-11,abstol=2e-13,save_everystep=false)
    occursin("Success",string(sol.retcode)) || error("propagation failed")
    sol.u[end]
end

function aggregation_laws(n,λ,μ,ω,r,Δ; nmax=40,ymax=30)
    natural=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    continuous=GeneralizedBDModel(vcat(natural.mechanisms,[
        MarkedBranchingMechanism(:sample,ω,[BranchingOutcome(0,r),BranchingOutcome(1,1-r)];
            role=ComplementarySampling)]),0)
    windows=[CumulativeCountObservation(:sample,0.0,max(Δ,eps()),ymax)]
    Q=cumulative_count_generator(continuous,0.0,nmax,windows)
    v=zeros((nmax+1)*(ymax+1)); v[n+1]=1
    C=reshape(_aggregation_propagate(Q,v,Δ),nmax+1,ymax+1)
    p=-expm1(-ω*Δ)
    v0=zeros(nmax+1); v0[n+1]=1
    before=_aggregation_propagate(transpose(population_generator(natural,0.0,nmax)),v0,Δ)
    S=zeros(nmax+1,ymax+1)
    for m in 0:nmax,y in 0:min(m,ymax),d in 0:y
        q=Float64(binomial(big(m),y))*p^y*(1-p)^(m-y)*
          Float64(binomial(big(y),d))*r^d*(1-r)^(y-d)
        S[m-d+1,y+1]+=before[m+1]*q
    end
    C,S
end

function aggregation_two_windows(n,λ,μ,segments; nmax=30)
    natural=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    c=zeros(nmax+1); c[n+1]=1; s=copy(c)
    for (Δ,ω,r,y) in segments
        model=GeneralizedBDModel(vcat(natural.mechanisms,[
            MarkedBranchingMechanism(:sample,ω,[BranchingOutcome(0,r),BranchingOutcome(1,1-r)];
                role=ComplementarySampling)]),0)
        window=[CumulativeCountObservation(:sample,0.0,Δ,y)]
        Q=cumulative_count_generator(model,0.0,nmax,window)
        v=zeros((nmax+1)*(y+1)); v[1:nmax+1].=c
        c=reshape(_aggregation_propagate(Q,v,Δ),nmax+1,y+1)[:,end]
        s=_aggregation_propagate(transpose(population_generator(natural,0.0,nmax)),s,Δ)
        p=-expm1(-ω*Δ); next=zeros(nmax+1)
        for m in y:nmax,d in 0:y
            next[m-d+1]+=s[m+1]*Float64(binomial(big(m),y))*p^y*(1-p)^(m-y)*
                Float64(binomial(big(y),d))*r^d*(1-r)^(y-d)
        end
        s=next
    end
    pc=sum(c); ps=sum(s)
    (likelihood_C=pc,likelihood_S=ps,conditional_tv=pc>0 && ps>0 ? sum(abs,c/pc-s/ps)/2 : NaN)
end

function summarize_laws(C,S,mom,bound)
    ny=size(C,2); nn=size(C,1)
    yc=sum((y-1)*C[i,y] for i in 1:nn,y in 1:ny)
    ys=sum((y-1)*S[i,y] for i in 1:nn,y in 1:ny)
    nc=sum((i-1)*C[i,y] for i in 1:nn,y in 1:ny)
    ns=sum((i-1)*S[i,y] for i in 1:nn,y in 1:ny)
    lostC=max(0.0,1-sum(C)); lostS=max(0.0,1-sum(S))
    diff=sum(abs,C-S)
    tvlow=max(0.0,(diff-lostC-lostS)/2)
    tvhigh=min(1.0,(diff+lostC+lostS)/2)
    unsupported=0.0; conditional_tv=0.0
    for y in 1:ny
        pc=sum(C[:,y]); ps=sum(S[:,y])
        if ps<=0
            unsupported+=pc
        elseif pc>0
            conditional_tv+=pc*sum(abs,C[:,y]/pc-S[:,y]/ps)/2
        end
    end
    (YC=yc,YS=ys,NC=nc,NS=ns,moment_error=maximum(abs.([yc-mom.YC,ys-mom.YS,nc-mom.NC,ns-mom.NS])),
     tv_lower=tvlow,tv_upper=tvhigh,bound=bound,missing_C=lostC,missing_S=lostS,
     conditional_tv=conditional_tv,unsupported_count_mass=unsupported)
end

function exact_record_times(rng,n,λ,μ,ω,r,Δ)
    t=0.0; pop=n; times=Float64[]
    while pop>0
        q=pop*(λ+μ+ω); q==0 && break
        t+=randexp(rng)/q; t>=Δ && break
        x=rand(rng)*(λ+μ+ω)
        if x<λ
            pop+=1
        elseif x<λ+μ
            pop-=1
        else
            push!(times,t); rand(rng)<r && (pop-=1)
        end
    end
    times
end

function exact_time_posterior(times,n,λ,μ,ω,r,Δ,nmax;with_loglik=false)
    # No-occurrence generator and observed occurrence density operator.
    A=zeros(nmax+1,nmax+1); D=zeros(nmax+1,nmax+1)
    for i in 0:nmax
        A[i+1,i+1]=-i*(λ+μ+ω)
        i<nmax && (A[i+2,i+1]=i*λ)
        if i>0
            A[i,i+1]=i*μ
            D[i,i+1]=i*ω*r
            D[i+1,i+1]=i*ω*(1-r)
        end
    end
    v=zeros(nmax+1); v[n+1]=1; prev=0.0; loglik=0.0
    for t in times
        v=D*(exp(A*(t-prev))*v)
        z=sum(v)
        z>0 || return with_loglik ? (zeros(nmax+1),-Inf) : zeros(nmax+1)
        loglik+=log(z); v./=z; prev=t
    end
    v=exp(A*(Δ-prev))*v
    z=sum(v)
    posterior=z>0 ? v/z : v
    with_loglik ? (posterior,z>0 ? loglik+log(z) : -Inf) : posterior
end

function information_experiment(;seed=1926,replicates=400,n=3,λ=0.4,μ=0.2,ω=0.5,r=0.4,Δ=1.0)
    nmax=30; ymax=25
    C,S=aggregation_laws(n,λ,μ,ω,r,Δ;nmax,ymax)
    step=1e-4*max(ω,0.1)
    Cminus,Sminus=aggregation_laws(n,λ,μ,ω-step,r,Δ;nmax,ymax)
    Cplus,Splus=aggregation_laws(n,λ,μ,ω+step,r,Δ;nmax,ymax)
    pc=vec(sum(C;dims=1)); ps=vec(sum(S;dims=1))
    score_count=log.(vec(sum(Cplus;dims=1))).-log.(vec(sum(Cminus;dims=1)))
    score_sched=log.(vec(sum(Splus;dims=1))).-log.(vec(sum(Sminus;dims=1)))
    rng=MersenneTwister(seed); gains=Float64[]; exact_scores=Float64[]
    count_scores=Float64[]; scheduled_scores=Float64[]; dropped=0
    for _ in 1:replicates
        times=exact_record_times(rng,n,λ,μ,ω,r,Δ); y=length(times)
        if y>ymax || sum(C[:,y+1])<=0
            dropped+=1; continue
        end
        timed=exact_time_posterior(times,n,λ,μ,ω,r,Δ,nmax)
        counted=C[:,y+1]/sum(C[:,y+1])
        if any(i->timed[i]>0 && counted[i]<=0,eachindex(timed))
            dropped+=1; continue
        end
        push!(gains,sum((timed[i]>0 ? timed[i]*log(timed[i]/counted[i]) : 0.0)
            for i in eachindex(timed)))
        _,lm=exact_time_posterior(times,n,λ,μ,ω-step,r,Δ,nmax;with_loglik=true)
        _,lp=exact_time_posterior(times,n,λ,μ,ω+step,r,Δ,nmax;with_loglik=true)
        push!(exact_scores,(lp-lm)/(2step))
        push!(count_scores,score_count[y+1]/(2step))
        push!(scheduled_scores,score_sched[y+1]/(2step))
    end
    score_summary(v)=(mean=mean(v),second_moment=mean(abs2,v))
    (mean_kl=mean(gains),se=std(gains)/sqrt(length(gains)),used=length(gains),dropped=dropped,
     exact_score=score_summary(exact_scores),count_score=score_summary(count_scores),
     scheduled_score=score_summary(scheduled_scores),missing_C=max(0.0,1-sum(C)))
end

function scheduled_pseudotrue_grid(n,λ,μ,ω,r,Δ,grid;nmax=30,ymax=25)
    C,_=aggregation_laws(n,λ,μ,ω,r,Δ;nmax,ymax)
    p=vec(sum(C;dims=1))
    objectives=Float64[]
    for candidate in grid
        _,S=aggregation_laws(n,λ,μ,candidate,r,Δ;nmax,ymax)
        q=vec(sum(S;dims=1))
        push!(objectives,any(i->p[i]>0 && q[i]<=0,eachindex(p)) ? -Inf :
            sum((p[i]>0 ? p[i]*log(q[i]) : 0.0) for i in eachindex(p)))
    end
    best=argmax(objectives)
    (omega=grid[best],objective=objectives[best],missing_C=max(0.0,1-sum(C)))
end

if abspath(PROGRAM_FILE)==@__FILE__
    output=isempty(ARGS) ? joinpath(@__DIR__,"temporal_aggregation.csv") : ARGS[1]
    BLAS.set_num_threads(1)
    open(output,"w") do io
        println(io,"n,lambda,mu,omega,r,delta,YC,YS,NC,NS,moment_error,tv_lower,tv_upper,bound,missing_C,missing_S,conditional_tv,unsupported_count_mass")
        for n in (1,5), λ in (0.2,0.6), μ in (0.1,0.4), ω in (0.2,0.7),
                r in (0.0,0.5,1.0), Δ in (0.1,0.5,1.0)
            C,S=aggregation_laws(n,λ,μ,ω,r,Δ)
            m=aggregation_moments(n,λ,μ,ω,r,Δ)
            s=summarize_laws(C,S,m,aggregation_bound(n,λ,μ,ω,Δ))
            println(io,join((n,λ,μ,ω,r,Δ,s...),","))
        end
    end
    info=information_experiment()
    println("information_experiment=",info)
    println("scheduled_pseudotrue_grid=",scheduled_pseudotrue_grid(3,0.4,0.2,0.5,0.4,1.0,collect(0.2:0.02:0.8)))
    println("heterogeneous_windows=",aggregation_two_windows(3,0.4,0.2,[(0.4,0.7,0.1,1),(0.6,0.2,0.8,1)]))
    println("table=",output)
end
