using BDUtils, LinearAlgebra, Random, Statistics, Printf
isdefined(@__MODULE__,:aggregation_moments) || include("temporal_aggregation.jl")

function simulate_aggregation_record(rng,n,λ,μ,ω,r,Δ)
    t=0.0; pop=n; mid=n; crossed=false; count=0; removals=Float64[]
    while pop>0 && λ+μ+ω>0
        t+=randexp(rng)/(pop*(λ+μ+ω))
        if !crossed && t>=Δ/2
            mid=pop; crossed=true
        end
        t>=Δ && break
        u=rand(rng)*(λ+μ+ω)
        if u<λ
            pop+=1
        elseif u<λ+μ
            pop-=1
        else
            count+=1
            if rand(rng)<r
                pop-=1; push!(removals,t)
            end
        end
    end
    !crossed && t<Δ/2 && (mid=pop)
    (count=count,mid=mid,removals=removals)
end

function midpoint_joint(n,λ,μ,ω,r,Δ; nmax=24,ymax=12)
    natural=GeneralizedBDModel([MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)])],0)
    continuous=GeneralizedBDModel(vcat(natural.mechanisms,[
        MarkedBranchingMechanism(:sample,ω,[BranchingOutcome(0,r),BranchingOutcome(1,1-r)];
            role=ComplementarySampling)]),0)
    Q=cumulative_count_generator(continuous,0.0,nmax,[CumulativeCountObservation(:sample,0.0,Δ,ymax)])
    N=(nmax+1)*(ymax+1)
    init=zeros(N); init[n+1]=1
    firsthalf=reshape(_aggregation_propagate(Q,init,Δ/2),nmax+1,ymax+1)
    future=zeros(nmax+1,ymax+1)
    for m in 0:nmax
        v=zeros(N); v[m+1]=1
        future[m+1,:].=vec(sum(reshape(_aggregation_propagate(Q,v,Δ/2),nmax+1,ymax+1);dims=1))
    end
    C=zeros(nmax+1,ymax+1)
    for m in 0:nmax, y in 0:ymax, a in 0:y
        C[m+1,y+1]+=firsthalf[m+1,a+1]*future[m+1,y-a+1]
    end
    P=exp(Matrix(transpose(population_generator(natural,0.0,nmax)))*(Δ/2))
    p=-expm1(-ω*Δ); S=zeros(nmax+1,ymax+1)
    for m in 0:nmax, y in 0:ymax, z in 0:nmax
        y<=z || continue
        S[m+1,y+1]+=P[m+1,n+1]*P[z+1,m+1]*Float64(binomial(big(z),y))*p^y*(1-p)^(z-y)
    end
    C,S
end

function conditional_midpoint(J)
    means=zeros(size(J,2)); lower=zeros(Int,size(J,2)); upper=similar(lower)
    for y in axes(J,2)
        mass=sum(J[:,y]); mass>0 || continue
        p=J[:,y]/mass; means[y]=sum((i-1)*p[i] for i in eachindex(p))
        c=cumsum(p)
        lower[y]=searchsortedfirst(c,0.025)-1
        upper[y]=min(length(p)-1,searchsortedfirst(c,0.975)-1)
    end
    means,lower,upper
end

function recovery_experiment(;seed=20261216,replicates=100,records=20)
    rng=MersenneTwister(seed); BLAS.set_num_threads(1)
    grid=collect(0.15:0.05:0.85); truth=0.5; trueidx=argmin(abs.(grid.-truth))
    results=NamedTuple[]
    for (n,λ,μ,r,Δ) in ((3,0.4,0.2,0.4,1.0),(5,0.6,0.1,0.0,0.5),(2,0.2,0.4,1.0,1.0))
        ymax=12; nmax=24
        pc=zeros(length(grid),ymax+1); ps=similar(pc)
        for (j,w) in enumerate(grid)
            C,S=aggregation_laws(n,λ,μ,w,r,Δ;nmax,ymax)
            pc[j,:].=vec(sum(C;dims=1)); ps[j,:].=vec(sum(S;dims=1))
        end
        C,S=midpoint_joint(n,λ,μ,truth,r,Δ;nmax,ymax)
        cm,cl,cu=conditional_midpoint(C); sm,sl,su=conditional_midpoint(S)
        marginal=vec(sum(C;dims=1))
        maximum(abs.(marginal.-pc[trueidx,:]))<2e-8 || error("midpoint marginal mismatch")
        all(pc.>0) && all(ps.>0) || error("zero grid probability")
        lc=log.(pc); ls=log.(ps)
        estimatesC=Float64[]; estimatesS=Float64[]; coverC=Bool[]; coverS=Bool[]
        mseC=0.0; mseS=0.0; pathcoverC=0; pathcoverS=0; used=0; dropped=0
        removal_sum=0.0; removal_n=0
        for _ in 1:replicates
            hist=zeros(Int,ymax+1)
            for _ in 1:records
                z=simulate_aggregation_record(rng,n,λ,μ,truth,r,Δ)
                if z.count>ymax
                    dropped+=1; continue
                end
                hist[z.count+1]+=1; y=z.count+1
                mseC+=(z.mid-cm[y])^2; mseS+=(z.mid-sm[y])^2
                pathcoverC+=cl[y]<=z.mid<=cu[y]; pathcoverS+=sl[y]<=z.mid<=su[y]
                used+=1; removal_sum+=sum(z.removals;init=0.0); removal_n+=length(z.removals)
            end
            for (ll,est,cover) in ((lc,estimatesC,coverC),(ls,estimatesS,coverS))
                objective=ll*hist; best=argmax(objective)
                push!(est,grid[best]); push!(cover,2*(objective[best]-objective[trueidx])<=3.841459)
            end
        end
        used>0 || error("no records")
        push!(results,(n=n,lambda=λ,mu=μ,r=r,delta=Δ,used=used,dropped=dropped,
            mean_estimate_C=mean(estimatesC),mean_estimate_S=mean(estimatesS),
            rmse_C=sqrt(mean((estimatesC.-truth).^2)),rmse_S=sqrt(mean((estimatesS.-truth).^2)),
            lr_coverage_C=mean(coverC),lr_coverage_S=mean(coverS),
            midpoint_mse_C=mseC/used,midpoint_mse_S=mseS/used,
            midpoint_coverage_C=pathcoverC/used,midpoint_coverage_S=pathcoverS/used,
            mean_removal_time_C=removal_n==0 ? NaN : removal_sum/removal_n,
            scheduled_removal_time_S=removal_n==0 ? NaN : Δ))
    end
    results
end

if abspath(PROGRAM_FILE)==@__FILE__
    measurement=@timed recovery_experiment()
    for row in measurement.value; println(row); end
    println("seconds=",measurement.time," allocated_bytes=",measurement.bytes)
end
