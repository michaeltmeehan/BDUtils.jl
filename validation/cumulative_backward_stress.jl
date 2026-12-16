using BDUtils, Printf

length(ARGS)==1 || error("expected case ID")
cases=[
    (1,0,0,:presence),(4,1,1,:presence),(12,1,2,:count),
    (24,1,1,:presence),(4,2,1,:count),(8,2,2,:presence),
    (2,3,1,:count),(12,0,2,:count)]
id=parse(Int,ARGS[1]); n,y1,y2,mode=cases[id]
model=GeneralizedBDModel([
    MarkedBranchingMechanism(:birth,PiecewiseConstantRate([0.45],[0.2,0.4]),
        [BranchingOutcome(2,1.0)];role=DemographicEvent),
    MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent),
    MarkedBranchingMechanism(:sample,PiecewiseConstantRate([0.6],[0.12,0.2]),
        [BranchingOutcome(0,0.35),BranchingOutcome(1,0.65)];role=ComplementarySampling)],0)
windows=[CumulativeCountObservation(:sample,0.1,0.8,y1),
         CumulativeCountObservation(:sample,0.4,1.0,y2)]
obs=mode==:presence ?
    [LikelihoodObservation(0.3,:presence;value=true,detection=0.4),
     LikelihoodObservation(0.65,:count;value=1,detection=0.6,removal_probability=0.2)] :
    [LikelihoodObservation(0.3,:count;value=1,detection=0.5),
     LikelihoodObservation(0.65,:presence;value=true,detection=0.7),
     LikelihoodObservation(0.9,:count;value=0,detection=0.4)]
function likelihood(extra=LikelihoodObservation[])
    result=analytical_cumulative_backward(model,vcat(obs,extra),windows,1.0)
    L=get(result.backward[0.0].pre,(),nothing)
    L===nothing ? 0.0 : backward_value(L,n)
end
likelihood()
GC.gc()
measured=@timed likelihood()
z=measured.value
z>0 || error("zero analytical likelihood")
function reference(cap)
    initial=zeros(cap+1); initial[n+1]=1
    finite_state_cumulative_smooth(model,initial,obs,windows,1.0,cap;
        query_times=[0.55],reltol=1e-10,abstol=1e-13)
end
lo=reference(n+16); hi=reference(n+26)
cutoff_error=abs(lo.loglik-hi.loglik)
log_error=abs(log(z)-hi.loglik)
constraint=LikelihoodObservation(0.55,:count;value=n,detection=1.0)
pmf_error=abs(likelihood([constraint])/z-hi.smoothed[0.55].post.population_pmf[n+1])
max(cutoff_error,log_error,pmf_error)<2e-6 ||
    error("reference discrepancy $((cutoff_error,log_error,pmf_error))")
@printf("id=%d n=%d counts=%d,%d mode=%s seconds=%.6g allocated_bytes=%d cutoff_log_error=%.3g log_error=%.3g pmf_error=%.3g\n",
    id,n,y1,y2,string(mode),measured.time,measured.bytes,cutoff_error,log_error,pmf_error)
