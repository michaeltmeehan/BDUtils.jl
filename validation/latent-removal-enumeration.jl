using BDUtils
record=[LikelihoodObservation(0.5,:count;value=1,detection=0.7,removal_probability=0.4,removal=:unknown)]
model=GeneralizedBDModel([
    MarkedBranchingMechanism(:birth,0.4,[BranchingOutcome(2,1.0)];role=DemographicEvent),
    MarkedBranchingMechanism(:death,0.2,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
cutoff=18
K=Matrix(finite_state_propagator(finite_state_interval_generator(model,0.25,cutoff),0.5))
weights=Tuple{Int,Float64}[]
for pre in 0:cutoff
    incoming=K[pre+1,3]
    for detected in 0:pre,removed in 0:detected
        detected==1 || continue
        post=pre-removed
        outgoing=K[3,post+1]
        w=incoming*binomial(pre,detected)*0.7^detected*0.3^(pre-detected)*
          binomial(detected,removed)*0.4^removed*0.6^(detected-removed)*outgoing
        w>0 && push!(weights,(removed,w))
    end
end
p=sum(w for (d,w) in weights if d==1)/sum(last,weights)
println("independent conditional removal probability = ",p)
