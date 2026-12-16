using LinearAlgebra

@testset "Fully recorded population demographic events" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:recorded,0.3,[BranchingOutcome(0,0.4),BranchingOutcome(2,0.6)];role=DemographicEvent),
        MarkedBranchingMechanism(:birth,0.2,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:death,0.1,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
    obs=LikelihoodObservation[
        LikelihoodObservation(0.2,:demographic;mechanism=:recorded,value=2),
        LikelihoodObservation(0.6,:demographic;mechanism=:recorded),
        LikelihoodObservation(0.8,:demographic;mechanism=:recorded,value=0)]
    queries=[0.1,0.4,0.7,0.9]
    function reference(cap)
        d=cap+1
        Q=zeros(d,d)
        for n in 0:cap
            Q[n+1,n+1]=-0.6*n
            n<cap && (Q[n+2,n+1]=0.2*n)
            n>0 && (Q[n,n+1]=0.1*n)
        end
        times=sort(vcat([0.0,1.0],queries,[o.time for o in obs]))
        ops=Matrix{Float64}[]
        for j in 2:length(times)
            push!(ops,exp((times[j]-times[j-1])*Q))
            event=findfirst(o->o.time==times[j],obs)
            if event!==nothing
                J=zeros(d,d)
                for n in 1:cap, (offspring,p) in ((0,0.4),(2,0.6))
                    obs[event].value===nothing || obs[event].value==offspring || continue
                    dest=n-1+offspring
                    0<=dest<=cap && (J[dest+1,n+1]+=0.3*p*n)
                end
                push!(ops,J)
            end
        end
        f=[zeros(d) for _ in 1:length(ops)+1]; f[1][4]=1
        for j in eachindex(ops); f[j+1]=ops[j]*f[j]; end
        b=[zeros(d) for _ in 1:length(ops)+1]; b[end][3]=1
        for j in reverse(eachindex(ops)); b[j]=ops[j]'*b[j+1]; end
        z=dot(f[end],b[end])
        pmf=Dict{Float64,Vector{Float64}}()
        for t in queries
            stage=findfirst(==(t),times)+count(o->o.time<t,obs)
            pmf[t]=f[stage].*b[stage]./z
        end
        (z=z,pmf=pmf)
    end
    lo=reference(24); hi=reference(36)
    @test lo.z ≈ hi.z rtol=1e-12
    backward(extra=LikelihoodObservation[])=analytical_backward_filter(model,vcat(obs,extra),1.0;
        terminal_likelihood=backward_fixed_endpoint(2))
    likelihood=backward_value(backward().message,3)
    @test likelihood ≈ hi.z rtol=2e-11
    for t in queries
        for n in 0:8
            constraint=LikelihoodObservation(t,:count;value=n,detection=1.0)
            @test backward_value(backward([constraint]).message,3)/likelihood ≈ hi.pmf[t][n+1] atol=2e-10
        end
    end
    initial_forward=positive_forward(positive_monomial(1.0,3))
    point=positive_apply_observation(initial_forward,model,obs[2])
    @test positive_coefficient(point,2) ≈ 3*0.3*0.4
    @test positive_coefficient(point,4) ≈ 3*0.3*0.6
    pure=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.3,[BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    single=[LikelihoodObservation(0.2,:demographic;mechanism=:birth,value=2)]
    forward=positive_forward_filter(pure,initial_forward,single,1.0)
    expected=exp(-0.3*3*0.2)*(3*0.3)*exp(-0.3*4*0.8)
    @test exp(forward.loglik) ≈ expected rtol=2e-10
    @test backward_value(analytical_backward_filter(pure,single,1.0).message,3) ≈ expected rtol=2e-10
    initial=zeros(37); initial[4]=1
    terminal=zeros(37); terminal[3]=1
    finite=finite_state_smooth(model,initial,obs,1.0,36;query_times=queries,terminal_likelihood=terminal)
    @test finite.loglik ≈ log(hi.z) atol=2e-11
    for t in queries
        @test finite.smoothed[t].post.hidden_pmf ≈ hi.pmf[t] atol=2e-12
    end
    @test_throws ArgumentError analytical_backward_filter(model,obs,1.0;initial_lineages=1)
    @test_throws ArgumentError analytical_backward_filter(model,obs,1.0;genealogy=GenealogySchedule(LikelihoodObservation[]))
    @test_throws ArgumentError analytical_backward_filter(model,obs,1.0;genealogy_mechanisms=[:birth])
    @test_throws ArgumentError observation_operator(model,LikelihoodObservation(0.2,:demographic;mechanism=:recorded,value=1),10)
end
