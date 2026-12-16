using Test
using BDUtils
using Random
using LinearAlgebra
using TreeSim

include("generalized/backward_arithmetic.jl")
include("generalized/marker_recovery.jl")
include("generalized/forward_recovery.jl")
include("generalized/backward_observations.jl")
include("generalized/analytical_scaling.jl")
include("generalized/analytical_schedule.jl")
include("generalized/conditional_sampling.jl")
include("generalized/rare_callable_bridges.jl")
include("generalized/rare_cumulative_callable.jl")
include("generalized/cumulative_poisson_bridge.jl")
include("generalized/cumulative_analytical_smoothing.jl")
include("generalized/cumulative_backward.jl")
include("generalized/threshold_observations.jl")
include("generalized/temporal_aggregation.jl")
include("generalized/aggregation_recovery.jl")
include("generalized/positive_divided_difference.jl")
include("generalized/divided_markers.jl")
include("generalized/positive_matrix_likelihood.jl")
include("generalized/repeated_presence.jl")
include("generalized/recorded_demographic.jl")
include("generalized/calibration_constraints.jl")
include("generalized/analytical_c2e.jl")

@testset "C3a rational likelihood primitives" begin
    f=polynomial_likelihood([1.0,2.0,1.0])
    @test likelihood_value(f,2.0)==9.0
    @test likelihood_derivative(f,2.0,2)==2.0
    @test likelihood_coefficient(f,1)==2.0
    @test likelihood_value(point_mass_likelihood(4),0.5)==0.0625
    g=linear_fractional_likelihood(LFTransition(0.2,0.6,0.3))
    for z in (0.0,0.2,0.8)
        @test likelihood_value(g,z) ≈ evaluate(LFTransition(0.2,0.6,0.3),z)
    end
    @test likelihood_value(f+f,0.3) ≈ 2likelihood_value(f,0.3)
    @test likelihood_value(f-f,0.3)==0.0
    @test likelihood_value(f*f,0.3) ≈ likelihood_value(f,0.3)^2
    df=differentiate_likelihood(f)
    @test likelihood_value(df,0.7) ≈ likelihood_derivative(f,0.7,1)
    @test likelihood_value(differentiate_likelihood(f,3),0.7) ≈ likelihood_derivative(f,0.7,3)
    @test likelihood_value(polynomial_multiply(f,f),0.3) ≈ likelihood_value(f,0.3)^2
    @test likelihood_value(likelihood_rescale(f,0),0.4)==0
    composed=compose_likelihood(g,polynomial_likelihood([0.2,0.5]))
    @test likelihood_value(composed,0.3) ≈ evaluate(LFTransition(0.2,0.6,0.3),0.35)
    @test likelihood_derivative(g,0.4,1) ≈ derivative_z(LFTransition(0.2,0.6,0.3),0.4)
    hi=LFTransition(big"0.1",big"0.8",big"0.2")
    @test typeof(transition_piecewise(GeneralizedBDModel([MarkedBranchingMechanism(:birth,BigFloat(0.3),[BranchingOutcome(2,1.0)])],0),0,1).ξ) == BigFloat
    @test likelihood_value(multiply_lf_derivative(f,hi,2),big"0.1") ≈
          likelihood_value(f,big"0.1")*derivative_z(hi,big"0.1")^2

    roles=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.4,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:geo,0.2,[BranchingOutcome(1,1.0)];role=GenealogicalSampling),
        MarkedBranchingMechanism(:report,0.3,[BranchingOutcome(0,1.0)];role=ComplementarySampling)],0)
    @test Matrix(finite_state_interval_generator(roles,0.0,2;k=1,genealogy=true,genealogy_mechanisms=[:geo])) ≈
          Matrix(finite_state_interval_generator(roles,0.0,2;k=1,genealogy=true,genealogy_mechanisms=[:geo]))
    @test all(isfinite, observation_operator(roles,LikelihoodObservation(0.5,:count;value=1,detection=0.5),100))
end

@testset "C3a positive resolvent prototype independent identities" begin
    H=positive_product(positive_constant(0.7),positive_monomial(1.0,2),positive_resolvent(1.0,0.6),positive_resolvent(1.0,0.6))
    for z in (0.0,0.2,0.9)
        @test positive_value(H,z) ≈ 0.7*z^2/(1-0.6z)^2 rtol=2e-14
    end
    for n in 0:20
        @test positive_coefficient(H,n) ≈ (n>=2 ? 0.7*(n-1)*0.6^(n-2) : 0.0) rtol=2e-13 atol=1e-16
    end
    @test positive_derivative(positive_resolvent(1.0,0.6),0.3,4) ≈ 24*0.6^4/(1-0.18)^5 rtol=1e-13
    A=positive_affine_compose(positive_resolvent(0.7,0.4),0.2,0.6)
    @test positive_value(A,0.3) ≈ 0.7/(1-0.4*(0.2+0.6*0.3))
    mon=positive_affine_compose(positive_monomial(0.8,3),0.2,0.6)
    @test positive_value(mon,0.3) ≈ 0.8*(0.2+0.6*0.3)^3
    prodnode=positive_product(positive_resolvent(1.0,0.4),positive_monomial(0.7,2))
    @test positive_derivative(prodnode,0.2,2) ≈ 0.7*(2/(1-0.4*0.2) +
        4*0.4*0.2/(1-0.4*0.2)^2 + 2*0.4^2*0.2^2/(1-0.4*0.2)^3)
    tr=LFTransition(0.2,0.6,0.3)
    C=positive_lf_compose(positive_resolvent(0.5),tr)
    @test positive_value(C,0.4) ≈ 1/(1-0.5*evaluate(tr,0.4)) rtol=1e-14
    D=positive_lf_derivative_power(positive_resolvent(0.4),tr,3)
    @test positive_value(D,0.2) ≈ (1/(1-0.4*0.2))*(derivative_z(tr,0.2)^3)
    U=positive_presence_update(positive_resolvent(0.7),1e-9,0.4)
    p=1e-9; r=0.4; Hx=x->1/(1-0.7x)
    direct_big=setprecision(BigFloat,128) do
        pp=BigFloat("1e-9"); rr=BigFloat("0.4"); zz=BigFloat("0.25"); bb=BigFloat("0.7")
        (1-pp*rr)/(1-bb*(pp*rr+(1-pp*rr)*zz))-(1-pp)/(1-bb*((1-pp)*zz))
    end
    direct=(1-p*r)*Hx(p*r+(1-p*r)*0.25)-(1-p)*Hx((1-p)*0.25)
    @test abs(positive_value(U,0.25)-Float64(direct_big)) < abs(direct-Float64(direct_big))
    @test positive_value(U,0.25) ≈ direct_big rtol=3e-7 atol=1e-17
    @test positive_size(H)==5
end

@testset "C3c rational marker algebra and C3d analytical filter" begin
    f=positive_forward(positive_constant(0.5))
    a=positive_marker_message(f,(2,1)); b=positive_marker_message(positive_forward(positive_constant(0.25)),(2,1))
    c=positive_marker_convolve(a,b)
    @test positive_marker_value(c,1.0,(0,0)) ≈ 0.125
    @test positive_marker_value(c,1.0,(1,0)) == 0
    extracted=positive_marker_extract(a,1,0)
    @test extracted.bounds==(1,)
    @test positive_marker_value(extracted,1.0,(0,)) ≈ 0.5
    @test positive_marker_value(positive_marker_extract(positive_marker_message(f,(0,0)),2,0),1.0,(0,)) ≈ 0.5
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.2,[BranchingOutcome(2,1.0)])],0)
    initial=positive_forward(positive_monomial(1.0,1))
    af=positive_forward_filter(model,initial,LikelihoodObservation[],0.5;evaluation_times=[0.2])
    @test positive_value(af.message,1.0) ≈ 1.0 atol=1e-10
    ref=finite_state_filter(model,[zeros(30);1.0],LikelihoodObservation[],0.5,30;record_history=false)
    @test sum(positive_coefficient(af.message,n) for n in 0:10) ≈ sum(ref.filter) atol=1e-8
    @test positive_diagnostics(af.message).expression_nodes>0
end

@testset "C3b positive forward interval and occurrence" begin
    f=positive_forward(positive_resolvent(1.0,0.2);normalized=true)
    tr=LFTransition(0.1,0.8,0.1)
    got=positive_apply_interval(f,tr)
    @test positive_value(got,0.3) ≈ positive_value(f.expression,evaluate(tr,0.3))
    @test !got.normalized
    gm=positive_apply_interval(f,tr;genealogy_k=2)
    @test positive_value(gm,0.3) ≈ derivative_z(tr,0.3)^2*positive_value(f.expression,evaluate(tr,0.3))
    m=GeneralizedBDModel([MarkedBranchingMechanism(:event,0.4,[BranchingOutcome(0,0.25,[1]),BranchingOutcome(1,0.75,[1])])],1)
    obs=LikelihoodObservation(0.2,:occurrence;mechanism=:event)
    # Reproduce the original failure with the specified oracle and a matching
    # removal/retention model: M=z^3, k=2, ω=.4, r=.25 gives
    # .3z^2 + 1.5z^3, total likelihood 1.8.
    M=positive_forward(positive_monomial(1.0,3))
    updated=positive_apply_observation(M,m,obs;k=2)
    @test [positive_coefficient(updated,n) for n in 0:4] ≈ [0.0,0.0,0.3,1.5,0.0]
    @test positive_value(updated,1.0) ≈ 1.8
    @test positive_coefficient(updated,2)/1.8 ≈ 1/6
    @test positive_coefficient(updated,3)/1.8 ≈ 5/6
    @test positive_value(updated,0.2) ≈ 0.4*(0.25+0.75*0.2)*positive_derivative(M.expression,0.2)+2*0.4*0.75*positive_value(M.expression,0.2) rtol=1e-14 atol=0
    # Independent finite-state event kernel has identical coefficients.
    J=observation_operator(m,obs,8;k=2)
    finite=J*[0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0]
    @test finite[3:4] ≈ [positive_coefficient(updated,2),positive_coefficient(updated,3)]
    @test sum(finite) ≈ positive_value(updated,1.0)

    # Constant, point-mass, geometric and negative-binomial inputs; known
    # removal selects one event class, unknown removal sums both classes.
    for r in (0.0,0.25,1.0), k in (0,2)
        model=GeneralizedBDModel([MarkedBranchingMechanism(:event,0.4,
            [BranchingOutcome(0,r,[1]),BranchingOutcome(1,1-r,[1])])],1)
        for (input, label) in ((positive_constant(0.7),:constant),
                (positive_monomial(1.0,4),:point_mass),
                (positive_product(positive_constant(0.4),positive_resolvent(0.6)),:geometric),
                (positive_product(positive_constant(0.25),positive_resolvent(0.5),positive_resolvent(0.5)),:negative_binomial))
            for status in (:unknown,:removed,:retained)
                event=LikelihoodObservation(0.2,:occurrence;mechanism=:event,removal=status)
                result=positive_apply_observation(positive_forward(input),model,event;k)
                cutoff=40
                ref=observation_operator(model,event,cutoff;k)
                inputcoef(n)=label==:constant ? (n==0 ? 0.7 : 0.0) :
                    label==:point_mass ? (n==4 ? 1.0 : 0.0) :
                    label==:geometric ? 0.4*0.6^n : 0.25*(n+1)*0.5^n
                coeffin=[inputcoef(n) for n in 0:cutoff]
                coeffref=ref*coeffin
                @test [positive_coefficient(result,n) for n in 0:12] ≈ coeffref[1:13] atol=1e-12
                # The finite reference cutoff tail is bounded independently by
                # the input coefficient tail; compare on an exact finite support
                # when available and on a converged prefix otherwise.
                if label in (:constant,:point_mass)
                    @test positive_value(result,1.0) ≈ sum(coeffref) atol=1e-12
                end
                # Independent infinite-support cutoff convergence (and exact
                # finite-support total likelihood) for the full output mass.
                cutoffs=label in (:constant,:point_mass) ? (40,) : (40,80,160)
                totals=Float64[]; lastout=Float64[]
                for c in cutoffs
                    U=observation_operator(model,event,c;k)
                    out=U*[inputcoef(n) for n in 0:c]
                    push!(totals,sum(out)); lastout=out
                end
                exacttotal=positive_value(result,1.0)
                @test totals[end] ≈ exacttotal atol=1e-12 rtol=1e-12
                length(totals)>1 && @test totals[end] ≈ totals[end-1] atol=1e-12 rtol=1e-12
                if exacttotal>0
                    @test lastout[1:13]./totals[end] ≈
                          [positive_coefficient(result,n)/exacttotal for n in 0:12] atol=1e-12 rtol=1e-12
                end
            end
        end
    end
end

@testset "C3b model interval propagation" begin
    for (λ,μ) in ((0.0,0.0),(0.4,0.0),(0.0,0.4),(0.4,0.4),(0.40000001,0.4))
        model=GeneralizedBDModel([
            MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)];role=DemographicEvent),
            MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)];role=DemographicEvent)],0)
        for init in (positive_monomial(1.0,3),positive_product(positive_constant(0.4),positive_resolvent(0.6)),
                     positive_product(positive_constant(0.25),positive_resolvent(0.5),positive_resolvent(0.5)))
            f=positive_forward(init;normalized=true)
            g=transition_matrix(model,0.0,0.7)
            out=positive_apply_interval(f,model,0.0,0.7)
            for z in (0.0,0.2,0.8,1.0)
                @test positive_value(out,z) ≈ positive_value(init,evaluate(g,z)) rtol=2e-10 atol=2e-12
            end
            @test positive_value(out,1.0) ≈ positive_value(init,1.0) rtol=2e-10 atol=2e-12
        end
        @test positive_value(positive_apply_interval(positive_forward(positive_monomial(1.0,2)),model,0.3,0.3),0.6)==0.36
    end
    birth=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.5,[BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    f=positive_forward(positive_monomial(1.0,2))
    for k in (0,1,2,5)
        out=positive_apply_interval(f,birth,0.0,0.4;genealogy=true,genealogy_k=k)
        tr=transition_matrix(birth,0.0,0.4)
        for z in (0.1,0.5,0.9)
            @test positive_value(out,z) ≈ derivative_z(tr,z)^k*positive_value(f.expression,evaluate(tr,z)) rtol=2e-9 atol=2e-11
        end
        K=finite_state_interval_propagator(birth,0.0,0.4,60;k,genealogy=true)
        coeffin=[positive_coefficient(f.expression,n) for n in 0:60]
        ref=K*coeffin
        @test [positive_coefficient(out,n) for n in 0:12] ≈ ref[1:13] rtol=2e-5 atol=2e-8
    end
    callable=GeneralizedBDModel([MarkedBranchingMechanism(:birth,t->0.2+0.1t,
        [BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    cg=transition_ode(callable,0.0,0.8;reltol=1e-12,abstol=1e-14)
    cm=positive_apply_interval(positive_forward(positive_monomial(1.0,1)),callable,0.0,0.8)
    @test positive_value(cm,0.37) ≈ evaluate(cg,0.37) rtol=3e-9
    CK=finite_state_interval_propagator(callable,0.0,0.8,45;reltol=1e-12,abstol=1e-14)
    cref=CK*[0.0,1.0,zeros(44)...]
    @test [positive_coefficient(cm,n) for n in 0:10] ≈ cref[1:11] rtol=3e-5 atol=2e-8
    pw=PiecewiseConstantRate([0.35],[0.2,0.55])
    piece=GeneralizedBDModel([MarkedBranchingMechanism(:birth,pw,[BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    split=compose_transitions(transition_piecewise(piece,0.0,0.35),transition_piecewise(piece,0.35,0.8))
    seq=positive_apply_interval(positive_apply_interval(positive_forward(positive_monomial(1.0,1)),piece,0.0,0.35),piece,0.35,0.8)
    direct=positive_apply_interval(positive_forward(positive_monomial(1.0,1)),piece,0.0,0.8)
    @test positive_value(seq,0.4) ≈ positive_value(direct,0.4) rtol=2e-9
    @test evaluate(split,0.4) ≈ evaluate(transition_piecewise(piece,0.0,0.8),0.4) rtol=2e-9
    @test_throws ArgumentError positive_apply_interval(f,birth,0.0,1.0;genealogy_k=1)
    scaled=positive_rescale(positive_forward(positive_monomial(1.0,1)),1e-100)
    scaled_out=positive_apply_interval(scaled,birth,0.0,0.2)
    plain_out=positive_apply_interval(positive_forward(positive_monomial(1.0,1)),birth,0.0,0.2)
    @test positive_value(scaled_out,0.7) ≈ 1e-100*positive_value(plain_out,0.7) rtol=1e-12
    d=positive_diagnostics(scaled_out)
    @test d.logscale ≈ log(1e-100)
    @test d.expression_nodes==positive_size(scaled_out.expression)
    sampler=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.3,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)],0)
    missing=positive_apply_interval(positive_forward(positive_monomial(1.0,1)),sampler,0.0,1.0)
    observed_empty=positive_apply_interval(positive_forward(positive_monomial(1.0,1)),sampler,0.0,1.0;genealogy=true)
    @test positive_value(missing,1.0) ≈ 1.0
    @test positive_value(observed_empty,1.0) ≈ exp(-0.3)
end

@testset "C3b positive scheduled observation identities" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.0,[BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    for input in (positive_monomial(1.0,3),positive_resolvent(0.5),
                  positive_product(positive_constant(0.25),positive_resolvent(0.5),positive_resolvent(0.5)))
        f=positive_forward(input)
        for k in (0,2), p in (0.0,0.4,1.0), r in (0.0,0.35,1.0)
            for kind in (:count,:presence,:absence,:survey,:unrecorded_survey)
                obs= if kind==:count
                    LikelihoodObservation(0.0,kind;value=2,detection=p,removal_probability=r)
                elseif kind in (:presence,:absence)
                    LikelihoodObservation(0.0,kind;value=(kind==:presence),detection=p,removal_probability=r)
                else
                    LikelihoodObservation(0.0,kind;detection=p,removal_probability=r)
                end
                out=positive_apply_observation(f,model,obs;k)
                U=observation_operator(model,obs,40;k)
                coeffin=[positive_coefficient(input,n) for n in 0:40]
                ref=U*coeffin
                @test [positive_coefficient(out,n) for n in 0:10] ≈ ref[1:11] atol=2e-11 rtol=2e-11
                @test positive_value(out,1.0) ≈ sum(ref) atol=2e-10 rtol=2e-10
            end
        end
    end
    for d in (0,1,2)
        obs=LikelihoodObservation(0.0,:count;value=2,detection=0.8,removal_probability=0.3,
            removal=:known,removed_count=d)
        f=positive_forward(positive_monomial(1.0,4))
        out=positive_apply_observation(f,model,obs)
        ref=observation_operator(model,obs,8)*[0.,0.,0.,0.,1.,0.,0.,0.,0.]
        @test [positive_coefficient(out,n) for n in 0:8] ≈ ref atol=2e-12
    end
end

@testset "C3b positive genealogical point operators" begin
    model=GeneralizedBDModel(MarkedBranchingMechanism[],0)
    M=positive_product(positive_constant(0.3),positive_resolvent(0.4),positive_resolvent(0.4))
    for (kind,options,k) in ((:branching,(branching_rate=0.7,),2),
        (:tip,(sampling_rate=0.5,removal_probability=0.3),1),
        (:ancestor,(sampling_rate=0.5,removal_probability=0.3),2),
        (:terminal,(sampling_probability=0.8,),2))
        statuses=kind==:tip ? (:unknown,:removed,:retained) : (:unknown,)
        for status in statuses
            kw=kind==:tip ? merge(options,(removal=status,)) : options
            obs=LikelihoodObservation(0.4,kind;kw...)
            out=positive_apply_observation(positive_forward(M),model,obs;k)
            U=observation_operator(model,obs,60;k)
            coeffin=[positive_coefficient(M,n) for n in 0:60]
            if kind==:terminal
                ref=sum(U[n+1,n+1]*coeffin[n+1] for n in 0:60)
                @test positive_value(out,1.0) ≈ ref atol=2e-11
            else
                ref=U*coeffin
                @test [positive_coefficient(out,n) for n in 0:10] ≈ ref[1:11] atol=2e-12
                @test positive_value(out,1.0) ≈ sum(ref) atol=2e-11
            end
        end
    end
    branch=LikelihoodObservation(0.4,:branching;branching_rate=0.7)
    @test positive_value(positive_apply_observation(positive_forward(M),model,branch;k=0),1.0)==0
end

_test_resolvent_power(x,n)=positive_product((x for _ in 1:n)...)

@testset "C3a negative-binomial independent coefficients" begin
    for η in (0.1,0.5,0.9), d in (1,5,10)
        f=rational_likelihood([(1-η)^d],[binomial(d,j)*(-η)^j for j in 0:d])
        for n in (0,1,5,20)
            ref=(1-η)^d*binomial(n+d-1,d-1)*η^n
            @test likelihood_coefficient(f,n) ≈ ref rtol=2e-8 atol=1e-15
        end
        pos=positive_product(positive_constant((1-η)^d),_test_resolvent_power(positive_resolvent(1.0,η),d))
        for n in (0,1,5,20)
            @test positive_coefficient(pos,n) ≈ (1-η)^d*binomial(n+d-1,d-1)*η^n rtol=2e-14 atol=1e-16
        end
    end
end

@testset "C3a surveillance generator semantics" begin
    m=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.4,[BranchingOutcome(2,1.0)];role=DemographicEvent),
        MarkedBranchingMechanism(:retained,0.2,[BranchingOutcome(1,1.0)];role=ComplementarySampling),
        MarkedBranchingMechanism(:removed,0.1,[BranchingOutcome(0,1.0)];role=ComplementarySampling)],0)
    # A zero-event monitored window and no monitoring both use the same
    # killed competing-hazard interval; the exact occurrence is a separate
    # event-density operator and consumes the corresponding window count.
    q0=finite_state_interval_generator(m,0.0,3;k=0,genealogy=true,genealogy_mechanisms=Symbol[])
    @test q0[1,1] == 0.0
    @test q0[2,2] ≈ -0.7
    event=LikelihoodObservation(0.5,:occurrence;mechanism=:retained,removal=:retained)
    @test observation_operator(m,event,3)[2,2] ≈ 0.2
    # The population generator and its zero-counter augmented form agree
    # exactly when no count constraint is active.
    @test Matrix(population_generator(m,0.0,3)') ≈
          Matrix(BDUtils.cumulative_count_generator(m,0.0,3,CumulativeCountObservation[];genealogy=false))
    @test Matrix(finite_state_interval_generator(m,0.0,3;k=0,genealogy=true)) ≈
          Matrix(BDUtils.cumulative_count_generator(m,0.0,3,CumulativeCountObservation[];genealogy=true))
end

@testset "C3a LF coefficient admissibility" begin
    valid=LFTransition(0.25,0.525,0.3)
    @test sum(transition_coefficient(valid,1,n) for n in 0:100) ≈ 1.0 atol=1e-13
    killed=LFTransition(0.0,0.4,0.3)
    @test sum(transition_coefficient(killed,1,n;admissibility=:subprobability) for n in 0:100) ≈ 0.4/0.7 atol=1e-13
    weighted=LFTransition(-0.2,1.1,0.3)
    @test transition_coefficient(weighted,1,0;admissibility=:weighted)==-0.2
    @test_throws DomainError transition_coefficient(weighted,1,0)
    @test_throws DomainError transition_coefficient(LFTransition(0.2,-0.1,0.3),1,1)
    @test_throws DomainError transition_coefficient(LFTransition(0.0,0.8,0.3),1,0;admissibility=:subprobability)
end

@testset "C2d mechanism roles and TreeSim schedule conversion" begin
    birth=MarkedBranchingMechanism(:birth,0.4,[BranchingOutcome(2,1.0)];role=DemographicEvent)
    fossil=MarkedBranchingMechanism(:fossil,0.2,[BranchingOutcome(1,1.0)];role=GenealogicalSampling)
    report=MarkedBranchingMechanism(:report,0.1,[BranchingOutcome(1,1.0)];role=ComplementarySampling)
    model=GeneralizedBDModel([birth,fossil,report],0)
    @test [m.role for m in model.mechanisms] == [DemographicEvent,GenealogicalSampling,ComplementarySampling]
    @test BDUtils._genealogy_role_names(model,Symbol[]) == [:fossil]
    @test Matrix(finite_state_interval_generator(model,0.2,2;k=1,genealogy=true,genealogy_mechanisms=[:fossil])) ≈
          Matrix(finite_state_interval_generator(model,0.2,2;k=1,genealogy=true,genealogy_mechanisms=[:fossil]))
    # A root, a reconstructed binary split, an ancestor sample and two tips.
    tree=TreeSim.Tree([0.0,0.4,0.7,0.8,0.9],
        [2,3,4,0,0],[0,5,0,0,0],[0,1,2,3,2],
        [TreeSim.Root,TreeSim.Binary,TreeSim.SampledUnary,TreeSim.SampledLeaf,TreeSim.SampledLeaf],
        [1,1,1,1,1],[0,0,0,1,1])
    converted=treesim_genealogy_schedule(tree;origin=0.0,horizon=1.2,
        branching_rate=0.4,sampling_rate=0.2,removal_probability=0.5,
        terminal_sampling_probability=0.8)
    @test converted.k0 == 1
    @test converted.horizon == 1.2
    @test count(e->e.kind==:branching,converted.schedule.events)==1
    @test count(e->e.kind==:ancestor,converted.schedule.events)==1
    @test count(e->e.kind==:tip,converted.schedule.events)==2
    @test last(converted.schedule.events).kind == :terminal
    @test [(x.kind,x.k_pre,x.k_post) for x in converted.lineage_trajectory[1:4]] ==
          [(:branching,1,2),(:ancestor,2,2),(:tip,2,1),(:tip,1,0)]
    manual=GenealogySchedule([
        LikelihoodObservation(0.4,:branching;branching_rate=0.4),
        LikelihoodObservation(0.7,:ancestor;sampling_rate=0.2,removal_probability=0.5),
        LikelihoodObservation(0.8,:tip;sampling_rate=0.2,removal_probability=0.5,removal=:unknown),
        LikelihoodObservation(0.9,:tip;sampling_rate=0.2,removal_probability=0.5,removal=:unknown),
        LikelihoodObservation(1.2,:terminal;sampling_probability=0.8)])
    @test [(e.time,e.kind,e.options) for e in converted.schedule.events] ==
          [(e.time,e.kind,e.options) for e in manual.events]
    @test converted.origin == 0.0 && converted.horizon == 1.2
    no_mass=treesim_genealogy_schedule(tree;origin=0.0,horizon=1.2,
        branching_rate=0.4,sampling_rate=0.2,removal_probability=0.5)
    @test count(e->e.kind==:terminal,no_mass.schedule.events)==0
    @test_throws ArgumentError treesim_genealogy_schedule(tree;origin=0.1,horizon=1.2,
        branching_rate=0.4,sampling_rate=0.2,removal_probability=0.5)
    @test_throws ArgumentError treesim_genealogy_schedule(tree;origin=0.0,horizon=0.85,
        branching_rate=0.4,sampling_rate=0.2,removal_probability=0.5)
    @test_throws ArgumentError treesim_genealogy_schedule(tree;origin=0.0,horizon=1.2,
        branching_rate=0.4,sampling_rate=0.2,removal_probability=0.5,
        terminal_sampling_probability=1.1)
    unsupported=TreeSim.Tree([0.0,0.3,0.6],[2,3,0],[0,0,0],[0,1,2],
        [TreeSim.Root,TreeSim.UnsampledUnary,TreeSim.SampledLeaf],[0,0,0],[0,0,0])
    @test_throws ArgumentError treesim_genealogy_schedule(unsupported;origin=0.0,horizon=1.0,
        branching_rate=0.4,sampling_rate=0.2,removal_probability=0.5)
end

@testset "C2d converted genealogy with complementary observations" begin
    tree=TreeSim.Tree([0.0,0.2,0.8,0.9,1.0],
        [2,3,0,5,0],[0,4,0,0,0],[0,1,2,2,4],
        [TreeSim.Root,TreeSim.Binary,TreeSim.SampledLeaf,TreeSim.SampledUnary,TreeSim.SampledLeaf],
        zeros(Int,5),zeros(Int,5))
    auto=treesim_genealogy_schedule(tree;origin=0.0,horizon=1.2,
        branching_rate=0.12,sampling_rate=0.18,removal_probability=0.35,
        terminal_sampling_probability=0.7)
    manual=GenealogySchedule([
        LikelihoodObservation(0.2,:branching;branching_rate=0.12),
        LikelihoodObservation(0.8,:tip;sampling_rate=0.18,removal_probability=0.35,removal=:unknown),
        LikelihoodObservation(0.9,:ancestor;sampling_rate=0.18,removal_probability=0.35),
        LikelihoodObservation(1.0,:tip;sampling_rate=0.18,removal_probability=0.35,removal=:unknown),
        LikelihoodObservation(1.2,:terminal;sampling_probability=0.7)])
    report=MarkedBranchingMechanism(:report,0.16,[BranchingOutcome(1,1.0,[1])];
        role=ComplementarySampling)
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.12,[BranchingOutcome(2,1.0,[0])];role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.18,[BranchingOutcome(0,0.35,[0]),BranchingOutcome(1,0.65,[0])];
            role=GenealogicalSampling), report],1)
    observations=[
        LikelihoodObservation(0.3,:occurrence;mechanism=:report,source=:hidden,mark_index=1),
        LikelihoodObservation(0.45,:count;value=2,detection=0.65,
            removal_probability=0.3,removal=:unknown),
        LikelihoodObservation(0.55,:presence;value=true,detection=0.7,
            removal_probability=0.25),
        LikelihoodObservation(0.7,:absence;value=nothing,detection=0.6,
            removal_probability=0.2)]
    initial=[1.0,zeros(8)...]; qs=[0.25,0.65,0.95]
    for gs in (auto.schedule,manual)
        simple=finite_state_smooth(model,initial,observations,auto.horizon,8;
            origin=auto.origin,k0=auto.k0,genealogy=gs,genealogy_mechanisms=[:sample],query_times=qs)
        @test isfinite(simple.loglik)
        @test all(t->isapprox(sum(simple.smoothed[t].post.hidden_pmf),1.0;atol=2e-12),qs)
    end
    simple_auto=finite_state_smooth(model,initial,observations,auto.horizon,8;
        origin=auto.origin,k0=auto.k0,genealogy=auto.schedule,genealogy_mechanisms=[:sample],query_times=qs)
    simple_manual=finite_state_smooth(model,initial,observations,auto.horizon,8;
        origin=auto.origin,k0=auto.k0,genealogy=manual,genealogy_mechanisms=[:sample],query_times=qs)
    @test simple_auto.loglik ≈ simple_manual.loglik atol=2e-11
    for t in qs
        @test simple_auto.smoothed[t].post.hidden_pmf ≈ simple_manual.smoothed[t].post.hidden_pmf atol=2e-11
    end
    windows=[CumulativeCountObservation(:report,0.05,0.83,2),
             CumulativeCountObservation(:report,0.1,1.1,2)]
    ca=finite_state_cumulative_smooth(model,initial,observations,windows,auto.horizon,8;
        origin=auto.origin,k0=auto.k0,genealogy=auto.schedule,genealogy_mechanisms=[:sample],query_times=qs)
    cm=finite_state_cumulative_smooth(model,initial,observations,windows,auto.horizon,8;
        origin=auto.origin,k0=auto.k0,genealogy=manual,genealogy_mechanisms=[:sample],query_times=qs)
    @test isfinite(ca.loglik)
    @test ca.loglik ≈ cm.loglik atol=2e-11
    for t in qs
        @test ca.smoothed[t].post.joint ≈ cm.smoothed[t].post.joint atol=2e-11
    end
end

@testset "C2d elementary genealogy likelihood oracles" begin
    ψ=0.6; T=1.3; u=0.4; v=0.9; ρ=0.35
    sampling=GeneralizedBDModel([MarkedBranchingMechanism(:sample,ψ,
        [BranchingOutcome(0,1.0)];role=GenealogicalSampling)],0)
    # The reference measure is oriented, labelled, ranked and stem-origin.
    # In this sampling-only regime p(0)=exp(-ψT): an empty genealogy has no
    # continuous events on its one founder lineage.
    empty=finite_state_smooth(sampling,[0.0,1.0],LikelihoodObservation[],T,1;
        k0=0,genealogy=GenealogySchedule(LikelihoodObservation[]),genealogy_mechanisms=[:sample])
    @test empty.loglik ≈ -ψ*T atol=2e-11
    # Removing tip at u: exp(-ψu) ψr. Removal ends this reconstructed lineage,
    # so extending the surveillance horizon adds no post-tip factor.
    tip=LikelihoodObservation(u,:tip;sampling_rate=ψ,removal_probability=1.0,removal=:removed)
    one_tip=finite_state_smooth(sampling,[1.0,0.0],LikelihoodObservation[],T,1;
        k0=1,genealogy=GenealogySchedule([tip]),genealogy_mechanisms=[:sample])
    @test one_tip.loglik ≈ log(ψ)-ψ*u atol=2e-11
    shorter=finite_state_smooth(sampling,[1.0,0.0],LikelihoodObservation[],0.8,1;
        k0=1,genealogy=GenealogySchedule([tip]),genealogy_mechanisms=[:sample])
    @test shorter.loglik ≈ one_tip.loglik atol=2e-11
    # Non-removing sample at u continues the lineage through T.
    ancestor=LikelihoodObservation(u,:ancestor;sampling_rate=ψ,removal_probability=0.0)
    one_ancestor=finite_state_smooth(sampling,[1.0,0.0],LikelihoodObservation[],T,1;
        k0=1,genealogy=GenealogySchedule([ancestor]),genealogy_mechanisms=[:sample])
    @test one_ancestor.loglik ≈ log(ψ)-ψ*T atol=2e-11
    mixed_mass=finite_state_smooth(sampling,[1.0,0.0],LikelihoodObservation[],T,1;
        k0=1,genealogy=GenealogySchedule([ancestor,
            LikelihoodObservation(T,:terminal;sampling_probability=ρ)]),
        genealogy_mechanisms=[:sample])
    @test mixed_mass.loglik ≈ log(ψ)+log(ρ)-ψ*T atol=2e-11
    # Sampled ancestor at u then removing sampled tip at v: ψ² exp(-ψv).
    lasttip=LikelihoodObservation(v,:tip;sampling_rate=ψ,removal_probability=1.0,removal=:removed)
    ancestor_tip=finite_state_smooth(sampling,[1.0,0.0],LikelihoodObservation[],T,1;
        k0=1,genealogy=GenealogySchedule([ancestor,lasttip]),genealogy_mechanisms=[:sample])
    @test ancestor_tip.loglik ≈ 2log(ψ)-ψ*v atol=2e-11
    # Terminal mass sample uses counting measure and contributes rho per
    # sampled reconstructed tip, independently of continuous sampling.
    mass=finite_state_smooth(sampling,[1.0,0.0],LikelihoodObservation[],T,1;
        k0=1,genealogy=GenealogySchedule([LikelihoodObservation(T,:terminal;
            sampling_probability=ρ)]),genealogy_mechanisms=[:sample])
    @test mass.loglik ≈ log(ρ)-ψ*T atol=2e-11

    # One specified ordered binary split and two labelled terminal samples.
    # Under pure birth, F_a(z)=z*e^(-λa)/(1-z(1-e^(-λa))) and
    # F'_a(z)=e^(-λa)/(1-z(1-e^(-λa)))^2. Recursion gives
    # D(0,b)*λ*(rho*D(b,T))^2 under the fixed oriented tree measure.
    λ=0.45; b=0.5; T2=1.2; rho=0.3
    yule=GeneralizedBDModel([MarkedBranchingMechanism(:birth,λ,
        [BranchingOutcome(2,1.0)];role=DemographicEvent)],0)
    pgf(x,z)=z*exp(-λ*x)/(1-z*(1-exp(-λ*x)))
    dpgf(x,z)=exp(-λ*x)/(1-z*(1-exp(-λ*x)))^2
    pb=pgf(T2-b,1-rho)
    tree_density=dpgf(b,pb)*λ*(rho*dpgf(T2-b,1-rho))^2
    branch=LikelihoodObservation(b,:branching;branching_rate=λ)
    branch_mass=LikelihoodObservation(T2,:terminal;sampling_probability=rho)
    shared=finite_state_smooth(yule,[1.0,zeros(40)...],LikelihoodObservation[],T2,40;
        k0=1,genealogy=GenealogySchedule([branch,branch_mass]))
    @test exp(shared.loglik) ≈ tree_density rtol=2e-8 atol=2e-12

    # Independent closed form for one pure-birth population with no event: the
    # finite-state genealogy-conditioned kernel includes its competing hazard.
    purebirth=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.7,
        [BranchingOutcome(2,1.0)])],0)
    K=finite_state_interval_propagator(purebirth,0.0,T,1;k=0,genealogy=true)
    @test K[1,1] ≈ 1.0 atol=2e-12
    @test K[2,2] ≈ exp(-0.7*T) atol=2e-12
end

@testset "C2d PGF and finite-state propagation identity" begin
    # RK4 is used for both the forward PGF and the independently integrated
    # linearized equation. The only shared input is the rate schedule.
    ratesets = [
        (0.35, 0.12, 0.18),
        (PiecewiseConstantRate([0.37,0.81],[0.2,0.5,0.3]),
         PiecewiseConstantRate([0.55],[0.1,0.25]),
         PiecewiseConstantRate([0.62],[0.15,0.28])),
        (t->0.25+0.12t, t->0.08+0.04t, t->0.16+0.03sin(t)),
    ]
    function rk4(f,y0,a,b,n)
        h=(b-a)/n; y=y0; x=a
        for _ in 1:n
            k1=f(x,y); k2=f(x+h/2,y+h*k1/2)
            k3=f(x+h/2,y+h*k2/2); k4=f(x+h,y+h*k3)
            y += h*(k1+2k2+2k3+k4)/6; x += h
        end
        y
    end
    for (λ,μ,ψ) in ratesets
        λf=λ isa Real ? (_->λ) : λ; μf=μ isa Real ? (_->μ) : μ; ψf=ψ isa Real ? (_->ψ) : ψ
        T=1.1; n=6000; γ(t)=λf(t)+μf(t)+ψf(t)
        # p(t) uses the no-future-sample terminal boundary p(T)=1.
        h=T/n; pgrid=zeros(n+1); pgrid[end]=1.0
        fp=(x,p)->γ(x)*p-λf(x)*p^2-μf(x)
        for j in n:-1:1
            x=(j-1)*h; y=pgrid[j+1]; q=-h
            k1=fp(x+h,y); k2=fp(x+h+q/2,y+q*k1/2)
            k3=fp(x+h+q/2,y+q*k2/2); k4=fp(x,y+q*k3)
            pgrid[j]=y+q*(k1+2k2+2k3+k4)/6
        end
        # Backward integral of 2λp-γ, using high resolution Simpson quadrature.
        integ=0.0
        for j in 0:n
            v=j*h; w=(j==0||j==n) ? 1 : isodd(j) ? 4 : 2
            integ += w*(2λf(v)*pgrid[j+1]-γ(v))
        end
        D=exp(integ*h/3)
        # The terminal-argument PGF is propagated backward from t to s:
        # ∂s g=γ(s)g-λ(s)g²-μ(s). Its terminal derivative is independent of
        # the integral above and is estimated by a symmetric difference.
        G(z)=rk4((x,g)->γ(x)*g-λf(x)*g^2-μf(x),z,T,0.0,n)
        ϵ=1e-5; dpgf=(G(1+ϵ)-G(1-ϵ))/(2ϵ)
        model=GeneralizedBDModel([
            MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)];role=DemographicEvent),
            MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)];role=DemographicEvent),
            MarkedBranchingMechanism(:sample,ψ,[BranchingOutcome(0,1.0)];role=GenealogicalSampling)],0)
        for k in (1,2,3), cutoff in (20,40)
            K=finite_state_interval_propagator(model,0.0,T,cutoff;k,genealogy=true)
            e0=zeros(cutoff+1); e0[1]=1.0
            finite=sum(K*e0) # terminal p(T)^i=1
            @test finite ≈ D^k rtol=1e-4 atol=2e-7
            @test dpgf ≈ D rtol=3e-5 atol=2e-7
        end
    end
end
@testset "C2c cumulative-count augmentation" begin
    # Independent Poisson special case: population stays fixed at one and
    # mechanism events form a rate-λ Poisson process.
    λ=0.7; T=1.0; y=2
    model=GeneralizedBDModel([MarkedBranchingMechanism(:report,λ,
        [BranchingOutcome(1,1.0,[1])])],1)
    w=CumulativeCountObservation(:report,0.0,T,y)
    r=finite_state_cumulative_smooth(model,[0.0,1.0],LikelihoodObservation[],[w],T,1;
        query_times=[T/2])
    @test r.loglik ≈ log(exp(-λ*T)*(λ*T)^y/factorial(y)) rtol=2e-12 atol=1e-14
    @test sum(r.smoothed[T/2].post.joint) ≈ 1.0 atol=1e-14
    # Conditional count at T/2 given y total is Binomial(y, 1/2).
    mid=r.smoothed[T/2].post.joint
    @test mid[2] ≈ 0.25 atol=1e-12
    @test mid[4] ≈ 0.50 atol=1e-12
    @test mid[6] ≈ 0.25 atol=1e-12
    @test r.dimensions[T/2] == (1+1)*(y+1)

    # Disjoint subintervals of a single Poisson mechanism imply independent
    # increments; overlap-window totals are checked from that joint law.
    two=CumulativeCountObservation(:report,0.0,0.75,1)
    overlap=CumulativeCountObservation(:report,0.25,1.0,2)
    rr=finite_state_cumulative_smooth(model,[0.0,1.0],LikelihoodObservation[],
        [two,overlap],T,1)
    expected=0.0
    # A=[0,.25), B=[.25,.75), C=[.75,1); A+B=1, B+C=2.
    for a in 0:1, b in 0:1, c in 0:2
        a+b==1 && b+c==2 || continue
        means=(λ*0.25,λ*0.5,λ*0.25)
        pois(k,m)=exp(-m)*m^k/factorial(k)
        expected += pois(a,means[1])*pois(b,means[2])*pois(c,means[3])
    end
    @test rr.loglik ≈ log(expected) rtol=2e-12 atol=1e-14

    # A scheduled survey inside an unresolved count interval preserves the
    # count dimension and has the expected likelihood multiplier.
    survey=LikelihoodObservation(0.5,:presence;value=true,detection=1.0)
    mixed=finite_state_cumulative_smooth(model,[0.0,1.0], [survey], [w], T,1;
        query_times=[0.25,0.75])
    @test mixed.loglik ≈ r.loglik rtol=2e-12 atol=1e-14
    @test length(mixed.smoothed[0.25].post.joint)==6
    terminal_inside=LikelihoodObservation(0.5,:terminal;sampling_probability=0.5)
    terminal_mix=finite_state_cumulative_smooth(model,[0.0,1.0],
        [terminal_inside],[w],T,1;query_times=[0.25,0.75])
    @test terminal_mix.loglik ≈ r.loglik+log(0.5) rtol=2e-12 atol=1e-14
    varying=GeneralizedBDModel([MarkedBranchingMechanism(:report,t->0.2+0.1t,
        [BranchingOutcome(1,1.0,[1])])],1)
    vw=CumulativeCountObservation(:report,0.0,T,1)
    vr=finite_state_cumulative_smooth(varying,[0.0,1.0],LikelihoodObservation[],[vw],T,1)
    @test vr.loglik ≈ log(exp(-0.25)*0.25) rtol=2e-8 atol=2e-10
    @test vr.loglik ≈ log(marked_transition_coefficient(varying,0.0,T,1,1,[1])) rtol=2e-8 atol=2e-10
    piecewise=GeneralizedBDModel([MarkedBranchingMechanism(:report,
        PiecewiseConstantRate([0.4],[0.2,0.5]),[BranchingOutcome(1,1.0,[1])])],1)
    pr=finite_state_cumulative_smooth(piecewise,[0.0,1.0],LikelihoodObservation[],[vw],T,1)
    @test pr.loglik ≈ log(exp(-0.38)*0.38) rtol=2e-12 atol=1e-14
    zero_impossible=finite_state_cumulative_smooth(model,[1.0,0.0],LikelihoodObservation[],
        [CumulativeCountObservation(:report,0.0,T,1)],T,1)
    @test zero_impossible.impossible && zero_impossible.loglik==-Inf

    exact=CumulativeCountObservation(:report,0.0,T,2)
    exactobs=LikelihoodObservation(0.5,:occurrence;mechanism=:report,source=:hidden)
    er=finite_state_cumulative_smooth(model,[0.0,1.0], [exactobs], [exact],T,1)
    # One exact event density, plus one other event in the remaining interval.
    @test er.loglik ≈ log(λ*exp(-λ*T)*(λ*T)) rtol=2e-12 atol=1e-14
    eo=finite_state_cumulative_smooth(model,[0.0,1.0],[exactobs],[two,overlap],T,1)
    @test eo.loglik ≈ log(λ*exp(-λ*T)*(λ*0.25)) rtol=2e-12 atol=1e-14
    @test_throws ArgumentError finite_state_cumulative_smooth(model,[0.0,1.0],
        [LikelihoodObservation(0.0,:presence;value=true)], [w],T,1)
    filtered_window=CumulativeCountObservation(:report,0.0,T,1;outcomes=[2])
    @test_throws ArgumentError cumulative_count_generator(model,0.5,1,[filtered_window])
    ambiguous=GeneralizedBDModel([
        MarkedBranchingMechanism(:report,0.2,[BranchingOutcome(1,1.0,[1])]),
        MarkedBranchingMechanism(:report,0.3,[BranchingOutcome(1,1.0,[1])])],1)
    @test_throws ArgumentError cumulative_count_generator(ambiguous,0.5,1,[w])
    # Cumulative compatible-occurrence generator: non-removing lineages carry
    # the (k+i) count intensity, removals act on hidden i only.
    ω=0.3; rr0=0.25; Tk=0.8
    sampling=GeneralizedBDModel([MarkedBranchingMechanism(:sample,ω,
        [BranchingOutcome(0,rr0,[1]),BranchingOutcome(1,1-rr0,[1])])],1)
    kw=CumulativeCountObservation(:sample,0.0,Tk,1)
    G=cumulative_count_generator(sampling,0.4,1,[kw];genealogy=true,k=1,
        genealogy_mechanisms=[:sample])
    @test G[4,2] ≈ ω*(1-rr0)*2 # non-removing occurrence, i=1,k=1
    @test G[3,2] ≈ ω*rr0       # removing occurrence, hidden removal only
    @test G[2,2] ≈ -2ω
    kg=finite_state_cumulative_smooth(sampling,[0.0,1.0],LikelihoodObservation[],[kw],Tk,1;
        k0=1,genealogy=GenealogySchedule(LikelihoodObservation[]),genealogy_mechanisms=[:sample],query_times=[Tk/2])
    qrem=ω*rr0; qkeep=2ω*(1-rr0)
    expectedk=qrem*exp(-ω*Tk)*(1-exp(-ω*Tk))/ω + qkeep*Tk*exp(-2ω*Tk)
    @test kg.loglik ≈ log(expectedk) rtol=2e-9 atol=2e-11
    @test kg.identity_error < 2e-9
    @test sum(kg.smoothed[Tk].post.hidden_pmf) ≈ 1 atol=1e-12
    @test kg.smoothed[Tk/2].post.mean_hidden >= 0
    remove_only=CumulativeCountObservation(:sample,0.0,Tk,1;outcomes=[0])
    removed_genea=finite_state_cumulative_smooth(sampling,[0.0,1.0],LikelihoodObservation[],
        [remove_only],Tk,1;k0=1,genealogy=GenealogySchedule(LikelihoodObservation[]),
        genealogy_mechanisms=[:sample])
    expected_removed=qrem*exp(-ω*Tk)*(1-exp(-ω*Tk))/ω
    @test removed_genea.loglik ≈ log(expected_removed) rtol=2e-9 atol=2e-11

    # Independent direct four-state enumeration for one retained occurrence
    # with a competing hidden removal, k=1 and i∈{0,1}.
    retain_only=CumulativeCountObservation(:sample,0.0,Tk,1;outcomes=[1])
    Ghand=zeros(4,4)
    ix(i,c)=i+1+2c
    for i in 0:1,c in 0:1
        col=ix(i,c); Ghand[col,col]=-ω*(1+i)
        if i==1
            Ghand[ix(0,c),col]+=ω*rr0
        end
        if c==0
            Ghand[ix(i,1),col]+=ω*(1-rr0)*(1+i)
        end
    end
    handprob=sum(exp(Ghand*Tk)[ix(i,1),ix(1,0)] for i in 0:1)
    retained_genea=finite_state_cumulative_smooth(sampling,[0.0,1.0],LikelihoodObservation[],
        [retain_only],Tk,1;k0=1,genealogy=GenealogySchedule(LikelihoodObservation[]),
        genealogy_mechanisms=[:sample])
    @test retained_genea.loglik ≈ log(handprob) rtol=2e-12 atol=1e-14

    # Unknown-removal exact density is split by latent outcome before the
    # distinct overlapping window filters are applied.
    mixed_windows=[CumulativeCountObservation(:sample,0.0,T,1;outcomes=[0]),
                   CumulativeCountObservation(:sample,0.25,1.0,0;outcomes=[1])]
    exact_sample=LikelihoodObservation(0.5,:occurrence;mechanism=:sample,source=:hidden)
    filtered_exact=finite_state_cumulative_smooth(sampling,[0.0,1.0],
        [exact_sample],mixed_windows,T,1)
    @test filtered_exact.loglik ≈ log(ω*rr0*exp(-ω*rr0*0.25-ω*0.25)) rtol=2e-10 atol=2e-12
    removed_exact=LikelihoodObservation(0.5,:occurrence;mechanism=:sample,source=:hidden,removal=:removed)
    retained_exact=LikelihoodObservation(0.5,:occurrence;mechanism=:sample,source=:hidden,removal=:retained)
    @test finite_state_cumulative_smooth(sampling,[0.0,1.0],[removed_exact],mixed_windows,T,1).loglik ≈ filtered_exact.loglik atol=1e-12
    @test finite_state_cumulative_smooth(sampling,[0.0,1.0],[retained_exact],mixed_windows,T,1).loglik == -Inf

    # Genealogical tip inside an active window consumes the selected removal
    # count and changes k; an intervening removing survey preserves counters.
    tip_window=CumulativeCountObservation(:sample,0.0,T,1;outcomes=[0])
    tip=LikelihoodObservation(0.5,:tip;sampling_rate=ω,removal_probability=rr0,
        removal=:removed,mechanism=:sample)
    survey=LikelihoodObservation(0.25,:count;value=1,detection=1.0,
        removal_probability=0.4)
    tipresult=finite_state_cumulative_smooth(sampling,[1.0,0.0], [survey], [tip_window],T,1;
        k0=1,genealogy=GenealogySchedule([tip]),genealogy_mechanisms=[:sample],query_times=[0.4,0.75])
    @test isfinite(tipresult.loglik)
    @test tipresult.forward[0.5].k_post==0
    @test sum(tipresult.smoothed[0.75].post.population_pmf)≈1 atol=1e-12
    @test tipresult.identity_error<2e-8
    @test tipresult.loglik ≈ log(0.6*ω*rr0*exp(-ω*0.5)) rtol=2e-10 atol=2e-12
    @test tipresult.smoothed[0.25].post.mean_hidden ≈ 0 atol=1e-12
    @test tipresult.smoothed[0.75].post.mean_total ≈ 0 atol=1e-12
    @test tipresult.smoothed[0.75].post.quantile_total(0.5)==0
    @test_throws ArgumentError finite_state_cumulative_smooth(model,[0.0,1.0],
        [LikelihoodObservation(T,:presence;value=true)],[w],T,1)
    @test_throws ArgumentError finite_state_cumulative_smooth(model,[0.0,1.0],
        [LikelihoodObservation(0.0,:presence;value=true)],[w],T,1)
    @test_throws ArgumentError finite_state_cumulative_smooth(model,[0.0,1.0],
        [LikelihoodObservation(0.25,:occurrence;mechanism=:report,mark_index=1),
         LikelihoodObservation(0.25,:presence;value=true)],[w],T,1)
    @test_throws ArgumentError finite_state_cumulative_smooth(model,[0.0,1.0],
        LikelihoodObservation[],[w],T,1;max_states=5)
    @test_throws ArgumentError finite_state_cumulative_smooth(model,[0.0,1.0],
        LikelihoodObservation[],[w],T,1;max_matrix_entries=10)

    # No-genealogy, empty-counter limit is exactly the existing population
    # generator with column-vector orientation.
    @test Matrix(cumulative_count_generator(model,0.3,3,CumulativeCountObservation[])) ≈
        Matrix(transpose(population_generator(model,0.3,3)))
    @test Matrix(cumulative_count_generator(model,0.3,3,CumulativeCountObservation[];genealogy=true,k=2,
        genealogy_mechanisms=[:report])) ≈ Matrix(finite_state_interval_generator(model,0.3,3;
        genealogy=true,k=2,genealogy_mechanisms=[:report]))
    @test Matrix(cumulative_count_generator(sampling,0.3,2,[kw];genealogy=true,k=0,
        genealogy_mechanisms=[:sample])) ≈ Matrix(cumulative_count_generator(sampling,0.3,2,[kw]))

    # Independent C1 marker-series comparisons: joint count probability for
    # two fixed-population Poisson channels, then recorded birth/death counts.
    pois_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:a,0.2,[BranchingOutcome(1,1.0,[1,0])]),
        MarkedBranchingMechanism(:b,0.35,[BranchingOutcome(1,1.0,[0,1])])],2)
    pa=CumulativeCountObservation(:a,0.0,1.0,1); pb=CumulativeCountObservation(:b,0.0,1.0,2)
    joint_c=finite_state_cumulative_smooth(pois_model,[0.0,1.0],LikelihoodObservation[],[pa,pb],1.0,1)
    joint_c1=marked_transition_coefficient(pois_model,0.0,1.0,1,1,[1,2])
    @test joint_c.loglik ≈ log(joint_c1) rtol=2e-8 atol=2e-10
    birth_model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.4,
        [BranchingOutcome(2,1.0,[1])])],1)
    birth_count=CumulativeCountObservation(:birth,0.0,1.0,1)
    birth_c=finite_state_cumulative_smooth(birth_model,[0.0,1.0,0,0,0],LikelihoodObservation[],[birth_count],1.0,4;
        terminal_likelihood=[0,0,1,0,0])
    birth_c1=marked_transition_coefficient(birth_model,0.0,1.0,1,2,[1])
    @test birth_c.loglik ≈ log(birth_c1) rtol=2e-8 atol=2e-10
    death_model=GeneralizedBDModel([MarkedBranchingMechanism(:death,0.3,
        [BranchingOutcome(0,1.0,[1])])],1)
    death_count=CumulativeCountObservation(:death,0.0,1.0,1)
    death_c=finite_state_cumulative_smooth(death_model,[0.0,1.0],LikelihoodObservation[],[death_count],1.0,1;
        terminal_likelihood=[1,0])
    death_c1=marked_transition_coefficient(death_model,0.0,1.0,1,0,[1])
    @test death_c.loglik ≈ log(death_c1) rtol=2e-8 atol=2e-10
    marked_sample=GeneralizedBDModel([MarkedBranchingMechanism(:sample,ω,
        [BranchingOutcome(0,rr0,[1,0]),BranchingOutcome(1,1-rr0,[0,1])])],2)
    rw0=CumulativeCountObservation(:sample,0.0,T,1;outcomes=[0])
    rw1=CumulativeCountObservation(:sample,0.0,T,0;outcomes=[1])
    filtered_c=finite_state_cumulative_smooth(marked_sample,[0.0,1.0],LikelihoodObservation[],[rw0,rw1],T,1;
        terminal_likelihood=[1,0])
    filtered_c1=marked_transition_coefficient(marked_sample,0.0,T,1,0,[1,0])
    @test filtered_c.loglik ≈ log(filtered_c1) rtol=2e-8 atol=2e-10

    # Identical windows with different latent outcome filters are distinct,
    # and an unknown-removal exact observation is summed only after updates.
    same_start=[CumulativeCountObservation(:sample,0.0,T,1;outcomes=[0]),
                CumulativeCountObservation(:sample,0.0,T,0;outcomes=[1])]
    filtered_same=finite_state_cumulative_smooth(sampling,[0.0,1.0],[exact_sample],same_start,T,1)
    @test filtered_same.loglik ≈ log(ω*rr0*exp(-ω*T/2)) rtol=2e-10 atol=2e-12

    # Outcome indices disambiguate latent outcomes that share the same
    # offspring number. The exact event is split before its selected counter
    # is incremented; the second same-offspring outcome is excluded.
    sameoffspring=GeneralizedBDModel([MarkedBranchingMechanism(:amb,0.4,
        [BranchingOutcome(1,0.3,[1]),BranchingOutcome(1,0.7,[1])])],1)
    first_outcome=CumulativeCountObservation(:amb,0.0,T,1;outcome_indices=[1])
    second_outcome=CumulativeCountObservation(:amb,0.0,T,0;outcome_indices=[2])
    exact_amb=LikelihoodObservation(0.5,:occurrence;mechanism=:amb,source=:hidden)
    index_result=finite_state_cumulative_smooth(sameoffspring,[0.0,1.0],[exact_amb],
        [first_outcome,second_outcome],T,1)
    @test index_result.loglik ≈ log(0.4*0.3*exp(-0.4*T)) rtol=2e-10 atol=2e-12
    known_r=finite_state_cumulative_smooth(sampling,[0.0,1.0],[removed_exact],same_start,T,1)
    known_nr=finite_state_cumulative_smooth(sampling,[0.0,1.0],[retained_exact],
        [CumulativeCountObservation(:sample,0.0,T,0;outcomes=[0]),
         CumulativeCountObservation(:sample,0.0,T,1;outcomes=[1])],T,1)
    @test known_r.loglik ≈ filtered_same.loglik atol=2e-12
    @test isfinite(known_nr.loglik)

    # A known removing scheduled survey gives distinct pre/post summaries
    # while the cumulative process remains active.
    report_model=GeneralizedBDModel([MarkedBranchingMechanism(:report,0.1,
        [BranchingOutcome(1,1.0,[1])])],1)
    zero_reports=CumulativeCountObservation(:report,0.0,T,0)
    removing_survey=LikelihoodObservation(0.5,:count;value=1,detection=1.0,
        removal_probability=1.0,removed_count=1,removal=:known)
    survey_result=finite_state_cumulative_smooth(report_model,[0.0,1.0],
        [removing_survey],[zero_reports],T,1;query_times=[0.25,0.75])
    @test survey_result.smoothed[0.5].pre.mean_hidden ≈ 1 atol=1e-12
    @test survey_result.smoothed[0.5].post.mean_hidden ≈ 0 atol=1e-12
    @test survey_result.smoothed[0.25].post.credible_interval_hidden(0.95)==(1,1)

    # Reconstructed branching and sampled ancestor point operators also consume
    # a matching active count without changing counter indexing.
    birth_genea=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.4,
        [BranchingOutcome(2,1.0,[1])])],1)
    bw=CumulativeCountObservation(:birth,0.0,1.0,1;outcomes=[2])
    branch_event=LikelihoodObservation(0.5,:branching;branching_rate=0.4,mechanism=:birth)
    branch_sm=finite_state_cumulative_smooth(birth_genea,[1.0], LikelihoodObservation[],[bw],1.0,0;
        k0=1,genealogy=GenealogySchedule([branch_event]),genealogy_mechanisms=[:birth],query_times=[0.25,0.75])
    @test branch_sm.loglik ≈ log(0.4*exp(-0.4*0.5-0.8*0.5)) rtol=2e-9 atol=2e-11
    @test branch_sm.forward[0.5].k_post==2
    @test branch_sm.identity_error<2e-8

    ancestor=LikelihoodObservation(0.5,:ancestor;sampling_rate=ω,removal_probability=rr0,
        mechanism=:sample)
    aw=CumulativeCountObservation(:sample,0.0,T,1;outcomes=[1])
    ancestor_sm=finite_state_cumulative_smooth(sampling,[1.0,0.0],LikelihoodObservation[],[aw],T,1;
        k0=1,genealogy=GenealogySchedule([ancestor]),genealogy_mechanisms=[:sample],query_times=[0.25,0.75])
    @test ancestor_sm.loglik ≈ log(ω*(1-rr0)*exp(-ω*T)) rtol=2e-9 atol=2e-11
    @test ancestor_sm.forward[0.5].k_post==1
    @test ancestor_sm.identity_error<2e-8
end

@testset "C2 independent finite-state reference foundation" begin
    out(k,p,marks...) = BranchingOutcome(k,p,collect(Int,marks))
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.4,[out(2,1.0,0)]),
        MarkedBranchingMechanism(:death,0.25,[out(0,1.0,0)]),
        MarkedBranchingMechanism(:sample,0.1,[out(0,0.3,1),out(1,0.7,1)]),
    ],1)
    Q=population_generator(model,0.0,60)
    @test Q[2,2] ≈ -0.68
    @test Q[2,3] ≈ 0.4
    @test Q[2,1] ≈ 0.28
    @test all(abs.(vec(sum(Q[1:60,:],dims=2))) .< 1e-14)
    @test sum(Q[61,:]) < 0 # upward transitions are killed at the cutoff

    # Independent oracle for the fixed-k genealogy-compatible interval matrix.
    G=genealogy_generator(0.4,0.25,0.65,2,4)
    @test G[1,2] ≈ 1.6
    @test G[2,1] ≈ 0.25
    @test G[1,1] ≈ -1.3
    @test G[1,1]+G[1,2] ≈ 0.3 # non-conservative genealogy weight operator
    P=finite_state_propagator(Q,0.3)
    @test P[:,2] ≈ exp(Matrix(Q)'*0.3)[:,2]

    obs=LikelihoodObservation(0.5,:count;mechanism=:sample,value=1,detection=0.5)
    @test observation_weights(model,obs,3) ≈ [0,0.5,0.5,0.375]
    pres=LikelihoodObservation(0.5,:presence;value=false,detection=1.0)
    @test observation_weights(model,pres,3) == [1,0,0,0]
    rem=LikelihoodObservation(0.5,:occurrence;mechanism=:sample,removal=:removed)
    @test observation_weights(model,rem,3) ≈ [0,0.03,0.06,0.09]

    init=zeros(31); init[2]=1
    filtered=finite_state_filter(model,init,[LikelihoodObservation(0.2,:presence;value=true,detection=0.7)],0.5,30)
    @test isfinite(filtered.loglik)
    @test sum(filtered.filter) ≈ 1
    @test !filtered.impossible
    impossible=finite_state_filter(model,init,[LikelihoodObservation(0.2,:count;mechanism=:sample,value=50)],0.5,30)
    @test impossible.impossible && impossible.loglik == -Inf
    @test all(iszero,impossible.filter)

    @test isempty(GenealogySchedule(LikelihoodObservation[]).events)
    diag=truncation_diagnostics(n -> (loglik=-1/n,),[10,20,40];tol=0.06)
    @test diag.success && !diag.rigorous_bound
end

@testset "C2e adaptive cutoff diagnostics" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.7,
        [BranchingOutcome(2,1.0)])],0)
    makeinit(n)=vcat(zeros(n),1.0)
    runner=(n; kw...)->finite_state_smooth(model,makeinit(n),LikelihoodObservation[],1.0,n;
        query_times=[0.5],kw...)
    a=runner(6); b=runner(12); c=runner(24)
    d=truncation_diagnostics([a,b,c];loglik_atol=1e-8,pmf_tv_tol=1e-8,
        mean_atol=1e-8,mean_rtol=1e-8,variance_atol=1e-8,variance_rtol=1e-8,
        quantile_atol=0,boundary_tol=1e-8)
    @test d.cutoffs == [6,12,24]
    @test length(d.pairs)==2
    @test haskey(d.pairs[1].summaries,(0.5,:post))
    @test haskey(d.pairs[1].summaries[(0.5,:post)].metrics,:hidden_pmf)
    @test !d.rigorous_bound

    # Likelihood stabilizes to machine precision while the conditional tail
    # and moments remain sensitive to cutoff.
    fake(n,pmf)=(loglik=-0.123456789, population_cutoff=n,
        smoothed=Dict(0.0=>(pre=conditional_population_summary(pmf),
                            post=conditional_population_summary(pmf))))
    f=truncation_diagnostics([fake(4,[0.0,0.6,0.4,0,0]),
                              fake(8,[0.0,0.6,0.2,0,0,0,0,0.2,0])];
        loglik_atol=1e-10,pmf_tv_tol=0.01,mean_atol=0.01,mean_rtol=0.01,
        variance_atol=0.01,variance_rtol=0.01,quantile_atol=0,boundary_tol=0.01)
    @test f.pairs[1].loglik_difference == 0
    @test !f.success

    impossible_runner=(n; kw...)->finite_state_smooth(model,makeinit(n),
        [LikelihoodObservation(0.2,:count;value=n+2)],0.5,n;kw...)
    impossible=truncation_diagnostics(impossible_runner,[2,4])
    @test impossible.pairs[1].impossible_lower
    @test !impossible.success

    adapt=adaptive_finite_state_smooth(runner;initial_cutoff=2,max_cutoff=32,
        growth=2.0,consecutive=1,loglik_atol=10.0,pmf_tv_tol=10.0,
        mean_atol=10.0,mean_rtol=10.0,variance_atol=10.0,variance_rtol=10.0,
        quantile_atol=10.0,boundary_tol=10.0)
    @test adapt.status == :converged
    @test adapt.cutoffs == [2,4]
    limited=adaptive_finite_state_smooth(runner;initial_cutoff=2,max_cutoff=20,
        max_states=5,growth=2.0,consecutive=1)
    @test limited.status == :max_states_reached
    @test !limited.converged && limited.result.population_cutoff==4
    countwin=CumulativeCountObservation(:birth,0.0,1.0,1)
    counter_runner=(n;kw...)->finite_state_cumulative_smooth(model,makeinit(n),
        LikelihoodObservation[],[countwin],1.0,n;query_times=[0.5],kw...)
    counter=adaptive_finite_state_smooth(counter_runner;initial_cutoff=1,max_cutoff=2,
        max_states=100,max_matrix_entries=100_000,consecutive=1)
    @test first(counter.cutoffs)==1
    @test counter.result.population_cutoff==last(counter.cutoffs)
    matrix_limited=adaptive_finite_state_smooth(counter_runner;initial_cutoff=2,max_cutoff=20,
        max_states=100,max_matrix_entries=1,consecutive=1)
    @test matrix_limited.status==:max_matrix_entries_reached
    @test isempty(matrix_limited.cutoffs) && matrix_limited.result===nothing

    # Exact small-state checks exercise pure death, critical and supercritical
    # dynamics; the broader pure-birth/death suite remains independently covered.
    for (λ,μ) in ((0.0,0.3),(0.3,0.3),(0.7,0.2))
        dyn=GeneralizedBDModel([
            MarkedBranchingMechanism(:birth,λ,[BranchingOutcome(2,1.0)]),
            MarkedBranchingMechanism(:death,μ,[BranchingOutcome(0,1.0)])],0)
        initdyn=vcat(zeros(24),1.0)
        exact=finite_state_smooth(dyn,initdyn,LikelihoodObservation[],0.5,24;query_times=[0.5])
        @test isapprox(sum(exact.smoothed[0.5].post.hidden_pmf),1.0;atol=1e-12)
        comparison=truncation_diagnostics([exact,exact];cutoffs=[24,48])
        @test comparison.pairs[1].loglik_difference==0
    end
    death=GeneralizedBDModel([MarkedBranchingMechanism(:death,0.3,
        [BranchingOutcome(0,1.0)])],0)
    death_result=finite_state_smooth(death,[0.0,1.0],LikelihoodObservation[],0.5,1;
        query_times=[0.5])
    @test death_result.smoothed[0.5].post.hidden_pmf ≈ [1-exp(-0.15),exp(-0.15)] atol=1e-11
end

@testset "C2a direct observation operators" begin
    out(k,p,mark) = BranchingOutcome(k,p,[mark])
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [out(0,0.25,1),out(1,0.75,1)])],1)
    obs(y,p,r; k=0, kw...) = LikelihoodObservation(0.0,:count;value=y,detection=p,
        removal_probability=r,kw...)
    # Brute-force individual outcome enumeration for k=0, i=3, p=.6, r=.25.
    K=Matrix(observation_operator(model,obs(2,0.6,0.25),4))
    expected=0.0
    outcomes=[(false,false,0),(true,false,0),(true,true,1)]
    probs=[0.4,0.6*0.75,0.6*0.25]
    for a in 1:3,b in 1:3,c in 1:3
        ys=(outcomes[a][1] ? 1 : 0)+(outcomes[b][1] ? 1 : 0)+(outcomes[c][1] ? 1 : 0)
        ds=outcomes[a][3]+outcomes[b][3]+outcomes[c][3]
        ys==2 && (expected+=probs[a]*probs[b]*probs[c])
    end
    @test sum(K[:,4]) ≈ expected
    @test sum(observation_operator(model,LikelihoodObservation(0.0,:unrecorded_survey;
        detection=0.6,removal_probability=0.25),4)[:,4]) ≈ 1
    @test Matrix(observation_operator(model,LikelihoodObservation(0.0,:presence;value=false,
        detection=0.6,removal_probability=0.25),4))[:,4] +
        Matrix(observation_operator(model,LikelihoodObservation(0.0,:presence;value=true,
        detection=0.6,removal_probability=0.25),4))[:,4] ≈
        Matrix(observation_operator(model,LikelihoodObservation(0.0,:unrecorded_survey;
        detection=0.6,removal_probability=0.25),4))[:,4]
    @test Matrix(observation_operator(model,LikelihoodObservation(0.0,:absence;
        detection=0.6,removal_probability=0.25),4)) ==
        Matrix(observation_operator(model,LikelihoodObservation(0.0,:presence;value=false,
        detection=0.6,removal_probability=0.25),4))

    # Boundary detection/removal and a mixed reconstructed/hidden population.
    for p in (0.0,1.0), r in (0.0,1.0)
        U=observation_operator(model,LikelihoodObservation(0.0,:unrecorded_survey;
            detection=p,removal_probability=r),3;k=0)
        @test all(isapprox.(vec(sum(U,dims=1)),1.0;atol=1e-14))
    end
    rec=observation_operator(model,LikelihoodObservation(0.0,:unrecorded_survey;
        detection=1.0,removal_probability=1.0),3;k=2)
    @test sum(rec[:,1]) == 0 # reconstructed lineages cannot be removed
    mixed=Matrix(observation_operator(model,LikelihoodObservation(0.0,:count;value=1,
        detection=0.5,removal_probability=0.25),3;k=1))
    @test mixed[1,2] ≈ 0.5*0.5*0.25
    @test mixed[2,2] ≈ 2*0.5*0.5*0.75
    @test sum(observation_operator(model,LikelihoodObservation(0.0,:count;value=1,
        detection=0.7,removal_probability=0.4,removed_count=0),3;k=1)[:,2]) +
        sum(observation_operator(model,LikelihoodObservation(0.0,:count;value=1,
        detection=0.7,removal_probability=0.4,removed_count=1),3;k=1)[:,2]) ≈
        sum(observation_operator(model,LikelihoodObservation(0.0,:count;value=1,
        detection=0.7,removal_probability=0.4),3;k=1)[:,2])

    interval=observation_operator(model,LikelihoodObservation(0.0,:count;lower=1,upper=2,
        detection=0.4,removal_probability=0.0),4)
    threshold=observation_operator(model,LikelihoodObservation(0.0,:threshold;threshold=2,
        detection=0.4,removal_probability=0.0),4)
    @test interval[:,4] ≈ (observation_operator(model,LikelihoodObservation(0.0,:count;value=1,
        detection=0.4,removal_probability=0.0),4)+
        observation_operator(model,LikelihoodObservation(0.0,:count;value=2,
        detection=0.4,removal_probability=0.0),4))[:,4]
    @test threshold[:,4] ≈ sum(observation_operator(model,LikelihoodObservation(0.0,:count;value=y,
        detection=0.4,removal_probability=0.0),4)[:,4] for y in 2:4)

    occ=observation_operator(model,LikelihoodObservation(0.5,:occurrence;mechanism=:sample,
        removal=:unknown),4;k=2)
    occ_known=observation_operator(model,LikelihoodObservation(0.5,:occurrence;mechanism=:sample,
        removal=:removed),4;k=2)
    occ_retained=observation_operator(model,LikelihoodObservation(0.5,:occurrence;mechanism=:sample,
        removal=:retained),4;k=2)
    @test Matrix(occ) ≈ Matrix(occ_known+occ_retained)
    @test occ[1,2] ≈ 0.4*0.25 # one hidden individual, removing outcome
    @test occ_retained[2,2] ≈ (2+1)*0.4*0.75
    @test observation_operator(model,LikelihoodObservation(0.5,:occurrence;mechanism=:sample,
        removal=:retained,source=:reconstructed),2;k=2)[1,1] ≈ 2*0.4*0.75

    branch=observation_operator(model,LikelihoodObservation(0.0,:branching;branching_rate=0.7),3;k=1)
    tip=observation_operator(model,LikelihoodObservation(0.0,:tip;sampling_rate=0.5,
        removal_probability=0.4),3;k=1)
    anc=observation_operator(model,LikelihoodObservation(0.0,:ancestor;sampling_rate=0.5,
        removal_probability=0.4),3;k=1)
    terminal=observation_operator(model,LikelihoodObservation(0.0,:terminal;
        sampling_probability=1.0),3;k=1)
    @test branch[1,1] == 0.7
    @test tip[1,1] == 0.2 && tip[2,1] == 0.3
    @test anc[1,1] == 0.3
    @test terminal[1,1] == 1 && all(iszero,terminal[2:end,:])
    for O in (branch,tip,anc,terminal,interval,threshold,occ)
        f=ones(size(O,2)); b=collect(1.0:size(O,1))
        @test dot(apply_observation_forward(O,f),b) ≈ dot(f,apply_observation_backward(O,b))
    end
    for O in (observation_operator(model,LikelihoodObservation(0.0,:presence;value=false,
                         detection=0.35,removal_probability=0.6),3;k=2),
              observation_operator(model,LikelihoodObservation(0.0,:presence;value=true,
                         detection=0.35,removal_probability=0.6),3;k=2),
              observation_operator(model,LikelihoodObservation(0.0,:unrecorded_survey;
                         detection=0.35,removal_probability=0.6),3;k=2))
        f=ones(size(O,2)); b=collect(1.0:size(O,1))
        @test dot(apply_observation_forward(O,f),b) ≈ dot(f,apply_observation_backward(O,b))
    end
    # Zero hidden individuals still contribute reconstructed observation rates.
    @test observation_operator(model,LikelihoodObservation(0.5,:occurrence;mechanism=:sample,
        removal=:retained,source=:reconstructed),2;k=2)[1,1] ≈ 2*0.4*0.75
    tip_unknown=observation_operator(model,LikelihoodObservation(0.0,:tip;sampling_rate=0.5,
        removal_probability=0.4),3;k=1)
    tip_removed=observation_operator(model,LikelihoodObservation(0.0,:tip;sampling_rate=0.5,
        removal_probability=0.4,removal=:removed),3;k=1)
    tip_retained=observation_operator(model,LikelihoodObservation(0.0,:tip;sampling_rate=0.5,
        removal_probability=0.4,removal=:retained),3;k=1)
    @test Matrix(tip_unknown) ≈ Matrix(tip_removed+tip_retained)
    tip_known=observation_operator(model,LikelihoodObservation(0.0,:tip;sampling_rate=0.5,
        removal_probability=1.0,removal=:retained),3;k=1)
    @test all(iszero,tip_known)
    tvbranch=observation_operator(model,LikelihoodObservation(0.5,:branching;
        branching_rate=t->0.2+t),3;k=1)
    @test tvbranch[1,1] ≈ 0.7
    missing_genealogy=nothing
    empty_genealogy=GenealogySchedule(LikelihoodObservation[])
    @test missing_genealogy === nothing
    @test isempty(empty_genealogy.events)
end

@testset "C2b finite-state filtering and smoothing" begin
    bd(outcomes...; rate=0.0,name=:event) = GeneralizedBDModel(
        [MarkedBranchingMechanism(name,rate,collect(outcomes))],0)
    # Entire joint likelihood and intermediate smoothing by direct enumeration.
    static=bd(BranchingOutcome(1,1.0);rate=0.0,name=:static)
    prior=[0.2,0.5,0.3]
    survey1=LikelihoodObservation(0.25,:count;value=1,detection=0.5,removal_probability=0.4)
    survey2=LikelihoodObservation(0.75,:presence;value=true,detection=0.7,removal_probability=0.2)
    terminal=[1.0,2.0,3.0]
    report(i,y,d,p,r)=binomial(i,y)*p^y*(1-p)^(i-y)*binomial(y,d)*r^d*(1-r)^(y-d)
    expected=0.0; midweights=zeros(3)
    for i in 0:2, y1 in 0:i, d1 in 0:y1
        y1==1 || continue
        j=i-d1
        for y2 in 1:j, d2 in 0:y2
            w=prior[i+1]*report(i,y1,d1,0.5,0.4)*report(j,y2,d2,0.7,0.2)*terminal[j-d2+1]
            expected+=w; midweights[j+1]+=w
        end
    end
    joint=finite_state_smooth(static,prior,[survey1,survey2],1.0,2;
        query_times=[0.5],terminal_likelihood=terminal,reltol=1e-12,abstol=1e-14)
    @test isapprox(exp(joint.loglik),expected;rtol=2e-12,atol=1e-14)
    @test isapprox(joint.smoothed[0.5].post.hidden_pmf,midweights./expected;rtol=2e-12,atol=1e-14)
    @test joint.identity_error < 2e-10
    @test maximum(max(x.pre_error,x.post_error) for x in values(joint.identity_by_time)) < 2e-10
    @test isfinite(joint.forward[0.5].post.logscale) && isfinite(joint.backward[0.5].post.logscale)

    # A removing survey has distinct pre- and post-observation states.
    remove_one=LikelihoodObservation(0.5,:count;value=1,detection=0.5,
        removal_probability=1.0,removed_count=1,removal=:known)
    prepost=finite_state_smooth(static,[0.0,0.0,1.0],[remove_one],1.0,2;
        query_times=[0.5],reltol=1e-12,abstol=1e-14)
    @test prepost.smoothed[0.5].pre.hidden_pmf ≈ [0,0,1] rtol=0 atol=1e-14
    @test prepost.smoothed[0.5].post.hidden_pmf ≈ [0,1,0] rtol=0 atol=1e-14
    @test prepost.history[1].backward_pre.vector ≈ [0,0.5,0.5] rtol=0 atol=1e-14
    @test prepost.history[1].backward_post.vector ≈ fill(1/3,3) rtol=0 atol=1e-14
    @test prepost.history[1].backward_pre.logscale != prepost.history[1].backward_post.logscale

    # Pure-birth bridge probabilities against the closed-form Yule transitions.
    λ=0.7; T=1.0; s=0.4; m=4
    yule=bd(BranchingOutcome(2,1.0);rate=λ,name=:birth)
    terminal_m=zeros(13);terminal_m[m+1]=1
    birth=finite_state_smooth(yule,[0.0,1.0,zeros(11)...],LikelihoodObservation[],T,12;
        query_times=[s],terminal_likelihood=terminal_m,reltol=1e-12,abstol=1e-14)
    p1=exp(-λ*s); p2=exp(-λ*(T-s)); w=zeros(m)
    for j in 1:m
        w[j]=p1*(1-p1)^(j-1)*binomial(m-1,j-1)*p2^j*(1-p2)^(m-j)
    end
    @test isapprox(birth.smoothed[s].post.hidden_pmf[2:m+1],w./sum(w);rtol=2e-10,atol=2e-12)
    @test isapprox(exp(birth.loglik),exp(-λ*T)*(1-exp(-λ*T))^(m-1);rtol=2e-10,atol=2e-12)
    uncond=finite_state_smooth(yule,[0.0,1.0,zeros(29)...],LikelihoodObservation[],s,30;
        query_times=[s],reltol=1e-12,abstol=1e-14)
    pu=exp(-λ*s)
    @test isapprox(uncond.smoothed[s].post.hidden_pmf[2:15],
        [pu*(1-pu)^(j-1) for j in 1:14];rtol=2e-10,atol=2e-12)

    # Pure-death bridge conditional on extinction by T.
    μ=0.4; death=bd(BranchingOutcome(0,1.0);rate=μ,name=:death)
    dterm=[1.0,0,0,0]
    died=finite_state_smooth(death,[0.0,0.0,0.0,1.0],LikelihoodObservation[],T,3;
        query_times=[s],terminal_likelihood=dterm,reltol=1e-12,abstol=1e-14)
    sd=exp(-μ*s); tail=1-exp(-μ*(T-s)); wd=[binomial(3,j)*sd^j*(1-sd)^(3-j)*tail^j for j in 0:3]
    @test isapprox(died.smoothed[s].post.hidden_pmf,wd./sum(wd);rtol=2e-10,atol=2e-12)

    # Time-varying rates: piecewise exponential and callable ODE paths.
    piece=bd(BranchingOutcome(2,1.0);rate=PiecewiseConstantRate([0.4],[0.2,0.7]),name=:birth)
    Kp=finite_state_interval_propagator(piece,0.0,1.0,5)
    @test isapprox(Kp[2,2],exp(-0.2*0.4-0.7*0.6);rtol=2e-12,atol=2e-14)
    piece_filter=finite_state_smooth(piece,[0.0,1.0,zeros(4)...],LikelihoodObservation[],1.0,5;
        query_times=[0.4],reltol=1e-12,abstol=1e-14)
    @test haskey(piece_filter.forward,0.4)
    callable=bd(BranchingOutcome(2,1.0);rate=t->0.2+0.1t,name=:birth)
    Kc=finite_state_interval_propagator(callable,2.0,3.0,5;reltol=1e-12,abstol=1e-14)
    @test isapprox(Kc[2,2],exp(-0.45);rtol=2e-9,atol=2e-11)
    jump=bd(BranchingOutcome(2,1.0);rate=t->(t<0.4 ? 0.2 : 0.7),name=:birth)
    Kj=finite_state_interval_propagator(jump,0.0,1.0,5;rate_change_times=[0.4],reltol=1e-12,abstol=1e-14)
    @test isapprox(Kj[2,2],exp(-0.2*0.4-0.7*0.6);rtol=2e-9,atol=2e-11)

    # Missing genealogy marginalizes sampling; an explicit empty genealogy does not.
    sample_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.2,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:genealogy_sampling,0.5,[BranchingOutcome(1,1.0)])],0)
    miss=finite_state_smooth(sample_model,[0.0,1.0,zeros(10)...],LikelihoodObservation[],0.5,11;
        reltol=1e-12,abstol=1e-14)
    empty=finite_state_smooth(sample_model,[0.0,1.0,zeros(10)...],LikelihoodObservation[],0.5,11;
        genealogy=GenealogySchedule(LikelihoodObservation[]),genealogy_mechanisms=[:genealogy_sampling],
        reltol=1e-12,abstol=1e-14)
    @test miss.genealogy_observed == false && empty.genealogy_observed == true
    @test miss.loglik > empty.loglik

    # Mixed complementary observations and a manually specified genealogy.
    mixed_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.2,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:death,0.1,[BranchingOutcome(0,1.0)]),
        MarkedBranchingMechanism(:fossil,0.15,[BranchingOutcome(0,0.4),BranchingOutcome(1,0.6)]),
        MarkedBranchingMechanism(:reported,0.05,[BranchingOutcome(0,0.25),BranchingOutcome(1,0.75)])],0)
    gs=GenealogySchedule([
        LikelihoodObservation(0.2,:branching;branching_rate=0.2),
        LikelihoodObservation(0.75,:tip;sampling_rate=0.15,removal_probability=0.5)])
    mixed_obs=[LikelihoodObservation(0.4,:count;value=0,detection=0.5,removal_probability=0.2),
        LikelihoodObservation(0.5,:occurrence;mechanism=:reported,source=:hidden,removal=:unknown),
        LikelihoodObservation(1.0,:terminal;sampling_probability=0.3)]
    mixed_result=finite_state_smooth(mixed_model,[1.0,zeros(12)...],mixed_obs,1.0,12;k0=1,
        genealogy=gs,genealogy_mechanisms=[:fossil],query_times=[0.1,0.4,0.6,0.9],
        reltol=1e-10,abstol=1e-12)
    @test isfinite(mixed_result.loglik)
    @test mixed_result.identity_error<2e-8
    @test mixed_result.forward[0.9].post.k==1
    @test mixed_result.smoothed[0.6].post.total_pmf[3:end] ≈
        mixed_result.smoothed[0.6].post.hidden_pmf rtol=2e-10 atol=2e-12
    tip_record=only(filter(x->x.kind==:tip,mixed_result.history))
    @test tip_record.k_pre==2 && tip_record.k_post==1

    # Impossible observations have zero likelihood and no conditional PMF.
    impossible=finite_state_smooth(static,[0.0,1.0,0.0],
        [LikelihoodObservation(0.0,:count;value=5)],0.0,2)
    @test impossible.impossible && impossible.loglik==-Inf && isempty(impossible.smoothed)

    # Long low-probability sequences remain in log space.
    repeated=fill(LikelihoodObservation(0.0,:presence;value=true,detection=1e-3),1000)
    long=finite_state_smooth(static,[0.0,1.0],repeated,0.0,1;reltol=1e-12,abstol=1e-14)
    @test isapprox(long.loglik,1000log(1e-3);rtol=0,atol=2e-10)
    @test isfinite(long.forward_logscale)
    @test long.identity_error < 1e-8
    smry=conditional_population_summary([0.0,0.25,0.75];k=2)
    @test smry.mean_hidden==1.75 && smry.mean_total==3.75
    @test smry.quantile_hidden(0.5)==2 && smry.quantile_total(0.5)==4
    @test smry.credible_interval_total(0.95)==(3,4)
end

@testset "C1 repeated-root and near-critical transition regression" begin
    λ = 1.7
    for τ in (0.0, 0.1, 1.0, 10.0)
        pars = ConstantRateBDParameters(λ, λ, 0.0, 0.0)
        ξ = alpha_bd(1.0, 0.0, τ, pars)
        β = beta_bd(1.0, 0.0, τ, pars)
        η = gamma_bd(1.0, 0.0, τ, pars)
        x = λ*τ/(1 + λ*τ)
        @test ξ ≈ x rtol=2e-13 atol=2e-14
        @test η ≈ x rtol=2e-13 atol=2e-14
        @test β ≈ (1 + λ*τ)^(-2) rtol=2e-13 atol=2e-14
        for z in (0.0, 0.2, 0.8, 1.0)
            expected = 1 - (1-z)/(1 + λ*τ*(1-z))
            actual = ξ + β*z/(1-η*z)
            @test actual ≈ expected rtol=3e-13 atol=3e-14
        end
    end

    for δ in (1e-4, 1e-8, 1e-12, -1e-12, -1e-8, -1e-4)
        τ = 1.3
        p = ConstantRateBDParameters(1.0, 1.0+δ, 0.0, 0.0)
        @test all(isfinite, (alpha_bd(1.0, 0.0, τ, p), beta_bd(1.0, 0.0, τ, p), gamma_bd(1.0, 0.0, τ, p)))
        @test alpha_bd(1.0, 0.0, τ, p) ≈ 1.3/2.3 rtol=2e-4 atol=2e-7
        @test gamma_bd(1.0, 0.0, τ, p) ≈ 1.3/2.3 rtol=2e-4 atol=2e-7
        @test beta_bd(1.0, 0.0, τ, p) ≈ (1/2.3)^2 rtol=4e-4 atol=3e-7
    end

    ρ₀ = 0.4
    pars = ConstantRateBDParameters(λ, λ, 0.0, 0.0, ρ₀)
    for τ in (0.0, 0.2, 1.0, 3.0)
        den = 1 + λ*ρ₀*τ
        @test E_constant(τ, pars) ≈ 1 - ρ₀/den rtol=2e-13 atol=2e-14
        @test g_constant(τ, pars) ≈ -2log(den) rtol=2e-13 atol=2e-14
    end
    αs, βs, ηs = constant_rate_pgf_series(4, 0.0, 1.0, ConstantRateBDParameters(λ, λ, 0.0, 0.0))
    @test αs[1] ≈ λ/(1+λ)
    @test βs[1] ≈ 1/(1+λ)^2
    @test ηs[1] ≈ λ/(1+λ)
    @test all(iszero, αs[2:end]) && all(iszero, βs[2:end]) && all(iszero, ηs[2:end])
end

@testset "C1 generalized marked transition laws" begin
    out(k, p, marks...) = BranchingOutcome(k, p, collect(Int, marks))
    birth = MarkedBranchingMechanism(:birth, 0.8, [out(2, 1.0, 0, 0)])
    death = MarkedBranchingMechanism(:death, 0.3, [out(0, 1.0, 0, 0)])
    sample_a = MarkedBranchingMechanism(:sample_a, 0.25,
        [out(0, 0.4, 1, 0), out(1, 0.6, 1, 0)])
    sample_b = MarkedBranchingMechanism(:sample_b, 0.15,
        [out(0, 0.2, 0, 1), out(1, 0.8, 0, 1)])
    model = GeneralizedBDModel([birth, death, sample_a, sample_b], 2)

    @test collect(marked_quadratic(model, 0.2, [1.0, 1.0])) ≈ [0.8, -1.23, 0.43]
    @test collect(marked_quadratic(model, 0.2, [0.0, 0.0])) ≈ [0.8, -1.5, 0.3]
    mat = transition_matrix(model, 0.0, 0.7)
    fwd = transition_ode(model, 0.0, 0.7; reltol=1e-12, abstol=1e-14)
    bwd = transition_backward(model, 0.0, 0.7; reltol=1e-12, abstol=1e-14)
    for tr in (fwd, bwd)
        @test tr.ξ ≈ mat.ξ rtol=2e-10 atol=2e-12
        @test tr.β ≈ mat.β rtol=2e-10 atol=2e-12
        @test tr.η ≈ mat.η rtol=2e-10 atol=2e-12
    end

    pure_death = GeneralizedBDModel([MarkedBranchingMechanism(:death, 0.7, [out(0, 1.0)])], 0)
    @test evaluate(transition_matrix(pure_death, 0.0, 2.0), 0.37) ≈ 1-exp(-1.4)+exp(-1.4)*0.37
    zero_model = GeneralizedBDModel([MarkedBranchingMechanism(:zero, 0.0, [out(2, 1.0)])], 0)
    @test transition_ode(zero_model, 0.0, 5.0) == LFTransition(0.0, 1.0, 0.0)

    nonremoving = GeneralizedBDModel([MarkedBranchingMechanism(:poisson, 0.4,
        [out(1, 1.0, 1)])], 1)
    tr = transition_matrix(nonremoving, 0.0, 2.0; markers=[0.3])
    @test tr.ξ ≈ 0.0
    @test tr.η ≈ 0.0
    @test tr.β ≈ exp(0.4*(0.3-1)*2)

    removing = GeneralizedBDModel([MarkedBranchingMechanism(:removing, 0.4,
        [out(0, 1.0, 1)])], 1)
    tr = transition_matrix(removing, 0.0, 2.0; markers=[0.0])
    @test evaluate(tr, 1.0) ≈ exp(-0.8)
    @test tr.ξ ≈ 0.0

    rate = PiecewiseConstantRate([0.4, 1.1], [0.2, 1.0, 0.5])
    piece_model = GeneralizedBDModel([MarkedBranchingMechanism(:birth, rate, [out(2, 1.0)])], 0)
    composed = transition_piecewise(piece_model, 0.0, 1.7; reltol=1e-12, abstol=1e-14)
    direct = transition_ode(piece_model, 0.0, 1.7; reltol=1e-9, abstol=1e-11, dtmax=0.005)
    @test evaluate(composed, 0.43) ≈ evaluate(direct, 0.43) rtol=2e-7 atol=2e-9

    varying = GeneralizedBDModel([MarkedBranchingMechanism(:poisson, t -> 0.2+t,
        [out(1, 1.0, 1)])], 1)
    tv = transition_ode(varying, 0.0, 1.0; markers=[0.25], reltol=1e-12, abstol=1e-14)
    @test tv.β ≈ exp((0.25-1)*(0.2+0.5)) rtol=2e-11
    @test transition_coefficient(tv, 1, 0) ≈ 0.0 atol=1e-14
    @test transition_coefficient(tv, 1, 1) ≈ tv.β rtol=1e-14

    poisson_model = GeneralizedBDModel([
        MarkedBranchingMechanism(:count_a, 0.4, [out(1, 1.0, 1, 0)]),
        MarkedBranchingMechanism(:count_b, 0.2, [out(1, 1.0, 0, 1)]),
    ], 2)
    for ya in 0:2, yb in 0:2
        expected = exp(-1.2) * 0.8^ya/factorial(ya) * 0.4^yb/factorial(yb)
        @test marked_transition_coefficient(poisson_model, 0.0, 2.0, 1, 1, [ya, yb];
            reltol=1e-12, abstol=1e-14) ≈ expected rtol=2e-10 atol=2e-12
    end

    recorded_birth = GeneralizedBDModel([MarkedBranchingMechanism(:recorded_birth, 0.6,
        [out(2, 0.3, 0), out(2, 0.7, 1)])], 1)
    @test collect(marked_quadratic(recorded_birth, 0.0, [0.0])) ≈ [0.18, -0.6, 0.0]
    @test collect(marked_quadratic(recorded_birth, 0.0, [1.0])) ≈ [0.6, -0.6, 0.0]
    recorded_death = GeneralizedBDModel([MarkedBranchingMechanism(:recorded_death, 0.3,
        [out(0, 0.4, 0), out(0, 0.6, 1)])], 1)
    @test collect(marked_quadratic(recorded_death, 0.0, [0.0])) ≈ [0.0, -0.3, 0.12]

    yule = transition_matrix(GeneralizedBDModel([MarkedBranchingMechanism(:birth, 0.9,
        [out(2, 1.0)])], 0), 0.0, 1.0)
    @test sum(transition_coefficient(yule, 1, n) for n in 1:1000) ≈ 1.0 atol=2e-13

    split_sampling = GeneralizedBDModel([
        MarkedBranchingMechanism(:s1, 0.2, [out(0, 0.3, 1), out(1, 0.7, 1)]),
        MarkedBranchingMechanism(:s2, 0.3, [out(0, 0.3, 1), out(1, 0.7, 1)]),
    ], 1)
    merged_sampling = GeneralizedBDModel([
        MarkedBranchingMechanism(:s, 0.5, [out(0, 0.3, 1), out(1, 0.7, 1)]),
    ], 1)
    @test collect(marked_quadratic(split_sampling, 0.0, [0.4])) ≈ collect(marked_quadratic(merged_sampling, 0.0, [0.4]))
    split_tr = transition_matrix(split_sampling, 0.0, 0.8; markers=[0.4])
    merged_tr = transition_matrix(merged_sampling, 0.0, 0.8; markers=[0.4])
    @test collect((split_tr.ξ, split_tr.β, split_tr.η)) ≈ collect((merged_tr.ξ, merged_tr.β, merged_tr.η))

    # Independent finite-state generator reference for a small birth-death law.
    λref, μref, tref, ncut = 0.4, 0.25, 0.6, 80
    reference_model = GeneralizedBDModel([
        MarkedBranchingMechanism(:birth, λref, [out(2, 1.0)]),
        MarkedBranchingMechanism(:death, μref, [out(0, 1.0)]),
    ], 0)
    Q = zeros(ncut+1, ncut+1)
    for i in 0:ncut
        Q[i+1,i+1] = -(λref+μref)*i
        i < ncut && (Q[i+1,i+2] += λref*i)
        i > 0 && (Q[i+1,i] += μref*i)
    end
    refp = exp(transpose(Q)*tref)[:,2]
    trref = transition_matrix(reference_model, 0.0, tref)
    for n in 0:12
        @test transition_coefficient(trref, 1, n) ≈ refp[n+1] rtol=2e-11 atol=2e-13
    end

    simpars = ConstantRateBDParameters(λref, μref, 0.0, 0.0)
    rng = MersenneTwister(91827)
    nrep = 3000
    simlogs = [simulate_bd(rng, simpars, tref; apply_ρ₀=false) for _ in 1:nrep]
    empirical_zero = count(log -> N_at(log, tref) == 0, simlogs) / nrep
    @test empirical_zero ≈ transition_coefficient(trref, 1, 0) atol=0.04
end
using TreeSim

function tiny_tree()
    return Tree(
        [0.0, 0.6, 1.0, 1.4],
        [2, 3, 0, 0],
        [0, 4, 0, 0],
        [0, 1, 2, 2],
        [Root, Binary, SampledLeaf, SampledLeaf],
        [0, 0, 0, 0],
        [0, 0, 101, 102],
    )
end

function unsampled_unary_tree()
    return Tree(
        [0.0, 0.5, 1.0],
        [2, 3, 0],
        [0, 0, 0],
        [0, 1, 2],
        [Root, UnsampledUnary, SampledLeaf],
        [0, 0, 0],
        [0, 0, 101],
    )
end

function root_only_tree()
    return Tree(
        [0.0],
        [0],
        [0],
        [0],
        [Root],
        [0],
        [0],
    )
end

function scalar_joint_pgf(z, w, ti, tj, pars)
    γw = gamma_bd(w, ti, tj, pars)
    return alpha_bd(w, ti, tj, pars) + beta_bd(w, ti, tj, pars) * z / (1 - γw * z)
end

bd_a(w, pars) = pars.μ + pars.r * pars.ψ * w
bd_b_backward(w, pars) = -(pars.λ + bd_a(w, pars) + pars.ψ * (1 - w))

function backward_generator(y, w, pars)
    return (y - 1) * (pars.λ * y - bd_a(w, pars)) - pars.ψ * (1 - w) * y
end

function p_unsampled(tj, tk, pars)
    z = 1 - pars.ρ₀
    α0 = alpha_bd(0.0, tj, tk, pars)
    β0 = beta_bd(0.0, tj, tk, pars)
    γ0 = gamma_bd(0.0, tj, tk, pars)
    return α0 + β0 * z / (1 - γ0 * z)
end

function transformed_rates(tj, tk, pars)
    p = p_unsampled(tj, tk, pars)
    one_minus_p = 1 - p
    return (
        λ=pars.λ * one_minus_p,
        μ=pars.ψ * (pars.r + (1 - pars.r) * p) / one_minus_p,
        ψ=pars.ψ / one_minus_p,
    )
end

function transformed_alpha_beta_gamma(w, ti, tj, tk, pars)
    p = p_unsampled(tj, tk, pars)
    αij = alpha_bd(w, ti, tj, pars)
    βij = beta_bd(w, ti, tj, pars)
    γij = gamma_bd(w, ti, tj, pars)
    den = 1 - γij * p
    return (
        α=αij + βij * p / den,
        β=βij * (1 - p) / den^2,
        γ=1 - (1 - γij) / den,
    )
end

function central_first_derivative(f, x; h=1e-5)
    return (f(x + h) - f(x - h)) / (2h)
end

function central_second_derivative(f, x; h=1e-4)
    return (f(x + h) - 2f(x) + f(x - h)) / (h^2)
end

function table_pgf_sum(table, z, w)
    total = zero(eltype(table))
    for n in 0:(size(table, 1) - 1), s in 0:(size(table, 2) - 1)
        total += table[n + 1, s + 1] * z^n * w^s
    end
    return total
end

function total_variation_on_support(empirical::Dict, analytical::Dict, support)
    return 0.5 * sum(abs(get(empirical, key, 0.0) - get(analytical, key, 0.0)) for key in support)
end

function max_abs_error_on_support(empirical::Dict, analytical::Dict, support)
    isempty(support) && return 0.0
    return maximum(abs(get(empirical, key, 0.0) - get(analytical, key, 0.0)) for key in support)
end

function simulate_original_process(seed, pars, tmax, nsims)
    rng = MersenneTwister(seed)
    return [simulate_bd(rng, pars, tmax; apply_ρ₀=false) for _ in 1:nsims]
end

function analytical_joint_dict(table)
    return Dict((n - 1, s - 1) => table[n, s] for n in axes(table, 1), s in axes(table, 2))
end

function analytical_marginal_dict(values)
    return Dict(i - 1 => values[i] for i in eachindex(values))
end

function original_process_validation_summary(seed, pars, tj, nsims; tail_atol=2e-4, max_smax=1_000)
    logs = simulate_original_process(seed, pars, tj, nsims)
    nmax = n_truncation(0.0, tj, pars; atol=tail_atol)
    smax = s_truncation(0.0, tj, pars; atol=tail_atol, max_smax=max_smax)
    diagnostic = joint_pmf_NS_table(nmax, smax, 0.0, tj, pars; diagnostics=true)
    analytical_joint = analytical_joint_dict(diagnostic.table)
    support = collect(keys(analytical_joint))

    empirical_counts = joint_counts_NS(logs, tj)
    empirical_joint = joint_pmf_NS(empirical_counts)
    empirical_marginals = marginal_pmf_NS(empirical_counts)

    analytical_n = analytical_marginal_dict([n_marginal_pmf(n, 0.0, tj, pars) for n in 0:nmax])
    analytical_s = analytical_marginal_dict([s_marginal_pmf(s, 0.0, tj, pars) for s in 0:smax])
    n_support = collect(keys(analytical_n))
    s_support = collect(keys(analytical_s))

    empirical_retained = sum(get(empirical_joint, key, 0.0) for key in support)
    empirical_n_retained = sum(get(empirical_marginals.N, n, 0.0) for n in n_support)
    empirical_s_retained = sum(get(empirical_marginals.S, s, 0.0) for s in s_support)

    return (
        diagnostic=diagnostic,
        empirical_joint=empirical_joint,
        analytical_joint=analytical_joint,
        empirical_marginals=empirical_marginals,
        analytical_n=analytical_n,
        analytical_s=analytical_s,
        support=support,
        n_support=n_support,
        s_support=s_support,
        empirical_retained=empirical_retained,
        empirical_n_retained=empirical_n_retained,
        empirical_s_retained=empirical_s_retained,
        joint_tv=total_variation_on_support(empirical_joint, analytical_joint, support),
        joint_maxerr=max_abs_error_on_support(empirical_joint, analytical_joint, support),
        n_tv=total_variation_on_support(empirical_marginals.N, analytical_n, n_support),
        n_maxerr=max_abs_error_on_support(empirical_marginals.N, analytical_n, n_support),
        s_tv=total_variation_on_support(empirical_marginals.S, analytical_s, s_support),
        s_maxerr=max_abs_error_on_support(empirical_marginals.S, analytical_s, s_support),
    )
end

function reconstructed_validation_summary(seed, pars, tj, tk, nsims; tail_atol=2e-4, max_smax=1_000, apply_ρ₀=false)
    rng = MersenneTwister(seed)
    logs = [simulate_bd(rng, pars, tk; apply_ρ₀=apply_ρ₀) for _ in 1:nsims]

    amax = reconstructed_count_truncation(0.0, tj, tk, pars; atol=tail_atol)
    smax = reconstructed_sampling_truncation(0.0, tj, tk, pars; atol=tail_atol, max_smax=max_smax)
    diagnostic = reconstructed_joint_pmf_table(amax, smax, 0.0, tj, tk, pars; diagnostics=true)
    analytical_joint = analytical_joint_dict(diagnostic.table)
    support = collect(keys(analytical_joint))

    empirical_a = reconstructed_pmf_A(logs, tj)
    empirical_joint = reconstructed_joint_pmf_AS(logs, tj)
    analytical_a = analytical_marginal_dict([reconstructed_count_pmf(a, 0.0, tj, tk, pars) for a in 0:amax])
    analytical_s = analytical_marginal_dict([reconstructed_sampling_marginal_pmf(s, 0.0, tj, tk, pars) for s in 0:smax])
    s_counts = marginal_counts_NS(joint_counts_NS(logs, tj)).S
    total = length(logs)
    empirical_s = Dict(k => v / total for (k, v) in s_counts)

    a_support = collect(keys(analytical_a))
    s_support = collect(keys(analytical_s))
    empirical_retained = sum(get(empirical_joint, key, 0.0) for key in support)
    empirical_a_retained = sum(get(empirical_a, a, 0.0) for a in a_support)
    empirical_s_retained = sum(get(empirical_s, s, 0.0) for s in s_support)
    empirical_a_mean = sum(a * p for (a, p) in empirical_a)
    η = reconstructed_eta(0.0, tj, tk, pars)
    count_tail = reconstructed_count_tail(amax, 0.0, tj, tk, pars)
    analytical_a_mean = sum(a * reconstructed_count_pmf(a, 0.0, tj, tk, pars) for a in 0:amax) +
                        count_tail * ((amax + 1) + η / (1 - η))

    return (
        logs=logs,
        diagnostic=diagnostic,
        empirical_a=empirical_a,
        empirical_s=empirical_s,
        empirical_joint=empirical_joint,
        analytical_a=analytical_a,
        analytical_s=analytical_s,
        analytical_joint=analytical_joint,
        support=support,
        a_support=a_support,
        s_support=s_support,
        empirical_retention_probability=empirical_retention_probability(logs, tj, tk),
        analytical_retention_probability=1 - unsampled_probability(tj, tk, pars),
        empirical_a_zero=get(empirical_a, 0, 0.0),
        analytical_a_zero=reconstructed_count_pmf(0, 0.0, tj, tk, pars),
        empirical_a_mean=empirical_a_mean,
        analytical_a_mean=analytical_a_mean,
        empirical_retained=empirical_retained,
        empirical_a_retained=empirical_a_retained,
        empirical_s_retained=empirical_s_retained,
        joint_tv=total_variation_on_support(empirical_joint, analytical_joint, support),
        joint_maxerr=max_abs_error_on_support(empirical_joint, analytical_joint, support),
        a_tv=total_variation_on_support(empirical_a, analytical_a, a_support),
        a_maxerr=max_abs_error_on_support(empirical_a, analytical_a, a_support),
        s_tv=total_variation_on_support(empirical_s, analytical_s, s_support),
        s_maxerr=max_abs_error_on_support(empirical_s, analytical_s, s_support),
    )
end

function assert_reconstructed_validation(summary;
                                         joint_tv_atol,
                                         marginal_tv_atol,
                                         maxerr_atol,
                                         tail_slack,
                                         retention_atol)
    @test summary.diagnostic.retained_mass >= 1.0 - summary.diagnostic.count_tail_mass - summary.diagnostic.sampling_tail_mass - 1e-10
    @test summary.diagnostic.retained_mass <= 1.0 + 1e-10
    @test abs(summary.empirical_retention_probability - summary.analytical_retention_probability) <= retention_atol
    @test abs(summary.empirical_a_zero - summary.analytical_a_zero) <= maxerr_atol
    @test abs(summary.empirical_a_mean - summary.analytical_a_mean) <= 2 * maxerr_atol
    @test abs(summary.empirical_retained - summary.diagnostic.retained_mass) <= tail_slack
    @test abs(summary.empirical_a_retained - (1 - summary.diagnostic.count_tail_mass)) <= tail_slack
    @test abs(summary.empirical_s_retained - (1 - summary.diagnostic.sampling_tail_mass)) <= tail_slack
    @test summary.joint_tv <= joint_tv_atol
    @test summary.a_tv <= marginal_tv_atol
    @test summary.s_tv <= marginal_tv_atol
    @test summary.joint_maxerr <= maxerr_atol
    @test summary.a_maxerr <= maxerr_atol
    @test summary.s_maxerr <= maxerr_atol
end

function assert_original_process_validation(summary;
                                            joint_tv_atol,
                                            marginal_tv_atol,
                                            maxerr_atol,
                                            tail_slack)
    @test summary.diagnostic.retained_mass >= 1.0 - summary.diagnostic.n_tail_mass - summary.diagnostic.s_tail_mass - 1e-10
    @test summary.diagnostic.retained_mass <= 1.0 + 1e-10
    @test abs(summary.empirical_retained - summary.diagnostic.retained_mass) <= tail_slack
    @test abs(summary.empirical_n_retained - (1 - summary.diagnostic.n_tail_mass)) <= tail_slack
    @test abs(summary.empirical_s_retained - (1 - summary.diagnostic.s_tail_mass)) <= tail_slack
    @test summary.joint_tv <= joint_tv_atol
    @test summary.n_tv <= marginal_tv_atol
    @test summary.s_tv <= marginal_tv_atol
    @test summary.joint_maxerr <= maxerr_atol
    @test summary.n_maxerr <= maxerr_atol
    @test summary.s_maxerr <= maxerr_atol
end

# Constant-rate analytical regression fixtures.
#
# Core invariants protected below:
# - closed-form α/β/γ agree with their formal power-series coefficients,
# - joint PMF tables agree with scalar PMFs, marginals, tails, and PGFs,
# - forward and backward triangular ODE residuals vanish,
# - scalar PGF residuals satisfy the backward Kolmogorov equation,
# - Kendall, Riccati, and transformed-rate identities remain coherent.
#
# The stress grid intentionally spans small/large intervals, near-critical
# dynamics, low/no sampling, r = 0, and high sampling/removal cases.
const ODE_REGIMES = (
    ConstantRateBDParameters(0.9, 1.1, 0.4, 0.6),
    ConstantRateBDParameters(1.02, 0.8, 0.4, 0.5),
    ConstantRateBDParameters(1.8, 0.5, 0.7, 0.4),
    ConstantRateBDParameters(1.3, 0.6, 0.0, 0.0),
    ConstantRateBDParameters(1.4, 0.6, 0.7, 0.0),
    ConstantRateBDParameters(1.5, 0.2, 2.5, 0.95),
)

const KENDALL_REGIMES = (
    ODE_REGIMES[1],
    ODE_REGIMES[2],
    ODE_REGIMES[3],
    ODE_REGIMES[5],
    ODE_REGIMES[6],
)

const STRESS_REGIMES = (
    (name="small_t", pars=ConstantRateBDParameters(2.0, 0.5, 0.4, 0.7), ti=0.0, tj=1e-6),
    (name="moderate_t", pars=ConstantRateBDParameters(2.0, 0.5, 0.4, 0.7), ti=0.0, tj=1.5),
    (name="near_critical", pars=ConstantRateBDParameters(1.02, 0.8, 0.4, 0.5), ti=0.0, tj=2.0),
    (name="low_sampling", pars=ConstantRateBDParameters(1.4, 0.8, 1e-8, 0.3), ti=0.0, tj=1.0),
    (name="no_sampling", pars=ConstantRateBDParameters(1.4, 0.8, 0.0, 0.0), ti=0.0, tj=1.0),
    (name="high_sampling_removal", pars=ConstantRateBDParameters(1.5, 0.2, 3.0, 0.95), ti=0.0, tj=1.2),
    (name="zero_removal", pars=ConstantRateBDParameters(1.5, 0.6, 0.8, 0.0), ti=0.0, tj=1.4),
    (name="larger_t_subcritical", pars=ConstantRateBDParameters(0.9, 1.1, 0.6, 0.8), ti=0.0, tj=4.0),
)

const FORWARD_W_VALUES = (0.0, 0.3, 0.75, 1.0)
const BACKWARD_W_VALUES = (0.0, 0.25, 0.7, 1.0)
const FORWARD_TJ_VALUES = (0.55, 1.1, 1.8)
const BACKWARD_T_PAIRS = ((0.1, 0.45), (0.2, 1.2), (0.7, 2.0))
const PGF_T_PAIRS = ((0.1, 0.6), (0.3, 1.4), (0.8, 2.2))

@testset "BDUtils constant-rate core" begin
    λ = 2.0
    μ = 0.5
    ψ = 0.4
    r = 0.7
    pars = ConstantRateBDParameters(λ, μ, ψ, r, 0.25)

    @testset "derived helpers" begin
        @test compute_R0(λ, μ, ψ, r) == λ / (μ + ψ * r)
        @test compute_delta(λ, μ, ψ, r) == μ + ψ * r
        @test compute_sampled_removal_rate(pars) == r * ψ
        @test compute_sampling_fraction(pars) == (r * ψ) / (μ + ψ * r)
        @test compute_R0([λ], [μ], [ψ], r) == [λ / (μ + ψ * r)]
        @test compute_R0(pars) == compute_R0(λ, μ, ψ, r)
        @test compute_delta(pars) == compute_delta(λ, μ, ψ, r)

        alt = reparameterize_R0_delta_s(pars)
        @test keys(alt) == (:R0, :δ, :s, :r, :ρ₀)
        @test alt.R0 == compute_R0(pars)
        @test alt.δ == compute_delta(pars)
        @test alt.s == compute_sampling_fraction(pars)
        @test alt.r == pars.r
        @test alt.ρ₀ == pars.ρ₀

        roundtrip = parameters_from_R0_delta_s_r(alt.R0, alt.δ, alt.s, alt.r, alt.ρ₀)
        @test roundtrip.λ ≈ pars.λ
        @test roundtrip.μ ≈ pars.μ
        @test roundtrip.ψ ≈ pars.ψ
        @test roundtrip.r == pars.r
        @test roundtrip.ρ₀ == pars.ρ₀

        hand = parameters_from_R0_delta_s_r(2.0, 1.5, 0.2, 0.5, 0.1)
        @test hand.λ == 3.0
        @test hand.μ ≈ 1.2
        @test hand.ψ ≈ 0.6
        @test hand.r == 0.5
        @test hand.ρ₀ == 0.1

        zero_r = parameters_from_R0_delta_s_r(2.0, 1.5, 0.0, 0.0, 0.25)
        @test zero_r.λ == 3.0
        @test zero_r.μ == 1.5
        @test zero_r.ψ == 0.0
        @test zero_r.r == 0.0
        @test zero_r.ρ₀ == 0.25

        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, 1.5, 0.1, 0.0, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(0.0, 1.5, 0.0, 0.0, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, 0.0, 0.0, 0.0, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, 1.5, -0.1, 0.5, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, 1.5, 1.1, 0.5, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, 1.5, 0.1, -0.1, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, 1.5, 0.1, 0.5, 1.1)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(Inf, 1.5, 0.1, 0.5, 0.0)
        @test_throws ArgumentError parameters_from_R0_delta_s_r(2.0, NaN, 0.1, 0.5, 0.0)
    end

    @testset "constant-rate parameter object" begin
        @test pars.λ == λ
        @test pars.μ == μ
        @test pars.ψ == ψ
        @test pars.r == r
        @test pars.ρ₀ == 0.25
        @test ConstantRateBDParameters(λ, μ, ψ, r).ρ₀ == 0.0
        @test ConstantRateBDParameters(2, 0, 0, 0, 1) isa ConstantRateBDParameters{Float64}
        @test sprint(show, pars) == "ConstantRateBDParameters(λ=2.0, μ=0.5, ψ=0.4, r=0.7, ρ₀=0.25)"

        @test ConstantRateBDParameters(λ, μ, ψ, 0.0, 0.0).r == 0.0
        @test ConstantRateBDParameters(λ, μ, ψ, 1.0, 1.0).ρ₀ == 1.0

        @test_throws ArgumentError ConstantRateBDParameters(0.0, μ, ψ, r)
        @test_throws ArgumentError ConstantRateBDParameters(λ, -μ, ψ, r)
        @test_throws ArgumentError ConstantRateBDParameters(λ, μ, -ψ, r)
        @test_throws ArgumentError ConstantRateBDParameters(λ, μ, ψ, 1.1)
        @test_throws ArgumentError ConstantRateBDParameters(λ, μ, ψ, r, -0.1)
        @test_throws ArgumentError ConstantRateBDParameters(Inf, μ, ψ, r)
        @test_throws ArgumentError ConstantRateBDParameters(NaN, μ, ψ, r)
        @test_throws ArgumentError ConstantRateBDParameters(λ, Inf, ψ, r)
        @test_throws ArgumentError ConstantRateBDParameters(λ, μ, NaN, r)
        @test_throws ArgumentError ConstantRateBDParameters(λ, μ, ψ, NaN)
        @test_throws ArgumentError ConstantRateBDParameters(λ, μ, ψ, r, Inf)
    end

    @testset "constant-rate native simulation and empirical extraction" begin
        handcrafted = BDEventLog(
            [0.2, 0.4, 0.6, 0.8],
            [2, 2, 1, 3],
            [1, 0, 0, 2],
            [Birth, FossilizedSampling, SerialSampling, Death],
            1,
            1.0,
        )

        @test length(handcrafted) == 4
        @test handcrafted[1] == BDEventRecord(0.2, 2, 1, Birth)
        @test collect(record.kind for record in handcrafted) == [Birth, FossilizedSampling, SerialSampling, Death]
        @test sprint(show, handcrafted) == "BDEventLog(4 events, initial_lineages=1, tmax=1.0)"

        @test NS_at(handcrafted, 0.0) == (N=1, S=0)
        @test NS_at(handcrafted, 0.2) == (N=2, S=0)
        @test NS_at(handcrafted, 0.5) == (N=2, S=1)
        @test NS_at(handcrafted, 0.7) == (N=1, S=2)
        @test NS_at(handcrafted, 1.0) == (N=0, S=2)
        @test N_at(handcrafted, 0.7) == 1
        @test S_at(handcrafted, 0.7) == 2
        @test N_over_time(handcrafted, [0.0, 0.5, 1.0]) == [1, 2, 0]
        @test S_over_time(handcrafted, [0.0, 0.5, 1.0]) == [0, 1, 2]
        @test NS_over_time(handcrafted, [0.0, 0.7]) == [(N=1, S=0), (N=1, S=2)]

        @test extant_lineages_at(handcrafted, 0.0) == [1]
        @test extant_lineages_at(handcrafted, 0.2) == [1, 2]
        @test extant_lineages_at(handcrafted, 0.7) == [2]
        @test retained_lineages_at(handcrafted, 0.0) == [1]
        @test retained_lineages_at(handcrafted, 0.2) == [1, 2]
        @test retained_lineages_at(handcrafted, 0.5) == [1]
        @test retained_lineages_at(handcrafted, 0.7) == Int[]
        @test A_at(handcrafted, 0.0) == 1
        @test A_over_time(handcrafted, [0.0, 0.2, 0.7, 1.0]) == [1, 2, 0, 0]

        terminal_sample = BDEventLog([0.25, 1.0], [2, 2], [1, 0], [Birth, SerialSampling], 1, 1.0)
        @test extant_lineages_at(terminal_sample, 0.5) == [1, 2]
        @test retained_lineages_at(terminal_sample, 0.5) == [2]
        @test retained_lineages_at(terminal_sample, 1.0) == Int[]
        @test A_at(terminal_sample, 0.5) == 1

        fossil_at_tj = BDEventLog([0.5], [1], [0], [FossilizedSampling], 1, 1.0)
        @test retained_lineages_at(fossil_at_tj, 0.5) == Int[]
        @test A_at(fossil_at_tj, 0.49, 0.5) == 1

        serial_at_tj = BDEventLog([0.5], [1], [0], [SerialSampling], 1, 1.0)
        @test extant_lineages_at(serial_at_tj, 0.5) == Int[]
        @test A_at(serial_at_tj, 0.5) == 0
        @test A_at(serial_at_tj, 0.49, 0.5) == 1

        sample_after_tj = BDEventLog([0.500001], [1], [0], [FossilizedSampling], 1, 1.0)
        @test A_at(sample_after_tj, 0.5) == 1
        @test A_at(sample_after_tj, 0.500001) == 0

        truncated = BDEventLog([0.8, 0.9], [1, 1], [0, 0], [FossilizedSampling, SerialSampling], 1, 1.0)
        @test A_at(truncated, 0.5, 0.7) == 0
        @test A_at(truncated, 0.5, 0.8) == 1
        @test A_at(truncated, 0.85, 0.87) == 0
        @test A_at(truncated, 0.85, 0.9) == 1
        @test A_at(truncated, 0.8, 0.8) == 0
        @test A_over_time(truncated, [0.5, 0.8, 0.85]; tk=0.9) == [1, 1, 1]
        @test A_over_time(truncated, [0.5, 0.8]; tk=0.8) == [1, 0]

        extinct_unsampled = BDEventLog([0.1], [1], [0], [Death], 1, 1.0)
        counts = joint_counts_NS([handcrafted, extinct_unsampled], 1.0)
        @test counts == Dict((0, 2) => 1, (0, 0) => 1)
        @test joint_pmf_NS(counts) == Dict((0, 2) => 0.5, (0, 0) => 0.5)
        @test marginal_counts_NS(counts) == (N=Dict(0 => 2), S=Dict(2 => 1, 0 => 1))
        @test marginal_pmf_NS(counts) == (N=Dict(0 => 1.0), S=Dict(2 => 0.5, 0 => 0.5))
        @test reconstructed_counts_A([handcrafted, extinct_unsampled], 0.0) == Dict(1 => 1, 0 => 1)
        @test reconstructed_pmf_A([handcrafted, extinct_unsampled], 0.0) == Dict(1 => 0.5, 0 => 0.5)
        @test reconstructed_joint_counts_AS([handcrafted, extinct_unsampled], 0.5) == Dict((1, 1) => 1, (0, 0) => 1)
        @test reconstructed_joint_pmf_AS([handcrafted, extinct_unsampled], 0.5) == Dict((1, 1) => 0.5, (0, 0) => 0.5)
        @test empirical_retention_probability([handcrafted, extinct_unsampled], 0.0) == 0.5
        @test joint_counts_NS([handcrafted, extinct_unsampled], [0.0, 1.0]) == [
            Dict((1, 0) => 2),
            Dict((0, 2) => 1, (0, 0) => 1),
        ]

        birth_only = simulate_bd(MersenneTwister(1), ConstantRateBDParameters(1.0, 0.0, 0.0, 0.0), 0.5)
        @test birth_only isa BDEventLog
        @test all(==(Birth), birth_only.kind)
        @test issorted(birth_only.time)
        @test N_at(birth_only, 0.5) == birth_only.initial_lineages + length(birth_only)
        @test S_at(birth_only, 0.5) == 0

        serial_only = simulate_bd(MersenneTwister(2), ConstantRateBDParameters(1.0, 0.0, 10.0, 1.0), 10.0; apply_ρ₀=false)
        @test SerialSampling in serial_only.kind
        @test all(kind -> kind == Birth || kind == SerialSampling, serial_only.kind)
        @test N_at(serial_only, 10.0) >= 0
        @test S_at(serial_only, 10.0) == count(==(SerialSampling), serial_only.kind)

        contemp = simulate_bd(MersenneTwister(3), ConstantRateBDParameters(1.0, 0.0, 0.0, 0.0, 1.0), 0.0)
        @test length(contemp) == 1
        @test contemp.time == [0.0]
        @test contemp.kind == [SerialSampling]
        @test NS_at(contemp, 0.0) == (N=0, S=1)

        @test_throws ArgumentError simulate_bd(ConstantRateBDParameters(1.0, 0.0, 0.0, 0.0), -0.1)
        @test_throws ArgumentError simulate_bd(ConstantRateBDParameters(1.0, 0.0, 0.0, 0.0), 1.0; initial_lineages=-1)
        @test_throws ArgumentError NS_at(handcrafted, -0.1)
        @test_throws ArgumentError joint_pmf_NS(Dict{Tuple{Int,Int},Int}())
        @test_throws ArgumentError A_at(handcrafted, -0.1)
        @test_throws ArgumentError A_at(handcrafted, 0.8, 0.7)
        @test_throws ArgumentError A_at(handcrafted, 0.5, 1.1)
        @test_throws ArgumentError retained_lineages_at(handcrafted, 0.8, 0.7)
        @test_throws ArgumentError A_over_time(handcrafted, [0.1]; tk=1.1)
        @test_throws ArgumentError reconstructed_pmf_A(Dict{Int,Int}())
        @test_throws ArgumentError reconstructed_joint_pmf_AS(Dict{Tuple{Int,Int},Int}())
        @test_throws ArgumentError empirical_retention_probability([extinct_unsampled], 0.5)
    end

    @testset "multitype simulation foundation" begin
        pars_mt = MultitypeBDParameters(
            [0.0 1.0; 0.5 0.0],
            [0.1, 0.2],
            [0.3, 0.4],
            [0.0, 1.0],
            [0.0 0.7; 0.2 0.0],
            [0.0, 0.0],
        )
        @test length(pars_mt) == 2
        @test sprint(show, pars_mt) == "MultitypeBDParameters(K=2)"

        handcrafted_mt = MultitypeBDEventLog(
            [0.2, 0.3, 0.4, 0.5, 0.6],
            [2, 1, 2, 2, 1],
            [1, 0, 0, 0, 0],
            [MultitypeBirth, MultitypeTransition, MultitypeFossilizedSampling,
             MultitypeSerialSampling, MultitypeDeath],
            [1, 1, 2, 2, 2],
            [2, 2, 2, 2, 2],
            [1],
            1.0,
        )
        @test length(handcrafted_mt) == 5
        @test handcrafted_mt[1] == MultitypeBDEventRecord(0.2, 2, 1, MultitypeBirth, 1, 2)
        @test collect(record.kind for record in handcrafted_mt) == [
            MultitypeBirth,
            MultitypeTransition,
            MultitypeFossilizedSampling,
            MultitypeSerialSampling,
            MultitypeDeath,
        ]
        @test sprint(show, handcrafted_mt) == "MultitypeBDEventLog(5 events, K=2, initial_lineages=1, tmax=1.0)"
        @test validate_multitype_eventlog(handcrafted_mt)

        @test multitype_NS_at(handcrafted_mt, 0.0) == (N=[1, 0], S=[0, 0])
        @test multitype_NS_at(handcrafted_mt, 0.2) == (N=[1, 1], S=[0, 0])
        @test multitype_NS_at(handcrafted_mt, 0.35) == (N=[0, 2], S=[0, 0])
        @test multitype_NS_at(handcrafted_mt, 0.45) == (N=[0, 2], S=[0, 1])
        @test multitype_NS_at(handcrafted_mt, 1.0) == (N=[0, 0], S=[0, 2])
        @test multitype_N_at(handcrafted_mt, 0.35) == [0, 2]
        @test multitype_S_at(handcrafted_mt, 1.0) == [0, 2]
        @test multitype_N_over_time(handcrafted_mt, [0.0, 0.35, 1.0]) == [[1, 0], [0, 2], [0, 0]]
        @test multitype_S_over_time(handcrafted_mt, [0.0, 0.45, 1.0]) == [[0, 0], [0, 1], [0, 2]]
        @test multitype_mean_N([handcrafted_mt, handcrafted_mt], 0.35) == [0.0, 2.0]

        zero_mt = simulate_multitype_bd(
            MersenneTwister(11),
            MultitypeBDParameters(zeros(2, 2), zeros(2), zeros(2), zeros(2), zeros(2, 2), zeros(2)),
            1.0;
            initial_types=[1, 2],
        )
        @test isempty(zero_mt)
        @test multitype_N_at(zero_mt, 1.0) == [1, 1]
        @test multitype_S_at(zero_mt, 1.0) == [0, 0]
        @test validate_multitype_eventlog(zero_mt)

        transition_only = simulate_multitype_bd(
            MersenneTwister(12),
            MultitypeBDParameters(zeros(2, 2), zeros(2), zeros(2), zeros(2), [0.0 20.0; 0.0 0.0], zeros(2)),
            0.5;
            initial_types=[1],
        )
        @test all(==(MultitypeTransition), transition_only.kind)
        @test validate_multitype_eventlog(transition_only)
        @test sum(multitype_N_at(transition_only, 0.5)) == 1

        k1_pars = MultitypeBDParameters([1.0;;], [0.0], [0.0], [0.0], [0.0;;], [0.0])
        k1_log = simulate_multitype_bd(MersenneTwister(1), k1_pars, 0.5)
        @test all(==(MultitypeBirth), k1_log.kind)
        @test validate_multitype_eventlog(k1_log)
        @test multitype_N_at(k1_log, 0.5) == [1 + length(k1_log)]
        @test multitype_S_at(k1_log, 0.5) == [0]

        sampled_k1 = simulate_multitype_bd(
            MersenneTwister(3),
            MultitypeBDParameters([0.0;;], [0.0], [0.0], [1.0], [0.0;;], [1.0]),
            0.0,
        )
        @test sampled_k1.kind == [MultitypeSerialSampling]
        @test multitype_NS_at(sampled_k1, 0.0) == (N=[0], S=[1])

        bad_mt = MultitypeBDEventLog([0.1], [1], [0], [MultitypeDeath], [2], [2], [1], 1.0)
        @test_throws ArgumentError validate_multitype_eventlog(bad_mt)
        @test_throws ArgumentError MultitypeBDParameters(zeros(2, 2), zeros(1), zeros(1), zeros(1), zeros(2, 2))
        @test_throws ArgumentError MultitypeBDParameters([-1.0;;], [0.0], [0.0], [0.0], [0.0;;])
        @test_throws ArgumentError simulate_multitype_bd(k1_pars, 1.0; initial_types=[2])
        @test_throws ArgumentError multitype_NS_at(handcrafted_mt, -0.1)
        @test_throws ArgumentError multitype_mean_N(MultitypeBDEventLog[], 0.0)
    end

    @testset "multitype analytical backbone" begin
        analytical_mt = MultitypeBDParameters(
            [0.6 0.2; 0.1 0.4],
            [0.3, 0.5],
            [0.2, 0.1],
            [0.0, 0.8],
            [0.0 0.15; 0.05 0.0],
            [0.1, 0.25],
        )

        E0 = multitype_E(0.0, analytical_mt)
        @test E0 ≈ [0.9, 0.75]
        @test all(0 .<= multitype_E(1.0, analytical_mt) .<= 1)
        @test all(0 .<= multitype_E(2.0, analytical_mt) .<= 1)
        @test multitype_E_over_time([0.0, 0.5, 1.0], analytical_mt) == [
            multitype_E(0.0, analytical_mt),
            multitype_E(0.5, analytical_mt),
            multitype_E(1.0, analytical_mt),
        ]

        k1_analytical = MultitypeBDParameters([1.4;;], [0.6], [0.3], [0.7], [0.0;;], [0.2])
        @test only(multitype_E(0.0, k1_analytical)) ≈ E_constant(0.0, ConstantRateBDParameters(1.4, 0.6, 0.3, 0.0, 0.2))
        @test only(multitype_E(1.2, k1_analytical; steps_per_unit=1024)) ≈
              E_constant(1.2, ConstantRateBDParameters(1.4, 0.6, 0.3, 0.0, 0.2)) atol=2e-6

        no_observation = MultitypeBDParameters(
            [0.5 0.1; 0.2 0.4],
            [0.3, 0.7],
            zeros(2),
            zeros(2),
            [0.0 0.2; 0.1 0.0],
            zeros(2),
        )
        @test multitype_E(3.0, no_observation) ≈ [1.0, 1.0]

        no_birth = MultitypeBDParameters(zeros(2, 2), [0.4, 0.2], [0.6, 0.8], [0.0, 1.0], zeros(2, 2), [0.0, 0.0])
        E_no_birth = multitype_E(1.5, no_birth)
        @test all(multitype_E(2.0, no_birth) .<= multitype_E(1.0, no_birth) .+ 1e-8)
        @test E_no_birth[1] ≈ 0.4 / 1.0 + (1 - 0.4 / 1.0) * exp(-1.0 * 1.5) atol=1e-8
        @test E_no_birth[2] ≈ 0.2 / 1.0 + (1 - 0.2 / 1.0) * exp(-1.0 * 1.5) atol=1e-8

        death_only_with_present_sampling = MultitypeBDParameters(zeros(1, 1), [0.7], [0.0], [0.0], zeros(1, 1), [0.3])
        @test only(multitype_E(2.0, death_only_with_present_sampling)) ≈ 1 - 0.3 * exp(-0.7 * 2.0) atol=1e-8

        flow_no_birth = multitype_log_flow(1.25, no_birth)
        @test flow_no_birth ≈ [-1.0 * 1.25, -1.0 * 1.25] atol=1e-8
        @test multitype_flow(1.25, no_birth) ≈ exp.(flow_no_birth)
        @test multitype_log_flow(0.0, analytical_mt) == [0.0, 0.0]

        rng = MersenneTwister(20260417)
        sim_pars = MultitypeBDParameters(zeros(1, 1), [0.4], [0.6], [1.0], zeros(1, 1), [0.0])
        nsims = 2_000
        no_sample_count = 0
        for _ in 1:nsims
            log = simulate_multitype_bd(rng, sim_pars, 1.0; apply_ρ₀=true)
            no_sample_count += multitype_S_at(log, 1.0)[1] == 0
        end
        @test no_sample_count / nsims ≈ only(multitype_E(1.0, sim_pars)) atol=0.04

        @test_throws ArgumentError multitype_E(-0.1, analytical_mt)
        @test_throws ArgumentError multitype_E(1.0, analytical_mt; steps_per_unit=0)
        @test_throws ArgumentError multitype_E_over_time([0.0, Inf], analytical_mt)
        @test_throws ArgumentError multitype_log_flow(NaN, analytical_mt)
    end

    @testset "multitype fully colored likelihood" begin
        one_type_pars = MultitypeBDParameters([1.2;;], [0.4], [0.3], [0.5], [0.0;;], [0.8])
        one_type_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[MultitypeColoredSegment(1, 0.0, 1.0)],
            present_samples=[1],
        )
        @test validate_multitype_colored_tree(one_type_tree, one_type_pars)
        expected_one_type = log(0.8) + only(multitype_log_flow(1.0, one_type_pars))
        @test multitype_colored_loglikelihood(one_type_tree, one_type_pars) ≈ expected_one_type
        @test multitype_colored_likelihood(one_type_tree, one_type_pars) ≈ exp(expected_one_type)

        two_type_pars = MultitypeBDParameters(
            [0.5 0.7; 0.2 0.4],
            [0.2, 0.3],
            [0.6, 0.5],
            [0.25, 0.8],
            [0.0 0.9; 0.1 0.0],
            [0.4, 0.6],
        )
        birth_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[
                MultitypeColoredSegment(1, 0.5, 1.0),
                MultitypeColoredSegment(1, 0.0, 0.5),
                MultitypeColoredSegment(2, 0.0, 0.5),
            ],
            births=[MultitypeColoredBirth(0.5, 1, 2)],
            present_samples=[1, 2],
        )
        logflow_05 = multitype_log_flow(0.5, two_type_pars)
        logflow_10 = multitype_log_flow(1.0, two_type_pars)
        expected_birth = (logflow_10[1] - logflow_05[1]) + logflow_05[1] + logflow_05[2] +
                         log(two_type_pars.birth[1, 2]) + log(two_type_pars.ρ₀[1]) + log(two_type_pars.ρ₀[2])
        @test multitype_colored_loglikelihood(birth_tree, two_type_pars) ≈ expected_birth

        transition_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[
                MultitypeColoredSegment(1, 0.4, 1.0),
                MultitypeColoredSegment(2, 0.0, 0.4),
            ],
            transitions=[MultitypeColoredTransition(0.4, 1, 2)],
            present_samples=[2],
        )
        expected_transition = (logflow_10[1] - multitype_log_flow(0.4, two_type_pars)[1]) +
                              multitype_log_flow(0.4, two_type_pars)[2] +
                              log(two_type_pars.transition[1, 2]) + log(two_type_pars.ρ₀[2])
        @test multitype_colored_loglikelihood(transition_tree, two_type_pars) ≈ expected_transition

        hidden_birth_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[
                MultitypeColoredSegment(1, 0.4, 1.0),
                MultitypeColoredSegment(2, 0.0, 0.4),
            ],
            hidden_births=[MultitypeColoredHiddenBirth(0.4, 1, 2)],
            present_samples=[2],
        )
        E04 = multitype_E(0.4, two_type_pars)[1]
        expected_hidden_birth = (logflow_10[1] - multitype_log_flow(0.4, two_type_pars)[1]) +
                                multitype_log_flow(0.4, two_type_pars)[2] +
                                log(two_type_pars.birth[1, 2] * E04) + log(two_type_pars.ρ₀[2])
        @test multitype_colored_loglikelihood(hidden_birth_tree, two_type_pars) ≈ expected_hidden_birth
        @test multitype_colored_loglikelihood(hidden_birth_tree, two_type_pars) !=
              multitype_colored_loglikelihood(transition_tree, two_type_pars)

        sampling_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[
                MultitypeColoredSegment(1, 0.7, 1.0),
                MultitypeColoredSegment(1, 0.2, 0.7),
            ],
            terminal_samples=[MultitypeColoredSampling(0.2, 1)],
            ancestral_samples=[MultitypeColoredSampling(0.7, 1)],
        )
        E02 = multitype_E(0.2, two_type_pars)[1]
        lf02 = multitype_log_flow(0.2, two_type_pars)
        lf07 = multitype_log_flow(0.7, two_type_pars)
        expected_sampling = (logflow_10[1] - lf07[1]) + (lf07[1] - lf02[1]) +
                            log(two_type_pars.sampling[1] * (1 - two_type_pars.removal_probability[1])) +
                            log(two_type_pars.sampling[1] * (two_type_pars.removal_probability[1] +
                                (1 - two_type_pars.removal_probability[1]) * E02))
        @test multitype_colored_loglikelihood(sampling_tree, two_type_pars) ≈ expected_sampling

        higher_birth = MultitypeBDParameters(
            [0.5 1.4; 0.2 0.4],
            two_type_pars.death,
            two_type_pars.sampling,
            two_type_pars.removal_probability,
            two_type_pars.transition,
            two_type_pars.ρ₀,
        )
        @test multitype_colored_loglikelihood(birth_tree, higher_birth) >
              multitype_colored_loglikelihood(birth_tree, two_type_pars)

        bad_root = MultitypeColoredTree(1.0, 1; segments=[MultitypeColoredSegment(2, 0.0, 1.0)])
        @test_throws ArgumentError validate_multitype_colored_tree(bad_root, two_type_pars)
        @test_throws ArgumentError MultitypeColoredTree(-1.0, 1; segments=[MultitypeColoredSegment(1, 0.0, 1.0)]) |>
                                   tree -> validate_multitype_colored_tree(tree, one_type_pars)
        bad_birth = MultitypeColoredTree(
            1.0,
            1;
            segments=[MultitypeColoredSegment(1, 0.0, 1.0)],
            births=[MultitypeColoredBirth(0.5, 1, 2)],
        )
        @test_throws ArgumentError multitype_colored_loglikelihood(bad_birth, one_type_pars)
        bad_hidden_birth = MultitypeColoredTree(
            1.0,
            1;
            segments=[MultitypeColoredSegment(1, 0.0, 1.0)],
            hidden_births=[MultitypeColoredHiddenBirth(0.5, 1, 2)],
        )
        @test_throws ArgumentError multitype_colored_loglikelihood(bad_hidden_birth, one_type_pars)
        impossible_present = MultitypeColoredTree(
            1.0,
            1;
            segments=[MultitypeColoredSegment(1, 0.0, 1.0)],
            present_samples=[1],
        )
        no_present_sampling = MultitypeBDParameters([0.0;;], [0.1], [0.0], [0.0], [0.0;;], [0.0])
        @test_throws ArgumentError multitype_colored_loglikelihood(impossible_present, no_present_sampling)
    end

    @testset "uncoloured MTBD-2 likelihood" begin
        mtbd2_pars = UncolouredMTBD2ConstantParameters(
            [0.8 0.35; 0.25 0.7],
            [0.2, 0.3],
            [0.45, 0.55],
            [0.7, 0.4],
            [0.0 0.12; 0.08 0.0],
            [0.2, 0.3],
        )
        tree = tiny_tree()
        tip_states = Dict(3 => 1, 4 => 2)

        ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, tip_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8)
        @test isfinite(ll)
        @test likelihood_uncoloured_mtbd2(tree, mtbd2_pars, tip_states;
                                                     root_prior=[0.6, 0.4],
                                                     steps_per_unit=64,
                                                     min_steps=8) ≈ exp(ll)
        @test ll ≈ -4.404102999291537
        @test loglikelihood_uncoloured_mtbd2_known_tips(tree, mtbd2_pars, tip_states;
                                                        root_prior=[0.6, 0.4],
                                                        steps_per_unit=64,
                                                        min_steps=8) ≈ ll
        @test likelihood_uncoloured_mtbd2_known_tips(tree, mtbd2_pars, tip_states;
                                                     root_prior=[0.6, 0.4],
                                                     steps_per_unit=64,
                                                     min_steps=8) ≈ exp(ll)

        vector_tip_states = [0, 0, 1, 2]
        @test loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, vector_tip_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ ll
        @test loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => (1,), 4 => [2]);
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ ll

        unknown_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => missing, 4 => nothing);
                                                              root_prior=[0.6, 0.4],
                                                              steps_per_unit=64,
                                                              min_steps=8)
        @test isfinite(unknown_ll)
        @test unknown_ll >= ll
        @test loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => (1, 2), 4 => [true, true]);
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ unknown_ll

        mixed_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => 1, 4 => :);
                                                            root_prior=[0.6, 0.4],
                                                            steps_per_unit=64,
                                                            min_steps=8)
        @test isfinite(mixed_ll)
        @test ll <= mixed_ll <= unknown_ll

        swapped = Tree(
            [0.0, 0.6, 1.0, 1.4],
            [2, 4, 0, 0],
            [0, 3, 0, 0],
            [0, 1, 2, 2],
            [Root, Binary, SampledLeaf, SampledLeaf],
            [0, 0, 0, 0],
            [0, 0, 101, 102],
        )
        @test loglikelihood_uncoloured_mtbd2(swapped, mtbd2_pars, tip_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ ll
        @test loglikelihood_uncoloured_mtbd2(swapped, mtbd2_pars, Dict(3 => missing, 4 => nothing);
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ unknown_ll

        present_tip_tree = Tree(
            [0.0, 1.0, 1.0],
            [2, 0, 0],
            [3, 0, 0],
            [0, 1, 1],
            [Root, SampledLeaf, SampledLeaf],
            [0, 0, 0],
            [0, 101, 102],
        )
        present_pars = UncolouredMTBD2ConstantParameters(
            [0.9 0.1; 0.2 0.8],
            [0.1, 0.1],
            [0.3, 0.3],
            [1.0, 1.0],
            zeros(2, 2),
            [0.25, 0.75],
        )
        root1_ll = loglikelihood_uncoloured_mtbd2(present_tip_tree, present_pars, Dict(2 => 1, 3 => 2);
                                                             root_prior=[1.0, 0.0])
        root2_ll = loglikelihood_uncoloured_mtbd2(present_tip_tree, present_pars, Dict(2 => 1, 3 => 2);
                                                             root_prior=[0.0, 1.0])
        richer_present_pars = UncolouredMTBD2ConstantParameters(
            present_pars.birth,
            present_pars.death,
            present_pars.sampling,
            present_pars.removal_probability,
            present_pars.transition,
            [0.5, 0.9],
        )
        richer_present_ll = loglikelihood_uncoloured_mtbd2(present_tip_tree, richer_present_pars, Dict(2 => 1, 3 => 2);
                                                                      root_prior=[1.0, 0.0])
        @test isfinite(root1_ll)
        @test isfinite(root2_ll)
        @test root1_ll != root2_ll
        @test richer_present_ll > root1_ll

        sampled_unary_tree = Tree(
            [0.0, 0.4, 0.8, 1.0, 1.2],
            [2, 3, 4, 0, 0],
            [0, 5, 0, 0, 0],
            [0, 1, 2, 3, 2],
            [Root, Binary, SampledUnary, SampledLeaf, SampledLeaf],
            [0, 0, 0, 0, 0],
            [0, 0, 201, 202, 203],
        )
        sampled_unary_states = Dict(3 => 1, 4 => 2, 5 => 1)
        sampled_unary_ll = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, mtbd2_pars, sampled_unary_states;
                                                          root_prior=[0.6, 0.4],
                                                          steps_per_unit=64,
                                                          min_steps=8)
        @test isfinite(sampled_unary_ll)

        sampled_unary_unknown_ll = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, mtbd2_pars,
                                                                  Dict(3 => missing, 4 => nothing, 5 => :);
                                                                  root_prior=[0.6, 0.4],
                                                                  steps_per_unit=64,
                                                                  min_steps=8)
        sampled_unary_mixed_ll = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, mtbd2_pars,
                                                                Dict(3 => 1, 4 => missing, 5 => 1);
                                                                root_prior=[0.6, 0.4],
                                                                steps_per_unit=64,
                                                                min_steps=8)
        @test isfinite(sampled_unary_unknown_ll)
        @test isfinite(sampled_unary_mixed_ll)
        @test sampled_unary_ll <= sampled_unary_mixed_ll <= sampled_unary_unknown_ll

        sampled_unary_swapped = Tree(
            [0.0, 0.4, 0.8, 1.0, 1.2],
            [2, 5, 4, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 1, 2, 3, 2],
            [Root, Binary, SampledUnary, SampledLeaf, SampledLeaf],
            [0, 0, 0, 0, 0],
            [0, 0, 201, 202, 203],
        )
        @test loglikelihood_uncoloured_mtbd2(sampled_unary_swapped, mtbd2_pars, sampled_unary_states;
                                             root_prior=[0.6, 0.4],
                                             steps_per_unit=64,
                                             min_steps=8) ≈ sampled_unary_ll
        @test loglikelihood_uncoloured_mtbd2(sampled_unary_tree, mtbd2_pars, Dict(3 => [1], 4 => [false, true], 5 => (1,));
                                             root_prior=[0.6, 0.4],
                                             steps_per_unit=64,
                                             min_steps=8) ≈ sampled_unary_ll

        batch_trees = [tree, swapped, sampled_unary_tree]
        batch_observations = [
            tip_states,
            Dict(3 => missing, 4 => nothing),
            Dict(3 => 1, 4 => missing, 5 => 1),
        ]
        repeated_batch_ll = [
            loglikelihood_uncoloured_mtbd2(batch_trees[i], mtbd2_pars, batch_observations[i];
                                           root_prior=[0.6, 0.4],
                                           steps_per_unit=64,
                                           min_steps=8)
            for i in eachindex(batch_trees)
        ]
        batch_ll = loglikelihoods_uncoloured_mtbd2(batch_trees, mtbd2_pars, batch_observations;
                                                   root_prior=[0.6, 0.4],
                                                   steps_per_unit=64,
                                                   min_steps=8)
        @test batch_ll ≈ repeated_batch_ll
        @test likelihoods_uncoloured_mtbd2(batch_trees, mtbd2_pars, batch_observations;
                                           root_prior=[0.6, 0.4],
                                           steps_per_unit=64,
                                           min_steps=8) ≈ exp.(batch_ll)
        @test total_loglikelihood_uncoloured_mtbd2(batch_trees, mtbd2_pars, batch_observations;
                                                   root_prior=[0.6, 0.4],
                                                   steps_per_unit=64,
                                                   min_steps=8) ≈ sum(batch_ll)
        batch_score = score_uncoloured_mtbd2(batch_trees, mtbd2_pars, batch_observations;
                                             root_prior=[0.6, 0.4],
                                             steps_per_unit=64,
                                             min_steps=8)
        @test batch_score.per_tree_loglikelihood ≈ batch_ll
        @test batch_score.total_loglikelihood ≈ sum(batch_ll)
        @test batch_score.mean_loglikelihood ≈ sum(batch_ll) / length(batch_ll)
        @test batch_score.n_scored == 3
        @test_throws ArgumentError loglikelihoods_uncoloured_mtbd2(batch_trees, mtbd2_pars, batch_observations[1:2])

        θ = uncoloured_mtbd2_parameter_vector(mtbd2_pars)
        @test length(θ) == length(UNCOLOURED_MTBD2_PARAMETER_ORDER) == 16
        @test θ == [
            mtbd2_pars.birth[1, 1], mtbd2_pars.birth[1, 2], mtbd2_pars.birth[2, 1], mtbd2_pars.birth[2, 2],
            mtbd2_pars.death[1], mtbd2_pars.death[2],
            mtbd2_pars.sampling[1], mtbd2_pars.sampling[2],
            mtbd2_pars.removal_probability[1], mtbd2_pars.removal_probability[2],
            mtbd2_pars.transition[1, 1], mtbd2_pars.transition[1, 2], mtbd2_pars.transition[2, 1], mtbd2_pars.transition[2, 2],
            mtbd2_pars.ρ₀[1], mtbd2_pars.ρ₀[2],
        ]
        roundtrip_pars = uncoloured_mtbd2_parameters_from_vector(θ)
        @test roundtrip_pars.birth == mtbd2_pars.birth
        @test roundtrip_pars.death == mtbd2_pars.death
        @test roundtrip_pars.sampling == mtbd2_pars.sampling
        @test roundtrip_pars.removal_probability == mtbd2_pars.removal_probability
        @test roundtrip_pars.transition == mtbd2_pars.transition
        @test roundtrip_pars.ρ₀ == mtbd2_pars.ρ₀

        all_free_spec = UncolouredMTBD2ParameterSpec(mtbd2_pars)
        @test free_parameter_vector(all_free_spec) == θ
        @test free_parameter_vector(mtbd2_pars, all_free_spec) == θ
        all_free_rebuilt = uncoloured_mtbd2_parameters_from_free_vector(θ, all_free_spec)
        @test uncoloured_mtbd2_parameter_vector(all_free_rebuilt) == θ

        partial_spec = UncolouredMTBD2ParameterSpec(
            mtbd2_pars;
            birth=[true false; false true],
            death=[false, true],
            sampling=[true, false],
            removal_probability=[false, false],
            transition=[false true; true false],
            ρ₀=[true, false],
        )
        partial_free = free_parameter_vector(mtbd2_pars, partial_spec)
        @test partial_free == [
            mtbd2_pars.birth[1, 1],
            mtbd2_pars.birth[2, 2],
            mtbd2_pars.death[2],
            mtbd2_pars.sampling[1],
            mtbd2_pars.transition[1, 2],
            mtbd2_pars.transition[2, 1],
            mtbd2_pars.ρ₀[1],
        ]
        changed_free = partial_free .+ [0.1, 0.2, 0.03, 0.04, 0.01, 0.02, -0.05]
        changed_pars = uncoloured_mtbd2_parameters_from_free_vector(changed_free, partial_spec)
        @test changed_pars.birth[1, 1] == changed_free[1]
        @test changed_pars.birth[1, 2] == mtbd2_pars.birth[1, 2]
        @test changed_pars.birth[2, 1] == mtbd2_pars.birth[2, 1]
        @test changed_pars.birth[2, 2] == changed_free[2]
        @test changed_pars.death[1] == mtbd2_pars.death[1]
        @test changed_pars.death[2] == changed_free[3]
        @test changed_pars.sampling[1] == changed_free[4]
        @test changed_pars.sampling[2] == mtbd2_pars.sampling[2]
        @test changed_pars.transition[1, 2] == changed_free[5]
        @test changed_pars.transition[2, 1] == changed_free[6]
        @test changed_pars.ρ₀[1] == changed_free[7]
        @test changed_pars.ρ₀[2] == mtbd2_pars.ρ₀[2]

        fixed_spec = UncolouredMTBD2ParameterSpec(mtbd2_pars; birth=falses(2, 2), death=falses(2),
                                                  sampling=falses(2), removal_probability=falses(2),
                                                  transition=falses(2, 2), ρ₀=falses(2))
        @test isempty(free_parameter_vector(fixed_spec))
        @test uncoloured_mtbd2_parameter_vector(uncoloured_mtbd2_parameters_from_free_vector(Float64[], fixed_spec)) == θ

        @test loglikelihood_uncoloured_mtbd2_from_free(θ, tree, all_free_spec, tip_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ ll
        @test loglikelihood_uncoloured_mtbd2_from_free(θ, sampled_unary_tree, all_free_spec, sampled_unary_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8) ≈ sampled_unary_ll
        @test total_loglikelihood_uncoloured_mtbd2_from_free(θ, batch_trees, all_free_spec, batch_observations;
                                                             root_prior=[0.6, 0.4],
                                                             steps_per_unit=64,
                                                             min_steps=8) ≈ sum(batch_ll)
        @test loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, tip_states;
                                             root_prior=[0.6, 0.4],
                                             steps_per_unit=64,
                                             min_steps=8) ≈ ll

        @test_throws ArgumentError uncoloured_mtbd2_parameters_from_vector(θ[1:15])
        @test_throws ArgumentError uncoloured_mtbd2_parameters_from_vector(vcat(-0.1, θ[2:end]))
        @test_throws ArgumentError UncolouredMTBD2ParameterSpec(mtbd2_pars; birth=trues(3, 2))
        @test_throws ArgumentError UncolouredMTBD2ParameterSpec(mtbd2_pars; death=trues(3))
        @test_throws ArgumentError uncoloured_mtbd2_parameters_from_free_vector(partial_free[1:6], partial_spec)

        mle_spec = UncolouredMTBD2ParameterSpec(
            mtbd2_pars;
            birth=falses(2, 2),
            death=falses(2),
            sampling=[true, false],
            removal_probability=falses(2),
            transition=falses(2, 2),
            ρ₀=falses(2),
        )
        θ0_mle = free_parameter_vector(mtbd2_pars, mle_spec)
        initial_single_nll = -loglikelihood_uncoloured_mtbd2_from_free(θ0_mle, tree, mle_spec, tip_states;
                                                                       root_prior=[0.6, 0.4],
                                                                       steps_per_unit=64,
                                                                       min_steps=8)
        single_fit = fit_uncoloured_mtbd2_mle(tree, θ0_mle, mle_spec, tip_states;
                                              root_prior=[0.6, 0.4],
                                              steps_per_unit=64,
                                              min_steps=8,
                                              lower=[1e-6],
                                              upper=[2.0],
                                              initial_step=0.05,
                                              tolerance=1e-4,
                                              maxiter=100)
        @test length(single_fit.θ_free_hat) == 1
        @test single_fit.params_hat isa UncolouredMTBD2ConstantParameters
        @test isfinite(single_fit.maximum_loglikelihood)
        @test isfinite(single_fit.minimum_negloglikelihood)
        @test single_fit.minimum_negloglikelihood ≈ -single_fit.maximum_loglikelihood
        @test single_fit.initial_negloglikelihood ≈ initial_single_nll
        @test single_fit.minimum_negloglikelihood <= initial_single_nll + 1e-8
        @test single_fit.spec === mle_spec
        @test haskey(single_fit.optimizer_summary, :minimizer)

        single_fit_from_params = fit_uncoloured_mtbd2_mle(tree, mtbd2_pars, mle_spec, tip_states;
                                                         root_prior=[0.6, 0.4],
                                                         steps_per_unit=64,
                                                         min_steps=8,
                                                         lower=[1e-6],
                                                         upper=[2.0],
                                                         initial_step=0.05,
                                                         tolerance=1e-4,
                                                         maxiter=100)
        @test single_fit_from_params.initial_negloglikelihood ≈ single_fit.initial_negloglikelihood
        @test single_fit_from_params.minimum_negloglikelihood ≈ single_fit.minimum_negloglikelihood

        batch_fit = fit_uncoloured_mtbd2_mle(batch_trees, mtbd2_pars, mle_spec, batch_observations;
                                            root_prior=[0.6, 0.4],
                                            steps_per_unit=64,
                                            min_steps=8,
                                            lower=[1e-6],
                                            upper=[2.0],
                                            initial_step=0.05,
                                            tolerance=1e-4,
                                            maxiter=100)
        initial_batch_nll = -total_loglikelihood_uncoloured_mtbd2_from_free(θ0_mle, batch_trees, mle_spec, batch_observations;
                                                                            root_prior=[0.6, 0.4],
                                                                            steps_per_unit=64,
                                                                            min_steps=8)
        @test isfinite(batch_fit.maximum_loglikelihood)
        @test batch_fit.minimum_negloglikelihood ≈ -batch_fit.maximum_loglikelihood
        @test batch_fit.initial_negloglikelihood ≈ initial_batch_nll
        @test batch_fit.minimum_negloglikelihood <= initial_batch_nll + 1e-8

        @test_throws ArgumentError fit_uncoloured_mtbd2_mle(tree, Float64[], fixed_spec, tip_states)
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle(Tree[], θ0_mle, mle_spec, Dict[])
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle(batch_trees, θ0_mle, mle_spec, batch_observations[1:2])
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle(tree, Float64[], mle_spec, tip_states)
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle(tree, θ0_mle, mle_spec, tip_states; lower=[0.0, 0.0])

        transform_spec = UncolouredMTBD2ParameterSpec(
            mtbd2_pars;
            birth=[true false; false false],
            death=[false, true],
            sampling=[true, false],
            removal_probability=[true, false],
            transition=[false true; false false],
            ρ₀=[true, false],
        )
        θ_transform = free_parameter_vector(mtbd2_pars, transform_spec)
        η_transform = uncoloured_mtbd2_unconstrained_from_free(θ_transform, transform_spec)
        @test uncoloured_mtbd2_free_from_unconstrained(η_transform, transform_spec) ≈ θ_transform
        @test uncoloured_mtbd2_unconstrained_from_free(free_parameter_vector(mtbd2_pars, transform_spec), transform_spec) ≈ η_transform
        prob_spec = UncolouredMTBD2ParameterSpec(
            mtbd2_pars;
            birth=falses(2, 2),
            death=falses(2),
            sampling=falses(2),
            removal_probability=[true, false],
            transition=falses(2, 2),
            ρ₀=[true, false],
        )
        prob_free = free_parameter_vector(mtbd2_pars, prob_spec)
        prob_eta = uncoloured_mtbd2_unconstrained_from_free(prob_free, prob_spec)
        @test prob_eta ≈ log.(prob_free ./ (1 .- prob_free))
        @test uncoloured_mtbd2_free_from_unconstrained(prob_eta, prob_spec) ≈ prob_free

        @test loglikelihood_uncoloured_mtbd2_from_unconstrained(η_transform, tree, transform_spec, tip_states;
                                                                root_prior=[0.6, 0.4],
                                                                steps_per_unit=64,
                                                                min_steps=8) ≈
              loglikelihood_uncoloured_mtbd2_from_free(θ_transform, tree, transform_spec, tip_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8)
        @test loglikelihood_uncoloured_mtbd2_from_unconstrained(η_transform, sampled_unary_tree, transform_spec, sampled_unary_states;
                                                                root_prior=[0.6, 0.4],
                                                                steps_per_unit=64,
                                                                min_steps=8) ≈
              loglikelihood_uncoloured_mtbd2_from_free(θ_transform, sampled_unary_tree, transform_spec, sampled_unary_states;
                                                       root_prior=[0.6, 0.4],
                                                       steps_per_unit=64,
                                                       min_steps=8)
        @test total_loglikelihood_uncoloured_mtbd2_from_unconstrained(η_transform, batch_trees, transform_spec, batch_observations;
                                                                      root_prior=[0.6, 0.4],
                                                                      steps_per_unit=64,
                                                                      min_steps=8) ≈
              total_loglikelihood_uncoloured_mtbd2_from_free(θ_transform, batch_trees, transform_spec, batch_observations;
                                                             root_prior=[0.6, 0.4],
                                                             steps_per_unit=64,
                                                             min_steps=8)

        transformed_fit = fit_uncoloured_mtbd2_mle_transformed(tree, θ0_mle, mle_spec, tip_states;
                                                              root_prior=[0.6, 0.4],
                                                              steps_per_unit=64,
                                                              min_steps=8,
                                                              initial_step=0.05,
                                                              tolerance=1e-4,
                                                              maxiter=100)
        @test length(transformed_fit.η_free_hat) == length(transformed_fit.θ_free_hat) == 1
        @test transformed_fit.params_hat isa UncolouredMTBD2ConstantParameters
        @test transformed_fit.θ_free_hat ≈ free_parameter_vector(transformed_fit.params_hat, mle_spec)
        @test transformed_fit.minimum_negloglikelihood ≈ -transformed_fit.maximum_loglikelihood
        @test transformed_fit.minimum_negloglikelihood <= transformed_fit.initial_negloglikelihood + 1e-8
        @test transformed_fit.spec === mle_spec

        transformed_fit_from_eta = fit_uncoloured_mtbd2_mle_transformed(tree, log.(θ0_mle), mle_spec, tip_states;
                                                                        init_is_unconstrained=true,
                                                                        root_prior=[0.6, 0.4],
                                                                        steps_per_unit=64,
                                                                        min_steps=8,
                                                                        initial_step=0.05,
                                                                        tolerance=1e-4,
                                                                        maxiter=100)
        @test transformed_fit_from_eta.initial_negloglikelihood ≈ transformed_fit.initial_negloglikelihood

        transformed_batch_fit = fit_uncoloured_mtbd2_mle_transformed(batch_trees, mtbd2_pars, mle_spec, batch_observations;
                                                                     root_prior=[0.6, 0.4],
                                                                     steps_per_unit=64,
                                                                     min_steps=8,
                                                                     initial_step=0.05,
                                                                     tolerance=1e-4,
                                                                     maxiter=100)
        @test isfinite(transformed_batch_fit.maximum_loglikelihood)
        @test transformed_batch_fit.minimum_negloglikelihood <= transformed_batch_fit.initial_negloglikelihood + 1e-8

        @test_throws ArgumentError uncoloured_mtbd2_unconstrained_from_free([0.0], mle_spec)
        @test_throws ArgumentError uncoloured_mtbd2_unconstrained_from_free([1.0], prob_spec)
        @test_throws ArgumentError uncoloured_mtbd2_free_from_unconstrained(Float64[], mle_spec)
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle_transformed(tree, Float64[], fixed_spec, tip_states)
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle_transformed(tree, mtbd2_pars, mle_spec, tip_states; init_is_unconstrained=true)
        @test_throws ArgumentError fit_uncoloured_mtbd2_mle_transformed(batch_trees, θ0_mle, mle_spec, batch_observations[1:2])

        superspreader_pars = UncolouredMTBD2SuperspreaderParameters(
            1.8,
            0.2,
            6.0,
            [0.15, 0.25],
            [0.5, 0.7],
            [0.6, 0.4],
            [0.1, 0.2],
        )
        native_from_superspreader = uncoloured_mtbd2_native_parameters(superspreader_pars)
        q = superspreader_pars.superspreader_fraction
        ptypes = [1 - q, q]
        τ = [1.0, superspreader_pars.relative_transmissibility]
        δ1 = superspreader_pars.death[1] + superspreader_pars.sampling[1] * superspreader_pars.removal_probability[1]
        δ2 = superspreader_pars.death[2] + superspreader_pars.sampling[2] * superspreader_pars.removal_probability[2]
        c = superspreader_pars.total_R0 / (ptypes[1] * τ[1] + ptypes[2] * τ[2])
        λ1 = c * τ[1] * δ1
        λ2 = c * τ[2] * δ2
        @test native_from_superspreader.birth ≈ [λ1 * ptypes[1] λ1 * ptypes[2];
                                                 λ2 * ptypes[1] λ2 * ptypes[2]]
        @test native_from_superspreader.death == superspreader_pars.death
        @test native_from_superspreader.sampling == superspreader_pars.sampling
        @test native_from_superspreader.removal_probability == superspreader_pars.removal_probability
        @test native_from_superspreader.transition == zeros(2, 2)
        @test native_from_superspreader.ρ₀ == superspreader_pars.ρ₀
        @test sum(ptypes[i] * (sum(native_from_superspreader.birth[i, :]) / (i == 1 ? δ1 : δ2)) for i in 1:2) ≈
              superspreader_pars.total_R0
        @test sum(native_from_superspreader.birth[2, :]) / δ2 ≈
              superspreader_pars.relative_transmissibility * sum(native_from_superspreader.birth[1, :]) / δ1

        superspreader_vector = uncoloured_mtbd2_superspreader_parameter_vector(superspreader_pars)
        @test length(superspreader_vector) == length(UNCOLOURED_MTBD2_SUPERSPREADER_PARAMETER_ORDER) == 11
        superspreader_roundtrip = uncoloured_mtbd2_superspreader_parameters_from_vector(superspreader_vector)
        @test uncoloured_mtbd2_superspreader_parameter_vector(superspreader_roundtrip) == superspreader_vector

        @test loglikelihood_uncoloured_mtbd2_superspreader(tree, superspreader_pars, tip_states;
                                                           root_prior=[0.6, 0.4],
                                                           steps_per_unit=64,
                                                           min_steps=8) ≈
              loglikelihood_uncoloured_mtbd2(tree, native_from_superspreader, tip_states;
                                             root_prior=[0.6, 0.4],
                                             steps_per_unit=64,
                                             min_steps=8)
        @test likelihood_uncoloured_mtbd2_superspreader(tree, superspreader_pars, tip_states;
                                                        root_prior=[0.6, 0.4],
                                                        steps_per_unit=64,
                                                        min_steps=8) ≈
              exp(loglikelihood_uncoloured_mtbd2(tree, native_from_superspreader, tip_states;
                                                 root_prior=[0.6, 0.4],
                                                 steps_per_unit=64,
                                                 min_steps=8))
        @test total_loglikelihood_uncoloured_mtbd2_superspreader(batch_trees, superspreader_pars, batch_observations;
                                                                 root_prior=[0.6, 0.4],
                                                                 steps_per_unit=64,
                                                                 min_steps=8) ≈
              total_loglikelihood_uncoloured_mtbd2(batch_trees, native_from_superspreader, batch_observations;
                                                   root_prior=[0.6, 0.4],
                                                   steps_per_unit=64,
                                                   min_steps=8)

        @test_throws ArgumentError UncolouredMTBD2SuperspreaderParameters(0.0, 0.2, 6.0, [0.15, 0.25], [0.5, 0.7], [0.6, 0.4], [0.1, 0.2])
        @test_throws ArgumentError UncolouredMTBD2SuperspreaderParameters(1.8, 0.0, 6.0, [0.15, 0.25], [0.5, 0.7], [0.6, 0.4], [0.1, 0.2])
        @test_throws ArgumentError UncolouredMTBD2SuperspreaderParameters(1.8, 0.2, 0.0, [0.15, 0.25], [0.5, 0.7], [0.6, 0.4], [0.1, 0.2])
        @test_throws ArgumentError UncolouredMTBD2SuperspreaderParameters(1.8, 0.2, 6.0, [0.0, 0.25], [0.0, 0.7], [0.0, 0.4], [0.1, 0.2])
        @test_throws ArgumentError uncoloured_mtbd2_superspreader_parameters_from_vector(superspreader_vector[1:10])

        superspreader_roundtrip2 = uncoloured_mtbd2_superspreader_parameters_from_vector(
            uncoloured_mtbd2_superspreader_parameter_vector(superspreader_pars),
        )
        @test superspreader_roundtrip2.total_R0 == superspreader_pars.total_R0
        @test superspreader_roundtrip2.superspreader_fraction == superspreader_pars.superspreader_fraction
        @test superspreader_roundtrip2.relative_transmissibility == superspreader_pars.relative_transmissibility
        @test superspreader_roundtrip2.death == superspreader_pars.death
        @test superspreader_roundtrip2.sampling == superspreader_pars.sampling
        @test superspreader_roundtrip2.removal_probability == superspreader_pars.removal_probability
        @test superspreader_roundtrip2.ρ₀ == superspreader_pars.ρ₀

        superspreader_spec = UncolouredMTBD2SuperspreaderSpec(
            superspreader_pars;
            total_R0=true,
            superspreader_fraction=false,
            relative_transmissibility=true,
            death=[true, false],
            sampling=[false, true],
            removal_probability=[true, false],
            ρ₀=[false, true],
        )
        θ_super_free = free_parameter_vector(superspreader_pars, superspreader_spec)
        @test θ_super_free == [
            superspreader_pars.total_R0,
            superspreader_pars.relative_transmissibility,
            superspreader_pars.death[1],
            superspreader_pars.sampling[2],
            superspreader_pars.removal_probability[1],
            superspreader_pars.ρ₀[2],
        ]
        superspreader_rebuilt = uncoloured_mtbd2_superspreader_parameters_from_free_vector(
            θ_super_free, superspreader_spec,
        )
        @test uncoloured_mtbd2_superspreader_parameter_vector(superspreader_rebuilt) == superspreader_vector
        θ_super_changed = copy(θ_super_free)
        θ_super_changed[1] = 2.1
        θ_super_changed[2] = 4.0
        superspreader_changed = uncoloured_mtbd2_superspreader_parameters_from_free_vector(
            θ_super_changed, superspreader_spec,
        )
        @test superspreader_changed.total_R0 == 2.1
        @test superspreader_changed.superspreader_fraction == superspreader_pars.superspreader_fraction
        @test superspreader_changed.relative_transmissibility == 4.0
        @test superspreader_changed.death[2] == superspreader_pars.death[2]
        @test_throws ArgumentError UncolouredMTBD2SuperspreaderSpec(superspreader_pars; death=[true])
        @test_throws ArgumentError uncoloured_mtbd2_superspreader_parameters_from_free_vector(θ_super_free[1:5], superspreader_spec)

        η_super_free = uncoloured_mtbd2_superspreader_unconstrained_from_free(θ_super_free, superspreader_spec)
        @test uncoloured_mtbd2_superspreader_free_from_unconstrained(η_super_free, superspreader_spec) ≈ θ_super_free
        @test_throws ArgumentError uncoloured_mtbd2_superspreader_unconstrained_from_free([0.0], UncolouredMTBD2SuperspreaderSpec(superspreader_pars; total_R0=true, superspreader_fraction=false, relative_transmissibility=false, death=falses(2), sampling=falses(2), removal_probability=falses(2), ρ₀=falses(2)))

        @test loglikelihood_uncoloured_mtbd2_superspreader_from_free(θ_super_free, tree, superspreader_spec, tip_states;
                                                                     root_prior=[0.6, 0.4],
                                                                     steps_per_unit=64,
                                                                     min_steps=8) ≈
              loglikelihood_uncoloured_mtbd2(tree, native_from_superspreader, tip_states;
                                             root_prior=[0.6, 0.4],
                                             steps_per_unit=64,
                                             min_steps=8)
        @test total_loglikelihood_uncoloured_mtbd2_superspreader_from_free(θ_super_free, batch_trees, superspreader_spec, batch_observations;
                                                                           root_prior=[0.6, 0.4],
                                                                           steps_per_unit=64,
                                                                           min_steps=8) ≈
              total_loglikelihood_uncoloured_mtbd2(batch_trees, native_from_superspreader, batch_observations;
                                                   root_prior=[0.6, 0.4],
                                                   steps_per_unit=64,
                                                   min_steps=8)
        @test loglikelihood_uncoloured_mtbd2_superspreader_from_unconstrained(η_super_free, tree, superspreader_spec, tip_states;
                                                                              root_prior=[0.6, 0.4],
                                                                              steps_per_unit=64,
                                                                              min_steps=8) ≈
              loglikelihood_uncoloured_mtbd2_superspreader_from_free(θ_super_free, tree, superspreader_spec, tip_states;
                                                                     root_prior=[0.6, 0.4],
                                                                     steps_per_unit=64,
                                                                     min_steps=8)
        @test total_loglikelihood_uncoloured_mtbd2_superspreader_from_unconstrained(η_super_free, batch_trees, superspreader_spec, batch_observations;
                                                                                    root_prior=[0.6, 0.4],
                                                                                    steps_per_unit=64,
                                                                                    min_steps=8) ≈
              total_loglikelihood_uncoloured_mtbd2_superspreader_from_free(θ_super_free, batch_trees, superspreader_spec, batch_observations;
                                                                           root_prior=[0.6, 0.4],
                                                                           steps_per_unit=64,
                                                                           min_steps=8)

        superspreader_mle_spec = UncolouredMTBD2SuperspreaderSpec(
            superspreader_pars;
            total_R0=true,
            superspreader_fraction=false,
            relative_transmissibility=true,
            death=falses(2),
            sampling=falses(2),
            removal_probability=falses(2),
            ρ₀=falses(2),
        )
        θ_super_mle0 = free_parameter_vector(superspreader_pars, superspreader_mle_spec)
        η_super_mle0 = uncoloured_mtbd2_superspreader_unconstrained_from_free(θ_super_mle0, superspreader_mle_spec)
        initial_super_nll = -total_loglikelihood_uncoloured_mtbd2_superspreader_from_unconstrained(
            η_super_mle0, batch_trees, superspreader_mle_spec, batch_observations;
            root_prior=[0.6, 0.4], steps_per_unit=64, min_steps=8,
        )
        superspreader_fit = fit_uncoloured_mtbd2_superspreader_mle(
            batch_trees, superspreader_pars, superspreader_mle_spec, batch_observations;
            root_prior=[0.6, 0.4], steps_per_unit=64, min_steps=8,
            initial_step=0.02, tolerance=1e-4, maxiter=20,
        )
        @test isfinite(superspreader_fit.maximum_loglikelihood)
        @test superspreader_fit.minimum_negloglikelihood <= initial_super_nll + 1e-8
        @test superspreader_fit.initial_negloglikelihood ≈ initial_super_nll
        @test superspreader_fit.θ_free_hat ≈ free_parameter_vector(superspreader_fit.superspreader_params_hat, superspreader_mle_spec)
        @test uncoloured_mtbd2_parameter_vector(superspreader_fit.params_hat) ≈
              uncoloured_mtbd2_parameter_vector(uncoloured_mtbd2_native_parameters(superspreader_fit.superspreader_params_hat))
        superspreader_fit_from_η = fit_uncoloured_mtbd2_superspreader_mle(
            tree, η_super_mle0, superspreader_mle_spec, tip_states;
            init_is_unconstrained=true, root_prior=[0.6, 0.4],
            steps_per_unit=64, min_steps=8, initial_step=0.02,
            tolerance=1e-4, maxiter=5,
        )
        @test isfinite(superspreader_fit_from_η.minimum_negloglikelihood)
        no_free_superspreader_spec = UncolouredMTBD2SuperspreaderSpec(
            superspreader_pars;
            total_R0=false,
            superspreader_fraction=false,
            relative_transmissibility=false,
            death=falses(2),
            sampling=falses(2),
            removal_probability=falses(2),
            ρ₀=falses(2),
        )
        @test_throws ArgumentError fit_uncoloured_mtbd2_superspreader_mle(tree, superspreader_pars, no_free_superspreader_spec, tip_states)

        # Packet-12 diagnostic caveat: in the zero-transition superspreader map,
        # unknown sampled-node states can make superspreader coordinates weakly
        # identified. These checks are qualitative slice diagnostics, not formal
        # identifiability claims.
        function superspreader_with(base; total_R0=base.total_R0,
                                    superspreader_fraction=base.superspreader_fraction,
                                    relative_transmissibility=base.relative_transmissibility)
            return UncolouredMTBD2SuperspreaderParameters(
                total_R0,
                superspreader_fraction,
                relative_transmissibility,
                base.death,
                base.sampling,
                base.removal_probability,
                base.ρ₀,
            )
        end
        function superspreader_slice(grid, coordinate::Symbol, observations)
            return [
                total_loglikelihood_uncoloured_mtbd2_superspreader(
                    batch_trees,
                    coordinate === :total_R0 ? superspreader_with(superspreader_pars; total_R0=x) :
                    coordinate === :superspreader_fraction ? superspreader_with(superspreader_pars; superspreader_fraction=x) :
                    coordinate === :relative_transmissibility ? superspreader_with(superspreader_pars; relative_transmissibility=x) :
                    error("unexpected coordinate"),
                    observations;
                    root_prior=[0.6, 0.4],
                    steps_per_unit=64,
                    min_steps=8,
                )
                for x in grid
            ]
        end
        diagnostic_known = [
            Dict(3 => 1, 4 => 2),
            Dict(3 => 2, 4 => 1),
            Dict(3 => 1, 4 => 2, 5 => 1),
        ]
        diagnostic_unknown = [
            Dict(3 => missing, 4 => missing),
            Dict(3 => missing, 4 => missing),
            Dict(3 => missing, 4 => missing, 5 => missing),
        ]
        diagnostic_mixed = [
            Dict(3 => 1, 4 => missing),
            Dict(3 => missing, 4 => 1),
            Dict(3 => 1, 4 => missing, 5 => 1),
        ]
        R0_grid = collect(0.8:0.25:2.8)
        q_grid = collect(0.05:0.05:0.55)
        rel_grid = collect(1.0:1.0:10.0)
        for (grid, coordinate) in ((R0_grid, :total_R0),
                                   (q_grid, :superspreader_fraction),
                                   (rel_grid, :relative_transmissibility))
            known_values = superspreader_slice(grid, coordinate, diagnostic_known)
            unknown_values = superspreader_slice(grid, coordinate, diagnostic_unknown)
            mixed_values = superspreader_slice(grid, coordinate, diagnostic_mixed)
            @test all(isfinite, known_values)
            @test all(isfinite, unknown_values)
            @test all(isfinite, mixed_values)
            @test maximum(known_values) - minimum(known_values) >=
                  maximum(unknown_values) - minimum(unknown_values) - 1e-8
        end
        unknown_R0_values = superspreader_slice(R0_grid, :total_R0, diagnostic_unknown)
        @test 1 < argmax(unknown_R0_values) < length(unknown_R0_values)
        @test maximum(unknown_R0_values) - minimum(unknown_R0_values) > 0.25

        swap_mtbd2_pars(pars) = UncolouredMTBD2ConstantParameters(
            pars.birth[[2, 1], [2, 1]],
            pars.death[[2, 1]],
            pars.sampling[[2, 1]],
            pars.removal_probability[[2, 1]],
            pars.transition[[2, 1], [2, 1]],
            pars.ρ₀[[2, 1]],
        )
        swap_mtbd2_obs(obs::Integer) = 3 - obs
        swap_mtbd2_obs(::Missing) = missing
        swap_mtbd2_obs(::Nothing) = nothing
        swap_mtbd2_obs(::Colon) = (:)
        swap_mtbd2_obs(obs::Tuple) = tuple((swap_mtbd2_obs(x) for x in obs)...)
        swap_mtbd2_obs(obs::AbstractVector{Bool}) = reverse(obs)
        swap_mtbd2_obs(obs::AbstractVector{<:Integer}) = [swap_mtbd2_obs(x) for x in obs]
        swap_mtbd2_observations(obs::AbstractDict) = Dict(k => swap_mtbd2_obs(v) for (k, v) in obs)

        swapped_pars = swap_mtbd2_pars(mtbd2_pars)
        symmetry_obs = Dict(3 => 1, 4 => (1, 2))
        symmetry_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, symmetry_obs;
                                                     root_prior=[0.65, 0.35],
                                                     steps_per_unit=64,
                                                     min_steps=8)
        swapped_symmetry_ll = loglikelihood_uncoloured_mtbd2(tree, swapped_pars, swap_mtbd2_observations(symmetry_obs);
                                                             root_prior=[0.35, 0.65],
                                                             steps_per_unit=64,
                                                             min_steps=8)
        @test swapped_symmetry_ll ≈ symmetry_ll

        sampled_unary_symmetry_ll = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, mtbd2_pars,
                                                                   Dict(3 => 1, 4 => [true, true], 5 => 2);
                                                                   root_prior=[0.65, 0.35],
                                                                   steps_per_unit=64,
                                                                   min_steps=8)
        swapped_sampled_unary_symmetry_ll = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, swapped_pars,
                                                                           swap_mtbd2_observations(Dict(3 => 1, 4 => [true, true], 5 => 2));
                                                                           root_prior=[0.35, 0.65],
                                                                           steps_per_unit=64,
                                                                           min_steps=8)
        @test swapped_sampled_unary_symmetry_ll ≈ sampled_unary_symmetry_ll

        one_type_pars = UncolouredMTBD2ConstantParameters(
            [1.05 0.0; 0.0 1.05],
            [0.25, 0.25],
            [0.5, 0.5],
            [0.65, 0.65],
            zeros(2, 2),
            [0.2, 0.2],
        )
        one_type_binary_unknown = loglikelihood_uncoloured_mtbd2(tree, one_type_pars, Dict(3 => missing, 4 => missing);
                                                                 root_prior=[0.5, 0.5],
                                                                 steps_per_unit=64,
                                                                 min_steps=8)
        one_type_binary_known1 = loglikelihood_uncoloured_mtbd2(tree, one_type_pars, Dict(3 => 1, 4 => 1);
                                                                root_prior=[1.0, 0.0],
                                                                steps_per_unit=64,
                                                                min_steps=8)
        one_type_binary_known2 = loglikelihood_uncoloured_mtbd2(tree, one_type_pars, Dict(3 => 2, 4 => 2);
                                                                root_prior=[0.0, 1.0],
                                                                steps_per_unit=64,
                                                                min_steps=8)
        @test one_type_binary_unknown ≈ one_type_binary_known1
        @test one_type_binary_known1 ≈ one_type_binary_known2

        one_type_sampled_unary_unknown = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, one_type_pars,
                                                                        Dict(3 => missing, 4 => missing, 5 => missing);
                                                                        root_prior=[0.5, 0.5],
                                                                        steps_per_unit=64,
                                                                        min_steps=8)
        one_type_sampled_unary_known1 = loglikelihood_uncoloured_mtbd2(sampled_unary_tree, one_type_pars,
                                                                       Dict(3 => 1, 4 => 1, 5 => 1);
                                                                       root_prior=[1.0, 0.0],
                                                                       steps_per_unit=64,
                                                                       min_steps=8)
        @test one_type_sampled_unary_unknown ≈ one_type_sampled_unary_known1

        unknown_missing_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => missing, 4 => missing);
                                                           root_prior=[0.6, 0.4],
                                                           steps_per_unit=64,
                                                           min_steps=8)
        unknown_nothing_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => nothing, 4 => nothing);
                                                           root_prior=[0.6, 0.4],
                                                           steps_per_unit=64,
                                                           min_steps=8)
        unknown_colon_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => :, 4 => :);
                                                         root_prior=[0.6, 0.4],
                                                         steps_per_unit=64,
                                                         min_steps=8)
        unknown_mask_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => [true, true], 4 => [true, true]);
                                                        root_prior=[0.6, 0.4],
                                                        steps_per_unit=64,
                                                        min_steps=8)
        singleton_mask_ll = loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => [true, false], 4 => [false, true]);
                                                          root_prior=[0.6, 0.4],
                                                          steps_per_unit=64,
                                                          min_steps=8)
        @test unknown_missing_ll ≈ unknown_nothing_ll
        @test unknown_missing_ll ≈ unknown_colon_ll
        @test unknown_missing_ll ≈ unknown_mask_ll
        @test singleton_mask_ll ≈ ll

        function scaled_tree(base_tree, scale)
            return Tree(
                base_tree.time .* scale,
                copy(base_tree.left),
                copy(base_tree.right),
                copy(base_tree.parent),
                copy(base_tree.kind),
                copy(base_tree.host),
                copy(base_tree.label),
            )
        end
        stability_parameters = (
            mtbd2_pars,
            UncolouredMTBD2ConstantParameters(
                [0.15 0.03; 0.02 0.12],
                [0.01, 0.015],
                [0.02, 0.025],
                [0.2, 0.8],
                [0.0 0.01; 0.015 0.0],
                [0.05, 0.08],
            ),
            UncolouredMTBD2ConstantParameters(
                [2.5 0.4; 0.35 2.0],
                [0.7, 0.5],
                [1.1, 0.9],
                [0.95, 0.15],
                [0.0 0.3; 0.25 0.0],
                [0.4, 0.3],
            ),
        )
        for pars_i in stability_parameters, scale in (0.25, 1.0, 3.0)
            binary_scaled = scaled_tree(tree, scale)
            unary_scaled = scaled_tree(sampled_unary_tree, scale)
            coarse_binary = loglikelihood_uncoloured_mtbd2(binary_scaled, pars_i, Dict(3 => missing, 4 => 2);
                                                           root_prior=[0.55, 0.45],
                                                           steps_per_unit=48,
                                                           min_steps=8)
            fine_binary = loglikelihood_uncoloured_mtbd2(binary_scaled, pars_i, Dict(3 => missing, 4 => 2);
                                                         root_prior=[0.55, 0.45],
                                                         steps_per_unit=96,
                                                         min_steps=16)
            coarse_unary = loglikelihood_uncoloured_mtbd2(unary_scaled, pars_i, Dict(3 => 1, 4 => missing, 5 => 2);
                                                          root_prior=[0.55, 0.45],
                                                          steps_per_unit=48,
                                                          min_steps=8)
            fine_unary = loglikelihood_uncoloured_mtbd2(unary_scaled, pars_i, Dict(3 => 1, 4 => missing, 5 => 2);
                                                        root_prior=[0.55, 0.45],
                                                        steps_per_unit=96,
                                                        min_steps=16)
            @test isfinite(coarse_binary)
            @test isfinite(fine_binary)
            @test isfinite(coarse_unary)
            @test isfinite(fine_unary)
            @test coarse_binary ≈ fine_binary atol=0.05
            @test coarse_unary ≈ fine_unary atol=0.05
        end

        sim_true = UncolouredMTBD2ConstantParameters(
            [1.25 0.25; 0.12 0.85],
            [0.18, 0.28],
            [0.75, 0.55],
            [0.55, 0.35],
            [0.0 0.08; 0.05 0.0],
            [0.25, 0.20],
        )
        sim_perturbed = UncolouredMTBD2ConstantParameters(
            [0.65 0.08; 0.30 1.45],
            [0.35, 0.12],
            [0.35, 0.95],
            [0.20, 0.80],
            [0.0 0.22; 0.01 0.0],
            [0.08, 0.35],
        )
        multitype_for_validation(pars) = MultitypeBDParameters(
            pars.birth,
            pars.death,
            pars.sampling,
            pars.removal_probability,
            pars.transition,
            pars.ρ₀,
        )
        function plain_validation_eventlog(log::MultitypeBDEventLog)
            times = Float64[]
            lineages = Int[]
            parents = Int[]
            kinds = BDEventKind[]
            for i in 1:length(log)
                if log.kind[i] == MultitypeBirth
                    push!(times, log.time[i]); push!(lineages, log.lineage[i]); push!(parents, log.parent[i]); push!(kinds, Birth)
                elseif log.kind[i] == MultitypeDeath
                    push!(times, log.time[i]); push!(lineages, log.lineage[i]); push!(parents, log.parent[i]); push!(kinds, Death)
                elseif log.kind[i] == MultitypeFossilizedSampling
                    push!(times, log.time[i]); push!(lineages, log.lineage[i]); push!(parents, log.parent[i]); push!(kinds, FossilizedSampling)
                elseif log.kind[i] == MultitypeSerialSampling
                    push!(times, log.time[i]); push!(lineages, log.lineage[i]); push!(parents, log.parent[i]); push!(kinds, SerialSampling)
                end
            end
            return BDEventLog(times, lineages, parents, kinds, length(log.initial_types), log.tmax)
        end
        function sampled_validation_observations(tree::TreeSim.Tree, log::MultitypeBDEventLog)
            observations = Dict{Int,Int}()
            for node in eachindex(tree)
                tree.kind[node] in (TreeSim.SampledLeaf, TreeSim.SampledUnary) || continue
                event = findfirst(i -> log.lineage[i] == tree.host[node] &&
                                       isapprox(log.time[i], tree.time[node]; atol=1e-10, rtol=0.0) &&
                                       log.kind[i] in (MultitypeFossilizedSampling, MultitypeSerialSampling),
                                  1:length(log))
                event === nothing && error("missing sampled state for validation node $node")
                observations[node] = log.type_before[event]
            end
            return observations
        end
        validation_rng = MersenneTwister(20260418)
        validation_rows = []
        validation_attempts = 0
        while validation_attempts < 40 && length(validation_rows) < 8
            validation_attempts += 1
            log = simulate_multitype_bd(validation_rng, multitype_for_validation(sim_true), 2.0;
                                        initial_types=[1], apply_ρ₀=true)
            forest = forest_from_eventlog(plain_validation_eventlog(log); tj=0.0, tk=log.tmax)
            length(forest) == 1 || continue
            simulated_tree = only(forest)
            all(kind -> kind in (TreeSim.Root, TreeSim.Binary, TreeSim.SampledLeaf, TreeSim.SampledUnary), simulated_tree.kind) || continue
            known_obs = sampled_validation_observations(simulated_tree, log)
            unknown_obs = Dict(node => missing for node in keys(known_obs))
            mixed_obs = Dict(node => (isodd(node) ? state : missing) for (node, state) in known_obs)
            true_known = loglikelihood_uncoloured_mtbd2(simulated_tree, sim_true, known_obs)
            perturbed_known = loglikelihood_uncoloured_mtbd2(simulated_tree, sim_perturbed, known_obs)
            true_unknown = loglikelihood_uncoloured_mtbd2(simulated_tree, sim_true, unknown_obs)
            true_mixed = loglikelihood_uncoloured_mtbd2(simulated_tree, sim_true, mixed_obs)
            push!(validation_rows, (
                tree=simulated_tree,
                true_known=true_known,
                perturbed_known=perturbed_known,
                true_unknown=true_unknown,
                true_mixed=true_mixed,
            ))
        end
        @test length(validation_rows) >= 6
        @test any(row -> any(==(TreeSim.SampledUnary), row.tree.kind), validation_rows)
        @test all(row -> isfinite(row.true_known) &&
                         isfinite(row.perturbed_known) &&
                         isfinite(row.true_unknown) &&
                         isfinite(row.true_mixed),
                  validation_rows)
        @test sum(row.true_known for row in validation_rows) >
              sum(row.perturbed_known for row in validation_rows)

        @test_throws ArgumentError loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => 1))
        @test_throws ArgumentError loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => 1, 4 => 3))
        @test_throws ArgumentError loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => 1, 4 => Int[]))
        @test_throws ArgumentError loglikelihood_uncoloured_mtbd2(tree, mtbd2_pars, Dict(3 => 1, 4 => [true, false, true]))
        @test_throws ArgumentError loglikelihood_uncoloured_mtbd2(sampled_unary_tree, mtbd2_pars, Dict(4 => 2, 5 => 1))
        @test_throws ArgumentError loglikelihood_uncoloured_mtbd2(unsampled_unary_tree(), mtbd2_pars, Dict(3 => 1))
        @test_throws ArgumentError UncolouredMTBD2ConstantParameters([0.1 0.2], [0.1, 0.1], [0.1, 0.1], [1.0, 1.0], zeros(2, 2))
    end

    @testset "multitype event-log to colored-tree bridge" begin
        bridge_log = MultitypeBDEventLog(
            [0.2, 0.4, 0.5, 0.7, 1.0],
            [2, 1, 2, 1, 2],
            [1, 0, 0, 0, 0],
            [MultitypeBirth, MultitypeTransition, MultitypeFossilizedSampling,
             MultitypeSerialSampling, MultitypeSerialSampling],
            [1, 1, 2, 2, 2],
            [2, 2, 2, 2, 2],
            [1],
            1.0,
        )
        bridge_tree = multitype_colored_tree_from_eventlog(bridge_log)
        @test bridge_tree.origin_time == 1.0
        @test bridge_tree.root_type == 1
        @test [segment.type for segment in bridge_tree.segments] == [1, 1, 2, 2, 2]
        @test [segment.start_time for segment in bridge_tree.segments] ≈ [0.8, 0.6, 0.5, 0.3, 0.0]
        @test [segment.end_time for segment in bridge_tree.segments] ≈ [1.0, 0.8, 0.8, 0.6, 0.5]
        @test bridge_tree.births == [MultitypeColoredBirth(0.8, 1, 2)]
        @test bridge_tree.transitions == [MultitypeColoredTransition(0.6, 1, 2)]
        @test bridge_tree.ancestral_samples == [MultitypeColoredSampling(0.5, 2)]
        @test [sample.time for sample in bridge_tree.terminal_samples] ≈ [0.3]
        @test [sample.type for sample in bridge_tree.terminal_samples] == [2]
        @test bridge_tree.present_samples == [2]

        bridge_pars = MultitypeBDParameters(
            [0.4 0.8; 0.2 0.5],
            [0.1, 0.2],
            [0.3, 0.6],
            [0.2, 0.7],
            [0.0 0.9; 0.1 0.0],
            [0.4, 0.5],
        )
        @test validate_multitype_colored_tree(bridge_tree, bridge_pars)
        checked_bridge_tree = validate_multitype_colored_tree_from_eventlog(bridge_log, bridge_pars)
        @test checked_bridge_tree.origin_time == bridge_tree.origin_time
        @test checked_bridge_tree.root_type == bridge_tree.root_type
        @test length(checked_bridge_tree.segments) == length(bridge_tree.segments)
        @test isfinite(multitype_colored_loglikelihood(bridge_tree, bridge_pars))
        @test multitype_colored_likelihood(bridge_tree, bridge_pars) > 0

        terminal_at_tmax = multitype_colored_tree_from_eventlog(bridge_log; serial_at_tmax=:terminal)
        @test terminal_at_tmax.present_samples == Int[]
        @test terminal_at_tmax.terminal_samples[end] == MultitypeColoredSampling(0.0, 2)

        k1_bridge_log = MultitypeBDEventLog(
            [1.0],
            [1],
            [0],
            [MultitypeSerialSampling],
            [1],
            [1],
            [1],
            1.0,
        )
        k1_bridge_tree = multitype_colored_tree_from_eventlog(k1_bridge_log)
        @test k1_bridge_tree.segments == [MultitypeColoredSegment(1, 0.0, 1.0)]
        @test k1_bridge_tree.present_samples == [1]
        k1_bridge_pars = MultitypeBDParameters([0.2;;], [0.1], [0.0], [0.0], [0.0;;], [0.8])
        @test multitype_colored_loglikelihood(k1_bridge_tree, k1_bridge_pars) ≈
              log(0.8) + only(multitype_log_flow(1.0, k1_bridge_pars))

        death_log = MultitypeBDEventLog([0.5], [1], [0], [MultitypeDeath], [1], [1], [1], 1.0)
        @test_throws ArgumentError multitype_colored_tree_from_eventlog(death_log)
        survivor_log = MultitypeBDEventLog(Float64[], Int[], Int[], MultitypeBDEventKind[], Int[], Int[], [1], 1.0)
        @test_throws ArgumentError multitype_colored_tree_from_eventlog(survivor_log)
        multi_root_log = MultitypeBDEventLog([1.0, 1.0], [1, 2], [0, 0],
                                             [MultitypeSerialSampling, MultitypeSerialSampling],
                                             [1, 1], [1, 1], [1, 1], 1.0)
        @test_throws ArgumentError multitype_colored_tree_from_eventlog(multi_root_log)
        @test_throws ArgumentError multitype_colored_tree_from_eventlog(bridge_log; serial_at_tmax=:unknown)
    end

    @testset "multitype pruned event-log extraction" begin
        pruned_log = MultitypeBDEventLog(
            [0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0],
            [2, 3, 3, 1, 1, 1, 2],
            [1, 1, 0, 0, 0, 0, 0],
            [MultitypeBirth, MultitypeBirth, MultitypeDeath, MultitypeTransition,
             MultitypeFossilizedSampling, MultitypeSerialSampling, MultitypeSerialSampling],
            [1, 1, 2, 1, 2, 2, 2],
            [2, 2, 2, 2, 2, 2, 2],
            [1],
            1.0,
        )
        pruned_tree = pruned_multitype_colored_tree_from_eventlog(pruned_log)
        @test pruned_tree.origin_time == 1.0
        @test pruned_tree.root_type == 1
        @test [segment.type for segment in pruned_tree.segments] == [1, 1, 2, 2, 2]
        @test [segment.start_time for segment in pruned_tree.segments] ≈ [0.8, 0.5, 0.35, 0.2, 0.0]
        @test [segment.end_time for segment in pruned_tree.segments] ≈ [1.0, 0.8, 0.5, 0.35, 0.8]
        @test pruned_tree.births == [MultitypeColoredBirth(0.8, 1, 2)]
        @test pruned_tree.hidden_births == MultitypeColoredHiddenBirth[]
        @test pruned_tree.transitions == [MultitypeColoredTransition(0.5, 1, 2)]
        @test pruned_tree.ancestral_samples == [MultitypeColoredSampling(0.35, 2)]
        @test [sample.time for sample in pruned_tree.terminal_samples] ≈ [0.2]
        @test pruned_tree.present_samples == [2]

        pruned_pars = MultitypeBDParameters(
            [0.4 0.8; 0.2 0.5],
            [0.1, 0.2],
            [0.3, 0.6],
            [0.2, 0.7],
            [0.0 0.9; 0.1 0.0],
            [0.4, 0.5],
        )
        @test validate_multitype_colored_tree(pruned_tree, pruned_pars)
        @test validate_pruned_multitype_colored_tree_from_eventlog(pruned_log, pruned_pars).root_type == 1
        @test isfinite(multitype_colored_loglikelihood(pruned_tree, pruned_pars))

        terminal_fossil_log = MultitypeBDEventLog(
            [0.4, 0.9],
            [1, 1],
            [0, 0],
            [MultitypeFossilizedSampling, MultitypeDeath],
            [1, 1],
            [1, 1],
            [1],
            1.0,
        )
        terminal_fossil_tree = pruned_multitype_colored_tree_from_eventlog(terminal_fossil_log)
        @test terminal_fossil_tree.ancestral_samples == MultitypeColoredSampling[]
        @test terminal_fossil_tree.terminal_samples == [MultitypeColoredSampling(0.6, 1)]
        @test terminal_fossil_tree.segments == [MultitypeColoredSegment(1, 0.6, 1.0)]

        k1_pruned_log = MultitypeBDEventLog(
            [0.2, 0.4, 0.6],
            [2, 2, 1],
            [1, 0, 0],
            [MultitypeBirth, MultitypeDeath, MultitypeSerialSampling],
            [1, 1, 1],
            [1, 1, 1],
            [1],
            1.0,
        )
        k1_pruned_tree = pruned_multitype_colored_tree_from_eventlog(k1_pruned_log)
        @test k1_pruned_tree.births == MultitypeColoredBirth[]
        @test k1_pruned_tree.hidden_births == MultitypeColoredHiddenBirth[]
        @test k1_pruned_tree.terminal_samples == [MultitypeColoredSampling(0.4, 1)]
        @test k1_pruned_tree.segments == [MultitypeColoredSegment(1, 0.4, 1.0)]

        child_only_log = MultitypeBDEventLog(
            [0.2, 0.5, 0.8],
            [2, 1, 2],
            [1, 0, 0],
            [MultitypeBirth, MultitypeDeath, MultitypeSerialSampling],
            [1, 1, 2],
            [2, 1, 2],
            [1],
            1.0,
        )
        child_only_tree = pruned_multitype_colored_tree_from_eventlog(child_only_log)
        @test child_only_tree.births == MultitypeColoredBirth[]
        @test child_only_tree.hidden_births == [MultitypeColoredHiddenBirth(0.8, 1, 2)]
        @test [segment.type for segment in child_only_tree.segments] == [1, 2]
        @test [segment.start_time for segment in child_only_tree.segments] ≈ [0.8, 0.2]
        @test [segment.end_time for segment in child_only_tree.segments] ≈ [1.0, 0.8]
        @test [sample.time for sample in child_only_tree.terminal_samples] ≈ [0.2]
        @test [sample.type for sample in child_only_tree.terminal_samples] == [2]
        child_only_pars = MultitypeBDParameters([0.2 0.7; 0.1 0.3], [0.2, 0.2], [0.4, 0.5],
                                                [0.5, 0.5], [0.0 0.1; 0.1 0.0], [0.0, 0.0])
        @test isfinite(multitype_colored_loglikelihood(child_only_tree, child_only_pars))

        unsampled_log = MultitypeBDEventLog([0.5], [1], [0], [MultitypeDeath], [1], [1], [1], 1.0)
        @test_throws ArgumentError pruned_multitype_colored_tree_from_eventlog(unsampled_log)
        @test_throws ArgumentError pruned_multitype_colored_tree_from_eventlog(pruned_log; serial_at_tmax=:unknown)
    end

    @testset "multitype scoring and fitting wrappers" begin
        score_pars = MultitypeBDParameters(
            [0.4 0.8; 0.2 0.5],
            [0.1, 0.2],
            [0.3, 0.6],
            [0.2, 0.7],
            [0.0 0.9; 0.1 0.0],
            [0.4, 0.5],
        )
        score_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[
                MultitypeColoredSegment(1, 0.8, 1.0),
                MultitypeColoredSegment(1, 0.5, 0.8),
                MultitypeColoredSegment(2, 0.0, 0.8),
            ],
            births=[MultitypeColoredBirth(0.8, 1, 2)],
            transitions=[MultitypeColoredTransition(0.5, 1, 2)],
            present_samples=[2],
        )
        raw_ll = multitype_colored_loglikelihood(score_tree, score_pars)
        @test multitype_loglikelihood(score_tree, score_pars) ≈ raw_ll
        @test multitype_loglikelihood([score_tree, score_tree], score_pars) ≈ 2raw_ll

        spec = MultitypeMLESpec(
            score_pars;
            fit_birth=[false true; false false],
            fit_death=[false, false],
            fit_sampling=[false, false],
            fit_transition=[false false; false false],
        )
        θ = multitype_pack_parameters(score_pars, spec)
        @test length(θ) == 1
        unpacked = multitype_unpack_parameters(θ, spec)
        @test unpacked.birth == score_pars.birth
        @test unpacked.death == score_pars.death
        @test unpacked.sampling == score_pars.sampling
        @test unpacked.transition == score_pars.transition
        @test multitype_negloglikelihood(θ, score_tree, spec) ≈ -raw_ll
        @test multitype_negloglikelihood(θ, [score_tree, score_tree], spec) ≈ -2raw_ll

        lower_birth = MultitypeBDParameters(
            [0.4 0.2; 0.2 0.5],
            score_pars.death,
            score_pars.sampling,
            score_pars.removal_probability,
            score_pars.transition,
            score_pars.ρ₀,
        )
        fit_spec = MultitypeMLESpec(
            lower_birth;
            fit_birth=[false true; false false],
            fit_death=[false, false],
            fit_sampling=[false, false],
            fit_transition=[false false; false false],
        )
        before = multitype_loglikelihood(score_tree, lower_birth)
        fit = fit_multitype_mle(
            score_tree;
            spec=fit_spec,
            lower=[log(0.05)],
            upper=[log(5.0)],
            initial_step=0.5,
            tolerance=1e-4,
            maxiter=200,
        )
        @test fit.loglikelihood >= before
        @test fit.parameters.birth[1, 2] > lower_birth.birth[1, 2]
        @test fit.result.converged || fit.result.iterations == 200

        k1_score_pars = MultitypeBDParameters([0.2;;], [0.1], [0.4], [0.5], [0.0;;], [0.8])
        k1_score_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[MultitypeColoredSegment(1, 0.0, 1.0)],
            present_samples=[1],
        )
        @test multitype_loglikelihood(k1_score_tree, k1_score_pars) ≈
              multitype_colored_loglikelihood(k1_score_tree, k1_score_pars)

        @test_throws ArgumentError multitype_loglikelihood(MultitypeColoredTree[], score_pars)
        @test_throws ArgumentError multitype_unpack_parameters(Float64[], spec)
        @test_throws ArgumentError MultitypeMLESpec(score_pars; fit_birth=[true false])
        zero_support_pars = MultitypeBDParameters([0.0 0.8; 0.2 0.5], score_pars.death,
                                                  score_pars.sampling, score_pars.removal_probability,
                                                  score_pars.transition, score_pars.ρ₀)
        @test_throws ArgumentError MultitypeMLESpec(zero_support_pars; fit_birth=[true false; false false],
                                                         fit_death=[false, false],
                                                         fit_sampling=[false, false],
                                                         fit_transition=[false false; false false])
        @test_throws ArgumentError fit_multitype_mle(MultitypeColoredTree[]; spec=spec)
        no_fit_spec = MultitypeMLESpec(
            score_pars;
            fit_birth=falses(2, 2),
            fit_death=falses(2),
            fit_sampling=falses(2),
            fit_transition=falses(2, 2),
        )
        @test_throws ArgumentError fit_multitype_mle(score_tree; spec=no_fit_spec)

        rng_fit = MersenneTwister(20260418)
        sim_fit_pars = MultitypeBDParameters([0.0 0.9; 0.0 0.0], [0.15, 0.25], [0.05, 0.8],
                                             [1.0, 1.0], zeros(2, 2), [0.0, 0.0])
        extracted = MultitypeColoredTree[]
        attempts = 0
        while length(extracted) < 2 && attempts < 200
            attempts += 1
            log = simulate_multitype_bd(rng_fit, sim_fit_pars, 1.0; initial_types=[1], apply_ρ₀=false)
            try
                push!(extracted, pruned_multitype_colored_tree_from_eventlog(log))
            catch err
                err isa ArgumentError || rethrow()
            end
        end
        @test length(extracted) == 2
        @test multitype_loglikelihood(extracted, sim_fit_pars) ≈
              sum(tree -> multitype_loglikelihood(tree, sim_fit_pars), extracted)

        perturbed_fit_pars = MultitypeBDParameters([0.0 0.25; 0.0 0.0], sim_fit_pars.death,
                                                   sim_fit_pars.sampling, sim_fit_pars.removal_probability,
                                                   sim_fit_pars.transition, sim_fit_pars.ρ₀)
        extracted_spec = MultitypeMLESpec(perturbed_fit_pars;
                                          fit_birth=[false true; false false],
                                          fit_death=falses(2),
                                          fit_sampling=falses(2),
                                          fit_transition=falses(2, 2))
        extracted_before = multitype_loglikelihood(extracted, perturbed_fit_pars)
        extracted_fit = fit_multitype_mle(extracted; spec=extracted_spec, lower=[log(0.05)], upper=[log(5.0)],
                                          initial_step=0.5, tolerance=1e-4, maxiter=200)
        @test extracted_fit.loglikelihood >= extracted_before
    end

    @testset "multitype validation comparisons" begin
        validation_pars = MultitypeBDParameters(
            [0.15 0.08; 0.04 0.12],
            [0.35, 0.25],
            [0.20, 0.30],
            [0.70, 0.40],
            [0.0 0.10; 0.06 0.0],
            [0.15, 0.25],
        )
        t_validation = 0.8
        analytical_E = multitype_E(t_validation, validation_pars; steps_per_unit=512)
        rng = MersenneTwister(90417)
        nsims = 2_500
        for initial_type in 1:2
            no_observed = 0
            for _ in 1:nsims
                log = simulate_multitype_bd(rng, validation_pars, t_validation; initial_types=[initial_type])
                no_observed += sum(multitype_S_at(log, t_validation)) == 0
            end
            @test no_observed / nsims ≈ analytical_E[initial_type] atol=0.04
        end

        k1_validation = MultitypeBDParameters([0.45;;], [0.30], [0.25], [0.60], [0.0;;], [0.20])
        k1_single = ConstantRateBDParameters(0.45, 0.30, 0.25, 0.60, 0.20)
        @test only(multitype_E(1.1, k1_validation; steps_per_unit=1024)) ≈ E_constant(1.1, k1_single) atol=2e-6
        rng_k1 = MersenneTwister(90418)
        k1_no_observed = 0
        for _ in 1:nsims
            log = simulate_multitype_bd(rng_k1, k1_validation, 1.1)
            k1_no_observed += sum(multitype_S_at(log, 1.1)) == 0
        end
        @test k1_no_observed / nsims ≈ E_constant(1.1, k1_single) atol=0.04

        flow_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[MultitypeColoredSegment(1, 0.25, 1.0)],
            terminal_samples=[MultitypeColoredSampling(0.25, 1)],
        )
        logflow_025 = multitype_log_flow(0.25, validation_pars)
        logflow_100 = multitype_log_flow(1.0, validation_pars)
        E025 = multitype_E(0.25, validation_pars)[1]
        expected_flow_tree = (logflow_100[1] - logflow_025[1]) +
                             log(validation_pars.sampling[1] *
                                 (validation_pars.removal_probability[1] +
                                  (1 - validation_pars.removal_probability[1]) * E025))
        @test multitype_colored_loglikelihood(flow_tree, validation_pars) ≈ expected_flow_tree
        @test multitype_colored_likelihood(flow_tree, validation_pars) ≈ exp(expected_flow_tree)

        transition_tree = MultitypeColoredTree(
            1.0,
            1;
            segments=[
                MultitypeColoredSegment(1, 0.5, 1.0),
                MultitypeColoredSegment(2, 0.0, 0.5),
            ],
            transitions=[MultitypeColoredTransition(0.5, 1, 2)],
            present_samples=[2],
        )
        higher_transition = MultitypeBDParameters(
            validation_pars.birth,
            validation_pars.death,
            validation_pars.sampling,
            validation_pars.removal_probability,
            [0.0 0.25; 0.06 0.0],
            validation_pars.ρ₀,
        )
        @test multitype_colored_loglikelihood(transition_tree, higher_transition) >
              multitype_colored_loglikelihood(transition_tree, validation_pars)
    end

    @testset "TreeSim reconstructed extraction from BDEventLog" begin
        simple = BDEventLog([0.2, 0.5, 0.7], [2, 1, 2], [1, 0, 0], [Birth, FossilizedSampling, SerialSampling], 1, 1.0)

        forest = forest_from_eventlog(simple; tj=0.0, tk=1.0)
        @test length(forest) == A_at(simple, 0.0, 1.0) == 1
        @test validate_tree(only(forest); require_single_root=true, require_reachable=true)
        @test only(forest).kind == [Root, Binary, SampledLeaf, SampledLeaf]
        @test only(forest).host == [1, 1, 1, 2]

        after_birth = forest_from_eventlog(simple; tj=0.2, tk=1.0)
        @test length(after_birth) == A_at(simple, 0.2, 1.0) == 2
        @test sort([tree.host[TreeSim.root(tree)] for tree in after_birth]) == retained_lineages_at(simple, 0.2, 1.0)
        @test all(tree -> validate_tree(tree; require_single_root=true, require_reachable=true), after_birth)
        @test_throws ErrorException tree_from_eventlog(simple; tj=0.2, tk=1.0)

        fossil_chain = BDEventLog([0.3, 0.6], [1, 1], [0, 0], [FossilizedSampling, SerialSampling], 1, 1.0)
        chain_tree = tree_from_eventlog(fossil_chain; tj=0.0, tk=1.0)
        @test validate_tree(chain_tree; require_single_root=true, require_reachable=true)
        @test chain_tree.kind == [Root, SampledUnary, SampledLeaf]
        @test tree_from_eventlog(fossil_chain; tj=0.3, tk=1.0).kind == [Root, SampledLeaf]

        sample_at_tj = BDEventLog([0.5], [1], [0], [FossilizedSampling], 1, 1.0)
        @test forest_from_eventlog(sample_at_tj; tj=0.5, tk=1.0) == Tree[]
        @test length(forest_from_eventlog(sample_at_tj; tj=0.49, tk=0.5)) == A_at(sample_at_tj, 0.49, 0.5) == 1

        sample_at_tk = BDEventLog([0.5], [1], [0], [SerialSampling], 1, 1.0)
        @test length(forest_from_eventlog(sample_at_tk; tj=0.49, tk=0.5)) == A_at(sample_at_tk, 0.49, 0.5) == 1
        @test forest_from_eventlog(sample_at_tk; tj=0.5, tk=1.0) == Tree[]

        extinct_unsampled = BDEventLog([0.1], [1], [0], [Death], 1, 1.0)
        @test forest_from_eventlog(extinct_unsampled; tj=0.0, tk=1.0) == Tree[]
        @test isempty(tree_from_eventlog(extinct_unsampled; tj=0.0, tk=1.0))

        rng = MersenneTwister(20260417)
        sim_pars = ConstantRateBDParameters(1.4, 0.35, 0.8, 0.55, 0.25)
        for _ in 1:200
            log = simulate_bd(rng, sim_pars, 1.5; initial_lineages=2)
            for (tj, tk) in ((0.0, 1.5), (0.4, 1.2), (0.9, 1.5))
                forest = forest_from_eventlog(log; tj, tk)
                @test length(forest) == A_at(log, tj, tk)
                @test sort([tree.host[TreeSim.root(tree)] for tree in forest]) == retained_lineages_at(log, tj, tk)
                @test all(tree -> validate_tree(tree; require_single_root=true, require_reachable=true), forest)
                if length(forest) > 1
                    @test_throws ErrorException tree_from_eventlog(log; tj, tk)
                end
            end
        end

        @test_throws ArgumentError forest_from_eventlog(simple; tj=-0.1, tk=1.0)
        @test_throws ArgumentError forest_from_eventlog(simple; tj=0.8, tk=0.7)
        @test_throws ArgumentError forest_from_eventlog(simple; tj=0.0, tk=1.1)
    end

    @testset "TreeSim full sampled-ancestry extraction from BDEventLog" begin
        same_tree(a, b) = a.time == b.time &&
                          a.left == b.left &&
                          a.right == b.right &&
                          a.parent == b.parent &&
                          a.kind == b.kind &&
                          a.host == b.host &&
                          a.label == b.label
        same_forest(a, b) = length(a) == length(b) && all(same_tree(x, y) for (x, y) in zip(a, b))

        unary_birth = BDEventLog([0.2, 0.7], [2, 2], [1, 0], [Birth, SerialSampling], 1, 1.0)
        full = full_forest_from_eventlog(unary_birth; tj=0.0, tk=1.0)
        reconstructed = forest_from_eventlog(unary_birth; tj=0.0, tk=1.0)
        @test length(full) == length(reconstructed) == A_at(unary_birth, 0.0, 1.0) == 1
        @test validate_tree(only(full); require_single_root=true, require_reachable=true)
        @test only(full).kind == [Root, UnsampledUnary, SampledLeaf]
        @test only(full).host == [1, 1, 2]
        @test only(reconstructed).kind == [Root, SampledLeaf]
        @test same_forest([BDUtils._bd_collapse_unsampled_unary(tree) for tree in full], reconstructed)

        full_single = full_tree_from_eventlog(unary_birth; tj=0.0, tk=1.0)
        @test same_tree(full_single, only(full))

        sampled_parent_and_child = BDEventLog([0.2, 0.5, 0.7], [2, 1, 2], [1, 0, 0], [Birth, FossilizedSampling, SerialSampling], 1, 1.0)
        full_binary = full_forest_from_eventlog(sampled_parent_and_child; tj=0.0, tk=1.0)
        @test same_forest(full_binary, forest_from_eventlog(sampled_parent_and_child; tj=0.0, tk=1.0))
        @test only(full_binary).kind == [Root, Binary, SampledLeaf, SampledLeaf]

        after_birth = full_forest_from_eventlog(sampled_parent_and_child; tj=0.2, tk=1.0)
        @test length(after_birth) == A_at(sampled_parent_and_child, 0.2, 1.0) == 2
        @test all(tree -> validate_tree(tree; require_single_root=true, require_reachable=true), after_birth)
        @test_throws ErrorException full_tree_from_eventlog(sampled_parent_and_child; tj=0.2, tk=1.0)

        sample_at_tj = BDEventLog([0.5], [1], [0], [FossilizedSampling], 1, 1.0)
        @test full_forest_from_eventlog(sample_at_tj; tj=0.5, tk=1.0) == Tree[]
        @test length(full_forest_from_eventlog(sample_at_tj; tj=0.49, tk=0.5)) == 1

        sample_at_tk = BDEventLog([0.5], [1], [0], [SerialSampling], 1, 1.0)
        @test length(full_forest_from_eventlog(sample_at_tk; tj=0.49, tk=0.5)) == 1
        @test full_forest_from_eventlog(sample_at_tk; tj=0.5, tk=0.5) == Tree[]

        rng = MersenneTwister(20260418)
        sim_pars = ConstantRateBDParameters(1.6, 0.4, 0.9, 0.5, 0.2)
        for _ in 1:200
            log = simulate_bd(rng, sim_pars, 1.5; initial_lineages=2)
            for (tj, tk) in ((0.0, 1.5), (0.3, 1.1), (0.8, 1.5), (1.0, 1.0))
                full = full_forest_from_eventlog(log; tj, tk)
                reconstructed = forest_from_eventlog(log; tj, tk)
                @test length(full) == length(reconstructed) == A_at(log, tj, tk)
                @test sort([tree.host[TreeSim.root(tree)] for tree in full]) == retained_lineages_at(log, tj, tk)
                @test all(tree -> validate_tree(tree; require_single_root=true, require_reachable=true), full)
                @test same_forest([BDUtils._bd_collapse_unsampled_unary(tree) for tree in full], reconstructed)
                if length(full) > 1
                    @test_throws ErrorException full_tree_from_eventlog(log; tj, tk)
                end
            end
        end

        @test_throws ArgumentError full_forest_from_eventlog(unary_birth; tj=-0.1, tk=1.0)
        @test_throws ArgumentError full_forest_from_eventlog(unary_birth; tj=0.8, tk=0.7)
        @test_throws ArgumentError full_forest_from_eventlog(unary_birth; tj=0.0, tk=1.1)
    end

    # Core analytical invariants: scalar closed forms, coefficients, PMFs,
    # marginals, and tails. These are the first line of defense for refactors.
    @testset "core invariant: PGF/probability helpers" begin
        a, b, Δ = bd_coefficients(1.0, λ, μ, ψ, r)
        a_struct, b_struct, Δ_struct = bd_coefficients(1.0, pars)
        @test isfinite(a)
        @test isfinite(b)
        @test isfinite(Δ)
        @test Δ >= 0
        @test (a_struct, b_struct, Δ_struct) == (a, b, Δ)

        @test γ(1.0, 0.0, 0.0, λ, μ, ψ, r) == 0.0
        @test α(1.0, 0.0, 0.0, λ, μ, ψ, r) == 0.0
        @test β(1.0, 0.0, 0.0, λ, μ, ψ, r) == 1.0
        @test pₙ(0, 0.0, 0.0, λ, μ, ψ, r) == 0.0
        @test pₙ(1, 0.0, 0.0, λ, μ, ψ, r) == 1.0
        @test pₙ(2, 0.0, 0.0, λ, μ, ψ, r) == 0.0
        @test γ(1.0, 0.0, 0.0, pars) == 0.0
        @test α(1.0, 0.0, 0.0, pars) == 0.0
        @test β(1.0, 0.0, 0.0, pars) == 1.0
        @test pₙ(1, 0.0, 0.0, pars) == 1.0

        vals = pn_birthdeath([0, 1, 2], 0.0, 1.0, λ, μ, ψ, r)
        vals_struct = pn_birthdeath([0, 1, 2], 0.0, 1.0, pars)
        @test length(vals) == 3
        @test all(isfinite, vals)
        @test all(>=(0), vals)
        @test vals_struct == vals

        @test gamma_bd(1, 0, 1, λ, μ, ψ, r) ≈ γ(1.0, 0.0, 1.0, λ, μ, ψ, r)
        @test alpha_bd(1, 0, 1, λ, μ, ψ, r) ≈ alpha_bd(1, 0, 1, ConstantRateBDParameters(λ, μ, ψ, r))
        @test beta_bd(1, 0, 1, λ, μ, ψ, r) ≈ beta_bd(1, 0, 1, ConstantRateBDParameters(λ, μ, ψ, r))
        @test pn_birthdeath(2, 0, 1, λ, μ, ψ, r) ≈ pn_birthdeath(2, 0, 1, ConstantRateBDParameters(λ, μ, ψ, r))

        @test_throws ArgumentError bd_coefficients(1.0, 0.0, μ, ψ, r)
        @test_throws ArgumentError bd_coefficients(1.0, λ, -μ, ψ, r)
        @test_throws ArgumentError bd_coefficients(1.0, λ, μ, ψ, 1.1)
        @test_throws ArgumentError bd_coefficients(Inf, λ, μ, ψ, r)
    end

    @testset "core invariant: joint NS series, marginals, and tails" begin
        ti = 0.0
        tj = 0.75
        smax = 14
        αs, βs, γs = constant_rate_pgf_series(smax, ti, tj, pars)

        w = 0.2
        powers = w .^ (0:smax)
        @test sum(αs .* powers) ≈ alpha_bd(w, ti, tj, pars) atol=1e-11
        @test sum(βs .* powers) ≈ beta_bd(w, ti, tj, pars) atol=1e-11
        @test sum(γs .* powers) ≈ gamma_bd(w, ti, tj, pars) atol=1e-11

        @test joint_pmf_NS(0, 2, ti, tj, pars) ≈ αs[3]
        @test joint_pmf_NS(1, 2, ti, tj, pars) ≈ βs[3]

        table = joint_pmf_NS_table(8, 6, ti, tj, pars)
        @test size(table) == (9, 7)
        @test table[1, 3] ≈ joint_pmf_NS(0, 2, ti, tj, pars)
        @test table[2, 3] ≈ joint_pmf_NS(1, 2, ti, tj, pars)
        @test table[5, 4] ≈ joint_pmf_NS(4, 3, ti, tj, pars)
        @test all(x -> x >= -1e-14, table)

        @test n_marginal_pmf(0, ti, tj, pars) ≈ alpha_bd(1.0, ti, tj, pars)
        @test n_marginal_pmf(4, ti, tj, pars) ≈ pn_birthdeath(4, ti, tj, pars)

        ncut = n_truncation(ti, tj, pars; atol=1e-10)
        @test n_marginal_tail(ncut, ti, tj, pars) <= 1e-10
        @test sum(n_marginal_pmf(n, ti, tj, pars) for n in 0:ncut) + n_marginal_tail(ncut, ti, tj, pars) ≈ 1.0

        @test s_marginal_pmf(0, ti, tj, pars) ≈ alpha_bd(0.0, ti, tj, pars) + beta_bd(0.0, ti, tj, pars) / (1 - gamma_bd(0.0, ti, tj, pars))
        @test s_marginal_pmf(3, ti, tj, pars) ≈ sum(joint_pmf_NS(n, 3, ti, tj, pars) for n in 0:120) atol=1e-12

        @test s_marginal_tail(0, ti, tj, pars) ≈ 1 - s_marginal_pmf(0, ti, tj, pars)
        @test s_marginal_tail(5, ti, tj, pars) ≈ 1 - sum(s_marginal_pmf(s, ti, tj, pars) for s in 0:5) atol=1e-12
        @test s_marginal_tail(6, ti, tj, pars) <= s_marginal_tail(5, ti, tj, pars)

        scut = s_truncation(ti, tj, pars; atol=1e-9)
        @test s_marginal_tail(scut, ti, tj, pars) <= 1e-9
        if scut > 0
            @test s_marginal_tail(scut - 1, ti, tj, pars) > 1e-9
        end

        no_sampling = ConstantRateBDParameters(λ, μ, 0.0, r)
        @test s_marginal_pmf(0, ti, tj, no_sampling) ≈ 1.0
        @test s_marginal_tail(0, ti, tj, no_sampling) == 0.0
        @test s_truncation(ti, tj, no_sampling; atol=0.0) == 0

        diagnostic = joint_pmf_NS_table(8, 6, ti, tj, pars; diagnostics=true)
        @test diagnostic.table == table
        @test diagnostic.nmax == 8
        @test diagnostic.smax == 6
        @test diagnostic.retained_mass ≈ sum(table)
        @test diagnostic.n_tail_mass ≈ n_marginal_tail(8, ti, tj, pars)
        @test diagnostic.s_tail_mass ≈ s_marginal_tail(6, ti, tj, pars)
        @test diagnostic.missing_mass ≈ 1 - diagnostic.retained_mass
        @test diagnostic.n_only_tail_mass + diagnostic.s_only_tail_mass + diagnostic.joint_tail_overlap_mass + diagnostic.retained_mass ≈ 1.0 atol=1e-12
        @test diagnostic.n_only_tail_mass + diagnostic.joint_tail_overlap_mass ≈ diagnostic.n_tail_mass atol=1e-12
        @test diagnostic.s_only_tail_mass + diagnostic.joint_tail_overlap_mass ≈ diagnostic.s_tail_mass atol=1e-12

        @test_throws ArgumentError constant_rate_pgf_series(-1, ti, tj, pars)
        @test_throws ArgumentError constant_rate_pgf_series(2, tj, ti, pars)
        @test_throws ArgumentError joint_pmf_NS(-1, 0, ti, tj, pars)
        @test_throws ArgumentError joint_pmf_NS(0, -1, ti, tj, pars)
        @test_throws ArgumentError s_marginal_tail(-1, ti, tj, pars)
        @test_throws ArgumentError s_truncation(ti, tj, pars; atol=-1.0)
        @test_throws ArgumentError s_truncation(ti, tj, pars; atol=NaN)
        @test_throws ArgumentError s_truncation(ti, tj, pars; atol=1e-14, max_smax=0)
        @test_throws ArgumentError n_truncation(ti, tj, pars; atol=-1.0)
    end

    @testset "simulation validation: original-process NS distribution" begin
        cases = (
            (name="subcritical_low_sampling", seed=11, pars=ConstantRateBDParameters(0.7, 1.0, 0.12, 0.35), tj=1.1, nsims=8_000),
            (name="near_critical_r_zero", seed=12, pars=ConstantRateBDParameters(1.0, 0.92, 0.35, 0.0), tj=0.9, nsims=8_000),
            (name="supercritical_high_sampling", seed=13, pars=ConstantRateBDParameters(1.45, 0.55, 0.9, 0.9), tj=0.8, nsims=8_000),
            (name="no_sampling_supported", seed=14, pars=ConstantRateBDParameters(1.25, 0.8, 0.0, 0.0), tj=0.9, nsims=8_000),
        )

        for case in cases
            summary = original_process_validation_summary(case.seed, case.pars, case.tj, case.nsims; tail_atol=1e-4)
            assert_original_process_validation(summary;
                joint_tv_atol=0.025,
                marginal_tv_atol=0.022,
                maxerr_atol=0.018,
                tail_slack=0.018,
            )
        end
    end

    @testset "simulation validation: original-process multi-time queries" begin
        multi_pars = ConstantRateBDParameters(1.1, 0.75, 0.35, 0.65)
        times = [0.35, 0.75, 1.1]
        logs = simulate_original_process(21, multi_pars, maximum(times), 7_000)

        for (i, tj) in pairs(times)
            summary = original_process_validation_summary(30 + i, multi_pars, tj, 7_000; tail_atol=1e-4)
            empirical_from_shared_logs = joint_pmf_NS(joint_counts_NS(logs, tj))
            @test total_variation_on_support(empirical_from_shared_logs, summary.analytical_joint, summary.support) <= 0.03
            @test abs(sum(get(empirical_from_shared_logs, key, 0.0) for key in summary.support) -
                      summary.diagnostic.retained_mass) <= 0.02
            assert_original_process_validation(summary;
                joint_tv_atol=0.03,
                marginal_tv_atol=0.026,
                maxerr_atol=0.02,
                tail_slack=0.02,
            )
        end

        count_series = joint_counts_NS(logs, times)
        @test length(count_series) == length(times)
        @test all(counts -> sum(values(counts)) == length(logs), count_series)
    end

    @testset "simulation validation: reconstructed process A and AS distribution" begin
        cases = (
            (name="subcritical_mixed_sampling", seed=41, pars=ConstantRateBDParameters(0.75, 1.0, 0.35, 0.35), tj=0.55, tk=1.3, nsims=10_000),
            (name="near_critical_r_zero", seed=42, pars=ConstantRateBDParameters(1.05, 0.9, 0.55, 0.0), tj=0.5, tk=1.2, nsims=10_000),
            (name="supercritical_high_sampling", seed=43, pars=ConstantRateBDParameters(1.45, 0.55, 0.9, 0.85), tj=0.45, tk=1.0, nsims=10_000),
        )

        for case in cases
            summary = reconstructed_validation_summary(case.seed, case.pars, case.tj, case.tk, case.nsims; tail_atol=1e-4)
            assert_reconstructed_validation(summary;
                joint_tv_atol=0.03,
                marginal_tv_atol=0.026,
                maxerr_atol=0.022,
                tail_slack=0.02,
                retention_atol=0.025,
            )
        end

        terminal_cases = (
            (name="subcritical_terminal_sampling", seed=44, pars=ConstantRateBDParameters(0.8, 1.0, 0.3, 0.4, 0.35), tj=0.5, tk=1.25, nsims=10_000),
            (name="supercritical_terminal_sampling", seed=45, pars=ConstantRateBDParameters(1.35, 0.55, 0.65, 0.7, 0.25), tj=0.45, tk=1.15, nsims=10_000),
        )

        for case in terminal_cases
            summary = reconstructed_validation_summary(case.seed, case.pars, case.tj, case.tk, case.nsims; tail_atol=1e-4, apply_ρ₀=true)
            assert_reconstructed_validation(summary;
                joint_tv_atol=0.035,
                marginal_tv_atol=0.03,
                maxerr_atol=0.025,
                tail_slack=0.025,
                retention_atol=0.03,
            )
        end
    end

    @testset "simulation validation: reconstructed multi-time queries" begin
        reconstructed_pars = ConstantRateBDParameters(1.2, 0.7, 0.45, 0.6)
        tk = 1.4
        times = [0.3, 0.7, 1.1]
        rng = MersenneTwister(51)
        logs = [simulate_bd(rng, reconstructed_pars, tk; apply_ρ₀=false) for _ in 1:8_000]

        count_series = reconstructed_counts_A(logs, times)
        joint_series = reconstructed_joint_counts_AS(logs, times)
        @test length(count_series) == length(times)
        @test length(joint_series) == length(times)
        @test all(counts -> sum(values(counts)) == length(logs), count_series)
        @test all(counts -> sum(values(counts)) == length(logs), joint_series)

        for (i, tj) in pairs(times)
            summary = reconstructed_validation_summary(60 + i, reconstructed_pars, tj, tk, 8_000; tail_atol=1e-4)
            empirical_from_shared_logs = reconstructed_joint_pmf_AS(reconstructed_joint_counts_AS(logs, tj))
            @test total_variation_on_support(empirical_from_shared_logs, summary.analytical_joint, summary.support) <= 0.035
            @test abs(sum(get(empirical_from_shared_logs, key, 0.0) for key in summary.support) -
                      summary.diagnostic.retained_mass) <= 0.025
            assert_reconstructed_validation(summary;
                joint_tv_atol=0.035,
                marginal_tv_atol=0.03,
                maxerr_atol=0.025,
                tail_slack=0.025,
                retention_atol=0.03,
            )
        end
    end

    if get(ENV, "BDUTILS_STRESS_TESTS", "false") == "true"
        @testset "stress: simulation validation original-process NS distribution" begin
            stress_cases = (
                (name="subcritical_high_removal", seed=101, pars=ConstantRateBDParameters(0.65, 1.15, 0.7, 0.98), tj=1.5, nsims=30_000),
                (name="near_critical_low_sampling", seed=102, pars=ConstantRateBDParameters(1.02, 0.98, 0.04, 0.4), tj=1.4, nsims=30_000),
                (name="supercritical_r_near_one", seed=103, pars=ConstantRateBDParameters(1.6, 0.4, 0.55, 0.99), tj=1.0, nsims=30_000),
            )

            for case in stress_cases
                summary = original_process_validation_summary(case.seed, case.pars, case.tj, case.nsims; tail_atol=5e-5, max_smax=2_000)
                assert_original_process_validation(summary;
                    joint_tv_atol=0.018,
                    marginal_tv_atol=0.015,
                    maxerr_atol=0.011,
                    tail_slack=0.011,
                )
            end
        end
    end

    # Extended analytical stress checks: same invariants under numerically
    # awkward but valid parameter/time regimes.
    @testset "stress: constant-rate NS numerical regimes" begin
        for regime in STRESS_REGIMES
            name, stress_pars, ti, tj = regime.name, regime.pars, regime.ti, regime.tj
            nmax = n_truncation(ti, tj, stress_pars; atol=1e-8)
            smax = s_truncation(ti, tj, stress_pars; atol=1e-8, max_smax=2_000)
            diagnostic = joint_pmf_NS_table(nmax, smax, ti, tj, stress_pars; diagnostics=true)
            table = diagnostic.table

            @test all(isfinite, table)
            @test minimum(table) >= -1e-10
            @test 0.0 <= diagnostic.retained_mass <= 1.0 + 1e-9
            @test diagnostic.n_tail_mass <= 1e-8 || name == "small_t"
            @test diagnostic.s_tail_mass <= 1e-8 || stress_pars.ψ == 0.0
            @test diagnostic.missing_mass ≈ 1 - diagnostic.retained_mass atol=1e-11
            @test diagnostic.n_only_tail_mass + diagnostic.s_only_tail_mass + diagnostic.joint_tail_overlap_mass + diagnostic.retained_mass ≈ 1.0 atol=2e-8

            for n in 0:min(nmax, 6), s in 0:min(smax, 5)
                @test table[n + 1, s + 1] ≈ joint_pmf_NS(n, s, ti, tj, stress_pars) atol=1e-12 rtol=1e-9
            end

            retained_n = vec(sum(table; dims=2))
            for n in 0:min(nmax, 8)
                @test retained_n[n + 1] <= n_marginal_pmf(n, ti, tj, stress_pars) + max(1e-10, diagnostic.s_tail_mass + 1e-10)
            end

            z = 0.45
            w = 0.35
            approx_pgf = table_pgf_sum(table, z, w)
            scalar_pgf = scalar_joint_pgf(z, w, ti, tj, stress_pars)
            @test isfinite(scalar_pgf)
            @test abs(approx_pgf - scalar_pgf) <= diagnostic.n_tail_mass + diagnostic.s_tail_mass + 5e-8
        end
    end

    @testset "core invariant: NS derivative identities" begin
        ti = 0.0
        tj = 1.1
        derivative_pars = ConstantRateBDParameters(1.7, 0.6, 0.5, 0.65)
        αs, βs, γs = constant_rate_pgf_series(4, ti, tj, derivative_pars)

        for (f, coeffs) in ((w -> alpha_bd(w, ti, tj, derivative_pars), αs),
                            (w -> beta_bd(w, ti, tj, derivative_pars), βs),
                            (w -> gamma_bd(w, ti, tj, derivative_pars), γs))
            @test central_first_derivative(f, 0.0; h=1e-5) ≈ coeffs[2] rtol=2e-5 atol=2e-7
            @test central_second_derivative(f, 0.0; h=2e-4) / 2 ≈ coeffs[3] rtol=2e-4 atol=2e-6
        end

        z = 0.4
        g_coeffs = vec(sum(joint_pmf_NS_table(12, 4, ti, tj, derivative_pars) .* (z .^ (0:12)), dims=1))
        gz = w -> scalar_joint_pgf(z, w, ti, tj, derivative_pars)
        @test central_first_derivative(gz, 0.0; h=1e-5) ≈ g_coeffs[2] rtol=2e-5 atol=2e-7
        @test central_second_derivative(gz, 0.0; h=2e-4) / 2 ≈ g_coeffs[3] rtol=2e-4 atol=2e-6

        γ1 = gamma_bd(1.0, ti, tj, derivative_pars)
        β1 = beta_bd(1.0, ti, tj, derivative_pars)
        expected_n = β1 / (1 - γ1)^2
        expected_n2factorial = 2β1 * γ1 / (1 - γ1)^3
        ncut = n_truncation(ti, tj, derivative_pars; atol=1e-12)
        @test sum(n * n_marginal_pmf(n, ti, tj, derivative_pars) for n in 0:ncut) + β1 * (γ1^ncut) * (ncut + 1 - ncut * γ1) / (1 - γ1)^2 ≈ expected_n rtol=1e-11
        @test central_first_derivative(zval -> scalar_joint_pgf(zval, 1.0, ti, tj, derivative_pars), 1.0; h=1e-5) ≈ expected_n rtol=1e-8
        @test central_second_derivative(zval -> scalar_joint_pgf(zval, 1.0, ti, tj, derivative_pars), 1.0; h=2e-4) ≈ expected_n2factorial rtol=2e-5

        scut = s_truncation(ti, tj, derivative_pars; atol=1e-12, max_smax=2_000)
        expected_s = sum(s * s_marginal_pmf(s, ti, tj, derivative_pars) for s in 0:scut)
        expected_s2factorial = sum(s * (s - 1) * s_marginal_pmf(s, ti, tj, derivative_pars) for s in 0:scut)
        s_tail = s_marginal_tail(scut, ti, tj, derivative_pars)
        gw = w -> scalar_joint_pgf(1.0, w, ti, tj, derivative_pars)
        @test central_first_derivative(gw, 1.0; h=1e-5) ≈ expected_s rtol=5e-6 atol=max(1e-9, 10s_tail)
        @test central_second_derivative(gw, 1.0; h=2e-4) ≈ expected_s2factorial rtol=2e-4 atol=max(1e-8, 100s_tail)

        table = joint_pmf_NS_table(n_truncation(ti, tj, derivative_pars; atol=1e-11),
                                   s_truncation(ti, tj, derivative_pars; atol=1e-11, max_smax=2_000),
                                   ti, tj, derivative_pars)
        z_inside = 0.55
        w_inside = 0.45
        @test table_pgf_sum(table, z_inside, w_inside) ≈ scalar_joint_pgf(z_inside, w_inside, ti, tj, derivative_pars) atol=3e-10
    end

    # Core ODE invariants: the closed forms must satisfy their defining
    # forward and backward triangular systems, plus scalar PGF equations.
    @testset "core invariant: forward triangular ODE residuals" begin
        ti = 0.2

        for ode_pars in ODE_REGIMES
            for w in FORWARD_W_VALUES
                @test alpha_bd(w, ti, ti, ode_pars) ≈ 0.0 atol=1e-14
                @test beta_bd(w, ti, ti, ode_pars) ≈ 1.0 atol=1e-14
                @test gamma_bd(w, ti, ti, ode_pars) ≈ 0.0 atol=1e-14

                a, b, _ = bd_coefficients(w, ode_pars)
                for tj in FORWARD_TJ_VALUES
                    γij = gamma_bd(w, ti, tj, ode_pars)
                    βij = beta_bd(w, ti, tj, ode_pars)
                    dγ = central_first_derivative(x -> gamma_bd(w, ti, x, ode_pars), tj; h=2e-5)
                    dβ = central_first_derivative(x -> beta_bd(w, ti, x, ode_pars), tj; h=2e-5)
                    dα = central_first_derivative(x -> alpha_bd(w, ti, x, ode_pars), tj; h=2e-5)

                    rhs_γ = (1 - γij) * (ode_pars.λ - a * γij) - ode_pars.ψ * (1 - w) * γij
                    rhs_β = (2a * γij + b) * βij
                    rhs_α = a * βij

                    @test dγ ≈ rhs_γ rtol=2e-7 atol=2e-8
                    @test dβ ≈ rhs_β rtol=2e-6 atol=2e-8
                    @test dα ≈ rhs_α rtol=2e-6 atol=2e-8
                end
            end
        end
    end

    @testset "core invariant: backward triangular ODE residuals" begin
        for backward_pars in ODE_REGIMES
            for w in BACKWARD_W_VALUES
                for t in (0.0, 0.8, 1.6)
                    @test alpha_bd(w, t, t, backward_pars) ≈ 0.0 atol=1e-14
                    @test beta_bd(w, t, t, backward_pars) ≈ 1.0 atol=1e-14
                    @test gamma_bd(w, t, t, backward_pars) ≈ 0.0 atol=1e-14
                end

                a = bd_a(w, backward_pars)
                b = bd_b_backward(w, backward_pars)
                for (ti, tj) in BACKWARD_T_PAIRS
                    αij = alpha_bd(w, ti, tj, backward_pars)
                    βij = beta_bd(w, ti, tj, backward_pars)
                    γij = gamma_bd(w, ti, tj, backward_pars)
                    dα = central_first_derivative(x -> alpha_bd(w, x, tj, backward_pars), ti; h=2e-5)
                    dβ = central_first_derivative(x -> beta_bd(w, x, tj, backward_pars), ti; h=2e-5)
                    dγ = central_first_derivative(x -> gamma_bd(w, x, tj, backward_pars), ti; h=2e-5)

                    rhs_α_quadratic = backward_pars.λ * αij^2 + b * αij + a
                    rhs_α_branching = (1 - αij) * (a - backward_pars.λ * αij) - backward_pars.ψ * (1 - w) * αij
                    rhs_β = (2backward_pars.λ * αij + b) * βij
                    rhs_γ = backward_pars.λ * βij

                    @test rhs_α_quadratic ≈ rhs_α_branching rtol=2e-13 atol=2e-14
                    @test -dα ≈ rhs_α_quadratic rtol=2e-6 atol=2e-8
                    @test -dβ ≈ rhs_β rtol=2e-6 atol=2e-8
                    @test -dγ ≈ rhs_γ rtol=2e-7 atol=2e-8
                end
            end
        end
    end

    @testset "core invariant: backward Kolmogorov PGF residuals" begin
        z_values = (0.0, 0.35, 0.8)
        w_values = (0.0, 0.4, 1.0)

        for backward_pars in ODE_REGIMES
            for z in z_values, w in w_values, (ti, tj) in PGF_T_PAIRS
                F = scalar_joint_pgf(z, w, ti, tj, backward_pars)
                dF = central_first_derivative(x -> scalar_joint_pgf(z, w, x, tj, backward_pars), ti; h=2e-5)
                rhs = backward_generator(F, w, backward_pars)
                @test -dF ≈ rhs rtol=4e-6 atol=3e-8
            end
        end
    end

    @testset "core invariant: backward Kendall specialization" begin
        for backward_pars in KENDALL_REGIMES
            δ = backward_pars.μ + backward_pars.r * backward_pars.ψ
            for (ti, tj) in BACKWARD_T_PAIRS
                ξ = alpha_bd(1.0, ti, tj, backward_pars)
                η = gamma_bd(1.0, ti, tj, backward_pars)
                β1 = beta_bd(1.0, ti, tj, backward_pars)
                dξ = central_first_derivative(x -> alpha_bd(1.0, x, tj, backward_pars), ti; h=2e-5)
                dη = central_first_derivative(x -> gamma_bd(1.0, x, tj, backward_pars), ti; h=2e-5)
                dβ = central_first_derivative(x -> beta_bd(1.0, x, tj, backward_pars), ti; h=2e-5)

                @test β1 ≈ (1 - ξ) * (1 - η) rtol=2e-12 atol=2e-14
                @test -dξ ≈ backward_pars.λ * ξ^2 - (backward_pars.λ + δ) * ξ + δ rtol=2e-6 atol=2e-8
                @test -dη ≈ backward_pars.λ * β1 rtol=2e-7 atol=2e-8
                @test -dβ ≈ (2backward_pars.λ * ξ - (backward_pars.λ + δ)) * β1 rtol=2e-6 atol=2e-8
            end
        end
    end

    @testset "core invariant: forward Kendall identities at w = 1" begin
        ti = 0.0

        for kendall_pars in KENDALL_REGIMES
            @test alpha_bd(1.0, ti, ti, kendall_pars) ≈ 0.0 atol=1e-14
            @test gamma_bd(1.0, ti, ti, kendall_pars) ≈ 0.0 atol=1e-14
            @test beta_bd(1.0, ti, ti, kendall_pars) ≈ 1.0 atol=1e-14

            δ = kendall_pars.μ + kendall_pars.r * kendall_pars.ψ
            for tj in (0.35, 1.0, 1.7)
                ξ = alpha_bd(1.0, ti, tj, kendall_pars)
                η = gamma_bd(1.0, ti, tj, kendall_pars)
                β1 = beta_bd(1.0, ti, tj, kendall_pars)
                @test β1 ≈ (1 - ξ) * (1 - η) rtol=2e-12 atol=2e-14

                dη = central_first_derivative(x -> gamma_bd(1.0, ti, x, kendall_pars), tj; h=2e-5)
                dξ = central_first_derivative(x -> alpha_bd(1.0, ti, x, kendall_pars), tj; h=2e-5)
                @test dη ≈ (kendall_pars.λ - δ * η) * (1 - η) rtol=2e-7 atol=2e-8
                @test dξ ≈ δ * (1 - ξ) * (1 - η) rtol=2e-6 atol=2e-8
            end
        end
    end

    @testset "core invariant: Riccati residual for p" begin
        for riccati_pars in ODE_REGIMES
            tk = 2.5
            @test p_unsampled(tk, tk, riccati_pars) ≈ 1.0 atol=1e-14
            for tj in (0.2, 1.0, 1.9)
                p = p_unsampled(tj, tk, riccati_pars)
                dp = central_first_derivative(x -> p_unsampled(x, tk, riccati_pars), tj; h=2e-5)
                rhs = riccati_pars.μ - (riccati_pars.λ + riccati_pars.μ + riccati_pars.ψ) * p + riccati_pars.λ * p^2
                @test -dp ≈ rhs rtol=2e-6 atol=2e-8
            end
        end
    end

    @testset "public API: reconstructed scalar helpers" begin
        ti = 0.0
        tk = 2.4

        for reconstructed_pars in KENDALL_REGIMES
            for w in (0.0, 0.4, 1.0), tj in (0.35, 1.0, 1.7)
                p = unsampled_probability(tj, tk, reconstructed_pars)
                expected = transformed_alpha_beta_gamma(w, ti, tj, tk, reconstructed_pars)

                @test p ≈ p_unsampled(tj, tk, reconstructed_pars)
                @test transformed_birth_rate(tj, tk, reconstructed_pars) ≈ reconstructed_pars.λ * (1 - p)
                @test transformed_death_rate(tj, tk, reconstructed_pars) ≈ reconstructed_pars.ψ * (reconstructed_pars.r + (1 - reconstructed_pars.r) * p) / (1 - p)
                @test transformed_sampling_rate(tj, tk, reconstructed_pars) ≈ reconstructed_pars.ψ / (1 - p)

                @test reconstructed_alpha_bd(w, ti, tj, tk, reconstructed_pars) ≈ expected.α
                @test reconstructed_beta_bd(w, ti, tj, tk, reconstructed_pars) ≈ expected.β
                @test reconstructed_gamma_bd(w, ti, tj, tk, reconstructed_pars) ≈ expected.γ

                z = 0.55
                @test reconstructed_pgf(z, w, ti, tj, tk, reconstructed_pars) ≈ expected.α + expected.β * z / (1 - expected.γ * z)
            end

            for tj in (0.35, 1.0, 1.7)
                ξ = reconstructed_xi(ti, tj, tk, reconstructed_pars)
                η = reconstructed_eta(ti, tj, tk, reconstructed_pars)
                β1 = reconstructed_beta_bd(1.0, ti, tj, tk, reconstructed_pars)
                @test β1 ≈ (1 - ξ) * (1 - η) rtol=2e-11 atol=2e-13
                @test reconstructed_count_pmf(0, ti, tj, tk, reconstructed_pars) ≈ ξ
                @test reconstructed_count_pmf(1, ti, tj, tk, reconstructed_pars) ≈ (1 - ξ) * (1 - η)
                @test reconstructed_count_pmf(4, ti, tj, tk, reconstructed_pars) ≈ (1 - ξ) * (1 - η) * η^3
                @test sum(reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) for a in 0:200) ≈ 1.0 atol=1e-12
            end
        end

        @test unsampled_probability(1.0, 1.0, pars) ≈ 1 - pars.ρ₀
        @test_throws ArgumentError unsampled_probability(2.0, 1.0, pars)
        @test_throws ArgumentError reconstructed_alpha_bd(1.0, 1.1, 1.0, 2.0, pars)
        @test_throws ArgumentError reconstructed_count_pmf(-1, 0.0, 1.0, 2.0, pars)
        @test_throws ArgumentError transformed_birth_rate(0.0, 1.0, ConstantRateBDParameters(1.0, 0.5, 0.0, 0.0))
    end

    @testset "public API: conditioned reconstructed scalar helpers" begin
        ti = 0.0
        tk = 2.4

        for reconstructed_pars in KENDALL_REGIMES
            for w in (0.0, 0.4, 1.0), tj in (0.35, 1.0, 1.7)
                pᵢ = unsampled_probability(ti, tk, reconstructed_pars)
                qᵢ = 1 - pᵢ
                raw_α = reconstructed_alpha_bd(w, ti, tj, tk, reconstructed_pars)
                raw_β = reconstructed_beta_bd(w, ti, tj, tk, reconstructed_pars)
                raw_γ = reconstructed_gamma_bd(w, ti, tj, tk, reconstructed_pars)

                @test conditioned_reconstructed_alpha_bd(w, ti, tj, tk, reconstructed_pars) ≈ (raw_α - pᵢ) / qᵢ
                @test conditioned_reconstructed_beta_bd(w, ti, tj, tk, reconstructed_pars) ≈ raw_β / qᵢ
                @test conditioned_reconstructed_gamma_bd(w, ti, tj, tk, reconstructed_pars) ≈ raw_γ

                z = 0.55
                raw_pgf = reconstructed_pgf(z, w, ti, tj, tk, reconstructed_pars)
                @test conditioned_reconstructed_pgf(z, w, ti, tj, tk, reconstructed_pars) ≈ (raw_pgf - pᵢ) / qᵢ
            end

            for tj in (0.35, 1.0, 1.7)
                ξ = conditioned_reconstructed_xi(ti, tj, tk, reconstructed_pars)
                η = conditioned_reconstructed_eta(ti, tj, tk, reconstructed_pars)
                β1 = conditioned_reconstructed_beta_bd(1.0, ti, tj, tk, reconstructed_pars)
                @test β1 ≈ (1 - ξ) * (1 - η) rtol=2e-11 atol=2e-13
                @test conditioned_reconstructed_count_pmf(0, ti, tj, tk, reconstructed_pars) ≈ ξ
                @test conditioned_reconstructed_count_pmf(1, ti, tj, tk, reconstructed_pars) ≈ (1 - ξ) * (1 - η)
                @test conditioned_reconstructed_count_pmf(4, ti, tj, tk, reconstructed_pars) ≈ (1 - ξ) * (1 - η) * η^3
                @test sum(conditioned_reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) for a in 0:200) ≈ 1.0 atol=1e-12
            end
        end

        @test_throws ArgumentError conditioned_reconstructed_alpha_bd(1.0, 1.1, 1.0, 2.0, pars)
        @test_throws ArgumentError conditioned_reconstructed_count_pmf(-1, 0.0, 1.0, 2.0, pars)
        @test_throws ArgumentError conditioned_reconstructed_alpha_bd(1.0, 1.0, 1.0, 1.0, ConstantRateBDParameters(λ, μ, ψ, r))
    end

    @testset "public API: reconstructed series, PMF, marginals, and truncation" begin
        ti = 0.0
        tj = 0.85
        tk = 2.4
        reconstructed_pars = ConstantRateBDParameters(1.8, 0.5, 0.7, 0.4)
        smax = 10
        αs, βs, γs = reconstructed_pgf_series(smax, ti, tj, tk, reconstructed_pars)

        w = 0.25
        powers = w .^ (0:smax)
        @test sum(αs .* powers) ≈ reconstructed_alpha_bd(w, ti, tj, tk, reconstructed_pars) atol=1e-11
        @test sum(βs .* powers) ≈ reconstructed_beta_bd(w, ti, tj, tk, reconstructed_pars) atol=1e-11
        @test sum(γs .* powers) ≈ reconstructed_gamma_bd(w, ti, tj, tk, reconstructed_pars) atol=1e-11

        table = reconstructed_joint_pmf_table(9, 7, ti, tj, tk, reconstructed_pars)
        @test size(table) == (10, 8)
        @test table[1, 3] ≈ reconstructed_joint_pmf(0, 2, ti, tj, tk, reconstructed_pars)
        @test table[2, 3] ≈ reconstructed_joint_pmf(1, 2, ti, tj, tk, reconstructed_pars)
        @test table[5, 4] ≈ reconstructed_joint_pmf(4, 3, ti, tj, tk, reconstructed_pars)
        @test all(x -> x >= -1e-13, table)

        z = 0.45
        w_inside = 0.35
        count_cut = reconstructed_count_truncation(ti, tj, tk, reconstructed_pars; atol=1e-11)
        sampling_cut = reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=1e-11, max_smax=2_000)
        pgf_table = reconstructed_joint_pmf_table(count_cut, sampling_cut, ti, tj, tk, reconstructed_pars)
        @test table_pgf_sum(pgf_table, z, w_inside) ≈ reconstructed_pgf(z, w_inside, ti, tj, tk, reconstructed_pars) atol=3e-10

        @test reconstructed_count_pmf(0, ti, tj, tk, reconstructed_pars) ≈ reconstructed_xi(ti, tj, tk, reconstructed_pars)
        @test reconstructed_count_pmf(4, ti, tj, tk, reconstructed_pars) ≈ sum(reconstructed_joint_pmf(4, s, ti, tj, tk, reconstructed_pars) for s in 0:120) atol=1e-12
        @test reconstructed_sampling_marginal_pmf(3, ti, tj, tk, reconstructed_pars) ≈ sum(reconstructed_joint_pmf(a, 3, ti, tj, tk, reconstructed_pars) for a in 0:120) atol=1e-12

        @test reconstructed_count_tail(count_cut, ti, tj, tk, reconstructed_pars) <= 1e-11
        if count_cut > 0
            @test reconstructed_count_tail(count_cut - 1, ti, tj, tk, reconstructed_pars) > 1e-11
        end
        @test sum(reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) for a in 0:count_cut) + reconstructed_count_tail(count_cut, ti, tj, tk, reconstructed_pars) ≈ 1.0

        @test reconstructed_sampling_tail(5, ti, tj, tk, reconstructed_pars) ≈ 1 - sum(reconstructed_sampling_marginal_pmf(s, ti, tj, tk, reconstructed_pars) for s in 0:5) atol=1e-12
        @test reconstructed_sampling_tail(sampling_cut, ti, tj, tk, reconstructed_pars) <= 1e-11
        if sampling_cut > 0
            @test reconstructed_sampling_tail(sampling_cut - 1, ti, tj, tk, reconstructed_pars) > 1e-11
        end

        diagnostic = reconstructed_joint_pmf_table(9, 7, ti, tj, tk, reconstructed_pars; diagnostics=true)
        @test diagnostic.table == table
        @test diagnostic.amax == 9
        @test diagnostic.smax == 7
        @test diagnostic.retained_mass ≈ sum(table)
        @test diagnostic.count_tail_mass ≈ reconstructed_count_tail(9, ti, tj, tk, reconstructed_pars)
        @test diagnostic.sampling_tail_mass ≈ reconstructed_sampling_tail(7, ti, tj, tk, reconstructed_pars)
        @test diagnostic.missing_mass ≈ 1 - diagnostic.retained_mass
        @test diagnostic.count_only_tail_mass + diagnostic.sampling_only_tail_mass + diagnostic.joint_tail_overlap_mass + diagnostic.retained_mass ≈ 1.0 atol=1e-11
        @test diagnostic.count_only_tail_mass + diagnostic.joint_tail_overlap_mass ≈ diagnostic.count_tail_mass atol=1e-11
        @test diagnostic.sampling_only_tail_mass + diagnostic.joint_tail_overlap_mass ≈ diagnostic.sampling_tail_mass atol=1e-11

        audit_amax = reconstructed_count_truncation(ti, tj, tk, reconstructed_pars; atol=1e-10)
        audit_smax = reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=1e-10, max_smax=2_000)
        audit_table = reconstructed_joint_pmf_table(audit_amax, audit_smax, ti, tj, tk, reconstructed_pars)
        for a in 0:audit_amax
            @test sum(audit_table[a + 1, :]) ≈ reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) atol=2e-10
        end
        for s in 0:audit_smax
            @test sum(audit_table[:, s + 1]) ≈ reconstructed_sampling_marginal_pmf(s, ti, tj, tk, reconstructed_pars) atol=2e-10
        end

        @test_throws ArgumentError reconstructed_pgf_series(-1, ti, tj, tk, reconstructed_pars)
        @test_throws ArgumentError reconstructed_pgf_series(2, tj, ti, tk, reconstructed_pars)
        @test_throws ArgumentError reconstructed_joint_pmf(-1, 0, ti, tj, tk, reconstructed_pars)
        @test_throws ArgumentError reconstructed_joint_pmf(0, -1, ti, tj, tk, reconstructed_pars)
        @test_throws ArgumentError reconstructed_count_truncation(ti, tj, tk, reconstructed_pars; atol=-1.0)
        @test_throws ArgumentError reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=-1.0)
        @test_throws ArgumentError reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=1e-14, max_smax=0)
        degenerate_series = reconstructed_pgf_series(2, 0.0, 0.5, 1.0, ConstantRateBDParameters(1.0, 0.5, 0.0, 0.0))
        @test all(v -> all(isfinite, v), degenerate_series)
    end

    @testset "public API: conditioned reconstructed series, PMF, marginals, and truncation" begin
        ti = 0.0
        tj = 0.85
        tk = 2.4
        reconstructed_pars = ConstantRateBDParameters(1.8, 0.5, 0.7, 0.4)
        smax = 30
        raw_αs, raw_βs, raw_γs = reconstructed_pgf_series(smax, ti, tj, tk, reconstructed_pars)
        αs, βs, γs = conditioned_reconstructed_pgf_series(smax, ti, tj, tk, reconstructed_pars)

        pᵢ = unsampled_probability(ti, tk, reconstructed_pars)
        qᵢ = 1 - pᵢ
        expected_αs = copy(raw_αs)
        expected_αs[1] -= pᵢ
        expected_αs ./= qᵢ
        @test αs ≈ expected_αs
        @test βs ≈ raw_βs ./ qᵢ
        @test γs ≈ raw_γs

        for w in (0.0, 0.25, 0.65)
            powers = w .^ (0:smax)
            @test sum(αs .* powers) ≈ conditioned_reconstructed_alpha_bd(w, ti, tj, tk, reconstructed_pars) atol=1e-11
            @test sum(βs .* powers) ≈ conditioned_reconstructed_beta_bd(w, ti, tj, tk, reconstructed_pars) atol=1e-11
            @test sum(γs .* powers) ≈ conditioned_reconstructed_gamma_bd(w, ti, tj, tk, reconstructed_pars) atol=1e-11
        end

        table = conditioned_reconstructed_joint_pmf_table(9, 7, ti, tj, tk, reconstructed_pars)
        @test size(table) == (10, 8)
        @test table[1, 3] ≈ conditioned_reconstructed_joint_pmf(0, 2, ti, tj, tk, reconstructed_pars)
        @test table[2, 3] ≈ conditioned_reconstructed_joint_pmf(1, 2, ti, tj, tk, reconstructed_pars)
        @test table[5, 4] ≈ conditioned_reconstructed_joint_pmf(4, 3, ti, tj, tk, reconstructed_pars)
        @test all(x -> x >= -1e-13, table)

        f = copy(βs)
        for _ in 2:4
            next = zeros(eltype(f), length(f))
            for i in eachindex(next), k in 1:i
                next[i] += γs[k] * f[i - k + 1]
            end
            f = next
        end
        @test conditioned_reconstructed_joint_pmf(0, 5, ti, tj, tk, reconstructed_pars) ≈ αs[6]
        @test conditioned_reconstructed_joint_pmf(4, 5, ti, tj, tk, reconstructed_pars) ≈ f[6]

        z = 0.45
        w_inside = 0.35
        count_cut = conditioned_reconstructed_count_truncation(ti, tj, tk, reconstructed_pars; atol=1e-11)
        sampling_cut = conditioned_reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=1e-11, max_smax=2_000)
        pgf_table = conditioned_reconstructed_joint_pmf_table(count_cut, sampling_cut, ti, tj, tk, reconstructed_pars)
        @test table_pgf_sum(pgf_table, z, w_inside) ≈ conditioned_reconstructed_pgf(z, w_inside, ti, tj, tk, reconstructed_pars) atol=3e-10

        @test conditioned_reconstructed_count_pmf(0, ti, tj, tk, reconstructed_pars) ≈ conditioned_reconstructed_xi(ti, tj, tk, reconstructed_pars)
        @test conditioned_reconstructed_count_pmf(4, ti, tj, tk, reconstructed_pars) ≈ sum(conditioned_reconstructed_joint_pmf(4, s, ti, tj, tk, reconstructed_pars) for s in 0:120) atol=1e-12
        @test conditioned_reconstructed_sampling_marginal_pmf(3, ti, tj, tk, reconstructed_pars) ≈ sum(conditioned_reconstructed_joint_pmf(a, 3, ti, tj, tk, reconstructed_pars) for a in 0:120) atol=1e-12

        @test conditioned_reconstructed_count_tail(5, ti, tj, tk, reconstructed_pars) >= 0
        @test conditioned_reconstructed_count_tail(6, ti, tj, tk, reconstructed_pars) <= conditioned_reconstructed_count_tail(5, ti, tj, tk, reconstructed_pars)
        @test conditioned_reconstructed_count_tail(count_cut, ti, tj, tk, reconstructed_pars) <= 1e-11
        if count_cut > 0
            @test conditioned_reconstructed_count_tail(count_cut - 1, ti, tj, tk, reconstructed_pars) > 1e-11
        end
        @test sum(conditioned_reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) for a in 0:count_cut) + conditioned_reconstructed_count_tail(count_cut, ti, tj, tk, reconstructed_pars) ≈ 1.0

        @test conditioned_reconstructed_sampling_tail(5, ti, tj, tk, reconstructed_pars) ≈ 1 - sum(conditioned_reconstructed_sampling_marginal_pmf(s, ti, tj, tk, reconstructed_pars) for s in 0:5) atol=1e-12
        @test conditioned_reconstructed_sampling_tail(5, ti, tj, tk, reconstructed_pars) >= 0
        @test conditioned_reconstructed_sampling_tail(6, ti, tj, tk, reconstructed_pars) <= conditioned_reconstructed_sampling_tail(5, ti, tj, tk, reconstructed_pars)
        @test conditioned_reconstructed_sampling_tail(sampling_cut, ti, tj, tk, reconstructed_pars) <= 1e-11
        if sampling_cut > 0
            @test conditioned_reconstructed_sampling_tail(sampling_cut - 1, ti, tj, tk, reconstructed_pars) > 1e-11
        end

        diagnostic = conditioned_reconstructed_joint_pmf_table(9, 7, ti, tj, tk, reconstructed_pars; diagnostics=true)
        @test diagnostic.table == table
        @test diagnostic.amax == 9
        @test diagnostic.smax == 7
        @test diagnostic.retained_mass ≈ sum(table)
        @test diagnostic.count_tail_mass ≈ conditioned_reconstructed_count_tail(9, ti, tj, tk, reconstructed_pars)
        @test diagnostic.sampling_tail_mass ≈ conditioned_reconstructed_sampling_tail(7, ti, tj, tk, reconstructed_pars)
        @test diagnostic.missing_mass ≈ 1 - diagnostic.retained_mass
        @test diagnostic.retained_mass + diagnostic.missing_mass ≈ 1.0 atol=1e-12
        @test diagnostic.count_only_tail_mass + diagnostic.sampling_only_tail_mass + diagnostic.joint_tail_overlap_mass + diagnostic.retained_mass ≈ 1.0 atol=1e-11

        audit_amax = conditioned_reconstructed_count_truncation(ti, tj, tk, reconstructed_pars; atol=1e-10)
        audit_smax = conditioned_reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=1e-10, max_smax=2_000)
        audit_table = conditioned_reconstructed_joint_pmf_table(audit_amax, audit_smax, ti, tj, tk, reconstructed_pars)
        for a in 0:audit_amax
            @test sum(audit_table[a + 1, :]) ≈ conditioned_reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) atol=2e-10
        end
        for s in 0:audit_smax
            @test sum(audit_table[:, s + 1]) ≈ conditioned_reconstructed_sampling_marginal_pmf(s, ti, tj, tk, reconstructed_pars) atol=2e-10
        end

        @test_throws ArgumentError conditioned_reconstructed_pgf_series(-1, ti, tj, tk, reconstructed_pars)
        @test_throws ArgumentError conditioned_reconstructed_joint_pmf(-1, 0, ti, tj, tk, reconstructed_pars)
        @test_throws ArgumentError conditioned_reconstructed_joint_pmf(0, -1, ti, tj, tk, reconstructed_pars)
        @test_throws ArgumentError conditioned_reconstructed_count_truncation(ti, tj, tk, reconstructed_pars; atol=-1.0)
        @test_throws ArgumentError conditioned_reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=-1.0)
        @test_throws ArgumentError conditioned_reconstructed_sampling_truncation(ti, tj, tk, reconstructed_pars; atol=1e-14, max_smax=0)
        @test_throws ArgumentError conditioned_reconstructed_pgf_series(2, 1.0, 1.0, 1.0, reconstructed_pars)
        @test_throws ArgumentError conditioned_reconstructed_joint_pmf_table(2, 2, 1.0, 1.0, 1.0, reconstructed_pars)
        @test_throws ArgumentError conditioned_reconstructed_count_tail(2, 1.0, 1.0, 1.0, reconstructed_pars)
        @test_throws ArgumentError conditioned_reconstructed_sampling_tail(2, 1.0, 1.0, 1.0, reconstructed_pars)
    end

    @testset "public API: grouped reconstructed sampling-time likelihood" begin
        removal_pars = ConstantRateBDParameters(1.8, 0.5, 0.7, 1.0)
        nonremoval_pars = ConstantRateBDParameters(1.8, 0.5, 0.7, 0.4)
        t0 = 0.0
        times = [0.4, 0.9, 1.3]
        counts = [1, 0, 2]
        tl = 1.8

        function brute_grouped_likelihood(
            t0,
            sampling_times,
            sample_counts,
            pars;
            tℓ=last(sampling_times),
            labelled_samples=false,
            terminal_condition=:terminated,
        )
            remaining = reverse(cumsum(reverse(sample_counts)))

            f = Dict{Int,Float64}(1 => 1.0)
            u = t0

            for i in eachindex(sampling_times)
                ti = sampling_times[i]
                c = sample_counts[i]
                before_max = remaining[i]
                after_max = i == length(sampling_times) ? 0 : remaining[i + 1]

                g = Dict{Int,Float64}()

                for (a, mass) in f
                    a < 1 && continue
                    for b in a:before_max
                        k = BDUtils._no_sample_reconstructed_kernel(
                            u, ti, tℓ, a, b, pars
                        )
                        g[b] = get(g, b, 0.0) + mass * k
                    end
                end

                ψ̃ = transformed_sampling_rate(ti, tℓ, pars)
                f_new = Dict{Int,Float64}()

                for (b, mass) in g
                    d = b - c
                    0 <= d <= after_max || continue

                    jump = BDUtils._grouped_removal_sampling_jump(
                        b, c, ψ̃; labelled_samples=labelled_samples
                    )

                    f_new[d] = get(f_new, d, 0.0) + mass * jump
                end

                f = f_new
                u = ti
            end

            if terminal_condition == :terminated
                return get(f, 0, 0.0)
            elseif terminal_condition == :any
                return sum(values(f))
            else
                throw(ArgumentError("unsupported terminal_condition"))
            end
        end

        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.4, 0.9], [1], removal_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, Float64[], Int[], removal_pars)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.9, 0.4], [1, 1], removal_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.4], [-1], removal_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.4], [0], removal_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(0.4, [0.4], [1], removal_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.4, 1.9], [1, 1], removal_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.4], [1], nonremoval_pars; tℓ=tl)
        @test_throws ArgumentError grouped_sampling_time_likelihood(t0, [0.4], [1], removal_pars; tℓ=tl, terminal_condition=:unsupported)

        @test grouped_sampling_time_likelihood(t0, times, counts, removal_pars) ≈
            grouped_sampling_time_likelihood(t0, times, counts, removal_pars; tℓ=last(times))

        t1 = 0.6
        explicit_tl = 1.4
        ψ̃ = transformed_sampling_rate(t1, explicit_tl, removal_pars)
        @test grouped_sampling_time_likelihood(t0, [t1], [1], removal_pars; tℓ=explicit_tl) ≈
            BDUtils._no_sample_reconstructed_kernel(t0, t1, explicit_tl, 1, 1, removal_pars) * ψ̃

        c = 3
        expected_unlabelled =
            BDUtils._no_sample_reconstructed_kernel(t0, t1, explicit_tl, 1, c, removal_pars) *
            binomial(c, c) * ψ̃^c
        expected_labelled =
            BDUtils._no_sample_reconstructed_kernel(t0, t1, explicit_tl, 1, c, removal_pars) *
            BDUtils._falling_factorial(c, c) * ψ̃^c
        @test grouped_sampling_time_likelihood(t0, [t1], [c], removal_pars; tℓ=explicit_tl) ≈ expected_unlabelled
        @test grouped_sampling_time_likelihood(t0, [t1], [c], removal_pars; tℓ=explicit_tl, labelled_samples=true) ≈ expected_labelled

        ratio_times = [0.4, 0.9, 1.3]
        ratio_counts = [2, 1, 3]
        ratio_tl = 1.8
        unlabelled = grouped_sampling_time_likelihood(
            t0, ratio_times, ratio_counts, removal_pars; tℓ=ratio_tl
        )
        labelled = grouped_sampling_time_likelihood(
            t0, ratio_times, ratio_counts, removal_pars;
            tℓ=ratio_tl,
            labelled_samples=true,
        )
        @test labelled ≈ unlabelled * prod(factorial, ratio_counts)

        small_times = [0.5, 1.1]
        small_counts = [1, 2]
        small_tl = 1.4
        @test grouped_sampling_time_likelihood(
            t0, small_times, small_counts, removal_pars; tℓ=small_tl
        ) ≈ brute_grouped_likelihood(
            t0, small_times, small_counts, removal_pars; tℓ=small_tl
        )
        @test grouped_sampling_time_likelihood(
            t0, small_times, small_counts, removal_pars;
            tℓ=small_tl,
            labelled_samples=true,
        ) ≈ brute_grouped_likelihood(
            t0, small_times, small_counts, removal_pars;
            tℓ=small_tl,
            labelled_samples=true,
        )
        @test grouped_sampling_time_likelihood(
            t0, small_times, small_counts, removal_pars;
            tℓ=small_tl,
            terminal_condition=:any,
        ) ≈ brute_grouped_likelihood(
            t0, small_times, small_counts, removal_pars;
            tℓ=small_tl,
            terminal_condition=:any,
        )

        b = 5
        ψ = 0.8
        @test BDUtils._grouped_removal_sampling_jump(b, 2, ψ) ≈ binomial(b, 2) * ψ^2
        @test BDUtils._grouped_removal_sampling_jump(b, 3, ψ; labelled_samples=true) ≈ BDUtils._falling_factorial(b, 3) * ψ^3
        @test BDUtils._grouped_removal_sampling_jump(2, 3, ψ) == 0

        state_lengths = Int[]
        remaining = reverse(cumsum(reverse(counts)))
        f = zeros(Float64, remaining[1] + 1)
        f[2] = 1.0
        u = t0
        for i in eachindex(times)
            before_max = remaining[i]
            g = zeros(Float64, before_max + 1)
            for a in 1:(length(f) - 1), b2 in a:before_max
                g[b2 + 1] += f[a + 1] *
                    BDUtils._no_sample_reconstructed_kernel(u, times[i], tl, a, b2, removal_pars)
            end
            after_max = i == length(times) ? 0 : remaining[i + 1]
            next = zeros(Float64, after_max + 1)
            ψi = transformed_sampling_rate(times[i], tl, removal_pars)
            for b2 in counts[i]:before_max
                d = b2 - counts[i]
                d <= after_max || continue
                next[d + 1] += g[b2 + 1] * BDUtils._grouped_removal_sampling_jump(b2, counts[i], ψi)
            end
            push!(state_lengths, length(next))
            f = next
            u = times[i]
        end
        @test state_lengths == [remaining[2] + 1, remaining[3] + 1, 1]
        @test length(BDUtils._grouped_sampling_time_filter(t0, times, counts, removal_pars; tℓ=tl)) == 1

        terminated = grouped_sampling_time_likelihood(t0, times, counts, removal_pars; tℓ=tl)
        any_terminal = grouped_sampling_time_likelihood(t0, times, counts, removal_pars; tℓ=tl, terminal_condition=:any)
        @test any_terminal ≈ sum(BDUtils._grouped_sampling_time_filter(t0, times, counts, removal_pars; tℓ=tl))
        @test any_terminal >= terminated
    end

    @testset "algebraic identities: conditioned reconstructed process" begin
        identity_pars = (
            ConstantRateBDParameters(1.4, 0.6, 0.7, 1.0),
            ConstantRateBDParameters(1.8, 0.5, 0.7, 0.4),
            ConstantRateBDParameters(0.9, 1.1, 0.4, 0.6),
            ConstantRateBDParameters(1.5, 0.2, 2.5, 0.95),
        )
        triples = ((0.0, 0.55, 1.8), (0.2, 0.9, 2.4))
        quadruples = ((0.0, 0.45, 1.1, 2.0), (0.2, 0.8, 1.5, 2.7))

        function count_convolve(x, y)
            out = zeros(promote_type(eltype(x), eltype(y)), length(x) + length(y) - 1)
            for i in eachindex(x), j in eachindex(y)
                out[i + j - 1] += x[i] * y[j]
            end
            return out
        end

        for reconstructed_pars in identity_pars
            for (ti, tj, tk) in triples
                @test conditioned_reconstructed_pgf(1.0, 1.0, ti, tj, tk, reconstructed_pars) ≈ 1.0 rtol=1e-10 atol=1e-12

                α1 = conditioned_reconstructed_alpha_bd(1.0, ti, tj, tk, reconstructed_pars)
                β1 = conditioned_reconstructed_beta_bd(1.0, ti, tj, tk, reconstructed_pars)
                γ1 = conditioned_reconstructed_gamma_bd(1.0, ti, tj, tk, reconstructed_pars)
                @test α1 + β1 / (1 - γ1) ≈ 1.0 rtol=1e-10 atol=1e-12

                @test conditioned_reconstructed_alpha_bd(0.0, ti, tj, tk, reconstructed_pars) ≈ 0.0 atol=1e-12
                @test conditioned_reconstructed_pgf(0.0, 0.0, ti, tj, tk, reconstructed_pars) ≈ 0.0 atol=1e-12

                β0 = conditioned_reconstructed_beta_bd(0.0, ti, tj, tk, reconstructed_pars)
                γ0 = conditioned_reconstructed_gamma_bd(0.0, ti, tj, tk, reconstructed_pars)
                for z in (0.0, 0.2, 0.6, 0.9)
                    @test conditioned_reconstructed_pgf(z, 0.0, ti, tj, tk, reconstructed_pars) ≈
                        β0 * z / (1 - γ0 * z) rtol=1e-10 atol=1e-12
                end

                ξ = conditioned_reconstructed_xi(ti, tj, tk, reconstructed_pars)
                η = conditioned_reconstructed_eta(ti, tj, tk, reconstructed_pars)
                single = [conditioned_reconstructed_count_pmf(a, ti, tj, tk, reconstructed_pars) for a in 0:400]
                two_lineage = count_convolve(single, single)
                three_lineage = count_convolve(two_lineage, single)
                @test sum(two_lineage) ≈ 1.0 rtol=1e-10 atol=1e-11
                @test sum(three_lineage) ≈ 1.0 rtol=1e-10 atol=1e-11
                @test ξ + (1 - ξ) * (1 - η) / (1 - η) ≈ 1.0 rtol=1e-10 atol=1e-12
            end

            for (ti, tj, tk, tl) in quadruples
                β_ik = conditioned_reconstructed_beta_bd(0.0, ti, tk, tl, reconstructed_pars)
                β_ij = conditioned_reconstructed_beta_bd(0.0, ti, tj, tl, reconstructed_pars)
                β_jk = conditioned_reconstructed_beta_bd(0.0, tj, tk, tl, reconstructed_pars)
                γ_ik = conditioned_reconstructed_gamma_bd(0.0, ti, tk, tl, reconstructed_pars)
                γ_ij = conditioned_reconstructed_gamma_bd(0.0, ti, tj, tl, reconstructed_pars)
                γ_jk = conditioned_reconstructed_gamma_bd(0.0, tj, tk, tl, reconstructed_pars)

                @test β_ik ≈ β_ij * β_jk rtol=1e-10 atol=1e-12
                @test γ_ik ≈ γ_jk + γ_ij * β_jk rtol=1e-10 atol=1e-12

                for z in (0.0, 0.15, 0.5, 0.85)
                    direct = conditioned_reconstructed_pgf(z, 0.0, ti, tk, tl, reconstructed_pars)
                    inner = conditioned_reconstructed_pgf(z, 0.0, tj, tk, tl, reconstructed_pars)
                    composed = conditioned_reconstructed_pgf(inner, 0.0, ti, tj, tl, reconstructed_pars)
                    @test direct ≈ composed rtol=1e-10 atol=1e-12
                end
            end
        end
    end

    # Extended reconstructed/conditioned residuals now exercise the public API.
    @testset "extended invariant: transformed-system residuals" begin
        ti = 0.0
        tk = 2.4

        for transformed_pars in KENDALL_REGIMES
            for w in (0.0, 0.4, 1.0), tj in (0.35, 1.0, 1.7)
                α = reconstructed_alpha_bd(w, ti, tj, tk, transformed_pars)
                β = reconstructed_beta_bd(w, ti, tj, tk, transformed_pars)
                γ = reconstructed_gamma_bd(w, ti, tj, tk, transformed_pars)
                λ̃ = transformed_birth_rate(tj, tk, transformed_pars)
                μ̃ = transformed_death_rate(tj, tk, transformed_pars)
                ψ̃ = transformed_sampling_rate(tj, tk, transformed_pars)
                dγ = central_first_derivative(x -> reconstructed_gamma_bd(w, ti, x, tk, transformed_pars), tj; h=2e-5)
                dβ = central_first_derivative(x -> reconstructed_beta_bd(w, ti, x, tk, transformed_pars), tj; h=2e-5)
                dα = central_first_derivative(x -> reconstructed_alpha_bd(w, ti, x, tk, transformed_pars), tj; h=2e-5)

                rate_sum = λ̃ + μ̃ * w + ψ̃ * (1 - w)
                rhs_γ = λ̃ - rate_sum * γ + μ̃ * w * γ^2
                rhs_β = (2μ̃ * w * γ - rate_sum) * β
                rhs_α = μ̃ * w * β

                @test dγ ≈ rhs_γ rtol=5e-6 atol=2e-7
                @test dβ ≈ rhs_β rtol=8e-6 atol=2e-7
                @test dα ≈ rhs_α rtol=8e-6 atol=2e-7
            end
        end
    end

    @testset "extended invariant: transformed Kendall identities" begin
        ti = 0.0
        tk = 2.4

        for transformed_pars in KENDALL_REGIMES
            for tj in (0.35, 1.0, 1.7)
                ξ = reconstructed_xi(ti, tj, tk, transformed_pars)
                η = reconstructed_eta(ti, tj, tk, transformed_pars)
                β1 = reconstructed_beta_bd(1.0, ti, tj, tk, transformed_pars)
                λ̃ = transformed_birth_rate(tj, tk, transformed_pars)
                μ̃ = transformed_death_rate(tj, tk, transformed_pars)
                @test β1 ≈ (1 - ξ) * (1 - η) rtol=2e-11 atol=2e-13

                dη = central_first_derivative(x -> reconstructed_eta(ti, x, tk, transformed_pars), tj; h=2e-5)
                dξ = central_first_derivative(x -> reconstructed_xi(ti, x, tk, transformed_pars), tj; h=2e-5)
                @test dη ≈ (λ̃ - μ̃ * η) * (1 - η) rtol=5e-6 atol=2e-7
                @test dξ ≈ μ̃ * (1 - ξ) * (1 - η) rtol=8e-6 atol=2e-7
            end
        end
    end

    @testset "extinction and survival helpers" begin
        λ0, μ0, ψ0, r0 = pars.λ, pars.μ, pars.ψ, pars.r

        @test E_constant(0.0, λ0, μ0, ψ0) == 1.0
        @test E_constant(0.0, λ0, μ0, ψ0; ρ₀=pars.ρ₀) == 1 - pars.ρ₀
        @test E_constant(0.0, pars) == 0.75
        @test g_constant(0.0, λ0, μ0, ψ0) == 0.0
        @test g_constant(0.0, pars) == 0.0

        E1 = E_constant(1.0, λ0, μ0, ψ0)
        g1 = g_constant(1.0, λ0, μ0, ψ0)
        @test E_constant(1.0, pars) ≈ E_constant(1.0, λ0, μ0, ψ0; ρ₀=pars.ρ₀)
        @test g_constant(1.0, pars) ≈ g_constant(1.0, λ0, μ0, ψ0; ρ₀=pars.ρ₀)
        @test isfinite(E1)
        @test isfinite(g1)
        @test 0.0 <= E1 <= 1.0
        @test logaddexp(log(0.25), log(0.75)) ≈ 0.0 atol=eps(Float64)

        @test_throws ArgumentError E_constant(1.0, 0.0, μ0, ψ0)
        @test_throws ArgumentError E_constant(1.0, λ0, μ0, ψ0; ρ₀=-0.1)
        @test_throws ArgumentError g_constant(NaN, λ0, μ0, ψ0)
    end

    @testset "TreeSim likelihood benchmark and admissibility" begin
        λ0, μ0, ψ0, r0 = pars.λ, pars.μ, pars.ψ, pars.r
        tree = tiny_tree()
        @test validate_tree(tree; require_single_root=true, require_reachable=true)

        ll = bd_loglikelihood_constant(tree, λ0, μ0, ψ0, r0)
        @test isfinite(ll)
        @test ll ≈ -1.6722221934689507
        @test bd_loglikelihood_constant(tree, ConstantRateBDParameters(λ0, μ0, ψ0, r0)) ≈ ll
        @test bd_loglikelihood_constant(tree, pars) ≈ bd_loglikelihood_constant(tree, λ0, μ0, ψ0, r0; ρ₀=pars.ρ₀)

        ll_ascii = bd_loglikelihood_constant(tree, 2, 0.5, 0.4, 0.7)
        @test ll_ascii ≈ ll

        @test_throws ArgumentError bd_loglikelihood_constant(tree, 0.0, μ0, ψ0, r0)
        @test_throws ArgumentError bd_loglikelihood_constant(tree, λ0, μ0, 0.0, r0)
        @test_throws ArgumentError bd_loglikelihood_constant(tree, λ0, μ0, ψ0, -0.01)
        @test_throws ArgumentError bd_loglikelihood_constant(tree, λ0, μ0, ψ0, r0; ρ₀=1.01)

        analytically_invalid = unsampled_unary_tree()
        @test validate_tree(analytically_invalid; require_single_root=true, require_reachable=true)
        @test_throws ArgumentError bd_loglikelihood_constant(analytically_invalid, λ, μ, ψ, r)

        @test_throws ArgumentError bd_loglikelihood_constant(Tree(), λ, μ, ψ, r)
        @test_throws ArgumentError bd_loglikelihood_constant(root_only_tree(), λ, μ, ψ, r)
    end

    @testset "constant-rate fitting output" begin
        fit = fit_bd_full(
            tiny_tree();
            param=RateParameterization(BDFixedSpec(:λ, λ)),
            r=r,
            θ_init=log.([μ, ψ]),
        )
        @test fit.constant_rates isa ConstantRateBDParameters
        @test fit.constant_rates.λ == fit.rates.λ
        @test fit.constant_rates.μ == fit.rates.μ
        @test fit.constant_rates.ψ == fit.rates.ψ
        @test fit.constant_rates.r == r
        @test fit.constant_rates.ρ₀ == 0.0
    end

    @testset "reconstructed tree statistics analytics" begin
        stats_pars = ConstantRateBDParameters(1.35, 0.45, 0.75, 0.65)
        t0 = 0.0
        T = 3.0

        @test reconstructed_y(t0, T, stats_pars) ≈ 1 - unsampled_probability(t0, T, stats_pars)
        rates = reconstructed_effective_rates(0.5, T, stats_pars)
        @test rates.b ≈ transformed_birth_rate(0.5, T, stats_pars)
        @test rates.d ≈ transformed_death_rate(0.5, T, stats_pars)
        @test rates.R ≈ rates.b + rates.d

        @test reconstructed_mean_lineages(t0, t0, T, stats_pars) ≈ 1.0
        @test reconstructed_one_tip_probability(T, T, stats_pars) ≈ 1.0
        @test isfinite(expected_reconstructed_cherries(t0, T, stats_pars))
        @test expected_reconstructed_cherries(t0, T, stats_pars) > 0

        q_from_internal = 1 - BDUtils._quad_simpson(
            ℓ -> reconstructed_internal_branch_density(ℓ, t0, T, stats_pars),
            t0,
            T;
            n=1024,
        )
        @test q_from_internal ≈ reconstructed_one_tip_probability(t0, T, stats_pars) atol=1e-8

        tree_counts = reconstructed_tree_stat_counts(tiny_tree())
        @test tree_counts.node_count == 1
        @test tree_counts.cherries == 1
        @test tree_counts.internal_branches == 1
        @test tree_counts.external_branches == 2
    end

    @testset "constant-rate numerical regression regimes" begin
        tree = tiny_tree()

        @test bd_loglikelihood_constant(tree, 1e-9, 1e-12, 1e-12, 1e-6) ≈ -103.27978391012593
        @test bd_loglikelihood_constant(tree, 50.0, 10.0, 5.0, 0.99) ≈ -11.941695345332093
        @test bd_loglikelihood_constant(tree, 2.0, 0.5, 1e-9, 0.0) ≈ -59.312744030768314

        close_times = Tree(
            [0.0, 1e-10, 2e-10],
            [2, 0, 0],
            [3, 0, 0],
            [0, 1, 1],
            [Root, SampledLeaf, SampledLeaf],
            [0, 0, 0],
            [0, 101, 102],
        )
        @test isfinite(bd_loglikelihood_constant(close_times, λ, μ, ψ, r))
    end
end
