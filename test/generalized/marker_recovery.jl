using Test, BDUtils
const B = BDUtils
@testset "marker scales and resolvent coefficients" begin
    f(c,s=0.0) = B.PositiveForwardLikelihood(B.positive_constant(c); logscale=s)
    a = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,)=>f(1,log(2)), (1,)=>f(1,log(3))), (2,), log(5))
    b = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,)=>f(1,log(7)), (1,)=>f(1,log(11))), (2,), log(13))
    c = B.positive_marker_convolve(a,b)
    @test B.positive_marker_value(c,0.4,(1,)) ≈ 65*(2*11+3*7) rtol=1e-14
    d = B._pm_sum(a,b)
    @test B.positive_marker_value(d,0.4,(1,)) ≈ 5*3+13*11 rtol=1e-14
    eta = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((1,)=>f(0.2)), (3,), 0.0)
    h = B.positive_marker_resolvent(eta)
    for j in 0:3
        @test B.positive_marker_value(h,0.4,(j,)) ≈ (0.2*0.4)^j
    end
end

@testset "C3c backward cumulative count for state-preserving events" begin
    rate=0.35; duration=0.8; nmax=12; maxcount=4
    model=GeneralizedBDModel([MarkedBranchingMechanism(:neutral,rate,
        [BranchingOutcome(1,1.0,[1])])],1)
    window=[CumulativeCountObservation(:neutral,0.0,duration,maxcount)]
    generator=cumulative_count_generator(model,0.0,nmax,window)
    reference=finite_state_propagator(generator,duration)
    for count in 0:maxcount
        backward=backward_linear_event_count(rate,duration,count)
        for population in 0:nmax
            source=B._cc_state_index(population,(0,),nmax,(maxcount,))
            target=B._cc_state_index(population,(count,),nmax,(maxcount,))
            @test backward_value(backward,population) ≈ reference[source,target] rtol=2e-12 atol=2e-14
        end
    end
    @test backward_logvalue(backward_linear_event_count(0.0,duration,0),0)==0.0
    @test backward_linear_event_count(0.0,duration,1).coefficients==Dict{Tuple{BigFloat,Int},BigFloat}()
    @test backward_linear_event_count(rate,0.0,0).coefficients==Dict((BigFloat(1),0)=>BigFloat(1))
    @test_throws ArgumentError backward_linear_event_count(-rate,duration,1)
    @test_throws ArgumentError backward_linear_event_count(rate,-duration,1)
    @test_throws ArgumentError backward_linear_event_count(rate,duration,-1)
end

@testset "marker-valued LF composition" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:report,0.4,
        [BranchingOutcome(1,0.5,[0]),BranchingOutcome(2,0.5,[1])])],1)
    s=0.0; t=0.6; orders=[2]
    series=transition_marker_series(model,s,t,orders)
    initial=positive_forward(positive_sum(positive_monomial(0.7,2),
        positive_product(positive_resolvent(1.0,0.2),positive_resolvent(1.0,0.1))))
    marked=positive_marker_message(initial,(2,))
    propagated=positive_marker_lf_compose(marked,series)
    for count in 0:2, n in 0:8
        direct=sum(positive_coefficient(initial,n0)*
            marked_transition_coefficient(model,s,t,n0,n,[count]) for n0 in 0:80)
        @test positive_marker_population_value(propagated,n,(count,)) ≈ direct rtol=3e-8 atol=2e-11
    end
    premarked=PositiveMarkerMessage(Dict{Tuple,PositiveForwardLikelihood}(
        (1,)=>positive_forward(positive_monomial(1.0,1))),(2,),0.0)
    shifted=positive_marker_lf_compose(premarked,series)
    for count in 0:1, n in 0:8
        @test positive_marker_population_value(shifted,n,(count+1,)) ≈
            marked_transition_coefficient(model,s,t,1,n,[count]) rtol=3e-8 atol=2e-11
    end

    # The fixed-lineage factor is the marker-valued derivative of the same LF.
    geneal=positive_marker_lf_compose(positive_marker_message(
        positive_forward(positive_monomial(1.0,1)),(2,)),series;genealogy_k=1)
    for count in 0:2, n in 0:8
        direct=sum(marked_transition_coefficient(model,s,t,1,j,[left]) *
            (n-j+1)*marked_transition_coefficient(model,s,t,1,n-j+1,[count-left])
            for left in 0:count for j in 0:n)
        @test positive_marker_population_value(geneal,n,(count,)) ≈ direct rtol=3e-8 atol=2e-11
    end
end

@testset "multivariate marker-valued LF composition" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:report,0.3,
        [BranchingOutcome(2,0.4,[1,0]),BranchingOutcome(1,0.6,[0,1])])],2)
    s=0.0; t=0.5; orders=[1,1]
    series=transition_marker_series(model,s,t,orders)
    initial=positive_marker_message(positive_forward(positive_monomial(1.0,2)),(1,1))
    propagated=positive_marker_lf_compose(initial,series)
    for a in 0:1, b in 0:1, n in 0:10
        @test positive_marker_population_value(propagated,n,(a,b)) ≈
            marked_transition_coefficient(model,s,t,2,n,[a,b]) rtol=4e-8 atol=2e-11
    end
end

@testset "marked intervals with scheduled surveys" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [BranchingOutcome(0,0.4,[1]),BranchingOutcome(1,0.6,[1])])],1)
    observation=LikelihoodObservation(0.5,:presence;value=true,detection=0.7)
    initial=positive_forward(positive_monomial(1.0,1))
    message=positive_marker_message(initial,(1,))
    message=positive_marker_lf_compose(message,transition_marker_series(model,0.0,0.5,[1]))
    message=positive_marker_apply_observation(message,model,observation)
    message=positive_marker_lf_compose(message,transition_marker_series(model,0.5,1.0,[1]))
    analytical_mass=sum(positive_marker_value(message,1.0,(1,)))
    reference=finite_state_cumulative_smooth(model,vcat(0.0,1.0,zeros(7)), [observation],
        [CumulativeCountObservation(:sample,0.0,1.0,1)],1.0,8)
    @test log(analytical_mass) ≈ reference.loglik atol=2e-9
    @test_throws ArgumentError positive_marker_apply_observation(message,model,
        LikelihoodObservation(0.5,:occurrence;mechanism=:sample))
end

@testset "cumulative filtering with fixed genealogy lineages" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.4,
        [BranchingOutcome(0,0.4,[1]),BranchingOutcome(1,0.6,[1])];
        role=GenealogicalSampling)],1)
    windows=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    initial=positive_forward(positive_monomial(1.0,1))
    result=positive_cumulative_forward_filter(model,initial,LikelihoodObservation[],
        windows,1.0;genealogy_k=1)
    cutoff=30; initial_finite=zeros(cutoff+1); initial_finite[2]=1.0
    reference=finite_state_cumulative_smooth(model,initial_finite,
        LikelihoodObservation[],windows,1.0,cutoff;k0=1,
        genealogy=GenealogySchedule(LikelihoodObservation[]),query_times=[1.0])
    @test result.loglik ≈ reference.loglik atol=2e-8
    mass=result.likelihood
    for n in 0:15
        @test positive_marker_population_value(result.message,n,(1,))/mass ≈
            reference.smoothed[1.0].post.hidden_pmf[n+1] atol=2e-8
    end
    @test_throws ArgumentError positive_cumulative_forward_filter(model,initial,
        LikelihoodObservation[],windows,1.0;genealogy_k=-1)

    mixed_model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.2,[BranchingOutcome(2,1.0,[0])];
            role=DemographicEvent),
        MarkedBranchingMechanism(:sample,0.15,
            [BranchingOutcome(0,0.4,[1]),BranchingOutcome(1,0.6,[1])];
            role=GenealogicalSampling)],1)
    genealogy=GenealogySchedule([
        LikelihoodObservation(0.35,:branching;branching_rate=0.3),
        LikelihoodObservation(0.7,:tip;sampling_rate=0.2,removal_probability=0.3)])
    mixed_initial=positive_forward(positive_monomial(1.0,1))
    mixed_result=positive_cumulative_forward_filter(mixed_model,mixed_initial,
        LikelihoodObservation[],windows,1.0;genealogy,genealogy_k=1)
    mixed_reference=finite_state_cumulative_smooth(mixed_model,initial_finite,
        LikelihoodObservation[],windows,1.0,cutoff;k0=1,genealogy,query_times=[1.0])
    @test mixed_result.loglik ≈ mixed_reference.loglik atol=2e-8
    mixed_mass=mixed_result.likelihood
    for n in 0:15
        @test positive_marker_population_value(mixed_result.message,n,(1,))/mixed_mass ≈
            mixed_reference.smoothed[1.0].post.hidden_pmf[n+1] atol=2e-8
    end

    point_message=positive_marker_message(
        positive_forward(positive_monomial(1.0,1)),(1,))
    point_window=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    branch_point=LikelihoodObservation(0.5,:branching;branching_rate=0.3,
        mechanism=:sample)
    branch_marked=positive_marker_apply_genealogy_observation(point_message,
        mixed_model,branch_point,point_window;active=[true],k=1)
    @test positive_marker_value(branch_marked,1,(1,))≈0.3
    @test positive_marker_value(branch_marked,1,(0,))==0
    tip_point=LikelihoodObservation(0.5,:tip;sampling_rate=0.2,
        removal_probability=0.3,mechanism=:sample)
    tip_marked=positive_marker_apply_genealogy_observation(point_message,
        mixed_model,tip_point,point_window;active=[true],k=1)
    @test positive_marker_population_value(tip_marked,1,(1,))≈0.2*0.3
    @test positive_marker_population_value(tip_marked,2,(1,))≈0.2*0.7
    @test positive_marker_value(tip_marked,1,(1,))≈0.2
    @test_throws ArgumentError positive_cumulative_forward_filter(mixed_model,
        mixed_initial,LikelihoodObservation[],windows,1.0;genealogy_k=1,
        genealogy=GenealogySchedule([LikelihoodObservation(0.35,:branching;
            branching_rate=0.3,mechanism=:unknown)]))
    @test_throws ArgumentError positive_cumulative_forward_filter(mixed_model,
        mixed_initial,LikelihoodObservation[],windows,1.0;genealogy_k=1,
        genealogy=GenealogySchedule([
            LikelihoodObservation(0.35,:branching;branching_rate=0.3),
            LikelihoodObservation(0.35,:tip;sampling_rate=0.2)]))
end

@testset "cumulative marker activation and extraction schedule" begin
    rate=0.3
    model=GeneralizedBDModel([MarkedBranchingMechanism(:event,rate,
        [BranchingOutcome(1,1.0)];role=DemographicEvent)],0)
    windows=[CumulativeCountObservation(:event,0.2,0.6,0),
             CumulativeCountObservation(:event,0.6,0.9,1)]
    initial=positive_forward(positive_monomial(1.0,2))
    result=positive_cumulative_forward_filter(model,initial,LikelihoodObservation[],windows,1.0)
    expected=0.18*exp(-0.42)
    @test result.loglik ≈ log(expected) atol=2e-10
    @test result.marker_bounds==(0,1) && result.exact_count_index==(0,1)
    @test result.message.bounds==(0,1)
    @test result.history[0.0].bounds==() && result.history_active_windows[0.0]==Int[]
    @test result.history[0.2].bounds==(0,) && result.history_active_windows[0.2]==[1]
    @test result.history[0.6].bounds==(1,) && result.history_active_windows[0.6]==[2]
    @test result.history[0.9].bounds==() && result.history_active_windows[0.9]==Int[]
    base=positive_marker_message(initial,())
    activated=positive_marker_activate(base,1)
    @test activated.bounds==(1,) && positive_marker_population_value(activated,2,(0,))==1.0
    @test positive_marker_extract(activated,1,0).bounds==()
    @test_throws ArgumentError positive_marker_extract(activated,1,2)
end

@testset "overlapping cumulative windows against augmented reference" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,0.32,[BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:sample,0.18,
            [BranchingOutcome(0,0.35),BranchingOutcome(1,0.65)])],0)
    windows=[CumulativeCountObservation(:sample,0.0,0.7,1),
             CumulativeCountObservation(:birth,0.25,1.0,1)]
    initial=positive_forward(positive_monomial(1.0,1))
    result=positive_cumulative_forward_filter(model,initial,LikelihoodObservation[],windows,1.0)
    message=result.message
    initial=zeros(41); initial[2]=1.0
    reference=finite_state_cumulative_smooth(model,initial,
        LikelihoodObservation[],windows,1.0,40;query_times=[1.0])
    mass=sum(positive_marker_value(message,1.0,(1,1)))
    @test log(mass) ≈ reference.loglik atol=3e-8
    @test result.loglik ≈ reference.loglik atol=3e-8
    for n in 0:20
        @test positive_marker_population_value(message,n,(1,1))/mass ≈
            reference.smoothed[1.0].post.hidden_pmf[n+1] atol=3e-8
    end
    @test_throws ArgumentError positive_marker_apply_interval(message,model,0.0,0.8,windows;active=[true,false])
end

@testset "piecewise-rate marker transition composition" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:event,
        PiecewiseConstantRate([0.4],[0.1,0.7]),
        [BranchingOutcome(2,1.0,[1])])],1)
    initial=positive_marker_message(positive_forward(positive_monomial(1.0,1)),(2,))
    whole=positive_marker_lf_compose(initial,transition_marker_series(model,0.0,1.0,[2]))
    split=positive_marker_lf_compose(initial,transition_marker_series(model,0.0,0.4,[2]))
    split=positive_marker_lf_compose(split,transition_marker_series(model,0.4,1.0,[2]))
    for count in 0:2, n in 0:12
        @test positive_marker_population_value(whole,n,(count,)) ≈
            positive_marker_population_value(split,n,(count,)) rtol=3e-9 atol=2e-11
    end
end

@testset "time-varying cumulative window with survey" begin
    model=GeneralizedBDModel([
        MarkedBranchingMechanism(:birth,PiecewiseConstantRate([0.5],[0.2,0.45]),
            [BranchingOutcome(2,1.0)]),
        MarkedBranchingMechanism(:sample,t->0.1+0.1t,
            [BranchingOutcome(0,0.25),BranchingOutcome(1,0.75)])],0)
    window=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    survey=LikelihoodObservation(0.6,:presence;value=true,detection=0.75)
    result=positive_cumulative_forward_filter(model,
        positive_forward(positive_monomial(1.0,1)),[survey],window,1.0)
    message=result.message
    initial=zeros(41); initial[2]=1.0
    reference=finite_state_cumulative_smooth(model,initial,[survey],window,1.0,40;
        query_times=[1.0])
    mass=sum(positive_marker_value(message,1.0,(1,)))
    @test log(mass) ≈ reference.loglik atol=2e-7
    @test result.loglik ≈ reference.loglik atol=2e-7
    for n in 0:20
        @test positive_marker_population_value(message,n,(1,))/mass ≈
            reference.smoothed[1.0].post.hidden_pmf[n+1] atol=2e-7
    end
    @test !positive_cumulative_forward_filter(model,
        positive_forward(positive_monomial(1.0,1)),
        [LikelihoodObservation(0.7,:occurrence;mechanism=:sample)],window,1.0).impossible
    @test_throws ArgumentError positive_cumulative_forward_filter(model,
        positive_forward(positive_monomial(1.0,1)),
        [LikelihoodObservation(1.0,:presence;value=true)],window,1.0)
end

@testset "exact occurrence increments cumulative counters" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:sample,0.18,
        [BranchingOutcome(0,0.35),BranchingOutcome(1,0.65)])],0)
    window=[CumulativeCountObservation(:sample,0.0,1.0,1)]
    occurrence=LikelihoodObservation(0.5,:occurrence;mechanism=:sample,removal=:unknown)
    result=positive_cumulative_forward_filter(model,
        positive_forward(positive_monomial(1.0,1)),[occurrence],window,1.0)
    initial=zeros(31); initial[2]=1.0
    reference=finite_state_cumulative_smooth(model,initial,[occurrence],window,1.0,30;
        query_times=[1.0])
    mass=sum(positive_marker_value(result.message,1.0,(1,)))
    @test log(mass) ≈ reference.loglik atol=2e-9
    @test result.loglik ≈ reference.loglik atol=2e-9
    for n in 0:20
        @test positive_marker_population_value(result.message,n,(1,))/mass ≈
            reference.smoothed[1.0].post.hidden_pmf[n+1] atol=2e-9
    end
end

@testset "cumulative exact demographic births and deaths" begin
    cases=[
        (name=:birth,offspring=2,initial_population=1,removal=:retained,rate=0.22),
        (name=:death,offspring=0,initial_population=2,removal=:removed,rate=0.31)]
    for case in cases
        model=GeneralizedBDModel([MarkedBranchingMechanism(case.name,case.rate,
            [BranchingOutcome(case.offspring,1.0,[1])];role=DemographicEvent)],1)
        window=[CumulativeCountObservation(case.name,0.0,1.0,1;outcome_indices=[1])]
        occurrence=LikelihoodObservation(0.5,:occurrence;mechanism=case.name,
            source=:hidden,removal=case.removal,mark_index=1)
        result=positive_cumulative_forward_filter(model,
            positive_forward(positive_monomial(1.0,case.initial_population)),
            [occurrence],window,1.0)
        initial=zeros(31); initial[case.initial_population+1]=1.0
        reference=finite_state_cumulative_smooth(model,initial,[occurrence],window,1.0,30;
            query_times=[1.0])
        mass=sum(positive_marker_value(result.message,1.0,(1,)))
        @test result.loglik ≈ reference.loglik atol=2e-9
        @test log(mass) ≈ reference.loglik atol=2e-9
        for n in 0:20
            @test positive_marker_population_value(result.message,n,(1,))/mass ≈
                reference.smoothed[1.0].post.hidden_pmf[n+1] atol=2e-9
        end
    end
    sidebranch_model=GeneralizedBDModel([MarkedBranchingMechanism(:birth,0.22,
        [BranchingOutcome(2,1.0,[1])];role=GenealogicalSampling)],1)
    sidebranch_window=[CumulativeCountObservation(:birth,0.0,1.0,1;outcome_indices=[1])]
    sidebranch=LikelihoodObservation(0.5,:occurrence;mechanism=:birth,
        source=:reconstructed,removal=:retained,mark_index=1)
    message=positive_marker_message(positive_forward(positive_monomial(1.0,1)),(1,))
    propagated=positive_marker_apply_occurrence(message,sidebranch_model,sidebranch,
        sidebranch_window;active=[true],k=1)
    nmax=4
    point_operator=B._cc_lift_occurrence(sidebranch_model,sidebranch,nmax,1,sidebranch_window)
    source=B._cc_state_index(1,(0,),nmax,(1,))
    target=B._cc_state_index(2,(1,),nmax,(1,))
    @test positive_marker_population_value(propagated,2,(1,)) ≈ point_operator[target,source] atol=1e-14
end


@testset "multivariate marked resolvent" begin
    f(c,s=0.0) = B.PositiveForwardLikelihood(B.positive_constant(c); logscale=s)
    eta = B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,0)=>f(0.1,log(2)), (1,0)=>f(0.15,log(2)), (0,1)=>f(0.2,log(2))), (2,2), log(0.5))
    h = B.positive_marker_resolvent(eta)
    z=0.7
    @test B.positive_marker_value(h,z,(0,0)) ≈ 1/(1-0.1z)
    @test B.positive_marker_value(h,z,(1,0)) ≈ 0.15z/(1-0.1z)^2
    @test B.positive_marker_value(h,z,(1,1)) ≈ 2*0.15*0.2*z^2/(1-0.1z)^3
end
@testset "marker population coefficients and scale cancellation" begin
    f(c,s=0.0)=B.PositiveForwardLikelihood(B.positive_constant(c);logscale=s)
    eta=B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((1,)=>f(0.2)),(4,),0.0)
    h=B.positive_marker_resolvent(eta)
    for j in 0:4, n in 0:6
        @test B.positive_coefficient(h.coefficients[(j,)],n)*exp(h.logscale) ≈ (n==j ? 0.2^j : 0.0) atol=1e-15
    end
    a=B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((0,)=>B.positive_forward(B.positive_monomial(1.0,1))),(0,),0.0)
    b=B.PositiveMarkerMessage(Dict{Tuple,B.PositiveForwardLikelihood}((1-1,)=>f(1.0)),(0,),-1000.0)
    sum=B._pm_sum(a,b)
    @test log(B.positive_marker_value(sum,0.0,(0,))) ≈ -1000.0
end

@testset "marked LF population message composition" begin
    model=GeneralizedBDModel([MarkedBranchingMechanism(:report,0.4,
        [BranchingOutcome(1,0.5,[0]),BranchingOutcome(2,0.5,[1])])],1)
    s=0.0; t=0.6; tr=transition_matrix(model,s,t)
    initial=positive_marker_message(positive_forward(positive_monomial(1.0,1)),(2,))
    propagated=positive_marker_lf_compose(initial,tr)
    for markcount in 0:2, n in 0:8
        analytical=positive_marker_population_value(propagated,n,(markcount,))
        direct=markcount==0 ? transition_coefficient(tr,1,n) : 0.0
        @test analytical ≈ direct rtol=2e-9 atol=1e-12
    end
    coeffs=positive_marker_population_coefficient(propagated,2)
    @test positive_marker_value(coeffs,0.3,(1,)) ≈ positive_marker_population_value(propagated,2,(1,))
    k=2
    gprop=positive_marker_lf_compose(initial,tr;genealogy_k=k)
    base=positive_marker_lf_compose(initial,tr)
    dpg=positive_lf_derivative_power(positive_monomial(1.0,0),tr,k)
    dcoeff=[positive_coefficient(dpg,j) for j in 0:8]
    for n in 0:8
        a=positive_marker_population_value(gprop,n,(0,))
        direct=sum(dcoeff[j+1]*positive_marker_population_value(base,n-j,(0,)) for j in 0:n)
        @test a ≈ direct rtol=2e-9 atol=1e-12
    end
end
