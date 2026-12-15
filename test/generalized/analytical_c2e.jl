using Test, BDUtils
include("c2e_reference_datasets.jl")
@testset "analytical C2e non-cumulative fixtures" begin
    for case in c2e_reference_cases()[1:5]
        @testset "$(case.name)" begin
            initial=positive_forward(positive_monomial(1.0,1))
            a=analytical_smooth(case.model,initial,case.observations,1.0;
                genealogy=case.genealogy,initial_lineages=case.k0,query_times=case.times)
            ref=c2e_evaluate_reference_case(case;cutoff=40)
            ref20=c2e_evaluate_reference_case(case;cutoff=20)
            ref60=c2e_evaluate_reference_case(case;cutoff=60)
            ref80=c2e_evaluate_reference_case(case;cutoff=80)
            @test ref20.loglik ≈ ref.loglik atol=1e-6
            @test a.loglik ≈ ref.loglik atol=2e-7
            for t in case.times, side in (:pre,:post)
                smooth=getproperty(a.smoothed[t],side)
                reference=getproperty(ref.smoothed[t],side)
                @test smooth.loglik ≈ a.loglik atol=2e-7
                @test smooth.mean_hidden ≈ reference.mean_hidden atol=2e-6
                @test smooth.variance_hidden ≈ reference.variance_hidden atol=3e-5
                extracted=smooth.probabilities_hidden(20)
                tail=max(0.0,1-sum(extracted))
                reference_tail=sum(reference.hidden_pmf[22:end])
                tv_bound=(sum(abs.(extracted .- reference.hidden_pmf[1:21]))+tail+reference_tail)/2
                @test tv_bound < 1e-5
                for n in 0:10
                    @test extracted[n+1] ≈ reference.hidden_pmf[n+1] atol=2e-7
                end
                for q in (0.05,0.5,0.95)
                    @test smooth.quantile_hidden(q)==reference.quantile_hidden(q)
                    @test smooth.quantile_total(q)==reference.quantile_total(q)
                end
                @test sum(abs.(ref20.smoothed[t].post.hidden_pmf .- reference.hidden_pmf[1:21])) < 1e-5 || side==:pre
                af=getproperty(a.forward[t],side).message
                rf=getproperty(ref.forward[t],side)
                ab=getproperty(a.backward[t],side).message
                rb=getproperty(ref80.backward[t],side)
                rb60=getproperty(ref60.backward[t],side)
                filtered=analytical_forward_summary(af;k=getproperty(a.forward[t],side).k).probabilities_hidden(20)
                filtered_tail=max(0.0,1-sum(filtered))
                forward_tv_bound=(sum(abs.(filtered .- rf.vector[1:21]))+filtered_tail+sum(rf.vector[22:end]))/2
                @test forward_tv_bound < 1e-5
                for n in 0:20
                    @test positive_coefficient(af,n) ≈ rf.vector[n+1]*exp(rf.logscale) atol=2e-7 rtol=2e-6
                    @test backward_value(ab,n) ≈ rb.vector[n+1]*exp(rb.logscale) atol=2e-7 rtol=2e-6
                    @test rb60.vector[n+1]*exp(rb60.logscale) ≈ rb.vector[n+1]*exp(rb.logscale) atol=2e-7 rtol=2e-6
                end
            end
        end
    end
end

@testset "C2e cumulative reference fixtures" begin
    cases=c2e_reference_cases()[6:7]
    for case in cases
        @testset "$(case.name)" begin
            ref20=c2e_evaluate_reference_case(case;cutoff=20)
            ref40=c2e_evaluate_reference_case(case;cutoff=40)
            ref80=c2e_evaluate_reference_case(case;cutoff=80)
            @test ref20.loglik ≈ C2E_REFERENCE_LOG_LIKELIHOODS[case.name] atol=2e-8
            @test ref40.loglik ≈ C2E_REFERENCE_LOG_LIKELIHOODS[case.name] atol=2e-8
            @test ref80.loglik ≈ C2E_REFERENCE_LOG_LIKELIHOODS[case.name] atol=2e-8
            @test ref20.loglik ≈ ref80.loglik atol=2e-8
            for t in filter(t->!any(c->t==c.start||t==c.stop,case.counts),case.times)
                pmf40=ref40.smoothed[t].post.hidden_pmf
                pmf80=ref80.smoothed[t].post.hidden_pmf
                @test sum(abs.(pmf40 .- pmf80[1:length(pmf40)])) < 2e-7
                @test sum(pmf80[length(pmf40)+1:end]) < 2e-7
            end
        end
    end
end
