using BDUtils, Printf
include("../test/generalized/c2e_reference_datasets.jl")
const ETAS=(0.1,0.5,0.9,0.99,0.999); const DEGS=(1,5,10,20,50,100)
function nbpoly(η,d,T=Float64)
 e=T(η); num=T[(1-e)^d]; den=T[]
 for j in 0:d
  c=one(T)
  for k in 1:j; c*=T(d-j+k)/T(k); end
  push!(den,c*(-e)^j)
 end
 rational_likelihood(num,den)
end
println("eta,d,cond(z=1),eval_relative,z=1,first_moment_relative,second_moment_relative,coeff_max_relative")
for η in ETAS,d in DEGS
 f=nbpoly(η,d); cond=((1+η)/(1-η))^d; evalerr=0.; coefferr=0.
 for z in (0.,0.5,0.9,0.99,0.999,1.)
  ref=((1-η)/(1-η*z))^d; evalerr=max(evalerr,abs(likelihood_value(f,z)-ref)/max(abs(ref),eps()))
 end
 for n in (0,1,5,20,50,100)
  ref=(1-η)^d*prod((n+j)/j for j in 1:d-1;init=1.)*η^n
  coefferr=max(coefferr,abs(likelihood_coefficient(f,n)-ref)/max(abs(ref),1e-300))
 end
 m1=d*η/(1-η);m2=d*(d+1)*η^2/(1-η)^2
 println(η,",",d,",",cond,",",evalerr,",",abs(likelihood_value(f,1)-1),",",abs(likelihood_derivative(f,1,1)-m1)/m1,",",abs(likelihood_derivative(f,1,2)-m2)/m2,",",coefferr)
end
println("Comparative microbenchmark d=20 eta=.9: positive nodes vs expanded ratio")
η=.9;d=20; pr=positive_product(positive_constant((1-η)^d),(positive_resolvent(1.,η) for _ in 1:d)...); rr=nbpoly(η,d)
for _ in 1:3; positive_value(pr,.99); likelihood_value(rr,.99); end
@time for _ in 1:10000; positive_value(pr,.99); end
@time for _ in 1:10000; likelihood_value(rr,.99); end
println("alloc bytes positive=", @allocated positive_value(pr,.99)," ratio=",@allocated likelihood_value(rr,.99)," sizes positive nodes=",positive_size(pr)," ratio coeffs=",length(rr.numerator)+length(rr.denominator))
println("cutoff metric maxima (hidden PMF; post summaries across common times)")
for case in c2e_reference_cases()
 rs=[c2e_evaluate_reference_case(case;cutoff=n) for n in (20,40,80)]
 print(case.name)
 for j in 1:2
  a,b=rs[j],rs[j+1];tv=0.;dm=0.;dv=0.;dq=0.;bd=0.
  for t in intersect(collect(keys(a.smoothed)),collect(keys(b.smoothed)))
   x=a.smoothed[t].post;y=b.smoothed[t].post;n=max(length(x.hidden_pmf),length(y.hidden_pmf));px=zeros(n);py=zeros(n);px[1:length(x.hidden_pmf)].=x.hidden_pmf;py[1:length(y.hidden_pmf)].=y.hidden_pmf
   tv=max(tv,.5sum(abs.(px.-py)));dm=max(dm,abs(x.mean_hidden-y.mean_hidden));dv=max(dv,abs(x.variance_hidden-y.variance_hidden));bd=max(bd,px[end],py[end])
   for q in (.05,.5,.95);dq=max(dq,abs(x.quantile_hidden(q)-y.quantile_hidden(q)));end
  end
  println(" ",((20,40),(40,80))[j]," TV=",tv," mean=",dm," variance=",dv," quantile=",dq," boundary=",bd)
 end
end
