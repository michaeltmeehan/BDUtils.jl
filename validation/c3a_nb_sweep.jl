using BDUtils,Printf
function nb(η,d,T=Float64)
 e=T(η); n=T[(1-e)^d]; den=T[]
 for j=0:d; c=one(T);for k=1:j;c*=T(d-j+k)/T(k);end;push!(den,c*(-e)^j);end
 rational_likelihood(n,den)
end
for η in (.1,.5,.9,.99,.999),d in (1,5,10,20,50,100)
 f=nb(η,d); er=0.;ec=0.
 for z in (.99,.999,1.);ref=((1-η)/(1-η*z))^d;er=max(er,abs(likelihood_value(f,z)-ref)/max(abs(ref),eps()));end
 for n in (0,5,20,50,100);ref=(1-η)^d*prod((n+j)/j for j=1:d-1;init=1.)*η^n;ec=max(ec,abs(likelihood_coefficient(f,n)-ref)/max(ref,1e-300));end
 println(η,",",d,",",er,",",ec)
end
for η in (.99,.999),d in (20,100)
 setprecision(BigFloat,256) do
 e=BigFloat(η); f=nb(η,d,BigFloat);z=BigFloat("0.999");ref=((1-e)/(1-e*z))^d; println("big ",η," ",d," eval rel ",abs(likelihood_value(f,z)-ref)/ref)
 end
end
