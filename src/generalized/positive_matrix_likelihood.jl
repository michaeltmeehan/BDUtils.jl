"""Experimental nonnegative realization L_i = a' T^i b (R29–R37)."""
struct PositiveMatrixLikelihood
    a::Vector{BigFloat}
    T::Matrix{BigFloat}
    b::Vector{BigFloat}
    function PositiveMatrixLikelihood(a,T,b;max_dimension::Integer=512)
        d=length(a)
        0<d<=max_dimension && size(T)==(d,d) && length(b)==d ||
            throw(ArgumentError("invalid or excessive matrix dimension"))
        aa=BigFloat.(a); tt=BigFloat.(T); bb=BigFloat.(b)
        all(x->isfinite(x)&&x>=0,aa) && all(x->isfinite(x)&&x>=0,tt) &&
            all(x->isfinite(x)&&x>=0,bb) || throw(ArgumentError("negative or nonfinite realization"))
        _pmat_radius(tt)<=1+1e-10 || throw(DomainError(T,"spectral radius exceeds one"))
        new(aa,tt,bb)
    end
end
function _pmat_radius(T)
    (istriu(T)||istril(T)) && return maximum(diag(T);init=big(0.0))
    maximum(abs,eigvals(Float64.(T));init=0.0)
end
matrix_diagnostics(L::PositiveMatrixLikelihood)=
    (dimension=length(L.a),spectral_radius=_pmat_radius(L.T))
function matrix_value(L::PositiveMatrixLikelihood,i::Integer)
    i>=0 || throw(ArgumentError("negative population"))
    dot(L.a,L.T^i*L.b)
end
function matrix_logvalue(L::PositiveMatrixLikelihood,i::Integer)
    v=matrix_value(L,i)
    iszero(v) ? -Inf : log(v)
end
function matrix_ratio(L::PositiveMatrixLikelihood,numerator::Integer,denominator::Integer)
    den=matrix_value(L,denominator)
    den>0 || throw(DomainError(den,"zero conditioning likelihood"))
    matrix_value(L,numerator)/den
end
function _pmat_dim(d,limit)
    0<d<=limit || throw(ArgumentError("positive matrix dimension limit exceeded"))
end
_pmat_I(d)=Matrix{BigFloat}(I,d,d)
function _pmat_clean(A)
    tol=256eps(BigFloat)*max(big(1.0),maximum(abs,A;init=big(0.0)))
    minimum(A;init=big(0.0))>=-tol || throw(DomainError(A,"negative matrix function"))
    max.(A,big(0.0))
end
function _pmat_scale(L,c)
    isfinite(c)&&c>=0 || throw(ArgumentError("invalid scale"))
    PositiveMatrixLikelihood(c*L.a,L.T,L.b)
end
matrix_constant(u::Real=1,c::Real=1)=PositiveMatrixLikelihood([c],reshape([u],1,1),[1])

"""Compress independent non-removing presence surveys on a static population.

Equal detection probabilities share a state recording how many surveys still
have no detection. Each additional individual independently leaves each of
those surveys undetected with probability `1-p`. The resulting realization
has dimension `prod(length(group)+1)` over equal-probability groups.
"""
function matrix_repeated_presence(probabilities::AbstractVector{<:Real};max_dimension::Integer=512)
    all(p->isfinite(p)&&0<=p<=1,probabilities) || throw(ArgumentError("invalid detection probability"))
    groups=Dict{BigFloat,Int}()
    for p in probabilities
        q=BigFloat(p); groups[q]=get(groups,q,0)+1
    end
    dimension=prod((big(n)+1 for n in values(groups));init=big(1))
    0<dimension<=max_dimension || throw(ArgumentError("positive matrix dimension limit exceeded"))
    a=BigFloat[1]; T=reshape(BigFloat[1],1,1); b=BigFloat[1]
    for (p,n) in sort!(collect(groups);by=first)
        q=1-p
        block=zeros(BigFloat,n+1,n+1)
        for m in 0:n, j in 0:m
            block[m+1,j+1]=binomial(big(m),j)*q^j*p^(m-j)
        end
        start=zeros(BigFloat,n+1); finish=zeros(BigFloat,n+1)
        start[end]=1; finish[1]=1
        a=kron(a,start); T=kron(T,block); b=kron(b,finish)
    end
    PositiveMatrixLikelihood(a,T,b;max_dimension)
end

function matrix_endpoint(i::Integer)
    i>=0 || throw(ArgumentError("negative endpoint"))
    d=i+1; _pmat_dim(d,512)
    T=zeros(BigFloat,d,d); a=zeros(BigFloat,d); b=zeros(BigFloat,d)
    for j in 1:i; T[j,j+1]=1; end
    a[1]=1; b[end]=1
    PositiveMatrixLikelihood(a,T,b)
end
function matrix_interval(L::PositiveMatrixLikelihood,tr::LFTransition;k::Integer=0)
    k>=0 || throw(ArgumentError("negative lineage count"))
    xi=BigFloat(tr.ξ); beta=BigFloat(tr.β); eta=BigFloat(tr.η)
    all(x->isfinite(x)&&x>=0,(xi,beta,eta)) || throw(ArgumentError("invalid LF transition"))
    eta*_pmat_radius(L.T)<1 || throw(DomainError(eta,"matrix resolvent diverges"))
    I0=_pmat_I(length(L.a))
    R=_pmat_clean((I0-eta*L.T)\I0)
    G=_pmat_clean(xi*I0+beta*L.T*R)
    D=_pmat_clean(beta^k*R^(2k))
    PositiveMatrixLikelihood(_pmat_clean(transpose(D)*L.a),G,L.b)
end

"""Independent backward Riccati/vector ODE propagation for ordinary intervals.
This numerical reference uses Float64 integration and a small matrix limit.
"""
function matrix_interval_ode(L::PositiveMatrixLikelihood,model::GeneralizedBDModel,s::Real,t::Real;
        k::Integer=0,markers=ones(model.nmarks),reltol=1e-10,abstol=1e-12,max_dimension::Integer=64)
    s<=t && k>=0 || throw(ArgumentError("invalid interval"))
    d=length(L.a); _pmat_dim(d,max_dimension)
    d==0 && throw(ArgumentError("empty matrix"))
    I0=Matrix{Float64}(I,d,d)
    initial=vcat(vec(Float64.(L.T)),vec(I0))
    function rhs!(du,u,p,age)
        G=reshape(view(u,1:d*d),d,d); D=reshape(view(u,d*d+1:2d*d),d,d)
        dG=reshape(view(du,1:d*d),d,d); dD=reshape(view(du,d*d+1:2d*d),d,d)
        theta2,theta1,theta0=marked_quadratic(model,t-age,markers)
        dG .= theta2*(G*G)+theta1*G+theta0*I0
        dD .= (2theta2*G+theta1*I0)*D
        nothing
    end
    cuts=sort!([Float64(t-c) for c in _rate_cuts(model,s,t,Float64[]) if s<c<t])
    if s==t
        return L
    end
    sol=solve(ODEProblem(rhs!,initial,(0.0,Float64(t-s))),Tsit5();reltol,abstol,tstops=cuts)
    occursin("Success",string(sol.retcode)) || error("matrix Riccati integration failed")
    u=sol.u[end]
    function clean(x)
        minimum(x)>=-100abstol || throw(DomainError(x,"negative ODE result"))
        BigFloat.(max.(x,0.0))
    end
    G=clean(reshape(u[1:d*d],d,d)); D=clean(reshape(u[d*d+1:2d*d],d,d))
    PositiveMatrixLikelihood(transpose(D^k)*L.a,G,L.b;max_dimension)
end
function _pmat_affine(L,A,B,a,b)
    PositiveMatrixLikelihood(a*L.a,A*L.T+B*_pmat_I(length(L.a)),L.b)
end
function matrix_absence(L::PositiveMatrixLikelihood,p::Real;k::Integer=0)
    0<=p<=1 && k>=0 || throw(ArgumentError("invalid survey"))
    q=1-BigFloat(p); _pmat_affine(L,q,big(0.0),q^k,0)
end
function matrix_presence(L::PositiveMatrixLikelihood,p::Real,r::Real;k::Integer=0,max_dimension::Integer=512)
    0<=p<=1 && 0<=r<=1 && k>=0 || throw(ArgumentError("invalid survey"))
    p=BigFloat(p); r=BigFloat(r); d=length(L.a); _pmat_dim(2d,max_dimension)
    I0=_pmat_I(d); A=p*r*I0+(1-p*r)*L.T; B=(1-p)*L.T
    D=p*r*I0+p*(1-r)*L.T
    ca=1-p*r; cb=1-p
    diff=k==0 ? big(0.0) : p*(1-r)*sum((ca^(k-1-j)*cb^j for j in 0:k-1);init=big(0.0))
    PositiveMatrixLikelihood(vcat(ca^k*L.a,diff*L.a),[A D; zeros(BigFloat,d,d) B],
        vcat(zeros(BigFloat,d),L.b);max_dimension)
end
function matrix_occurrence(L::PositiveMatrixLikelihood,rate::Real,r::Real;
        k::Integer=0,max_dimension::Integer=512,removal::Symbol=:unknown)
    rate>=0 && 0<=r<=1 && k>=0 || throw(ArgumentError("invalid occurrence"))
    removal in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
    d=length(L.a); _pmat_dim(2d,max_dimension)
    removed=removal==:retained ? big(0.0) : BigFloat(r)
    retained=removal==:removed ? big(0.0) : 1-BigFloat(r)
    D=removed*_pmat_I(d)+retained*L.T
    PositiveMatrixLikelihood(BigFloat(rate)*vcat(L.a,k*retained*L.a),
        [L.T D; zeros(BigFloat,d,d) L.T],vcat(zeros(BigFloat,d),L.b);max_dimension)
end
function matrix_genealogy(L::PositiveMatrixLikelihood,kind::Symbol,rate::Real,r::Real=0;k::Integer=1)
    rate>=0 && 0<=r<=1 && k>=0 || throw(ArgumentError("invalid genealogy event"))
    kind==:branching && return _pmat_scale(L,k>0 ? rate : 0)
    kind==:ancestor && return _pmat_scale(L,k*rate*(1-r))
    kind==:tip && return PositiveMatrixLikelihood(L.a,L.T,
        (k>0 ? BigFloat(rate) : big(0.0))*(BigFloat(r)*_pmat_I(length(L.a))+(1-BigFloat(r))*L.T)*L.b)
    throw(ArgumentError("unsupported genealogy event"))
end
function matrix_terminal(rho::Real;k::Integer=0)
    0<=rho<=1 && k>=0 || throw(ArgumentError("invalid terminal sampling"))
    matrix_constant(1-BigFloat(rho),BigFloat(rho)^k)
end

"""Finite-state survey reporting. S0/S1 process undetected/detected individuals.
Reporting processes reconstructed individuals first, then hidden individuals.
"""
function matrix_report(L::PositiveMatrixLikelihood,p::Real,r::Real,S0,S1,alpha,tau;
        k::Integer=0,max_dimension::Integer=512)
    0<=p<=1 && 0<=r<=1 && k>=0 || throw(ArgumentError("invalid survey"))
    h=length(alpha); d=length(L.a); _pmat_dim(h*d,max_dimension)
    size(S0)==size(S1)==(h,h) && length(tau)==h || throw(DimensionMismatch("reporting states"))
    U=BigFloat.(S0); V=BigFloat.(S1); al=BigFloat.(alpha); ta=BigFloat.(tau)
    all(x->isfinite(x)&&x>=0,U) && all(x->isfinite(x)&&x>=0,V) &&
        all(x->isfinite(x)&&x>=0,al) && all(x->isfinite(x)&&0<=x<=1,ta) ||
        throw(ArgumentError("invalid reporting weights"))
    all(sum(U;dims=2).<=1+1e-12) && all(sum(V;dims=2).<=1+1e-12) && sum(al)<=1+1e-12 ||
        throw(ArgumentError("reporting transitions must be substochastic"))
    p=BigFloat(p); r=BigFloat(r); I0=_pmat_I(d)
    A0=(1-p)*L.T; A1=p*(r*I0+(1-r)*L.T)
    BR=(1-p)*U+p*(1-r)*V
    aa=kron(transpose(BR^k)*al,L.a)
    PositiveMatrixLikelihood(aa,kron(U,A0)+kron(V,A1),kron(ta,L.b);max_dimension)
end
function matrix_count(L::PositiveMatrixLikelihood,y::Integer,p::Real,r::Real;
        k::Integer=0,max_dimension::Integer=512,removed_count=nothing)
    y>=0 || throw(ArgumentError("negative count"))
    if removed_count!==nothing
        removed_count isa Integer && 0<=removed_count<=y || throw(ArgumentError("invalid removal count"))
        return _pmat_count_removed(L,y,removed_count,p,r,k,max_dimension)
    end
    h=y+1; _pmat_dim(h*length(L.a),max_dimension)
    S0=_pmat_I(h); S1=zeros(BigFloat,h,h)
    for j in 1:y; S1[j,j+1]=1; end
    alpha=zeros(BigFloat,h); tau=zeros(BigFloat,h); alpha[1]=1; tau[end]=1
    matrix_report(L,p,r,S0,S1,alpha,tau;k,max_dimension)
end
function _pmat_count_removed(L,y,removed,p,r,k,limit)
    0<=p<=1 && 0<=r<=1 && k>=0 || throw(ArgumentError("invalid survey"))
    p=BigFloat(p); r=BigFloat(r); d=length(L.a)
    h=(y+1)*(removed+1); _pmat_dim(h*d,limit)
    T=zeros(BigFloat,h*d,h*d); a=zeros(BigFloat,h*d); b=zeros(BigFloat,h*d)
    block(v,w)=((v*(removed+1)+w)*d+1):((v*(removed+1)+w+1)*d)
    I0=_pmat_I(d)
    for v in 0:y, w in 0:removed
        here=block(v,w)
        T[here,here].=(1-p)*L.T
        v<y && (T[here,block(v+1,w)].=p*(1-r)*L.T)
        v<y && w<removed && (T[here,block(v+1,w+1)].=p*r*I0)
    end
    for v in 0:min(y,k)
        a[block(v,0)].=BigFloat(binomial(big(k),v))*(1-p)^(k-v)*(p*(1-r))^v*L.a
    end
    b[block(y,removed)].=L.b
    PositiveMatrixLikelihood(a,T,b;max_dimension=limit)
end
function matrix_count_range(L::PositiveMatrixLikelihood,lo::Integer,hi::Integer,p::Real,r::Real;
        k::Integer=0,max_dimension::Integer=512)
    0<=lo<=hi || throw(ArgumentError("invalid count range"))
    h=hi+1; _pmat_dim(h*length(L.a),max_dimension)
    S0=_pmat_I(h); S1=zeros(BigFloat,h,h)
    for j in 1:hi; S1[j,j+1]=1; end
    alpha=zeros(BigFloat,h); tau=zeros(BigFloat,h); alpha[1]=1; tau[lo+1:hi+1].=1
    matrix_report(L,p,r,S0,S1,alpha,tau;k,max_dimension)
end
function matrix_threshold(L::PositiveMatrixLikelihood,q::Integer,p::Real,r::Real;
        k::Integer=0,max_dimension::Integer=512)
    q>=1 || throw(ArgumentError("threshold must be positive"))
    h=q+1; _pmat_dim(h*length(L.a),max_dimension)
    S0=_pmat_I(h); S1=zeros(BigFloat,h,h)
    for j in 1:q; S1[j,j+1]=1; end
    S1[end,end]=1
    alpha=zeros(BigFloat,h); tau=zeros(BigFloat,h); alpha[1]=1; tau[end]=1
    matrix_report(L,p,r,S0,S1,alpha,tau;k,max_dimension)
end

"""Upper block Toeplitz map of a matrix polynomial, preserving product order."""
function matrix_toeplitz(coefficients::AbstractVector)
    !isempty(coefficients) || throw(ArgumentError("empty series"))
    d=size(first(coefficients),1); all(A->size(A)==(d,d),coefficients) ||
        throw(DimensionMismatch("matrix series"))
    n=length(coefficients); out=zeros(BigFloat,n*d,n*d)
    for i in 0:n-1, j in i:n-1
        out[i*d+1:(i+1)*d,j*d+1:(j+1)*d].=coefficients[j-i+1]
    end
    out
end

"""Single marked interval coefficient lift. General overlapping matrix markers
remain provisional. The input series is from transition_marker_series.
"""
function matrix_marked_interval(L::PositiveMatrixLikelihood,series,y::Integer;
        k::Integer=0,max_dimension::Integer=512)
    y>=0 && k>=0 || throw(ArgumentError("invalid count or lineages"))
    d=length(L.a); n=y+1; _pmat_dim(n*d,max_dimension)
    all(x->length(x)==n,(series.ξ,series.β,series.η)) || throw(DimensionMismatch("one marker required"))
    shift=zeros(BigFloat,n,n)
    for j in 1:y; shift[j,j+1]=1; end
    scalar(x)=sum((BigFloat(x[j+1])*shift^j for j in 0:y);init=zeros(BigFloat,n,n))
    Tbar=kron(_pmat_I(n),L.T); I0=_pmat_I(n*d)
    xi=kron(scalar(vec(series.ξ)),_pmat_I(d))
    beta=kron(scalar(vec(series.β)),_pmat_I(d))
    eta=kron(scalar(vec(series.η)),_pmat_I(d))
    R=_pmat_clean((I0-eta*Tbar)\I0)
    G=_pmat_clean(xi+beta*Tbar*R)
    D=_pmat_clean((beta*R^2)^k)
    start=kron(BigFloat[1;zeros(n-1)],L.a)
    finish=kron(BigFloat[zeros(n-1);1],L.b)
    PositiveMatrixLikelihood(_pmat_clean(transpose(D)*start),G,finish;max_dimension)
end

function _pmat_sum(A,B,limit)
    n=length(A.a); m=length(B.a); _pmat_dim(n+m,limit)
    PositiveMatrixLikelihood(vcat(A.a,B.a),[A.T zeros(BigFloat,n,m); zeros(BigFloat,m,n) B.T],
        vcat(A.b,B.b);max_dimension=limit)
end
function _pmat_product(A,B,limit)
    n=length(A.a); m=length(B.a); _pmat_dim(n+m,limit)
    # The upper-right block implements coefficient convolution.
    T=[A.T A.T*A.b*transpose(B.a); zeros(BigFloat,m,n) B.T]
    a=vcat(A.a,dot(A.a,A.b)*B.a)
    PositiveMatrixLikelihood(a,T,vcat(zeros(BigFloat,n),B.b);max_dimension=limit)
end
function _pmat_expression(f::PositiveLikelihood,limit)
    f isa PositiveConstant && return matrix_constant(0,f.value)
    if f isa PositiveMonomial
        _pmat_dim(f.power+1,limit)
        return _pmat_scale(matrix_endpoint(f.power),f.coefficient)
    elseif f isa PositiveResolvent
        return matrix_constant(f.pole,f.coefficient)
    elseif f isa PositiveSum
        result=_pmat_expression(first(f.terms),limit)
        for term in Iterators.drop(f.terms,1)
            result=_pmat_sum(result,_pmat_expression(term,limit),limit)
        end
        return result
    elseif f isa PositiveProduct
        result=_pmat_expression(first(f.factors),limit)
        for term in Iterators.drop(f.factors,1)
            result=_pmat_product(result,_pmat_expression(term,limit),limit)
        end
        return result
    end
    throw(ArgumentError("unsupported positive expression"))
end
"""Convert a positive forward expression to a coefficient realization.
The representation can be much larger than the expression graph.
"""
function matrix_forward(f::PositiveForwardLikelihood;max_dimension::Integer=512)
    L=_pmat_expression(f.expression,max_dimension)
    _pmat_scale(L,exp(BigFloat(f.logscale)))
end

"""Pair forward coefficient and backward likelihood realizations."""
function matrix_pair(F::PositiveMatrixLikelihood,L::PositiveMatrixLikelihood;z::Real=1,
        max_dimension::Integer=512)
    0<=z<=1 || throw(ArgumentError("invalid PGF argument"))
    _pmat_dim(length(F.a)*length(L.a),max_dimension)
    R=kron(F.T,L.T); f=kron(F.a,L.a); g=kron(F.b,L.b)
    _pmat_radius(BigFloat(z)*R)<1 || throw(DomainError(z,"subcritical product required"))
    dot(f,_pmat_clean((_pmat_I(length(f))-BigFloat(z)*R)\g))
end

"""Sample the population from a subcritical product realization by absorption.
Zero-potential phases are removed. A step limit raises instead of truncating.
"""
function matrix_phase_sample(rng::AbstractRNG,F::PositiveMatrixLikelihood,L::PositiveMatrixLikelihood;
        max_dimension::Integer=512,max_steps::Integer=100000)
    max_steps>=0 || throw(ArgumentError("negative step limit"))
    _pmat_dim(length(F.a)*length(L.a),max_dimension)
    R=kron(F.T,L.T); f=kron(F.a,L.a); g=kron(F.b,L.b)
    _pmat_radius(R)<1 || throw(DomainError(R,"subcritical product required"))
    v=_pmat_clean((_pmat_I(length(f))-R)\g)
    total=dot(f,v); total>0 || throw(DomainError(total,"zero conditional mass"))
    keep=findall(>(0),v); v=v[keep]; R=R[keep,keep]; f=f[keep]; g=g[keep]
    function choose(weights)
        mass=sum(weights); mass>0 || throw(ErrorException("empty phase distribution"))
        target=BigFloat(rand(rng))*mass; acc=big(0.0)
        for j in eachindex(weights)
            acc+=weights[j]
            acc>target && return j
        end
        throw(ErrorException("phase rounding error"))
    end
    phase=choose(f.*v)
    for steps in 0:max_steps
        weights=vcat(g[phase],vec(R[phase,:]).*v)
        choice=choose(weights)
        choice==1 && return steps
        phase=choice-1
    end
    throw(ErrorException("phase sampling step limit exceeded"))
end

"""Apply a supported recorded observation to a matrix likelihood."""
function matrix_observation(L::PositiveMatrixLikelihood,model,obs::LikelihoodObservation;
        k::Integer=0,max_dimension::Integer=512)
    kind=obs.kind
    if kind in (:count,:presence,:absence,:survey,:unrecorded_survey,:threshold)
        p=get(obs.options,:detection,1.0); r=get(obs.options,:removal_probability,0.0)
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey"))
        removed=get(obs.options,:removed_count,nothing)
        get(obs.options,:removal,:unknown)==:known && removed===nothing &&
            throw(ArgumentError("known removal requires removed_count"))
        if kind==:count
            lo=get(obs.options,:lower,obs.value); hi=get(obs.options,:upper,obs.value)
            if lo==hi
                return matrix_count(L,lo,p,r;k,max_dimension,removed_count=removed)
            end
            removed===nothing || throw(ArgumentError("known removals with count ranges unsupported"))
            return matrix_count_range(L,lo,hi,p,r;k,max_dimension)
        end
        removed===nothing || throw(ArgumentError("known removals require an exact count"))
        kind==:threshold && return matrix_threshold(L,obs.value,p,r;k,max_dimension)
        kind==:absence && return matrix_absence(L,p;k)
        kind==:presence && return Bool(obs.value) ? matrix_presence(L,p,r;k,max_dimension) : matrix_absence(L,p;k)
        q=1-BigFloat(p)*BigFloat(r)
        return _pmat_affine(L,q,BigFloat(p)*BigFloat(r),q^k,0)
    elseif kind==:occurrence
        mech=_observation_mechanism(model,obs); source=get(obs.options,:source,:both)
        source in (:both,:hidden,:reconstructed) || throw(ArgumentError("invalid occurrence source"))
        status=get(obs.options,:removal,:unknown)
        status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        q0=big(0.0); q1=big(0.0)
        for o in mech.outcomes
            mark!==nothing && o.marks[mark]==0 && continue
            o.offspring in (0,1) || throw(ArgumentError("invalid occurrence offspring"))
            _matches_removal(status,o.offspring==0) || continue
            o.offspring==0 ? (q0+=BigFloat(o.probability)) : (q1+=BigFloat(o.probability))
        end
        rate=BigFloat(mechanism_rate(mech,obs.time))
        if source==:reconstructed
            return _pmat_scale(L,rate*q1*k)
        end
        mass=q0+q1
        return matrix_occurrence(L,rate*mass,mass==0 ? 0 : q0/mass;
            k=source==:hidden ? 0 : k,max_dimension)
    elseif kind in (:branching,:tip,:ancestor)
        key=kind==:branching ? :branching_rate : :sampling_rate
        raw=get(obs.options,key,NaN); rate=raw isa Real ? raw : raw(obs.time)
        r=kind==:tip && get(obs.options,:removal,:unknown)==:removed ? 1 :
            kind==:tip && get(obs.options,:removal,:unknown)==:retained ? 0 :
            get(obs.options,:removal_probability,0.0)
        return matrix_genealogy(L,kind,rate,r;k)
    elseif kind==:terminal
        rho=get(obs.options,:sampling_probability,NaN)
        0<=rho<=1 || throw(ArgumentError("invalid terminal sampling"))
        return _pmat_affine(L,1-BigFloat(rho),0,BigFloat(rho)^k,0)
    end
    throw(ArgumentError("unsupported matrix observation $kind"))
end

"""Backward schedule filter with a hard dimension limit on expanded matrices."""
function matrix_backward_filter(model::GeneralizedBDModel,observations::AbstractVector{<:LikelihoodObservation},
        horizon::Real;origin::Real=0,genealogy=nothing,initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        evaluation_times=Float64[],genealogy_mechanisms=Symbol[],terminal=matrix_constant(),
        max_dimension::Integer=512)
    origin<=horizon && initial_lineages>=0 || throw(ArgumentError("invalid interval"))
    events=LikelihoodObservation[observations...]
    if genealogy!==nothing
        genealogy isa GenealogySchedule || throw(ArgumentError("invalid genealogy"))
        append!(events,genealogy.events)
    end
    all(o->origin<=o.time<=horizon,events) && all(t->origin<=t<=horizon,evaluation_times) ||
        throw(ArgumentError("event or query outside interval"))
    times=sort!(unique!(Float64[origin,horizon,evaluation_times...,(o.time for o in events)...]))
    ks=Dict{Float64,Tuple{Int,Int}}(); k=Int(initial_lineages)
    for t in times
        before=k
        for o in events
            o.time==t || continue
            k=_next_k(k,o); k>=0 || throw(ArgumentError("negative lineage count"))
        end
        ks[t]=(before,k)
    end
    genealogy_on=genealogy!==nothing || initial_lineages>0 || any(_is_genealogy_event,events)
    b=terminal; messages=Dict{Float64,NamedTuple}()
    for idx in reverse(eachindex(times))
        t=times[idx]; post=b; k=ks[t][1]; local_events=Tuple{LikelihoodObservation,Int}[]
        for o in events
            o.time==t || continue
            push!(local_events,(o,k)); k=_next_k(k,o)
        end
        for (o,kpre) in reverse(local_events)
            b=matrix_observation(b,model,o;k=kpre,max_dimension)
        end
        messages[t]=(pre=(message=b,k=ks[t][1]),post=(message=post,k=ks[t][2]))
        if idx>1
            s=times[idx-1]
            tr=genealogy_on ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms) : transition_piecewise(model,s,t)
            b=matrix_interval(b,tr;k=ks[s][2])
        end
    end
    (message=b,backward=messages,times=times)
end

"""Pair a forward realization and a backward realization at one cut."""
function matrix_smooth_pair(F::PositiveMatrixLikelihood,L::PositiveMatrixLikelihood;
        k::Integer=0,max_dimension::Integer=512)
    k>=0 || throw(ArgumentError("negative lineage count"))
    mass=matrix_pair(F,L;max_dimension)
    mass>0 || return nothing
    pgf=z->BigFloat(z)^k*matrix_pair(F,L;z,max_dimension)/mass
    pmf=i->matrix_value(F,i)*matrix_value(L,i)/mass
    (loglik=Float64(log(mass)),total_pgf=pgf,probability_hidden=pmf)
end
function matrix_bffs_sample(rng::AbstractRNG,tr::LFTransition,i::Integer,L::PositiveMatrixLikelihood;
        k::Integer=0,max_dimension::Integer=512,max_steps::Integer=100000)
    i>=0 && k>=0 || throw(ArgumentError("negative population or lineages"))
    _pmat_dim(i+1,max_dimension)
    g=_positive_lf_expression(tr)
    f=positive_forward(positive_lf_derivative_power(positive_product((g for _ in 1:i)...),tr,k))
    F=matrix_forward(f;max_dimension)
    matrix_phase_sample(rng,F,L;max_dimension,max_steps)
end
function matrix_ffbs_sample(rng::AbstractRNG,F::PositiveMatrixLikelihood,tr::LFTransition,j::Integer;
        k::Integer=0,max_dimension::Integer=512,max_steps::Integer=100000)
    j>=0 || throw(ArgumentError("negative endpoint"))
    _pmat_dim(j+1,max_dimension)
    L=matrix_interval(matrix_endpoint(j),tr;k)
    matrix_phase_sample(rng,F,L;max_dimension,max_steps)
end

"""Experimental noncumulative matrix smoother.

Forward expression conversion and Kronecker pairing are dimension limited.
The forward filter retains its positive expression representation.
"""
function matrix_smooth(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,query_times=Float64[],origin::Real=0,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        genealogy_mechanisms=Symbol[],terminal=matrix_constant(),max_dimension::Integer=512)
    f=positive_forward_filter(model,initial,observations,horizon;genealogy,
        evaluation_times=query_times,origin,initial_lineages,genealogy_mechanisms)
    b=matrix_backward_filter(model,observations,horizon;genealogy,evaluation_times=f.times,
        origin,initial_lineages,genealogy_mechanisms,terminal,max_dimension)
    smoothed=Dict{Float64,NamedTuple}()
    for t in f.times
        function pair(side)
            ff=getproperty(f.forward[t],side); bb=getproperty(b.backward[t],side)
            matrix_smooth_pair(matrix_forward(ff.message;max_dimension),bb.message;k=ff.k,max_dimension)
        end
        smoothed[t]=(pre=pair(:pre),post=pair(:post))
    end
    final=smoothed[Float64(horizon)].post
    (loglik=final===nothing ? -Inf : final.loglik,smoothed=smoothed,forward=f.forward,
     backward=b.backward,times=f.times)
end
