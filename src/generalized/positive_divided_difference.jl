"""Experimental nonnegative sums of confluent divided differences (R22–R25).
Each term is coefficient × [nodes] x^i. Nodes are sorted by symmetry.
"""
struct PositiveDividedLikelihood
    terms::Dict{Tuple,BigFloat}
    function PositiveDividedLikelihood(terms::AbstractDict)
        out=Dict{Tuple,BigFloat}()
        for (nodes,c) in terms
            u=Tuple(sort!(BigFloat[nodes...]))
            !isempty(u) && all(x->isfinite(x)&&0<=x<=1,u) ||
                throw(ArgumentError("nodes must be nonempty and lie in [0,1]"))
            isfinite(c)&&c>=0 || throw(ArgumentError("coefficient must be nonnegative"))
            iszero(c) || (out[u]=get(out,u,big(0.0))+BigFloat(c))
        end
        new(out)
    end
end
positive_divided(nodes,c::Real=1)=PositiveDividedLikelihood(Dict(Tuple(nodes)=>c))
Base.:+(a::PositiveDividedLikelihood,b::PositiveDividedLikelihood)=begin
    d=copy(a.terms)
    for (u,c) in b.terms
        d[u]=get(d,u,big(0.0))+c
    end
    PositiveDividedLikelihood(d)
end

"""Complete homogeneous polynomial h_(i-j), evaluated with positive recurrence."""
function divided_basis(i::Integer,nodes)
    i>=0 || throw(ArgumentError("population must be nonnegative"))
    u=BigFloat[nodes...]
    !isempty(u) && all(x->isfinite(x)&&x>=0,u) || throw(ArgumentError("invalid nodes"))
    j=length(u)-1
    i<j && return big(0.0)
    h=zeros(BigFloat,i-j+1); h[1]=1
    for v in u, d in 1:i-j
        h[d+1]+=v*h[d]
    end
    h[end]
end
divided_value(a::PositiveDividedLikelihood,i::Integer)=
    sum((c*divided_basis(i,u) for (u,c) in a.terms);init=big(0.0))
divided_diagnostics(a::PositiveDividedLikelihood)=
    (terms=length(a.terms),max_order=maximum((length(u)-1 for u in keys(a.terms));init=0))

function _dd_add!(d,u,c,limit)
    iszero(c) && return
    # LF parameters are often Float64 ODE results; project only roundoff
    # at the probability boundary, and reject larger violations.
    nodes=BigFloat[v for v in u]
    for i in eachindex(nodes)
        1<nodes[i]<=1+32eps(Float64) && (nodes[i]=1)
    end
    key=Tuple(sort!(nodes))
    d[key]=get(d,key,big(0.0))+c
    length(d)<=limit || throw(ArgumentError("divided-difference term limit exceeded"))
end

"""Apply a presence survey using the positive node replacement identity."""
function divided_presence(a::PositiveDividedLikelihood,p::Real,r::Real;k::Integer=0,max_terms::Integer=100000)
    0<=p<=1 && 0<=r<=1 && k>=0 || throw(ArgumentError("invalid survey"))
    p=BigFloat(p); r=BigFloat(r)
    aa=1-p*r; bb=1-p; delta=p*(1-r)
    d=Dict{Tuple,BigFloat}()
    for (u,c) in a.terms
        j=length(u)-1; power=k+j
        ca=aa^power
        diff=power==0 ? big(0.0) : delta*sum((aa^(power-1-q)*bb^q for q in 0:power-1);init=big(0.0))
        A=[p*r+aa*v for v in u]; B=[bb*v for v in u]
        _dd_add!(d,B,c*diff,max_terms)
        for l in 1:j+1
            gap=p*r+delta*u[l]
            _dd_add!(d,vcat(A[1:l],B[l:end]),c*ca*gap,max_terms)
        end
    end
    PositiveDividedLikelihood(d)
end

"""Apply an absence survey."""
function divided_absence(a::PositiveDividedLikelihood,p::Real;k::Integer=0)
    0<=p<=1 && k>=0 || throw(ArgumentError("invalid survey"))
    q=1-BigFloat(p); d=Dict{Tuple,BigFloat}()
    for (u,c) in a.terms
        _dd_add!(d,[q*v for v in u],c*q^(k+length(u)-1),typemax(Int))
    end
    PositiveDividedLikelihood(d)
end

function _dd_homogeneous(u,n)
    h=zeros(BigFloat,n+1); h[1]=1
    for v in u, j in 1:n
        h[j+1]+=v*h[j]
    end
    h[end]
end
# [u_0,...,u_j] (1-ηu)^(-d) = η^j prod(R) h_(d-1)(R).
function _dd_resolvent(u,eta,d)
    j=length(u)-1
    d==0 && return j==0 ? big(1.0) : big(0.0)
    R=[inv(1-eta*v) for v in u]
    all(x->isfinite(x)&&x>0,R) || throw(DomainError(u,"resolvent outside convergence domain"))
    eta^j*prod(R)*_dd_homogeneous(R,d-1)
end

"""LF interval adjoint using positive product and chain rules.
Expansion is explicit; limits bound its order and number of distinct terms.
"""
function divided_interval(a::PositiveDividedLikelihood,tr::LFTransition;
        k::Integer=0,max_terms::Integer=100000,max_order::Integer=16)
    k>=0 || throw(ArgumentError("negative lineage count"))
    xi=BigFloat(tr.ξ); beta=BigFloat(tr.β); eta=BigFloat(tr.η)
    all(x->isfinite(x)&&x>=0,(xi,beta,eta)) || throw(ArgumentError("nonpositive LF transition"))
    g(u)=xi+beta*u/(1-eta*u)
    d=Dict{Tuple,BigFloat}()
    for (u,c) in a.terms
        j=length(u)-1
        j<=max_order || throw(ArgumentError("divided-difference order limit exceeded"))
        all(v->1-eta*v>0,u) || throw(DomainError(u,"LF pole"))
        for p in 0:j
            prefix=beta^k*_dd_resolvent(u[1:p+1],eta,2k)
            iszero(prefix) && continue
            if p==j
                _dd_add!(d,(g(u[p+1]),),c*prefix,max_terms)
                continue
            end
            function visit(indices::Vector{Int},weight::BigFloat)
                last=indices[end]
                if last==j+1
                    _dd_add!(d,[g(u[h]) for h in indices],c*prefix*weight,max_terms)
                    return
                end
                for next in last+1:j+1
                    order=next-last
                    dd=beta*eta^(order-1)/prod((1-eta*u[h] for h in last:next);init=big(1.0))
                    iszero(dd) || visit(vcat(indices,next),weight*dd)
                end
            end
            visit([p+1],big(1.0))
        end
    end
    PositiveDividedLikelihood(d)
end

function _dd_poly_product(a,b,y)
    c=zeros(BigFloat,min(y,length(a)+length(b)-2)+1)
    for i in eachindex(a), j in eachindex(b)
        i+j-2<=y && (c[i+j-1]+=a[i]*b[j])
    end
    c
end
function _dd_linear_power(a,b,n,y)
    out=BigFloat[1]
    for _ in 1:n
        out=_dd_poly_product(out,BigFloat[a,b],y)
    end
    out
end

"""Scheduled binomial count adjoint, including independent removal with probability r."""
function divided_count(a::PositiveDividedLikelihood,y::Integer,p::Real,r::Real;
        k::Integer=0,max_terms::Integer=100000,max_order::Integer=16)
    y>=0 && k>=0 && 0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid count survey"))
    p=BigFloat(p); r=BigFloat(r); d=Dict{Tuple,BigFloat}()
    for (u,c) in a.terms
        j=length(u)-1
        j+y<=max_order || throw(ArgumentError("divided-difference order limit exceeded"))
        # h_R(v)^k d(v)^j, where both factors are affine.
        pref=_dd_poly_product(_dd_linear_power(1-p,p*(1-r),k,y),
            _dd_linear_power(1-p,p*(1-r),j,y),y)
        b=[(1-p)*v for v in u]
        slope=[p*(r+(1-r)*v) for v in u]
        function distribute(idx,left,nodes,weight)
            if idx>j+1
                left+1<=length(pref) && _dd_add!(d,nodes,c*weight*pref[left+1],max_terms)
                return
            end
            for q in 0:left
                w=weight*slope[idx]^q
                iszero(w) || distribute(idx+1,left-q,
                    vcat(nodes,fill(b[idx],q+1)),w)
            end
        end
        # left after assigning node derivatives is the degree taken from pref.
        distribute(1,y,BigFloat[],big(1.0))
    end
    PositiveDividedLikelihood(d)
end

"""Hidden event adjoint: rate × i × L_(i-1+offspring)."""
function divided_hidden_event(a::PositiveDividedLikelihood,offspring::Integer,rate::Real;
        max_terms::Integer=100000)
    offspring>=0 && isfinite(rate) && rate>=0 || throw(ArgumentError("invalid event"))
    d=Dict{Tuple,BigFloat}()
    for (u,c) in a.terms
        j=length(u)-1
        # [u0..um] x^offspring × [um..uj] (d/dx)x^i.
        for m in 0:min(j,offspring)
            poly=_dd_homogeneous(u[1:m+1],offspring-m)
            for l in m:j
                _dd_add!(d,vcat(collect(u[m+1:l+1]),collect(u[l+1:end])),
                    c*BigFloat(rate)*poly,max_terms)
            end
        end
    end
    PositiveDividedLikelihood(d)
end

# Newton interpolation: [u0,...,uj] f is entry (1,j+1) of f(J), where
# J has the nodes on its diagonal and ones on its superdiagonal. All
# operations below preserve nonnegativity, including confluent nodes.
function _dd_expression_matrix(f::PositiveLikelihood,u::Vector{BigFloat},cache::IdDict)
    haskey(cache,f) && return cache[f]
    n=length(u); out=zeros(BigFloat,n,n)
    if f isa PositiveConstant
        for i in 1:n; out[i,i]=f.value; end
    elseif f isa PositiveMonomial
        base=zeros(BigFloat,n,n)
        for i in 1:n
            base[i,i]=u[i]
            i<n && (base[i,i+1]=1)
            out[i,i]=f.coefficient
        end
        power=f.power
        while power>0
            isodd(power) && (out=out*base)
            power>>=1
            power>0 && (base=base*base)
        end
    elseif f isa PositiveResolvent
        b=BigFloat(f.pole)
        for i in 1:n
            den=1-b*u[i]
            den>0 || throw(DomainError(u,"resolvent outside convergence domain"))
            out[i,i]=BigFloat(f.coefficient)/den
        end
        for gap in 1:n-1, i in 1:n-gap
            out[i,i+gap]=b*out[i,i+gap-1]/(1-b*u[i+gap])
        end
    elseif f isa PositiveSum
        for x in f.terms; out+=_dd_expression_matrix(x,u,cache); end
    elseif f isa PositiveProduct
        for i in 1:n; out[i,i]=1; end
        for x in f.factors; out=out*_dd_expression_matrix(x,u,cache); end
    else
        throw(ArgumentError("unsupported positive expression"))
    end
    cache[f]=out
    out
end

"""Pair a forward PGF with a positive backward message without population truncation."""
function divided_pair(f::PositiveForwardLikelihood,a::PositiveDividedLikelihood;z::Real=1)
    0<=z<=1 || throw(ArgumentError("z must lie in [0,1]"))
    zz=BigFloat(z)
    total=big(0.0)
    for (u,c) in a.terms
        nodes=BigFloat[zz*v for v in u]
        mat=_dd_expression_matrix(f.expression,nodes,IdDict())
        # [u0,...,uj] M(z u) = z^j [z u0,...,z uj] M.
        total+=c*zz^(length(u)-1)*mat[1,end]
    end
    total*exp(BigFloat(f.logscale))
end

"""Sample the hidden population from M_i L_i / <M,L>.
The supplied uniform draw is compared against the full pairing; reaching the
extraction limit raises an error rather than renormalising a truncated law.
"""
function divided_sample(rng::AbstractRNG,f::PositiveForwardLikelihood,a::PositiveDividedLikelihood;
        max_population::Integer=10000)
    max_population>=0 || throw(ArgumentError("invalid population limit"))
    total=divided_pair(f,a)
    total>0 || throw(DomainError(total,"impossible conditioning event"))
    target=BigFloat(rand(rng))*total
    cumulative=big(0.0)
    for i in 0:max_population
        coefficient=_positive_taylor(f.expression,big(0.0),i,IdDict())[i+1]*exp(BigFloat(f.logscale))
        cumulative+=coefficient*divided_value(a,i)
        cumulative>target && return i
    end
    throw(ErrorException("divided sampler population extraction limit exceeded"))
end

"""Sample the next hidden population conditional on a subsequent message."""
function divided_bffs_sample(rng::AbstractRNG,tr::LFTransition,i::Integer,a::PositiveDividedLikelihood;
        k::Integer=0,max_population::Integer=10000)
    i>=0 && k>=0 || throw(ArgumentError("invalid population or lineage count"))
    g=_positive_lf_expression(tr)
    f=positive_forward(positive_lf_derivative_power(
        positive_product((g for _ in 1:i)...),tr,k))
    divided_sample(rng,f,a;max_population)
end
function divided_ffbs_sample(rng::AbstractRNG,f::PositiveForwardLikelihood,tr::LFTransition,j::Integer;
        k::Integer=0,max_population::Integer=10000,max_order::Integer=16)
    j>=0 || throw(ArgumentError("negative endpoint"))
    L=divided_interval(positive_divided(ntuple(_->0,j+1)),tr;k,max_order)
    divided_sample(rng,f,L;max_population)
end

# [u0,...,uj] x^d x^i, with the product rule applied before
# evaluation of the population power.
function _dd_multiply_node_power(a,d,scale,limit)
    out=Dict{Tuple,BigFloat}()
    for (u,c) in a.terms
        for m in 0:min(length(u)-1,d)
            v=_dd_homogeneous(u[1:m+1],d-m)
            _dd_add!(out,u[m+1:end],c*scale*v,limit)
        end
    end
    PositiveDividedLikelihood(out)
end

"""Apply a supported observation to a positive divided-difference message.
Count and presence surveys here require unknown removal status. Thresholds
and cumulative marker propagation are not implemented in this backend.
"""
function divided_observation(a::PositiveDividedLikelihood,model::GeneralizedBDModel,
        obs::LikelihoodObservation;k::Integer=0,max_terms::Integer=100000,max_order::Integer=16)
    k>=0 || throw(ArgumentError("negative lineage count"))
    kind=obs.kind
    if kind in (:count,:presence,:absence,:survey,:unrecorded_survey)
        get(obs.options,:removal,:unknown)==:unknown && get(obs.options,:removed_count,nothing)===nothing ||
            throw(ArgumentError("known removals are not supported by divided surveys"))
        p=get(obs.options,:detection,1.0); r=get(obs.options,:removal_probability,0.0)
        0<=p<=1 && 0<=r<=1 || throw(ArgumentError("invalid survey probabilities"))
        if kind==:count
            get(obs.options,:lower,obs.value)==obs.value && get(obs.options,:upper,obs.value)==obs.value ||
                throw(ArgumentError("count ranges are not supported by divided surveys"))
        end
        kind==:count && return divided_count(a,obs.value,p,r;k,max_terms,max_order)
        if kind in (:survey,:unrecorded_survey)
            p=BigFloat(p); r=BigFloat(r); q=1-p*r
            d=Dict{Tuple,BigFloat}()
            for (u,c) in a.terms
                _dd_add!(d,[p*r+q*v for v in u],c*q^(k+length(u)-1),max_terms)
            end
            return PositiveDividedLikelihood(d)
        end
        kind==:absence && return divided_absence(a,p;k)
        return Bool(obs.value) ? divided_presence(a,p,r;k,max_terms) : divided_absence(a,p;k)
    elseif kind==:occurrence
        mech=_observation_mechanism(model,obs)
        rate=BigFloat(mechanism_rate(mech,obs.time))
        status=get(obs.options,:removal,:unknown); source=get(obs.options,:source,:both)
        source in (:both,:hidden,:reconstructed) || throw(ArgumentError("invalid occurrence source"))
        status in (:unknown,:removed,:retained) || throw(ArgumentError("invalid removal status"))
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        out=PositiveDividedLikelihood(Dict())
        for o in mech.outcomes
            mark!==nothing && o.marks[mark]==0 && continue
            o.offspring in (0,1) || throw(ArgumentError("occurrence requires offspring 0 or 1"))
            _matches_removal(status,o.offspring==0) || continue
            w=rate*BigFloat(o.probability)
            source in (:both,:hidden) && (out=out+divided_hidden_event(a,o.offspring,w;max_terms))
            source in (:both,:reconstructed) && o.offspring==1 &&
                (out=out+_dd_multiply_node_power(a,0,w*k,max_terms))
        end
        return out
    elseif kind in (:branching,:tip,:ancestor,:terminal)
        rate(key)=begin
            raw=get(obs.options,key,NaN)
            x=raw isa Real ? raw : applicable(raw,obs.time) ? raw(obs.time) : NaN
            isfinite(x)&&x>=0 || throw(ArgumentError("invalid rate"))
            BigFloat(x)
        end
        if kind==:branching
            return _dd_multiply_node_power(a,0,k>0 ? rate(:branching_rate) : big(0.0),max_terms)
        elseif kind==:tip
            ψ=rate(:sampling_rate); r=BigFloat(get(obs.options,:removal_probability,0.0))
            status=get(obs.options,:removal,:unknown)
            return (_matches_removal(status,true) && k>0 ? _dd_multiply_node_power(a,0,ψ*r,max_terms) : PositiveDividedLikelihood(Dict())) +
                (_matches_removal(status,false) && k>0 ? _dd_multiply_node_power(a,1,ψ*(1-r),max_terms) : PositiveDividedLikelihood(Dict()))
        elseif kind==:ancestor
            return _dd_multiply_node_power(a,0,k*rate(:sampling_rate)*(1-BigFloat(get(obs.options,:removal_probability,0.0))),max_terms)
        else
            ρ=BigFloat(get(obs.options,:sampling_probability,NaN))
            0<=ρ<=1 || throw(ArgumentError("invalid terminal sampling probability"))
            d=Dict{Tuple,BigFloat}()
            for (u,c) in a.terms
                _dd_add!(d,[(1-ρ)*v for v in u],c*ρ^k*(1-ρ)^(length(u)-1),max_terms)
            end
            return PositiveDividedLikelihood(d)
        end
    end
    throw(ArgumentError("unsupported divided observation $kind"))
end

"""Backward schedule filter using the experimental positive basis.
Only the observation kinds supported by divided_observation are accepted.
"""
function divided_backward_filter(model::GeneralizedBDModel,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        origin::Real=0,genealogy=nothing,initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        evaluation_times=Float64[],genealogy_mechanisms=Symbol[],
        terminal=positive_divided((1,)),max_terms::Integer=100000,max_order::Integer=16)
    origin<=horizon && initial_lineages>=0 || throw(ArgumentError("invalid interval or lineages"))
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
            k=_next_k(k,o)
            k>=0 || throw(ArgumentError("negative reconstructed lineage count"))
        end
        ks[t]=(before,k)
    end
    genealogy_on=genealogy!==nothing || initial_lineages>0 || any(_is_genealogy_event,events)
    b=terminal; messages=Dict{Float64,NamedTuple}()
    for idx in reverse(eachindex(times))
        t=times[idx]; post=b
        k=ks[t][1]
        local_events=Tuple{LikelihoodObservation,Int}[]
        for o in events
            o.time==t || continue
            push!(local_events,(o,k)); k=_next_k(k,o)
        end
        for (o,kpre) in reverse(local_events)
            b=divided_observation(b,model,o;k=kpre,max_terms,max_order)
        end
        messages[t]=(pre=(message=b,k=ks[t][1]),post=(message=post,k=ks[t][2]))
        if idx>1
            s=times[idx-1]
            tr=genealogy_on ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms) :
                transition_piecewise(model,s,t)
            b=divided_interval(b,tr;k=ks[s][2],max_terms,max_order)
        end
    end
    (message=b,backward=messages,times=times)
end

"""Smooth using positive forward PGFs and divided-difference backward messages."""
function divided_smooth(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},horizon::Real;
        genealogy=nothing,query_times=Float64[],origin::Real=0,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),genealogy_mechanisms=Symbol[],
        terminal=positive_divided((1,)),max_terms::Integer=100000,max_order::Integer=16)
    forward=positive_forward_filter(model,initial,observations,horizon;genealogy,
        evaluation_times=query_times,origin,initial_lineages,genealogy_mechanisms)
    backward=divided_backward_filter(model,observations,horizon;genealogy,
        evaluation_times=forward.times,origin,initial_lineages,genealogy_mechanisms,
        terminal,max_terms,max_order)
    function summary(f,b,k)
        denominator=divided_pair(f,b)
        denominator>0 || return nothing
        pgf=z->BigFloat(z)^k*divided_pair(f,b;z)/denominator
        pmf=i->(_positive_taylor(f.expression,big(0.0),i,IdDict())[i+1]*
            exp(BigFloat(f.logscale))*divided_value(b,i)/denominator)
        (loglik=Float64(log(denominator)),total_pgf=pgf,probability_hidden=pmf)
    end
    smoothed=Dict{Float64,NamedTuple}()
    for t in forward.times
        f=forward.forward[t]; b=backward.backward[t]
        smoothed[t]=(pre=summary(f.pre.message,b.pre.message,f.pre.k),
                     post=summary(f.post.message,b.post.message,f.post.k))
    end
    final=smoothed[Float64(horizon)].post
    (loglik=final===nothing ? -Inf : final.loglik,smoothed=smoothed,
     forward=forward.forward,backward=backward.backward,times=forward.times)
end

"""Extract a joint marker coefficient of a positive LF interval adjoint.

The series has the same shape as transition_marker_series. This primitive
expands transformed nodes by duplication; limits bound the explicit expansion.
"""
function divided_marked_interval(a::PositiveDividedLikelihood,series,counts::Tuple;
        k::Integer=0,max_terms::Integer=100000,max_order::Integer=16,max_work::Integer=1000000)
    !isempty(counts) && all(x->x isa Integer && x>=0,counts) && k>=0 || throw(ArgumentError("invalid marker bounds"))
    dims=Tuple(x+1 for x in counts)
    prod(dims)<=4096 || throw(ArgumentError("marker grid exceeds limit"))
    all(x->size(x)==dims,(series.ξ,series.β,series.η)) || throw(DimensionMismatch("marker dimensions"))
    function clean(x)
        v=BigFloat.(vec(x))
        all(isfinite,v) || throw(ArgumentError("nonfinite marker coefficient"))
        # ODE integration may produce tiny negative roundoff.
        tol=BigFloat(32eps(Float64))*max(big(1.0),maximum(abs,v))
        minimum(v)>=-tol || throw(DomainError(v,"negative marker coefficient"))
        max.(v,big(0.0))
    end
    xi=clean(series.ξ); beta=clean(series.β); eta=clean(series.η)
    n=prod(dims); onejet=zeros(BigFloat,n); onejet[1]=1
    mul(x,y)=_marker_product(x,y,dims)
    pow(x,p)=_marker_power(x,p,dims)
    function inverse(x)
        x[1]>0 || throw(DomainError(x,"nonpositive LF denominator"))
        delta=copy(x); delta[1]=0
        ratio=-delta/x[1]; result=copy(onejet); term=copy(onejet)
        for _ in 1:sum(counts)
            term=mul(term,ratio); result+=term
        end
        result/x[1]
    end
    function homogeneous_jets(nodes,degree)
        h=[zeros(BigFloat,n) for _ in 0:degree]; h[1]=copy(onejet)
        for v in nodes, d in 1:degree
            h[d+1]+=mul(v,h[d])
        end
        h[end]
    end
    out=Dict{Tuple,BigFloat}(); work=Ref(0)
    function tick()
        work[]+=1
        work[]<=max_work || throw(ArgumentError("divided marker work limit exceeded"))
    end
    for (u,c) in a.terms
        j=length(u)-1
        j+sum(counts)<=max_order || throw(ArgumentError("divided marker order limit exceeded"))
        R=[inverse(onejet-eta*v) for v in u]
        G=[xi+v*mul(beta,R[h]) for (h,v) in enumerate(u)]
        delta=[begin x=copy(g); x[1]=0; x end for g in G]
        function expand_nodes(indices,weight)
            function visit_node(pos,nodes,w)
                tick()
                if pos>length(indices)
                    idx=LinearIndices(dims)[CartesianIndex(ntuple(d->counts[d]+1,length(counts)))]
                    _dd_add!(out,nodes,c*w[idx],max_terms)
                    return
                end
                h=indices[pos]; term=copy(w)
                for q in 0:sum(counts)
                    all(iszero,term) && break
                    visit_node(pos+1,vcat(nodes,fill(G[h][1],q+1)),term)
                    term=mul(term,delta[h])
                end
            end
            visit_node(1,BigFloat[],weight)
        end
        for p in 0:j
            if k==0
                p==0 || continue
                pref=copy(onejet)
            else
                rs=R[1:p+1]
                pref=mul(pow(beta,k),pow(eta,p))
                for v in rs; pref=mul(pref,v); end
                pref=mul(pref,homogeneous_jets(rs,2k-1))
            end
            all(iszero,pref) && continue
            function chain(indices,w)
                tick()
                last=indices[end]
                if last==j+1
                    expand_nodes(indices,mul(pref,w))
                    return
                end
                for nxt in last+1:j+1
                    d=nxt-last
                    v=mul(beta,pow(eta,d-1))
                    for h in last:nxt; v=mul(v,R[h]); end
                    all(iszero,v) || chain(vcat(indices,nxt),mul(w,v))
                end
            end
            chain([p+1],onejet)
        end
    end
    PositiveDividedLikelihood(out)
end

"""Pull remaining-count messages across an interval with overlapping windows."""
function divided_marked_pullback(future::AbstractDict,model,s,t,
        windows::AbstractVector{<:CumulativeCountObservation};genealogy=false,k::Integer=0,
        genealogy_mechanisms=Symbol[],max_terms::Integer=100000,max_order::Integer=16,
        reltol=1e-10,abstol=1e-12)
    !isempty(windows) && all(w->w.start<=s<=t<=w.stop,windows) ||
        throw(ArgumentError("windows must cover interval"))
    _cc_check_mechanisms(model,windows)
    bounds=Tuple(w.count for w in windows); dims=Tuple(b+1 for b in bounds)
    prod(dims)<=4096 || throw(ArgumentError("marker grid exceeds limit"))
    series=_cumulative_marked_series(model,s,t,windows;genealogy,genealogy_mechanisms,reltol,abstol)
    cache=Dict{Tuple,PositiveDividedLikelihood}()
    out=Dict{Tuple,PositiveDividedLikelihood}()
    for ri in CartesianIndices(dims)
        r=Tuple(ri).-1; total=PositiveDividedLikelihood(Dict())
        for (remaining,L) in future
            length(remaining)==length(bounds) && all(j->0<=remaining[j]<=r[j],eachindex(bounds)) || continue
            d=Tuple(r[j]-remaining[j] for j in eachindex(bounds))
            key=(remaining,d)
            term=get!(cache,key) do
                inds=Tuple(1:(v+1) for v in d)
                sub=(ξ=series.ξ[inds...],β=series.β[inds...],η=series.η[inds...])
                divided_marked_interval(L,sub,d;k,max_terms,max_order)
            end
            total=total+term
            length(total.terms)<=max_terms || throw(ArgumentError("divided term limit exceeded"))
        end
        isempty(total.terms) || (out[r]=total)
    end
    out
end

"""Apply an observation to remaining-count positive messages."""
function divided_marked_observation(future::AbstractDict,model,obs,windows;
        k::Integer=0,active=Bool[w.start<=obs.time<w.stop for w in windows],max_terms::Integer=100000)
    bounds=Tuple(w.count for w in windows)
    out=Dict{Tuple,PositiveDividedLikelihood}()
    zero_delta=ntuple(_->0,length(bounds))
    function emit(delta,transform)
        for (remaining,L) in future
            r=Tuple(remaining[j]+(active[j] ? delta[j] : 0) for j in eachindex(bounds))
            all(j->r[j]<=bounds[j],eachindex(bounds)) || continue
            term=transform(L)
            isempty(term.terms) && continue
            out[r]=haskey(out,r) ? out[r]+term : term
            length(out[r].terms)<=max_terms || throw(ArgumentError("divided term limit exceeded"))
        end
    end
    if obs.kind==:occurrence
        mech=_observation_mechanism(model,obs)
        source=get(obs.options,:source,:both); status=get(obs.options,:removal,:unknown)
        mark=get(obs.options,:mark_index,model.nmarks==0 ? nothing : 1)
        rate=BigFloat(mechanism_rate(mech,obs.time))
        for (oi,o) in enumerate(mech.outcomes)
            (mark===nothing || o.marks[mark]>0) && _matches_removal(status,o.offspring==0) || continue
            d=_cc_increment(mech.name,o.offspring,windows,oi); w=rate*BigFloat(o.probability)
            source in (:both,:hidden) && emit(d,L->divided_hidden_event(L,o.offspring,w;max_terms))
            if source in (:both,:reconstructed) && o.offspring>0 && k>0
                emit(d,L->_dd_multiply_node_power(L,o.offspring-1,w*(o.offspring==2 ? 2k : k),max_terms))
            end
        end
    elseif obs.kind==:tip
        raw=get(obs.options,:sampling_rate,NaN); rate=BigFloat(raw isa Real ? raw : raw(obs.time))
        r=BigFloat(get(obs.options,:removal_probability,0.0)); status=get(obs.options,:removal,:unknown)
        for (removed,offspring,p) in ((true,0,r),(false,1,1-r))
            _matches_removal(status,removed) || continue
            d=_positive_marker_genealogy_increment(obs,offspring,windows,active)
            emit(d,L->_dd_multiply_node_power(L,offspring,k>0 ? rate*p : big(0.0),max_terms))
        end
    elseif obs.kind in (:branching,:ancestor)
        d=_positive_marker_genealogy_increment(obs,obs.kind==:branching ? 2 : 1,windows,active)
        emit(d,L->divided_observation(L,model,obs;k,max_terms))
    else
        emit(zero_delta,L->divided_observation(L,model,obs;k,max_terms))
    end
    out
end

"""Experimental cumulative backward filter using positive divided differences.
Overlapping windows use joint remaining budgets. Explicit expansion is limited
by max_terms and max_order; thresholds and known survey removals are excluded.
"""
function divided_cumulative_backward(model::GeneralizedBDModel,
        observations::AbstractVector{<:LikelihoodObservation},
        windows::AbstractVector{<:CumulativeCountObservation},horizon::Real;
        origin::Real=0,query_times=Float64[],terminal_z::Real=1,genealogy=nothing,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),
        genealogy_mechanisms=Symbol[],max_terms::Integer=100000,max_order::Integer=16,
        reltol=1e-10,abstol=1e-12)
    origin<=horizon && 0<=terminal_z<=1 && initial_lineages>=0 ||
        throw(ArgumentError("invalid interval or terminal"))
    !isempty(windows) && all(w->origin<=w.start<w.stop<=horizon,windows) ||
        throw(ArgumentError("invalid windows"))
    _cc_check_mechanisms(model,windows)
    gevents=genealogy===nothing ? LikelihoodObservation[] : genealogy isa GenealogySchedule ?
        genealogy.events : throw(ArgumentError("invalid genealogy"))
    obs=vcat(collect(observations),collect(gevents))
    all(o->origin<=o.time<=horizon,obs) && all(t->origin<=t<=horizon,query_times) ||
        throw(ArgumentError("event or query outside interval"))
    any(o->o.kind!=:occurrence && any(w->o.time==w.start||o.time==w.stop,windows),obs) &&
        throw(ArgumentError("scheduled observation tied to window boundary"))
    for t in unique(o.time for o in obs)
        same=[o for o in obs if o.time==t]
        length(same)<=1 && continue
        any(o->o.kind in (:occurrence,:branching,:tip,:ancestor,:terminal) ||
            Float64(get(o.options,:removal_probability,0.0))>0,same) &&
            throw(ArgumentError("ambiguous coincident observations"))
    end
    times=sort!(unique!(Float64[origin,horizon,query_times...,
        (w.start for w in windows)...,(w.stop for w in windows)...,(o.time for o in obs)...]))
    active=Int[]; k=Int(initial_lineages); stages=Dict{Float64,Any}()
    genealogy_on=genealogy!==nothing || initial_lineages>0
    for t in times
        before=copy(active); kbefore=k
        append!(active,(j for j in eachindex(windows) if windows[j].start==t))
        full=copy(active); events=NamedTuple[]
        for o in obs
            o.time==t || continue
            push!(events,(observation=o,k=k))
            k=_next_k(k,o); k>=0 || throw(ArgumentError("negative lineage count"))
        end
        filter!(j->windows[j].stop!=t,active)
        stages[t]=(pre=before,full=full,post=copy(active),events=events,kpre=kbefore,kpost=k)
    end
    b=Dict{Tuple,PositiveDividedLikelihood}(()=>positive_divided((terminal_z,)))
    result=Dict{Float64,Any}()
    for j in reverse(eachindex(times))
        t=times[j]; stage=stages[t]; post=b
        full=Dict{Tuple,PositiveDividedLikelihood}()
        for (idx,L) in b
            expanded=Tuple(begin
                p=findfirst(==(w),stage.post)
                p===nothing ? 0 : idx[p]
            end for w in stage.full)
            full[expanded]=L
        end
        tracked=windows[stage.full]
        flags=Bool[w.start<=t<w.stop for w in tracked]
        for event in reverse(stage.events)
            full=divided_marked_observation(full,model,event.observation,tracked;k=event.k,active=flags,max_terms)
        end
        pre=Dict{Tuple,PositiveDividedLikelihood}()
        for (idx,L) in full
            all(p->stage.full[p] in stage.pre || idx[p]==windows[stage.full[p]].count,
                eachindex(stage.full)) || continue
            reduced=Tuple(idx[findfirst(==(w),stage.full)] for w in stage.pre)
            pre[reduced]=L
        end
        result[t]=(pre=pre,post=post,active_pre=stage.pre,active_post=stage.post,
            k_pre=stage.kpre,k_post=stage.kpost)
        j==1 && break
        s=times[j-1]; tracked=windows[stage.pre]
        if isempty(tracked)
            tr=genealogy_on ? _genealogy_interval_transition(model,s,t,genealogy_mechanisms;reltol,abstol) :
                transition_piecewise(model,s,t;reltol,abstol)
            b=Dict(idx=>divided_interval(L,tr;k=stage.kpre,max_terms,max_order) for (idx,L) in pre)
        else
            b=divided_marked_pullback(pre,model,s,t,tracked;genealogy=genealogy_on,k=stage.kpre,
                genealogy_mechanisms,max_terms,max_order,reltol,abstol)
        end
    end
    (times=times,backward=result)
end

"""Pair a marked forward message with remaining-count divided messages."""
function divided_marker_pair(f::PositiveMarkerMessage,backward::AbstractDict;z::Real=1)
    total=big(0.0)
    for (accum,cell) in f.coefficients
        length(accum)==length(f.bounds) || throw(DimensionMismatch("marker bounds"))
        rem=Tuple(f.bounds[j]-accum[j] for j in eachindex(f.bounds))
        b=get(backward,rem,nothing)
        b===nothing && continue
        total+=divided_pair(cell,b;z)
    end
    total*exp(BigFloat(f.logscale))
end

"""Cumulative smoothing with positive divided backward messages."""
function divided_cumulative_smooth(model::GeneralizedBDModel,initial::PositiveForwardLikelihood,
        observations::AbstractVector{<:LikelihoodObservation},windows::AbstractVector{<:CumulativeCountObservation},
        horizon::Real;origin::Real=0,query_times=Float64[],terminal_z::Real=1,genealogy=nothing,
        initial_lineages::Integer=(genealogy===nothing ? 0 : 1),genealogy_mechanisms=Symbol[],
        max_terms::Integer=100000,max_order::Integer=16,reltol=1e-10,abstol=1e-12)
    back=divided_cumulative_backward(model,observations,windows,horizon;origin,query_times,terminal_z,
        genealogy,initial_lineages,genealogy_mechanisms,max_terms,max_order,reltol,abstol)
    events=vcat(collect(observations),genealogy===nothing ? LikelihoodObservation[] : genealogy.events)
    active=Int[]; k=Int(initial_lineages); prev=Float64(origin)
    m=positive_marker_message(initial,())
    forward=Dict{Float64,NamedTuple}(); genealogy_on=genealogy!==nothing || k>0
    for t in back.times
        if t>prev
            m=_cumulative_interval_operator(model,prev,t,windows[active];k,genealogy=genealogy_on,
                genealogy_mechanisms,reltol,abstol)(m)
        end
        pre=m; kpre=k; apre=copy(active)
        for j in eachindex(windows)
            windows[j].start==t || continue
            m=positive_marker_activate(m,windows[j].count); push!(active,j)
        end
        tracked=windows[active]
        for o in events
            o.time==t || continue
            flags=Bool[w.start<=t<w.stop for w in tracked]
            if o.kind==:occurrence
                m=positive_marker_apply_occurrence(m,model,o,tracked;active=flags,k)
            elseif o.kind in (:branching,:tip,:ancestor,:terminal)
                m=positive_marker_apply_genealogy_observation(m,model,o,tracked;active=flags,k)
                k=_next_k(k,o)
            else
                m=positive_marker_apply_observation(m,model,o;k)
            end
        end
        for pos in reverse(findall(j->windows[active[j]].stop==t,eachindex(active)))
            m=positive_marker_extract(m,pos,windows[active[pos]].count); deleteat!(active,pos)
        end
        forward[t]=(pre=pre,post=m,k_pre=kpre,k_post=k,active_pre=apre,active_post=copy(active))
        prev=t
    end
    likelihood=divided_marker_pair(forward[Float64(horizon)].post,back.backward[Float64(horizon)].post)
    function summary(f,b,k)
        likelihood>0 || return nothing
        function joint(i,idx)
            i>=0 || throw(ArgumentError("negative population"))
            cell=get(f.coefficients,idx,nothing); cell===nothing && return big(0.0)
            L=get(b,Tuple(f.bounds[j]-idx[j] for j in eachindex(idx)),nothing)
            L===nothing && return big(0.0)
            _positive_taylor(cell.expression,big(0.0),i,IdDict())[i+1]*
                exp(BigFloat(cell.logscale)+BigFloat(f.logscale))*divided_value(L,i)/likelihood
        end
        (joint_probability=joint,
         probability_hidden=i->sum((joint(i,idx) for idx in keys(f.coefficients));init=big(0.0)),
         allocation_probability=idx->begin
             cell=get(f.coefficients,idx,nothing); cell===nothing && return big(0.0)
             L=get(b,Tuple(f.bounds[j]-idx[j] for j in eachindex(idx)),nothing)
             L===nothing ? big(0.0) : divided_pair(cell,L)*exp(BigFloat(f.logscale))/likelihood
         end,
         total_pgf=z->BigFloat(z)^k*divided_marker_pair(f,b;z)/likelihood)
    end
    smoothed=Dict{Float64,NamedTuple}()
    for t in back.times
        f=forward[t]; b=back.backward[t]
        smoothed[t]=(pre=summary(f.pre,b.pre,f.k_pre),post=summary(f.post,b.post,f.k_post))
    end
    (loglik=likelihood>0 ? Float64(log(likelihood)) : -Inf,likelihood=likelihood,
     smoothed=smoothed,forward=forward,backward=back.backward,times=back.times)
end
