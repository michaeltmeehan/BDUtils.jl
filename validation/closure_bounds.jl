using LinearAlgebra

# Exact rational Hankel ranks certify lower bounds on any linear realization:
# H_ij = (a'T^i)(T^j b), so rank(H) <= dimension(T).
function presence_hankel(qs,d)
    [prod((1-q^(i+j) for q in qs);init=big(1)//big(1)) for i in 0:d-1,j in 0:d-1]
end
function closure_bounds()
    qs=Rational{BigInt}[1//2,1//3,1//5,1//7]
    rows=NamedTuple[]
    for p in 1:length(qs)
        d=2^p
        H=presence_hankel(qs[1:p],d)
        determinant=det(H)
        iszero(determinant) && error("distinct presence Hankel unexpectedly singular")
        same=presence_hankel(fill(qs[1],p),p+1)
        repeated=det(same)
        iszero(repeated) && error("identical presence Hankel unexpectedly singular")
        push!(rows,(surveys=p,distinct_lower_bound=d,identical_lower_bound=p+1,
            distinct_logabsdet=Float64(log(abs(BigFloat(determinant)))),
            identical_logabsdet=Float64(log(abs(BigFloat(repeated))))))
    end
    rows
end
if abspath(PROGRAM_FILE)==@__FILE__
    foreach(println,closure_bounds())
end
