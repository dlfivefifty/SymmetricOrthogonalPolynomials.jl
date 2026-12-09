using NumericalRepresentationTheory, DynamicPolynomials, Permutations, SymmetricOrthogonalPolynomials
using DynamicPolynomials: Monomial
using Combinatorics: combinations



# compute p((1,m+1) . 𝐱) + p((2,m+1) . 𝐱) + … + p((m,m+1) . 𝐱)
gelfand(p, x, m) = iszero(m) ? 0*p : sum(subs(p, x[k] => x[m+1], x[m+1] => x[k]) for k=1:m)
laplacian(p, x, k=1) = sum(differentiate.(p, x, k))

transp(p, x, k) = subs(p, x[k] => x[k+1], x[k+1] => x[k])

function _polydiff(q, x, k)
    isempty(x) && return q
    _polydiff(differentiate(q, x[1], k[1]), x[2:end], k[2:end])
end
polydiff(q, m::Monomial) = _polydiff(q, m.vars, m.z)
polydiff(q, p) = sum(t.coefficient*polydiff(q, t.monomial) for t in terms(p))
polydiff(q, k::Number) = k*q

# tests if content vectors of p match 𝐜
contentvectorequals(p, x, 𝐜) = all(gelfand.(Ref(p), Ref(x), 0:length(𝐜)-1) .== 𝐜 .* Ref(p))
contentvectorisapprox(p, x, 𝐜) = all(gelfand.(Ref(p), Ref(x), 0:length(𝐜)-1) .≈ 𝐜 .* Ref(p))

# partitions of m into parts of size at most k
partitionsupto(m, k=m) = m == 0 ? [Int[]] : [[r; μ] for r in min(m, k):-1:1 for μ in partitionsupto(m-r, r)]

_exact(c::AbstractFloat) = rationalize(BigInt, c)
_exact(c) = Rational{BigInt}(c)

"""
    gradedleadingterm(p, Ts, Ss, x)

Expand the homogeneous polynomial `p` in the basis `e_μ(x) F_T^S(x)`, where `S` runs over `Ss`,
`T` runs over `Ts`, and `e_μ` is a product of elementary symmetric polynomials. The basis is ordered
first by the position of `S` in `Ss` and then by the position of `T` in `Ts`. Return
`(S = j, T = k, coefficient = c)` for the largest `(j, k)` whose symmetric coefficient `c` is nonzero,
so that `p = c F_{Ts[k]}^{Ss[j]} + lower order terms`. Return `nothing` if `p` is zero.
"""
function gradedleadingterm(p, Ts, Ss, x)
    iszero(p) && return nothing
    d = maxdegree(p)
    mindegree(p) == d || throw(ArgumentError("p must be homogeneous"))
    issubset(effective_variables(p), x) || throw(ArgumentError("p must be a polynomial in $x"))
    e = [sum(prod(x[c]) for c in combinations(eachindex(x), r)) for r in eachindex(x)]
    labels, invariants, basis = Tuple{Int,Int}[], [], []
    for (j, S) in enumerate(Ss)
        F = [spechtpolynomial(T, S, x) for T in Ts]
        m = d - maxdegree(first(F)) # degree of the symmetric coefficients
        m < 0 && continue
        for (k, Fₖ) in enumerate(F), μ in partitionsupto(m, length(x))
            eμ = prod(e[r] for r in μ; init=1)
            push!(labels, (j, k)); push!(invariants, eμ); push!(basis, eμ * Fₖ)
        end
    end
    mons = monomials(x, d)
    A = [_exact(coefficient(b, mon)) for mon in mons, b in basis]
    b = [_exact(coefficient(p, mon)) for mon in mons]
    c = (A'A) \ (A'b)
    A*c == b || throw(ArgumentError("p is not in the span of e_μ F_T^S for the given Ts and Ss"))
    j, k = labels[findlast(!iszero, c)]
    block = findall(==((j, k)), labels)
    (S = j, T = k, coefficient = sum(c[block] .* invariants[block]))
end

# p ≅ q: p and q have the same graded leading term. By default this uses the current T, S and n.
≅(p, q; Ts=T, Ss=S, vars=x[1:n]) = gradedleadingterm(p, Ts, Ss, vars) == gradedleadingterm(q, Ts, Ss, vars)


# we investigate creating a _graded_ basis for λ = (n-1) + 1
@polyvar x[1:10]

# the ordering for j is reverse(youngtableaux(Partition(n-1,1)))
# while for k is youngtableaux(Partition(n-1,1))


function gradedorthogonalspecht(n, k, j, x)
    @assert n ≥ 2
    if n == 2
        @assert k == j == 1
        x[2]-x[1]
    elseif j == 1 && k < n-1
        (n-1) * gradedorthogonalspecht(n-1, k, 1, x)
    elseif k == 1 && j == n-1
        spechtpolynomial([[1; 3:n], [2]], [[1; 3:n], [2]], x)
    elseif k == 1
        (j-1)*x[n]gradedorthogonalspecht(n-1, k, j-1, x) + (n-j)*gradedorthogonalspecht(n-1, k, j, x)
    else
        @assert k > 1
        p = gradedorthogonalspecht(n, k-1, j, x)
        transp(p, x, k) - p / k
    end
end

# n = 2
n = 2
T = youngtableaux(Partition(n-1,1))
S = reverse(T)

@test contentvectorequals(gradedorthogonalspecht(n, 1, 1, x), x, contentvector(T[1]))
@test gradedorthogonalspecht(n, 1, 1, x) == spechtpolynomial([[1], [2]], [[1], [2]], x) == x[2]-x[1]

# n = 3
n = 3
T = youngtableaux(Partition(n-1,1))
S = reverse(T)
@test contentvectorequals(gradedorthogonalspecht(n, 1, 1, x), x, contentvector(T[1]))
@test gradedorthogonalspecht(n, 1, 1, x) == spechtpolynomial(T[1], S[1], x) == (n-1)*(x[2]-x[1])

@test contentvectorequals(gradedorthogonalspecht(n, 2, 1, x), x, contentvector(T[2]))
@test gradedorthogonalspecht(n, 2, 1, x) == spechtpolynomial(T[2], S[1], x) - spechtpolynomial(T[1], S[1], x) ÷ 2 == 2x[3] - x[1] - x[2]
for j = 1:n-1, k = 1:n-1
    @test contentvectorequals(gradedorthogonalspecht(n, k, j, x), x, contentvector(T[k]))
    @test gradedorthogonalspecht(n, k, j, x) ≅ spechtpolynomial(T[k], S[j], x)
end

import Base: front
for n = 2:7
    let T = youngtableaux(Partition(n-1,1))
        let S = reverse(T)
            for j = 1:n-1, k = 1:n-1
                @show n,k,j
                @test contentvectorisapprox(gradedorthogonalspecht(n, k, j, x), x, contentvector(T[k]))
                @test ≅(gradedorthogonalspecht(n, k, j, x), spechtpolynomial(T[k], S[j], x); Ts=T, Ss=S, vars=x[1:n])
            end
        end
    end
end






j,k = 2,1
contentvectorequals(x[n]gradedorthogonalspecht(n-1, 1, 1, x) + (n-2)gradedorthogonalspecht(n-1, 1, 2, x), x, contentvector(T[1]))

# j = 2
n = 4
@test x[n+1]spechtpolynomial([[1;3:n],[2]], [[1:n-1;],[n]], x) + (n-1)spechtpolynomial([[1;3:n],[2]], [[1:n-2; n],[n-1]], x)  == spechtpolynomial([[1;3:n+1],[2]], [[1:n-1; n+1],[n]], x)

# j = 3
n = 4
@test contentvectorequals(gradedorthogonalspecht(n, 1, 3, x), x, contentvector(YoungTableau([[1;3:n],[2]])))


@test contentvectorequals(2x[n+1]gradedorthogonalspecht(n, 1, 2, x) + (n-2)*gradedorthogonalspecht(n, 1, 3, x), x, contentvector(YoungTableau([[1;3:n],[2]])))
# x[n+1]spechtpolynomial([[1;3:n],[2]], [[1:n-2; n],[n-1]], x) + (n-1)spechtpolynomial([[1;3:n],[2]], [[1:n-3; n-1:n],[n-2]], x)

for n = 4:6
    @test spechtpolynomial([[1;3:n+1],[2]], [[1:n-2; n:n+1],[n-1]], x)  == 2x[n+1]spechtpolynomial([[1;3:n],[2]], [[1:n-2; n],[n-1]], x) + (n-2)*spechtpolynomial([[1;3:n],[2]], [[1:n-3; n-1:n],[n-2]], x)
end


spechtpolynomial([[1;3:n],[2]], [[1:n-3; n-1:n],[n-2]], x)

x[n+1]spechtpolynomial([[1;3:n],[2]], [[1:n-1;],[n]], x) + 


k,j = 2,2
@test contentvectorequals(gradedorthogonalspecht(3, k, j, x), x, contentvector(T[k]))
@test gradedorthogonalspecht(3, k, j, x) ≅ spechtpolynomial(T[k], S[j], x)


@test contentvectorequals(gradedorthogonalspecht(3, 2, 2, x), x, contentvector(T[2]))
@test contentvectorequals(p²⁺¹₂₂, x, contentvector(T[2]))


@test contentvectorequals(gradedorthogonalspecht(4, 1, 3, x), x, contentvector(T[1]))


for n = 2:6
    T = youngtableaux(Partition(n-1,1))
    S = reverse(T)
    for k = 1:n-1
        @test contentvectorequals(gradedorthogonalspecht(n, k, 1, x), x, contentvector(T[k]))
        @test gradedorthogonalspecht(n, k, 1, x) ≅ spechtpolynomial(T[k], S[1], x)
    end
end


