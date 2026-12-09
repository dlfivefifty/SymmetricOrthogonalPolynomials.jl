using Combinatorics: permutations, levicivita

"""
    spechtpolynomial(T, x)
    spechtpolynomial(T::YoungTableau, S::YoungTableau, x)

Evaluate the classical Specht polynomial of `T`, or the higher Specht polynomial
indexed by standard tableaux `T` and `S` of the same shape. The entries of `T`
index the variables in `x`. The cocharge labels of `S` give their exponents.
The label of 1 is zero and the label increases by one each time the next entry
lies in a lower row.

The higher polynomial uses the unnormalized row sum followed by the signed
column sum of `T`. For `S` filled consecutively along rows this gives the
classical polynomial multiplied by the product of the row-length factorials.
"""
function spechtpolynomial(T::YoungMatrix, x)
    prod(x[T[l,j]] - x[T[k,j]] for j in axes(T, 2)
         for k in 1:T.columns[j]-1 for l in k+1:T.columns[j]; init=1)
end

spechtpolynomial(T::YoungTableau, x) = spechtpolynomial(YoungMatrix(T), x)
spechtpolynomial(λ::Partition, x) = spechtpolynomial.(youngtableaux(λ), Ref(x))

function spechtpolynomial(T::YoungTableau, S::YoungTableau, x)
    variables, indices = YoungMatrix(T), YoungMatrix(S)
    variables.rows == indices.rows || throw(ArgumentError("T and S must have the same shape"))

    row = zeros(Int, length(S.partitions))
    for i in axes(indices, 1), j in 1:indices.rows[i]
        row[indices[i,j]] = i
    end
    labels = cumsum([0; diff(row) .> 0])
    if issorted(row)
        return prod(factorial(big(indices.rows[i])) for i in axes(indices, 1)) *
               spechtpolynomial(variables, x)
    end

    # Each row permutation assigns exponents to cells. The signed column
    # sum then factors into one alternant per column.
    rows = [permutations(labels[indices[i, 1:indices.rows[i]]]) for i in axes(indices, 1)]
    function alternant(j, exponents)
        cells = variables[1:variables.columns[j], j]
        sum(levicivita(p) * prod(x[cells[p[i]]]^exponents[i][j] for i in eachindex(p))
            for p in permutations(eachindex(cells)))
    end
    sum(prod(alternant(j, exponents) for j in axes(variables, 2))
        for exponents in Iterators.product(rows...))
end

spechtpolynomial(T, S, x) = spechtpolynomial(YoungTableau(T), YoungTableau(S), x)