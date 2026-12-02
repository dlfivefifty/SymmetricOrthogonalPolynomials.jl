using DynamicPolynomials, NumericalRepresentationTheory, SymmetricOrthogonalPolynomials, Test

@testset "Higher Specht polynomials" begin
    @polyvar x[1:4]
    A, B = youngtableaux(Partition(2,1)) # [1 3; 2] and [1 2; 3]
    @test spechtpolynomial(A, x) == x[2] - x[1]
    @test spechtpolynomial(Partition(2,1), x) == [x[2]-x[1], x[3]-x[1]]
    for T in (A, B)
        @test spechtpolynomial(T, B, x) == 2 * spechtpolynomial(T, x)
    end
    @test spechtpolynomial(A, A, x) == x[3] * (x[2] - x[1])
    @test spechtpolynomial(B, A, x) == x[2] * (x[3] - x[1])

    E = first(youngtableaux(Partition(3,1))) # [1 3 4; 2]
    @test spechtpolynomial(E, E, x) == 2 * (x[2] - x[1]) * x[3] * x[4]

    C, D = youngtableaux(Partition(2,2))
    @test spechtpolynomial(C, D, x) == 4 * spechtpolynomial(C, x)
    # Cocharge labels of C are [0 1; 1 2]. Both columns alternate.
    @test spechtpolynomial(D, C, [1, 2, 3, 4]) == 44
    @test_throws ArgumentError spechtpolynomial(A, C, x)
    R = only(youngtableaux(Partition(4)))
    V = only(youngtableaux(Partition(1,1,1,1)))
    @test spechtpolynomial(R, R, x) == 24
    @test spechtpolynomial(V, V, [1, 3, 4, 6]) == 180
end
