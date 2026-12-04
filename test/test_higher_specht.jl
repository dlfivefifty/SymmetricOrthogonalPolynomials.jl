using DynamicPolynomials, NumericalRepresentationTheory, SymmetricOrthogonalPolynomials, Test

@testset "Higher Specht polynomials" begin
    @polyvar x[1:4]
    A, B = youngtableaux(Partition(2,1)) # [1 3; 2] and [1 2; 3]
    @test spechtpolynomial(A, x) == x[2] - x[1]
    @test spechtpolynomial(Partition(2,1), x) == [x[2]-x[1], x[3]-x[1]]
    for T in (A, B)
        @test spechtpolynomial(T, B, x) == 2 * spechtpolynomial(T, x)
    end

    # Degree 1 Specht:
    # S = B = [1 2; 3] => permutation [3, 1, 2]  => cocharge [0, 0, 1] 
    # T = A = [1 3; 2] => monomial x[2]
    # R_T = {1,(1,3)}, C_T = {1,(1,2)}
    #  Σ_{τ in C_T} sign τ τ ∑_{σ in R_T} σ m = (1 - (1,2)) (1 + (1,3)) m =  2 (1 - (1,2)) x[2]
    #  2 * (x[2] - x[1])
    @test spechtpolynomial(A, B, x) == 2*(x[2]-x[1])
    # T = B = [1 2; 3] => monomial x[3]
    # R_T = {1,(1,2)}, C_T = {1,(1,3)}
    #  Σ_{τ in C_T} sign τ τ ∑_{σ in R_T} σ m = (1 - (1,3)) (1 + (1,2)) m =  2 (1 - (1,3)) x[3]
    #  = 2 * (x[3] - x[1])    
    @test spechtpolynomial(B, B, x) == 2*(x[3]-x[1])

    # Degree 2 Specht:
    # S = A = [1 3; 2] => permutation [2, 1, 3]  => cocharge [0, 1, 1] 

    # T = A = [1 3; 2] => monomial x[2]x[3]
    # R_T = {1,(1,3)}, C_T = {1,(1,2)}
    #  Σ_{τ in C_T} sign τ τ ∑_{σ in R_T} σ m = (1 - (1,2)) (1 + (1,3)) m =  (1 - (1,2)) (x[2]x[3]+x[1]x[2])
    # = (x[2]x[3]+x[1]x[2])-(x[1]x[3]+x[1]x[2]) = x[3]*(x[2]-x[1])
    @test spechtpolynomial(A, A, x) == x[3] * (x[2] - x[1])
    # T = B = [1 2; 3] => monomial x[2]x[3]
    # R_T = {1,(1,2)}, C_T = {1,(1,3)}
    #  Σ_{τ in C_T} sign τ τ ∑_{σ in R_T} σ m = (1 - (1,3)) (1 + (1,2)) m =  (1 - (1,3)) (x[2]x[3]+x[1]x[3])
    #  = x[2]x[3]+x[1]x[3] - (x[2]x[1]+x[1]x[3]) = x[2]*(x[3]-x[1])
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

    @testset "recursive formula" begin
        @testset "n = 2" begin
            @test spechtpolynomial(YoungTableau(map(Partition, [1,2])), x) == 1
            @test spechtpolynomial(YoungTableau(map(λ -> Partition(λ...), [1,(1,1)])), x) == x[2] - x[1]
        end
        @testset "n = 3" begin
            @test spechtpolynomial(YoungTableau(map(Partition, [1,2,3])), x) == 1
            A = YoungTableau(map(λ -> Partition(λ...), [1,(1,1),(2,1)])) # [1 3; 2]
            B = YoungTableau(map(λ -> Partition(λ...), [1,2,(2,1)])) # [1 2; 3]

            @test spechtpolynomial(A, B, x) == 2spechtpolynomial(YoungTableau(A.partitions[1:end-1]), YoungTableau(A.partitions[1:end-1]), x)
            @test spechtpolynomial(B, B, x) == -(x[1]+x[2]-2x[3] - spechtpolynomial(YoungTableau(A.partitions[1:end-1]), YoungTableau(A.partitions[1:end-1]), x))
            
            @test spechtpolynomial(A, A, x)  == x[3]*(x[2]-x[1])
            @test 2spechtpolynomial(B, A, x) == x[3]*(x[2]-x[1]) +  x[3]*(x[2]+x[1]) - 2x[1]x[2]
        end

        @testset "n = 4" begin
            A,B = youngtableaux(Partition(2,1))
            E,F,G = youngtableaux(Partition(3,1))
            @test spechtpolynomial(E, G, x) == 3spechtpolynomial(A, B, x)
            @test spechtpolynomial(F, G, x) == 3spechtpolynomial(B, B, x)
            A₄ = 3x[4]-x[1]-x[2]-x[3]
            @test spechtpolynomial(G, G, x) == 2A₄ + spechtpolynomial(A,B,x) + spechtpolynomial(B,B,x)

            @test spechtpolynomial(E, F, x) == x[4]*spechtpolynomial(A, B, x)  + 2spechtpolynomial(A, A, x)
            @test spechtpolynomial(F, F, x) == x[4]spechtpolynomial(B, B, x) + 2spechtpolynomial(B, A, x)
            e₁ = x[1] + x[2] + x[3]
            e₂ = x[1]*x[2] + x[1]*x[3] + x[2]*x[3]
            @test 3spechtpolynomial(G, F, x) == 4*(x[4]*e₁ - e₂) +
                x[4]*(spechtpolynomial(A, B, x) + spechtpolynomial(B, B, x)) +
                2*(spechtpolynomial(A, A, x) + spechtpolynomial(B, A, x))

            @test spechtpolynomial(E, E, x) == 2x[4]*spechtpolynomial(A, A, x)
            @test spechtpolynomial(F, E, x) == 2x[4]*spechtpolynomial(B, A, x)
            e₃ = x[1]*x[2]*x[3]
            @test 3spechtpolynomial(G, E, x) == 2x[4]*e₂ - 6e₃ +
                2x[4]*(spechtpolynomial(A, A, x) + spechtpolynomial(B, A, x))
        end
        
        @testset "n = 5" begin
            @polyvar x[1:5]
            @test spechtpolynomial(YoungTableau([[1,3,4,5], [2]]), YoungTableau([[1,2,3,4], [5]]), x) ==
                  4spechtpolynomial(YoungTableau([[1,3,4], [2]]), YoungTableau([[1,2,3], [4]]), x)
            @test spechtpolynomial(YoungTableau([[1,3,4,5], [2]]), YoungTableau([[1,2,3,5], [4]]), x) ==
                  x[5]*spechtpolynomial(YoungTableau([[1,3,4], [2]]), YoungTableau([[1,2,3], [4]]), x) +
                  3spechtpolynomial(YoungTableau([[1,3,4], [2]]), YoungTableau([[1,2,4], [3]]), x)
        end

        @testset "n = 6" begin
            @polyvar x[1:6]
            @test spechtpolynomial(YoungTableau([[1,3,4,5,6], [2]]), YoungTableau([[1,2,3,4,5], [6]]), x) ==
                  5spechtpolynomial(YoungTableau([[1,3,4,5], [2]]), YoungTableau([[1,2,3,4], [5]]), x)
            @test spechtpolynomial(YoungTableau([[1,3,4,5,6], [2]]), YoungTableau([[1,2,3,4,6], [5]]), x) ==
                  x[6]*spechtpolynomial(YoungTableau([[1,3,4,5], [2]]), YoungTableau([[1,2,3,4], [5]]), x) +
                  4spechtpolynomial(YoungTableau([[1,3,4,5], [2]]), YoungTableau([[1,2,3,5], [4]]), x)
        end
    end
end
