using ChainRulesCore: @ignore_derivatives
using Lux: Chain, Dense
using NeuralPDE: GridTraining, NNODE, StochasticTraining, WeightedIntervalTraining
using Optimisers: Adam
using SciMLBase: FullSpecialize, ODEFunction, ODEProblem, solve, successful_retcode
using Test

@testset "NNODE with a batched-only RHS" begin
    chain = Chain(Dense(1, 1))
    params = (; layer_1 = (; weight = zeros(1, 1), bias = zeros(1)))
    batch_size = Ref(0)
    function batch_rhs(u::AbstractVector, p, t::AbstractVector)
        @ignore_derivatives batch_size[] = length(t)
        return zero(u)
    end
    prob = ODEProblem(ODEFunction{false, FullSpecialize}(batch_rhs), 2.0, (0.0, 1.0))

    for (strategy, points) in (
            (GridTraining(0.25), 5),
            (StochasticTraining(4), 4),
            (WeightedIntervalTraining([1.0, 1.0], 4), 4),
        )
        @testset "$(nameof(typeof(strategy)))" begin
            batch_size[] = 0
            alg = NNODE(chain, Adam(0.01), params; strategy, batch = true, ode_batch_eval = true)
            @test !haskey(alg.kwargs, :ode_batch_eval)
            sol = solve(prob, alg; maxiters = 2, saveat = 0.25, verbose = false)
            @test batch_size[] == points
            @test successful_retcode(sol)
            @test iszero(sol.k.objective)
            @test sol.u == fill(2.0, 5)
        end
    end
end
