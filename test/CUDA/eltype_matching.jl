using CUDA
using MLDataDevices: CPUDevice, get_device
using NeuralPDE: EltypeAdaptor, QuasiRandomTraining, StochasticTraining, get_loss_function
using Test
using Zygote: Zygote

@testset "Element type adaptation checks CUDA devices" begin
    @test CUDA.functional()
    CUDA.allowscalar(false)
    host = reshape(Float64[1, 2, 3, 4], 2, 2)
    points = CuArray(host)
    adapt = EltypeAdaptor{Float32}(get_device(points))

    converted = adapt(points)
    @test converted isa CuArray{Float32, 2}
    @test Array(converted) == Float32.(host)
    @test get_device(converted) == get_device(points)
    @test Array(only(adapt((view(points, :, 1),)))) == Float32.(host[:, 1])
    gathered = view(points, CuArray([2, 1]), 1)
    converted_view = adapt(gathered)
    @test eltype(converted_view) === Float32
    @test get_device(converted_view) == get_device(points)
    @test Array(converted_view) == Float32.(host[[2, 1], 1])
    @test_throws ArgumentError adapt(host)
    @test_throws ArgumentError adapt((pde = [points], boundary = (view(host, :, 1),)))
    @test_throws ArgumentError EltypeAdaptor{Float32}(CPUDevice())(points)
end

@testset "Resampling transfers host points before CUDA loss differentiation" begin
    CUDA.allowscalar(false)
    θ = CuArray(Float32[2])
    residual(x::CuArray{Float32, 2}, p) = (p .- 1.0f0) .+ zero.(x)
    for strategy in (StochasticTraining(4), QuasiRandomTraining(4; resampling = true))
        objective = get_loss_function(θ, residual, ([0.0], [1.0]), Float32, strategy)
        @test objective(θ) === 1.0f0
        gradient = only(Zygote.gradient(objective, θ))
        @test gradient isa CuArray{Float32, 1}
        @test Array(gradient) ≈ Float32[2]
    end
end
