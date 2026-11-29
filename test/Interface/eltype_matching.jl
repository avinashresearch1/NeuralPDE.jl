using MLDataDevices: CPUDevice
using NeuralPDE: EltypeAdaptor
using Test

@testset "Element type adaptation on CPU" begin
    adapt = EltypeAdaptor{Float32}(CPUDevice())
    points = reshape(Float64[1, 2, 3, 4], 2, 2)
    expected = Float32.(points)

    converted = adapt(points)
    @test converted isa Matrix{Float32}
    @test converted == expected

    nested = adapt((pde = [points, 2points], boundary = (view(points, [2, 1], 1),)))
    @test nested.pde isa Vector{Matrix{Float32}}
    @test nested.pde == [expected, 2expected]
    @test eltype(only(nested.boundary)) === Float32
    @test only(nested.boundary) == expected[[2, 1], 1]
    @test adapt(ComplexF64[1 + 2im]) isa Vector{ComplexF32}
    @test adapt(Vector{Union{}}()) isa Vector{Float32}
end
