struct EltypeAdaptor{T, D}
    device::D
end

EltypeAdaptor{T}(device = nothing) where {T} = EltypeAdaptor{T, typeof(device)}(device)

(l::EltypeAdaptor)(x) = fmap(Adapt.adapt(l), x)
function (l::EltypeAdaptor)(x::AbstractArray{T}) where {T}
    return (isbitstype(T) || T <: Number) ? Adapt.adapt(l, x) : map(l, x)
end

function Adapt.adapt_structure(l::EltypeAdaptor, x::SubArray)
    return SubArray(Adapt.adapt(l, parent(x)), parentindices(x))
end

function Adapt.adapt_storage(l::EltypeAdaptor{T}, x::AbstractArray) where {T}
    if l.device !== nothing
        @ignore_derivatives begin
            actual = get_device(x)
            if actual !== nothing && actual != l.device
                throw(ArgumentError("Expected array on $(l.device), got $actual."))
            end
        end
    end
    return _convert_eltype(T, x)
end

function _convert_eltype(::Type{T}, x::AbstractArray) where {T}
    return convert(AbstractArray{T}, x)
end

function _convert_eltype(::Type{T}, x::AbstractArray{Union{}}) where {T}
    return convert(AbstractArray{T}, x)
end

function _convert_eltype(::Type{T}, x::AbstractArray{<:Complex}) where {T}
    return convert(AbstractArray{Complex{T}}, x)
end
