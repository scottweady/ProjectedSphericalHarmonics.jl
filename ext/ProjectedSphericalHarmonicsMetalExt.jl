module ProjectedSphericalHarmonicsMetalExt

# Metal holds kernel launches in a batch until it is full or synchronized: the device pipeline of the mapped operators
# submits each ring's work at once, so that the device runs it while the host makes the next ring's table

using ProjectedSphericalHarmonics, Metal

ProjectedSphericalHarmonics._flush(::MetalBackend) = Metal.flush!()

end
