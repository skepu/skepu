
# ------------------------------------------------
#   Map fundamentals
# ------------------------------------------------

skepu_add_test(map ALSO opencl_multi)

# a slice, a MatRow or a MatCol that the index of the output selects: refused when it has too few slices, rows or columns
# CUDA has no slice proxies
skepu_add_test(map_proxy_bounds EXCLUDE cuda hybrid_cuda)

# ------------------------------------------------
#   Map with index parameter
# ------------------------------------------------

# map_variants: map_in_place, map_index, map_tuple, mvmult (one program)
skepu_add_test(map_variants)


# ------------------------------------------------
#   Map with stride
# ------------------------------------------------

# With these sizes the if (gpuSize < 32) passes, so only OpenMP executes in the hybrid backend: the test passes, but it does not
# exercise the GPU part of the hybrid execution.
skepu_add_test(map_stride)

# ------------------------------------------------
#   Index of a strided Map
# ------------------------------------------------

skepu_add_test(map_stride_index EXCLUDE hybrid_opencl hybrid_cuda)

# ------------------------------------------------
#   Slice proxies
# ------------------------------------------------

# CUDA and MPI do not support slices yet
skepu_add_test(map_slices BACKENDS sequential cpu openmp opencl metal)
