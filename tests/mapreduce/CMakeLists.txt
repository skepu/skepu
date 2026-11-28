# ------------------------------------------------
#   MapReduce fundamentals
# ------------------------------------------------

skepu_add_test(mapreduce)

skepu_add_test(mapreduce_multiple)

# slice proxies and the partial MapReduce; CUDA and MPI do not support them yet
skepu_add_test(mapreduce_slices BACKENDS sequential cpu openmp opencl metal)
skepu_add_test(mapreduce_slices_multiple BACKENDS sequential cpu openmp opencl metal)

# a MatRow that the element of the reduction selects: refused when it has too few rows
skepu_add_test(mapreduce_proxy_bounds)
