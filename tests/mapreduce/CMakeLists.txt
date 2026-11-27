# ------------------------------------------------
#   MapReduce fundamentals
# ------------------------------------------------

skepu_add_test(mapreduce)

skepu_add_test(mapreduce_multiple)

# slice proxies and the partial MapReduce; CUDA and MPI do not support them yet
skepu_add_test(mapreduce_slices BACKENDS sequential cpu openmp opencl metal)
skepu_add_test(mapreduce_slices_multiple BACKENDS sequential cpu openmp opencl metal)
