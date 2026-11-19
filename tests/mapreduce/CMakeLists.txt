# ------------------------------------------------
#   MapReduce fundamentals
# ------------------------------------------------

skepu_add_test(mapreduce)

skepu_add_test(mapreduce_multiple)

# slice proxies and the partial MapReduce: the sequential implementation (plain C++), and the CPU, OpenMP and OpenCL backends; CUDA and MPI do not have them yet
skepu_add_test(mapreduce_slices BACKENDS sequential cpu openmp opencl)
skepu_add_test(mapreduce_slices_multiple BACKENDS sequential cpu openmp opencl)
