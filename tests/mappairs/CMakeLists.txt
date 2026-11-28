# ------------------------------------------------
#   MapPairs fundamentals
# ------------------------------------------------

skepu_add_test(mappairs)


# ------------------------------------------------
#   MapPairs with variadic return
# ------------------------------------------------

skepu_add_test(mappairs_tuple)

# ------------------------------------------------
#   MapPairs in place mode
# ------------------------------------------------

skepu_add_test(mappairs_in_place EXCLUDE hybrid_opencl hybrid_cuda)

# MatRow and MatCol: the row and the column of a pair, in MapPairs and MapPairsReduce
skepu_add_test(mappairs_proxy)
