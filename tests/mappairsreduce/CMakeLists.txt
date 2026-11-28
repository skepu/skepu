# ------------------------------------------------
#   MapPairsReduce fundamentals and variadic return
# ------------------------------------------------

# mappairsreduce: mappairsreduce, mpr_multi_return, mpr_start_value (one program)
skepu_add_test(mappairsreduce)

# the start value of a MapPairsReduce is the first operand of every row or column
skepu_add_test(mappairsreduce_start_value)
