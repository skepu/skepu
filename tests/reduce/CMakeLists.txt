# ------------------------------------------------
#   Reduce fundamentals
# ------------------------------------------------

# reduce: orreduce, reduce, startval (one program)
skepu_add_test(reduce)

# the start value of a Reduce of a matrix to a vector is the first operand of every row or column
skepu_add_test(reduce_start_value)
