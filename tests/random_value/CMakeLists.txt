# ------------------------------------------------
#   Random<N> by value
# ------------------------------------------------
# One program, on every backend. The values of an element do not depend on how many values the other elements draw (positional) and are those of the reference form (basic).
skepu_add_test(random_value)

# The reference form is deprecated (SKEPU_ALLOW_RANDOM_REFERENCE silences the warning): with the warning as an error
skepu_add_reject_group(random_value_reject LABEL random_value CASES
	"random_reference_deprecated~take the stream by value~-Werror=deprecated-declarations")
