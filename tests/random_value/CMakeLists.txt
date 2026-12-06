# The reference form is deprecated (SKEPU_ALLOW_RANDOM_REFERENCE silences the warning): with the warning as an error
skepu_add_reject_group(random_value_reject LABEL random_value CASES
	"random_reference_deprecated~take the stream by value~-Werror=deprecated-declarations")
