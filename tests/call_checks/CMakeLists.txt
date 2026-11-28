# ------------------------------------------------
#   Mismatched skeleton calls
# ------------------------------------------------
# A call that does not fit the skeleton and its user function is refused where the call is made, with a message that names the cause. One test: the front end only.

skepu_add_reject_group(call_checks LABEL call_checks CASES
	"call_missing_output~wrong number of arguments"
	"call_scalar_as_output~an output argument is not a container"
	"call_scalar_as_input~an element-wise argument is not a container"
	"call_container_as_uniform~a uniform argument is a container"
	"call_input_type_mismatch~element type of an input container differs"
	"call_output_type_mismatch~element type of an output container differs"
	"call_iterator_type_mismatch~element type of an input container differs"
	"call_overlap_output_type_mismatch~element type of an output container differs"
	"call_reduce_type_mismatch~element type of a container differs from the type of the reduction"
	"call_scan_type_mismatch~element type of a container differs from the type of the scan"
	"call_pairs_missing_output~wrong number of arguments"
	"call_pairs_scalar_as_input~an element-wise argument is not a container"
	"call_mapreduce_container_as_uniform~a uniform argument is a container"
	"call_reduce_scalar_argument~every argument of the call is a container to reduce"
	"call_scan_scalar_input~second argument of the call is not a container"
	"call_overlap_missing_output~wrong number of arguments"
	"call_overlap_container_as_uniform~a uniform argument is a container"
	"call_pool_scalar_as_output~an output argument is not a container"
	"call_mapreduce_zero_container_as_uniform~a uniform argument is a container"
	"call_mapreduce_iterator_scalar_input~an element-wise argument is not a container"
	"call_mapreduce_slices_scalar_argument~a random-access argument is not a container"
	"call_proxy_pairs_slice~MapPairs and MapPairsReduce take the random-access parameter types"
	"call_proxy_pairsreduce_slice~MapPairs and MapPairsReduce take the random-access parameter types"
	"call_proxy_map_matcol_index_space~Map takes the random-access parameter types"
	"call_proxy_map_slice_index_space~Map takes the random-access parameter types"
	"call_proxy_mapreduce_matcol~MapReduce takes the random-access parameter types"
	"call_proxy_pool_slice~MapOverlap and MapPool take the random-access parameter types"
	"call_proxy_overlap_matrow~MapOverlap and MapPool take the random-access parameter types"
	"call_proxy_overlap_second_window~a uniform argument is a container")
