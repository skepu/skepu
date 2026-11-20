# ------------------------------------------------
#   Const correctness
# ------------------------------------------------
# The programs that run are one executable, built once; the programs that the compiler must refuse are one test, checked by the front end only.

add_executable(const_correctness_test map_const_regression.cpp map_proxy_declarations.cpp map_slice_declarations.cpp skeletons_const_inputs.cpp flush_const.cpp sparse_const_inputs.cpp mapoverlap_const_regions.cpp map_const_inputs.cpp map_const_random_access.cpp map_const_iterators.cpp map_const_slices.cpp mapreduce_const_slices.cpp)
target_link_libraries(const_correctness_test PRIVATE SkePU::SkePU catch2_main)
target_include_directories(const_correctness_test PRIVATE ${test_helpers_dir})
add_test(NAME const_correctness COMMAND const_correctness_test)
set_tests_properties(const_correctness PROPERTIES LABELS const_correctness)

skepu_add_reject_group(const_correctness_reject LABEL const_correctness CASES
	"reject_write_through_region~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_region_data~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_region3d~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_region4d~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_const_proxy~not assignable|read-only|cannot assign|lvalue required"
	"reject_const_output~an output container cannot be const"
	"reject_const_output_mappairs~an output container cannot be const"
	"reject_const_output_mappairsreduce~an output container cannot be const"
	"reject_const_output_reduce~an output container cannot be const"
	"reject_const_output_scan~an output container cannot be const"
	"reject_const_output_sparse~an output container cannot be const"
	"reject_const_output_mapreduce~an output container cannot be const"
	"reject_const_overlap_output~an output container cannot be const"
	"reject_const_output_iterator~an output container cannot be const"
	"reject_write_through_proxy~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_matrow~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_slice~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_slice_data~not assignable|read-only|cannot assign|lvalue required"
	"reject_write_through_const_proxy_data~not assignable|read-only|cannot assign|lvalue required")
