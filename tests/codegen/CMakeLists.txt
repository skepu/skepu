
# ------------------------------------------------
#   The Metal backend
# ------------------------------------------------

skepu_add_test(metal_backend BACKENDS metal)
skepu_add_test(metal_skeletons BACKENDS metal)
skepu_add_test(metal_extended BACKENDS metal)
skepu_add_test(metal_pairs BACKENDS metal)
skepu_add_test(metal_overlap BACKENDS metal)

# copy mode: the containers are copied to the device, as when Metal refuses their memory
if(TARGET metal_backend_metal_test)
	add_test(metal_backend_metal_copy metal_backend_metal_test)
	set_tests_properties(metal_backend_metal_copy PROPERTIES ENVIRONMENT "SKEPU_METAL_COPY=1")
endif()

# containers that OpenCL and Metal calls use in turn
skepu_gate(_gate_ok backend_crossing metal metal_device unified_memory opencl opencl_device)
if(_gate_ok)
	skepu_add_executable(backend_crossing_test Metal OpenCL SKEPUSRC backend_crossing.cpp)
	target_link_libraries(backend_crossing_test PRIVATE catch2_main)
	add_test(NAME backend_crossing COMMAND backend_crossing_test)
	add_test(NAME backend_crossing_copy COMMAND backend_crossing_test)
	set_tests_properties(backend_crossing_copy PROPERTIES ENVIRONMENT "SKEPU_METAL_COPY=1")
endif()

# ------------------------------------------------
#   Built-in math functions
# ------------------------------------------------

# fundamental_types: fundamental_types, builtins (one program)
skepu_add_test(fundamental_types EXCLUDE sequential DOUBLES)
# Metal kernels have no printf
skepu_add_test(printf_builtin EXCLUDE sequential metal)

# ------------------------------------------------
#   User functions named like OpenCL C builtins, or like the library functions that user functions may call
# ------------------------------------------------

skepu_add_test(opencl_reserved_names EXCLUDE sequential)

# ------------------------------------------------
#   User types that only the functions called by an operator use
# ------------------------------------------------

skepu_add_test(helper_user_types EXCLUDE sequential)

# ------------------------------------------------
#   Code on the line of a skeleton instance declaration
# ------------------------------------------------

# proxies: proxies, same_line (one program)
skepu_add_test(proxies EXCLUDE sequential)

# ------------------------------------------------
#   Anonymous skeleton instances (created and called in one expression, with chained settings)
# ------------------------------------------------

# inline_skeletons: inline_skeletons, inline_skeletons_all (one program)
skepu_add_test(inline_skeletons EXCLUDE sequential MIXED)  # some of the skeletons are set to the CPU backend

# ------------------------------------------------
#   Linking multiple precompiled files
# ------------------------------------------------

# Built without tracing; the tracing of a program of several precompiled files is tested below (tracing_multi).

skepu_add_executable(linking_cpu_test SKEPUSRC linking-1.cpp linking-2.cpp)
target_link_libraries(linking_cpu_test PRIVATE catch2_main)
add_test(NAME linking_cpu COMMAND linking_cpu_test)

# ------------------------------------------------
#   Tracing in a program of several source files
# ------------------------------------------------

# Two precompiled files that write to one trace, and a plain file that includes SkePU: the
# plain one is compiled without tracing support (SKEPU_TRACING is only honoured in
# precompiled files), and the program must still run, exit and write the trace of both
# precompiled files.
skepu_add_executable(tracing_multi_test SKEPUSRC tracing_multi_main.cpp tracing_multi_other.cpp
	SRC tracing_multi_plain.cpp)
target_compile_definitions(tracing_multi_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_multi COMMAND tracing_multi_test)
set_tests_properties(tracing_multi PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_multi.json"
	FIXTURES_SETUP tracing_multi_run)
add_test(NAME tracing_multi_trace COMMAND ${CMAKE_COMMAND}
	-DTRACE=${CMAKE_CURRENT_BINARY_DIR}/tracing_multi.json -DCALLS=2
	-P ${CMAKE_CURRENT_LIST_DIR}/check_trace.cmake)
set_tests_properties(tracing_multi_trace PROPERTIES FIXTURES_REQUIRED tracing_multi_run)
# The files are named without the directories that all of them are in (the sources of the test are in one directory: their names are their file names)
add_test(NAME tracing_multi_paths COMMAND ${CMAKE_COMMAND}
	-DTRACE=${CMAKE_CURRENT_BINARY_DIR}/tracing_multi.json "-DFILES=tracing_multi_main.cpp;tracing_multi_other.cpp"
	-P ${CMAKE_CURRENT_LIST_DIR}/check_trace_paths.cmake)
set_tests_properties(tracing_multi_paths PROPERTIES FIXTURES_REQUIRED tracing_multi_run)

# Events from several threads: the tracer must take all of them.
skepu_gate(_gate_ok tracing_threads threads)
if(NOT _gate_ok)
	skepu_add_skipped_test(tracing_threads_trace threads)
else()
	skepu_add_executable(tracing_threads_test SKEPUSRC tracing_threads.cpp)
	target_compile_definitions(tracing_threads_test PRIVATE SKEPU_TRACING)
	target_link_libraries(tracing_threads_test PRIVATE Threads::Threads)
	add_test(NAME tracing_threads COMMAND tracing_threads_test)
	set_tests_properties(tracing_threads PROPERTIES
		ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_threads.json"
		FIXTURES_SETUP tracing_threads_run)
	add_test(NAME tracing_threads_trace COMMAND ${CMAKE_COMMAND}
		-DTRACE=${CMAKE_CURRENT_BINARY_DIR}/tracing_threads.json -DTYPE=allocation -DCALLS=16000 -DEXACT=ON
		-P ${CMAKE_CURRENT_LIST_DIR}/check_trace.cmake)
	set_tests_properties(tracing_threads_trace PROPERTIES FIXTURES_REQUIRED tracing_threads_run)
endif()

# The trace as it is written: complete after a flush, in order, renames in the window of the newest events, and the tracer replaying by itself while threads record.
skepu_gate(_gate_ok tracing_streaming threads)
if(NOT _gate_ok)
	skepu_add_skipped_test(tracing_streaming_trace threads)
else()
	skepu_add_executable(tracing_streaming_test SKEPUSRC tracing_streaming.cpp)
	target_compile_definitions(tracing_streaming_test PRIVATE SKEPU_TRACING)
	target_link_libraries(tracing_streaming_test PRIVATE Threads::Threads)
	add_test(NAME tracing_streaming COMMAND tracing_streaming_test)
	set_tests_properties(tracing_streaming PROPERTIES
		ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_streaming.json"
		FIXTURES_SETUP tracing_streaming_run)
	add_test(NAME tracing_streaming_trace COMMAND ${CMAKE_COMMAND}
		-DTRACE=${CMAKE_CURRENT_BINARY_DIR}/tracing_streaming.json -DTYPE=allocation -DCALLS=120501 -DEXACT=ON
		-P ${CMAKE_CURRENT_LIST_DIR}/check_trace.cmake)
	set_tests_properties(tracing_streaming_trace PROPERTIES FIXTURES_REQUIRED tracing_streaming_run)
endif()

# Regions that skepu-tool marks are in the trace only if they have two events or more
skepu_add_executable(tracing_auto_regions_test SKEPUSRC tracing_auto_regions.cpp)
target_compile_definitions(tracing_auto_regions_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_auto_regions COMMAND tracing_auto_regions_test)
set_tests_properties(tracing_auto_regions PROPERTIES ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_auto_regions.json")

# skepu-tool marks the functions of the program that make events as regions
skepu_add_executable(tracing_auto_functions_test SKEPUSRC tracing_auto_functions.cpp)
target_compile_definitions(tracing_auto_functions_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_auto_functions COMMAND tracing_auto_functions_test)
set_tests_properties(tracing_auto_functions PROPERTIES ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_auto_functions.json")

# ------------------------------------------------
#   User function in included file
# ------------------------------------------------

skepu_add_executable(included_uf_cpu_test SKEPUSRC included_uf.cpp)
target_link_libraries(included_uf_cpu_test PRIVATE catch2_main)
target_include_directories(included_uf_cpu_test PRIVATE ./)
add_test(NAME included_uf COMMAND included_uf_cpu_test)

# ------------------------------------------------
#   Library headers that come through headers of the program
# ------------------------------------------------

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
skepu_add_test(nested_includes)

# ------------------------------------------------
#   Kernels built for their configuration arguments
# ------------------------------------------------
# a user function with a slice argument cannot be run by the Hybrid backends
skepu_add_test(specialization MIXED EXCLUDE hybrid_cuda)

# ------------------------------------------------
#   Scalar results that are read after their call
# ------------------------------------------------
skepu_add_test(pending_results MIXED)

# ------------------------------------------------
#   Lambda expressions in skeleton instances
# ------------------------------------------------

skepu_add_test(lambda EXCLUDE sequential)

# ------------------------------------------------
#   Skeleton instances passed by reference to function templates
# ------------------------------------------------

skepu_add_test(skeleton_reference)

# ------------------------------------------------
#   Namespace in skeleton instances
# ------------------------------------------------

# namespace: namespace, objectoriented (one program)
skepu_add_test(namespace EXCLUDE sequential)

# ------------------------------------------------
#   Object-oriented SkePU usage
# ------------------------------------------------

# ------------------------------------------------
#   User types
# ------------------------------------------------

# codegen_types: library_types, usertype, namespaced_types, namespaced_types_same_name (one program)
skepu_add_test(codegen_types EXCLUDE sequential)

# ------------------------------------------------
#   User type that is only a return type
# ------------------------------------------------

# template_instances_types: template_instances_types, multiple_return_types, template_instances, usertype_return (one program)
skepu_add_test(template_instances_types EXCLUDE hybrid_opencl hybrid_cuda DOUBLES)

# ------------------------------------------------
#   Skeleton in a function template, several instantiations
# ------------------------------------------------


# Instantiated with different types (user functions, kernels), non-type parameters, Scan and MapOverlap


# User constants in the user functions of every skeleton, with several types
# userconstants_element_types: userconstants, element_types (one program)
skepu_add_test(userconstants_element_types DOUBLES)


# Regions of several threads that overlap in time: events belong to the region of their own thread.
skepu_gate(_gate_ok tracing_regions_threads threads)
if(NOT _gate_ok)
	skepu_add_skipped_test(tracing_regions_threads_trace threads)
else()
	skepu_add_executable(tracing_regions_threads_test SKEPUSRC tracing_regions_threads.cpp)
	target_compile_definitions(tracing_regions_threads_test PRIVATE SKEPU_TRACING)
	target_link_libraries(tracing_regions_threads_test PRIVATE Threads::Threads)
	add_test(NAME tracing_regions_threads COMMAND tracing_regions_threads_test)
	set_tests_properties(tracing_regions_threads PROPERTIES
		ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_regions_threads.json"
		FIXTURES_SETUP tracing_regions_threads_run)
	add_test(NAME tracing_regions_threads_trace COMMAND ${CMAKE_COMMAND}
		-DTRACE=${CMAKE_CURRENT_BINARY_DIR}/tracing_regions_threads.json -DREGIONS=4 -DEVENTS=200
		-P ${CMAKE_CURRENT_LIST_DIR}/check_trace_regions.cmake)
	set_tests_properties(tracing_regions_threads_trace PROPERTIES FIXTURES_REQUIRED tracing_regions_threads_run)
endif()

# The trace file name of a module (SKEPU_TRACE_MODULE), %m in SKEPU_TRACE_FILE, and flushing the trace.
foreach(_variant default_module env_module env_main)
	skepu_add_executable(tracing_file_names_${_variant}_test SKEPUSRC tracing_file_names.cpp)
	target_compile_definitions(tracing_file_names_${_variant}_test PRIVATE SKEPU_TRACING)
	if(NOT _variant STREQUAL env_main)
		target_compile_definitions(tracing_file_names_${_variant}_test PRIVATE SKEPU_TRACE_MODULE=mymod)
	endif()
	add_test(NAME tracing_file_names_${_variant} COMMAND tracing_file_names_${_variant}_test
		WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
	if(_variant STREQUAL default_module)
		set(_expected skepu_trace_mymod.json)
		set_tests_properties(tracing_file_names_${_variant} PROPERTIES ENVIRONMENT_MODIFICATION "SKEPU_TRACE_FILE=unset:")
	elseif(_variant STREQUAL env_module)
		set(_expected tracing_names_mymod.json)
		set_tests_properties(tracing_file_names_${_variant} PROPERTIES
			ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_names_%m.json")
	else()
		set(_expected tracing_names_main.json)
		set_tests_properties(tracing_file_names_${_variant} PROPERTIES
			ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_names_%m.json")
	endif()
	set_tests_properties(tracing_file_names_${_variant} PROPERTIES FIXTURES_SETUP tracing_file_names_${_variant}_run)
	add_test(NAME tracing_file_names_${_variant}_trace COMMAND ${CMAKE_COMMAND}
		-DTRACE=${CMAKE_CURRENT_BINARY_DIR}/${_expected} -DTYPE=allocation -DCALLS=2 -DEXACT=ON
		-P ${CMAKE_CURRENT_LIST_DIR}/check_trace.cmake)
	set_tests_properties(tracing_file_names_${_variant}_trace PROPERTIES FIXTURES_REQUIRED tracing_file_names_${_variant}_run)
endforeach()

# What the trace says about each skeleton, on each backend (the elements, parameters and names are the same on all)
foreach(_backend cpu openmp opencl metal cuda)
	set(_flags)
	set(_needs)
	if(_backend STREQUAL openmp)
		set(_flags OpenMP)
		set(_needs openmp)
	elseif(_backend STREQUAL opencl)
		set(_flags OpenCL)
		set(_needs opencl opencl_device)
	elseif(_backend STREQUAL metal)
		set(_flags Metal)
		set(_needs metal metal_device unified_memory)
	elseif(_backend STREQUAL cuda)
		set(_flags CUDA)
		set(_needs cuda)
	endif()
	skepu_gate(_gate_ok tracing_skeletons_${_backend} ${_needs})
	if(NOT _gate_ok)
		continue()
	endif()
	skepu_add_executable(tracing_skeletons_${_backend}_test ${_flags} SKEPUSRC tracing_skeletons.cpp)
	target_link_libraries(tracing_skeletons_${_backend}_test PRIVATE catch2_main)
	target_compile_definitions(tracing_skeletons_${_backend}_test PRIVATE SKEPU_TRACING)
	add_test(NAME tracing_skeletons_${_backend} COMMAND tracing_skeletons_${_backend}_test)
	# these tests expect one device
	set_tests_properties(tracing_skeletons_${_backend} PROPERTIES
		ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_skeletons_${_backend}.json;SKEPU_OPENCL_VIRTUAL_DEVICES=1")
endforeach()

# Where the skeleton instances and their user functions are defined (the table of the instances in the header of the trace)
skepu_add_executable(tracing_definitions_test SKEPUSRC tracing_definitions.cpp)
target_link_libraries(tracing_definitions_test PRIVATE catch2_main)
target_compile_definitions(tracing_definitions_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_definitions COMMAND tracing_definitions_test)
set_tests_properties(tracing_definitions PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_definitions.json")

# ... at the lines that a #line directive says (the code that another program generates)
skepu_add_executable(tracing_definitions_line_test SKEPUSRC tracing_definitions_line.cpp)
target_link_libraries(tracing_definitions_line_test PRIVATE catch2_main)
target_compile_definitions(tracing_definitions_line_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_definitions_line COMMAND tracing_definitions_line_test)
set_tests_properties(tracing_definitions_line PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_definitions_line.json")

# A skeleton instance that is named again keeps the names of its earlier calls
skepu_add_executable(tracing_instance_labels_test SKEPUSRC tracing_instance_labels.cpp)
target_link_libraries(tracing_instance_labels_test PRIVATE catch2_main)
target_compile_definitions(tracing_instance_labels_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_instance_labels COMMAND tracing_instance_labels_test)
set_tests_properties(tracing_instance_labels PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_instance_labels.json")

# The calls of the library functions (blas, fill, randomize, dnn) are regions at the places of the calls
skepu_add_executable(tracing_library_regions_test SKEPUSRC tracing_library_regions.cpp)
target_link_libraries(tracing_library_regions_test PRIVATE catch2_main)
target_compile_definitions(tracing_library_regions_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_library_regions COMMAND tracing_library_regions_test)
set_tests_properties(tracing_library_regions PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_library_regions.json")

# The containers that are declared as variables are named after the variables in the trace
skepu_add_executable(tracing_container_labels_test SKEPUSRC tracing_container_labels.cpp)
target_link_libraries(tracing_container_labels_test PRIVATE catch2_main)
target_compile_definitions(tracing_container_labels_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_container_labels COMMAND tracing_container_labels_test)
set_tests_properties(tracing_container_labels PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_container_labels.json")

# skepu::multiple of built-in types with names of several words (the precompiler removed the first letter of the names of the aliases it makes)

# Skeletons with double precision on OpenCL devices that have it, and on those that do not (they run on another backend, or it is an error in strict mode)
skepu_add_test(opencl_double_fallback BACKENDS opencl LENIENT)

# Elements of the types signed char and long long (the OpenCL names of the types), with rows and columns as arguments

# The builds of the OpenCL and Metal kernels are events of their skeleton instances
foreach(_backend opencl metal)
	if(_backend STREQUAL opencl)
		set(_flags OpenCL)
		set(_name tracing_compile)
		set(_needs opencl opencl_device)
	else()
		set(_flags Metal)
		set(_name tracing_compile_metal)
		set(_needs metal metal_device unified_memory)
	endif()
	skepu_gate(_gate_ok ${_name} ${_needs})
	if(NOT _gate_ok)
		continue()
	endif()
	skepu_add_executable(${_name}_test ${_flags} SKEPUSRC tracing_compile.cpp)
	target_link_libraries(${_name}_test PRIVATE catch2_main)
	target_compile_definitions(${_name}_test PRIVATE SKEPU_TRACING)
	if(_backend STREQUAL metal)
		target_compile_definitions(${_name}_test PRIVATE TRACED_METAL)
	endif()
	add_test(NAME ${_name} COMMAND ${_name}_test)
	set_tests_properties(${_name} PROPERTIES
		ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/${_name}.json")
endforeach()

# The values of the scalars (results of reductions, norms) are in the trace
skepu_add_executable(tracing_scalar_values_test SKEPUSRC tracing_scalar_values.cpp)
target_link_libraries(tracing_scalar_values_test PRIVATE catch2_main)
target_compile_definitions(tracing_scalar_values_test PRIVATE SKEPU_TRACING)
add_test(NAME tracing_scalar_values COMMAND tracing_scalar_values_test)
set_tests_properties(tracing_scalar_values PROPERTIES
	ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_scalar_values.json")

# ------------------------------------------------
#   What skepu-tool refuses
# run the tool on a source and check its status and its message; needs the tool to be built
# ------------------------------------------------

# Clang's headers go between the C++ library headers and the SDK headers, as in skepu_precompile
set(_tool_error_flag_list ${SKEPU_TOOL_SYSTEM_INCLUDE_FLAGS} -I ${SKEPU_CLANG_RESOURCE_HEADERS} ${SKEPU_TOOL_SYSTEM_INCLUDE_FLAGS_AFTER_CLANG})
list(JOIN _tool_error_flag_list "|" _tool_error_flags)
set(_tool_error_flags "${_tool_error_flags}|-I|${CMAKE_SOURCE_DIR}/skepu-headers/src")

function(skepu_add_tool_error_test name source expected)
	set(_options "${ARGN}")
	string(REPLACE ";" "|" _options "${_options}")
	add_test(NAME ${name}
		COMMAND ${CMAKE_COMMAND}
			-DTOOL=${SKEPU_EXECUTABLE}
			-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tool_errors/${source}
			-DOUT=${CMAKE_CURRENT_BINARY_DIR}/${name}_output
			-DFLAGS=${_tool_error_flags}
			-DEXPECT=${expected}
			-DOPTIONS=${_options}
			-P ${CMAKE_CURRENT_SOURCE_DIR}/expect_tool_error.cmake)
endfunction()

# A user constant is put into the kernels from its initializer: it must be constexpr, and have one
skepu_add_tool_error_test(tool_userconstant_not_constexpr userconstant_not_constexpr.cpp "must be declared constexpr")
skepu_add_tool_error_test(tool_userconstant_no_initializer userconstant_no_initializer.cpp "must be declared constexpr")
skepu_add_tool_error_test(tool_userconstant_valid userconstant_valid.cpp "")

# A skeleton instance is a variable at namespace scope or in a function; in a template that is not a function template at namespace scope, it has one set of
# user functions
skepu_add_tool_error_test(tool_instance_static_member instance_static_member.cpp "is a static data member")
skepu_add_tool_error_test(tool_instance_static_member_template instance_static_member_template.cpp "is a static data member" -openmp)
skepu_add_tool_error_test(tool_instance_template_member_types instance_template_member_types.cpp "different user functions in different instantiations")
skepu_add_tool_error_test(tool_instance_template_member_function instance_template_member_function.cpp "different user functions in different instantiations")

# User functions have no std::, and kernels no library functions but the math builtins (see kernel_builtins.h)
skepu_add_tool_error_test(tool_std_call_opencl std_call.cpp "cannot use std::" -opencl)
skepu_add_tool_error_test(tool_std_call_cuda std_call.cpp "cannot use std::" -cuda)
skepu_add_tool_error_test(tool_std_call_cpu std_call.cpp "cannot use std::")
skepu_add_tool_error_test(tool_std_type std_type.cpp "cannot use std::")
skepu_add_tool_error_test(tool_std_using std_using.cpp "cannot use std::")

skepu_add_tool_error_test(tool_library_call_opencl library_call.cpp "lgamma, a library function" -opencl)
skepu_add_tool_error_test(tool_library_call_cuda library_call.cpp "lgamma, a library function" -cuda)
skepu_add_tool_error_test(tool_library_call_openmp library_call.cpp "" -openmp)

skepu_add_tool_error_test(tool_printf_metal printf_metal.cpp "Metal backend does not support" -metal)
skepu_add_tool_error_test(tool_printf_openmp printf_metal.cpp "" -openmp)

# CUDA, OpenCL and Metal calls are timed by the device without waiting for it: see tracing_cuda.hpp, tracing_opencl.h and tracing_metal.h
foreach(_backend cuda opencl metal)
	if(_backend STREQUAL cuda)
		set(_flags CUDA)
		set(_needs cuda)
	elseif(_backend STREQUAL metal)
		set(_flags Metal)
		set(_needs metal metal_device unified_memory)
	else()
		set(_flags OpenCL)
		set(_needs opencl opencl_device)
	endif()
	skepu_gate(_gate_ok tracing_${_backend}_timing ${_needs})
	if(NOT _gate_ok)
		continue()
	endif()
	skepu_add_executable(tracing_${_backend}_timing_test ${_flags} SKEPUSRC tracing_device_timing.cpp)
	target_link_libraries(tracing_${_backend}_timing_test PRIVATE catch2_main)
	target_compile_definitions(tracing_${_backend}_timing_test PRIVATE SKEPU_TRACING)
	if(_backend STREQUAL opencl)
		target_compile_definitions(tracing_${_backend}_timing_test PRIVATE TIMING_OPENCL)
	elseif(_backend STREQUAL metal)
		target_compile_definitions(tracing_${_backend}_timing_test PRIVATE TIMING_METAL)
	endif()
	add_test(NAME tracing_${_backend}_timing COMMAND tracing_${_backend}_timing_test)
	set_tests_properties(tracing_${_backend}_timing PROPERTIES
		ENVIRONMENT "SKEPU_TRACE_FILE=${CMAKE_CURRENT_BINARY_DIR}/tracing_${_backend}_timing.json;SKEPU_OPENCL_VIRTUAL_DEVICES=1")
endforeach()

# ------------------------------------------------
#   `using namespace std;` before the SkePU headers
# ------------------------------------------------

skepu_add_test(using_namespace_std)

# ------------------------------------------------
#   What skepu-tool makes
# ------------------------------------------------
# run the tool on a source and check the program that it makes; needs the tool to be built. PENDING: expected to fail until the feature is done

function(skepu_add_tool_output_test name source)
	cmake_parse_arguments(_o "PENDING" "FORBID;REQUIRE" "OPTIONS" ${ARGN})
	string(REPLACE ";" "|" _options "${_o_OPTIONS}")
	add_test(NAME ${name}
		COMMAND ${CMAKE_COMMAND}
			-DTOOL=${SKEPU_EXECUTABLE}
			-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tool_outputs/${source}
			-DOUT=${CMAKE_CURRENT_BINARY_DIR}/${name}_output
			-DFLAGS=${_tool_error_flags}
			-DOPTIONS=${_options}
			-DFORBID=${_o_FORBID}
			-DREQUIRE=${_o_REQUIRE}
			-P ${CMAKE_CURRENT_SOURCE_DIR}/expect_tool_output.cmake)
	if(_o_PENDING)
		set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE LABELS "const_correctness;const_pending")
	endif()
endfunction()

# A proxy is read-only, declared const or not: it never gets the access mode that copies the container back from the device
skepu_add_tool_output_test(tool_proxy_access_modes_opencl proxy_access_modes.cpp OPTIONS -opencl
	FORBID "AccessMode::ReadWrite" REQUIRE "AccessMode::Read")

# A user function takes its pseudorandom stream by value; the tool accepts it for every backend
skepu_add_tool_error_test(tool_random_by_value_cpu random_by_value.cpp "")
skepu_add_tool_error_test(tool_random_by_value_openmp random_by_value.cpp "" -openmp)
skepu_add_tool_error_test(tool_random_by_value_opencl random_by_value.cpp "" -opencl)
set_tests_properties(tool_random_by_value_cpu tool_random_by_value_openmp tool_random_by_value_opencl PROPERTIES LABELS random_value)
