# SkePUTests.cmake — SkePU's own test suite. Included by tests/CMakeLists.txt; not installed.
#
# A test whose capabilities (SkePUCapabilities.cmake) the host lacks is registered as a placeholder that ctest reports as skipped, with the reason.
#
#   skepu_add_test(<name> ...)                      test program <name>.cpp for the backends
#   skepu_gate(<ok> <test-name> <capability>...)    <ok> is TRUE if the host has all; otherwise the placeholder <test-name> is registered
#   skepu_add_skipped_test(<test-name> <capabilities>...)
#
# What only a running test can see (no working device, a device too small) is reported by the test: it prints the reason and exits with 77
# (SKEPU_TEST_SKIP, tests/helpers/skip.hpp). Tests of skepu_add_test have SKIP_RETURN_CODE 77.

set(SKEPU_TEST_SKIP_CODE 77)

# Programs that the compiler must refuse: one test for a group, with the front end only (-fsyntax-only), the cases as "<name>~<regex>[~<flags>]" for <name>.cpp in the
# current source directory. The regex must match the compiler's output.
#
#   skepu_add_reject_group(<test-name> LABEL <label> CASES <case>...)
set(_SKEPU_REJECT_RUNNER ${CMAKE_CURRENT_LIST_DIR}/run_rejects.cmake)

function(skepu_add_reject_group name)
	cmake_parse_arguments(_g "" "LABEL" "CASES" ${ARGN})
	set(_cases_file ${CMAKE_CURRENT_BINARY_DIR}/${name}_cases.txt)
	string(REPLACE ";" "\\;" _unused "")
	file(WRITE ${_cases_file} "")
	foreach(_c IN LISTS _g_CASES)
		file(APPEND ${_cases_file} "${_c}\n")
	endforeach()
	if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
		set(_warn -Wno-attributes)
	else()
		set(_warn -Wno-unknown-attributes)
	endif()
	add_test(NAME ${name}
		COMMAND ${CMAKE_COMMAND}
			-DCXX=${CMAKE_CXX_COMPILER}
			"-DINCLUDES=$<JOIN:$<TARGET_PROPERTY:SkePU,INTERFACE_INCLUDE_DIRECTORIES>,|>"
			-DWARN=${_warn}
			-DDIR=${CMAKE_CURRENT_SOURCE_DIR}
			-DCASES=${_cases_file}
			-P ${_SKEPU_REJECT_RUNNER})
	set_tests_properties(${name} PROPERTIES LABELS "${_g_LABEL}")
endfunction()

# Placeholder reported as skipped, with the reasons.
function(skepu_add_skipped_test name)
	set(_reasons)
	foreach(_c IN LISTS ARGN)
		list(APPEND _reasons "${_c}: ${SKEPU_CAP_${_c}_WHY}")
	endforeach()
	string(REPLACE ";" ", " _reasons "${_reasons}")
	# reasons go in $0 to avoid quoting
	add_test(NAME ${name} COMMAND sh -c "echo \"SKIPPED: $0\"; exit ${SKEPU_TEST_SKIP_CODE}" "${_reasons}")
	set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE ${SKEPU_TEST_SKIP_CODE} LABELS skipped)
	string(REPLACE ";" "," _names "${ARGN}")
	set_property(GLOBAL APPEND PROPERTY SKEPU_SKIPPED_TESTS "${name}|${_names}")
endfunction()

# <ok> is FALSE, after registering the placeholder, if a capability is missing.
function(skepu_gate ok test)
	set(_missing)
	foreach(_c IN LISTS ARGN)
		if(NOT DEFINED SKEPU_CAP_${_c})
			message(FATAL_ERROR "skepu_gate(${test}): unknown capability '${_c}'")
		endif()
		if(NOT SKEPU_CAP_${_c})
			list(APPEND _missing ${_c})
		endif()
	endforeach()
	if(_missing)
		skepu_add_skipped_test(${test} ${_missing})
		set(${ok} FALSE PARENT_SCOPE)
	else()
		set(${ok} TRUE PARENT_SCOPE)
	endif()
endfunction()

# Without a double-precision device the OpenCL backends fall back to another backend and say so on stderr; a test passing that way tests nothing of OpenCL.
# SKEPU_STRICT_BACKEND makes the fallback an error; set unless `_t_LENIENT` (the test is about the fallback). Tests with doubles use DOUBLES.
function(skepu_test_strict test)
	if(NOT _t_LENIENT)
		set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT SKEPU_STRICT_BACKEND=1)
	endif()
endfunction()

# SKEPU_EXPECT_BACKEND (a compile definition, see SkeletonBase::selectBackend): a skeleton that runs on another backend than the one the program is built for is
# an error. Not for a test that selects backends itself (`MIXED`) or is about a fallback (`LENIENT`).
function(skepu_test_expect target backend)
	if(NOT _t_MIXED AND NOT _t_LENIENT)
		target_compile_definitions(${target} PRIVATE SKEPU_EXPECT_BACKEND=${backend})
	endif()
endfunction()

# exit 77 is reported as skipped
function(skepu_test_may_skip test)
	set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE ${SKEPU_TEST_SKIP_CODE})
endfunction()

# Macros for Catch2 test programs

macro(skepu_add_test_case_sequential name)
	add_executable(${name}_seq_test ${name}.cpp)
	target_link_libraries(${name}_seq_test PRIVATE SkePU::SkePU)
	if(_t_UNIFIED)
		target_compile_definitions(${name}_seq_test PRIVATE SKEPU_ENABLE_EXCEPTIONS)
	endif()
	target_link_libraries(${name}_seq_test PRIVATE catch2_main)
	target_include_directories(${name}_seq_test PRIVATE ${test_helpers_dir})
	add_test(NAME ${name}_seq COMMAND ${name}_seq_test)
endmacro()

macro(skepu_add_test_case_cpu name)
	skepu_add_executable(${name}_cpu_test SKEPUSRC ${name}.cpp)
	target_link_libraries(${name}_cpu_test PRIVATE catch2_main)
	target_include_directories(${name}_cpu_test PRIVATE ${test_helpers_dir})
	add_test(NAME ${name}_cpu COMMAND ${name}_cpu_test)
	skepu_test_expect(${name}_cpu_test CPU)
endmacro()

macro(skepu_add_test_case_openmp name)
	skepu_gate(_gate_ok ${name}_openmp openmp)
	if(_gate_ok)
		skepu_add_executable(${name}_openmp_test OpenMP SKEPUSRC ${name}.cpp)
		target_link_libraries(${name}_openmp_test PRIVATE catch2_main)
		target_include_directories(${name}_openmp_test PRIVATE ${test_helpers_dir})
		add_test(NAME ${name}_openmp COMMAND ${name}_openmp_test)
		skepu_test_may_skip(${name}_openmp)
		skepu_test_expect(${name}_openmp_test OpenMP)
	endif()
endmacro()

macro(skepu_add_test_case_opencl name)
	skepu_gate(_gate_ok ${name}_opencl opencl opencl_device)
	if(_gate_ok)
		skepu_add_executable(${name}_opencl_test OpenCL SKEPUSRC ${name}.cpp)
		target_link_libraries(${name}_opencl_test PRIVATE catch2_main)
		target_include_directories(${name}_opencl_test PRIVATE ${test_helpers_dir})
		add_test(NAME ${name}_opencl COMMAND ${name}_opencl_test ${_test_args})
		skepu_test_may_skip(${name}_opencl)
		skepu_test_strict(${name}_opencl)
		skepu_test_expect(${name}_opencl_test OpenCL)
	endif()
endmacro()

macro(skepu_add_test_case_metal name)
	skepu_gate(_gate_ok ${name}_metal metal metal_device unified_memory)
	if(_gate_ok)
		skepu_add_executable(${name}_metal_test Metal SKEPUSRC ${name}.cpp)
		target_link_libraries(${name}_metal_test PRIVATE catch2_main)
		target_include_directories(${name}_metal_test PRIVATE ${test_helpers_dir})
		add_test(NAME ${name}_metal COMMAND ${name}_metal_test ${_test_args})
		skepu_test_may_skip(${name}_metal)
		skepu_test_strict(${name}_metal)
	endif()
endmacro()

macro(skepu_add_test_case_cuda name)
	skepu_gate(_gate_ok ${name}_cuda cuda)
	if(_gate_ok)
		skepu_add_executable(${name}_cuda_test CUDA SKEPUSRC ${name}.cpp)
		target_link_libraries(${name}_cuda_test PRIVATE catch2_main)
		target_include_directories(${name}_cuda_test PRIVATE ${test_helpers_dir})
		# tests compare with host results exactly: no fused multiply-add
		target_compile_options(${name}_cuda_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
		add_test(NAME ${name}_cuda COMMAND ${name}_cuda_test)
		skepu_test_may_skip(${name}_cuda)
		skepu_test_expect(${name}_cuda_test CUDA)
	endif()
endmacro()

macro(skepu_add_test_case_hybrid_opencl name)
	skepu_gate(_gate_ok ${name}_hybrid_opencl openmp opencl opencl_device)
	if(_gate_ok)
		skepu_add_executable(${name}_hybrid_opencl_test OpenMP OpenCL SKEPUSRC ${name}.cpp)
		target_link_libraries(${name}_hybrid_opencl_test PRIVATE catch2_main)
		target_include_directories(${name}_hybrid_opencl_test PRIVATE ${test_helpers_dir})
		target_compile_definitions(${name}_hybrid_opencl_test PRIVATE SKEPU_SET_DEFAULT_BACKEND_HYBRID)
		add_test(NAME ${name}_hybrid_opencl COMMAND ${name}_hybrid_opencl_test)
		skepu_test_may_skip(${name}_hybrid_opencl)
		skepu_test_strict(${name}_hybrid_opencl)
	endif()
endmacro()

macro(skepu_add_test_case_hybrid_cuda name)
	skepu_gate(_gate_ok ${name}_hybrid_cuda openmp cuda)
	if(_gate_ok)
		skepu_add_executable(${name}_hybrid_cuda_test OpenMP CUDA SKEPUSRC ${name}.cpp)
		target_link_libraries(${name}_hybrid_cuda_test PRIVATE catch2_main)
		target_include_directories(${name}_hybrid_cuda_test PRIVATE ${test_helpers_dir})
		# tests compare with host results exactly: no fused multiply-add
		target_compile_options(${name}_hybrid_cuda_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
		target_compile_definitions(${name}_hybrid_cuda_test PRIVATE SKEPU_SET_DEFAULT_BACKEND_HYBRID)
		add_test(NAME ${name}_hybrid_cuda COMMAND ${name}_hybrid_cuda_test)
		skepu_test_may_skip(${name}_hybrid_cuda)
	endif()
endmacro()

# One program for several backends

# A program of header logic needs no separate build per backend: skepu-tool makes the kernels of all the backends of the host in one pass, and the backend is
# chosen when the program starts (SKEPU_TEST_BACKEND, tests/helpers/backend_hook.cpp). The cases a backend lacks are tagged [skip-<backend>] (hybrid for both
# hybrid backends; opencl_multi is opencl), and its test leaves them out.
set(_SKEPU_UNIFIED_HOOK ${CMAKE_CURRENT_LIST_DIR}/../tests/helpers/backend_hook.cpp)

function(skepu_add_unified_program name backends)
	set(_flags)
	foreach(_b IN LISTS backends)
		if(_b MATCHES "^(openmp|hybrid_.*)$" AND SKEPU_CAP_openmp)
			list(APPEND _flags OpenMP)
		endif()
		if(_b MATCHES "^(opencl|opencl_multi|hybrid_opencl)$" AND SKEPU_CAP_opencl AND SKEPU_CAP_opencl_device)
			list(APPEND _flags OpenCL)
		endif()
		if(_b STREQUAL metal AND SKEPU_CAP_metal AND SKEPU_CAP_metal_device AND SKEPU_CAP_unified_memory)
			list(APPEND _flags Metal)
		endif()
		if(_b MATCHES "^(cuda|hybrid_cuda)$" AND SKEPU_CAP_cuda)
			list(APPEND _flags CUDA)
		endif()
	endforeach()
	list(REMOVE_DUPLICATES _flags)

	skepu_add_executable(${name}_all_test ${_flags} SKEPUSRC ${name}.cpp SRC ${_SKEPU_UNIFIED_HOOK})
	target_link_libraries(${name}_all_test PRIVATE catch2_main)
	target_include_directories(${name}_all_test PRIVATE ${test_helpers_dir})
	target_compile_definitions(${name}_all_test PRIVATE SKEPU_TEST_BUILD SKEPU_ENABLE_EXCEPTIONS)
	list(FIND _flags CUDA _cuda_index)
	if(NOT _cuda_index EQUAL -1)
		# tests compare with host results exactly: no fused multiply-add
		target_compile_options(${name}_all_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
	endif()
endfunction()

# The test of <backend> runs the program of skepu_add_unified_program; <filter> is a Catch2 test spec.
function(skepu_add_unified_test name backend filter)
	set(_caps)
	if(backend STREQUAL openmp)
		set(_caps openmp)
	elseif(backend MATCHES "^(opencl|opencl_multi)$")
		set(_caps opencl opencl_device)
	elseif(backend STREQUAL metal)
		set(_caps metal metal_device unified_memory)
	elseif(backend STREQUAL cuda)
		set(_caps cuda)
	elseif(backend STREQUAL hybrid_opencl)
		set(_caps openmp opencl opencl_device)
	elseif(backend STREQUAL hybrid_cuda)
		set(_caps openmp cuda)
	endif()
	if(_caps)
		skepu_gate(_gate_ok ${name}_${backend} ${_caps})
		if(NOT _gate_ok)
			return()
		endif()
	endif()

	set(_hook ${backend})
	set(_tag ${backend})
	set(_env)
	if(backend STREQUAL opencl_multi)
		set(_hook opencl)
		set(_tag opencl)
		list(APPEND _env SKEPU_OPENCL_VIRTUAL_DEVICES=3)
	elseif(backend MATCHES "^hybrid_")
		set(_hook hybrid)
		set(_tag hybrid)
	endif()
	if(_t_MIXED OR _t_LENIENT)
		list(APPEND _env SKEPU_TEST_MIXED=1)
	endif()
	add_test(NAME ${name}_${backend} COMMAND ${name}_all_test "${filter}~[skip-${_tag}]")
	set_tests_properties(${name}_${backend} PROPERTIES ENVIRONMENT "SKEPU_TEST_BACKEND=${_hook};${_env}")
	skepu_test_may_skip(${name}_${backend})
	if(NOT backend STREQUAL cpu AND NOT backend STREQUAL openmp AND NOT backend STREQUAL cuda AND NOT backend STREQUAL hybrid_cuda)
		skepu_test_strict(${name}_${backend})
	endif()
endfunction()

# skepu_add_test(<name> [BACKENDS b1 [b2 ...]] [EXCLUDE b1 [b2 ...]] [ALSO b1 [b2 ...]] [REQUIRES c1 [c2 ...]] [DOUBLES] [LENIENT] [MIXED] [CPUONLY] [PERBACKEND])
#
# Registers the Catch2 test program <name>.cpp for a set of backends, with a skepu_add_test_case_<backend> macro each:
#     skepu_add_test(map)                                   all the default backends
#     skepu_add_test(mappool EXCLUDE hybrid_cuda)           all the default backends but those
#     skepu_add_test(mapoverlap_edges BACKENDS sequential cpu openmp opencl)    only those
#     skepu_add_test(map ALSO opencl_multi)                 the default backends and those
#     skepu_add_test(dbl REQUIRES opencl_fp64)              skipped, on every backend, where the host has no GPU with double precision
#     skepu_add_test(types DOUBLES)                         cases with doubles in kernels are tagged [fp64] (Catch2); on OpenCL backends without a device for
#                                                           them they are left out and <test>_<backend>_fp64 is a skipped test (OpenCL tests run with
#                                                           SKEPU_STRICT_BACKEND=1, so a fallback is no pass)
#     skepu_add_test(fallback BACKENDS opencl LENIENT)      without SKEPU_STRICT_BACKEND: the test is about the fallback
#     skepu_add_test(select MIXED)                          without SKEPU_EXPECT_BACKEND: the test selects backends itself
#     skepu_add_test(map CPUONLY)                           the cpu test is a program of its own, built without any backend (for a test that
#                                                           depends on which backends are compiled in, or covers the library without them)
#     skepu_add_test(tool PERBACKEND)                       a program for each backend, as before the single program (see skepu_add_unified_program)
# Backends: sequential, cpu, openmp, opencl, metal, cuda, hybrid_opencl, hybrid_cuda (default set, SKEPU_TEST_DEFAULT_BACKENDS), and opencl_multi (simulated
# multiple devices; only with ALSO or BACKENDS; it is opencl on 3 virtual devices, SKEPU_OPENCL_VIRTUAL_DEVICES). A backend the host lacks becomes
# a skipped placeholder. Comment why a backend is excluded.
set(SKEPU_TEST_DEFAULT_BACKENDS sequential cpu openmp opencl metal cuda hybrid_opencl hybrid_cuda)
set(SKEPU_TEST_ALL_BACKENDS ${SKEPU_TEST_DEFAULT_BACKENDS} opencl_multi)

function(skepu_add_test name)
	cmake_parse_arguments(_t "DOUBLES;LENIENT;MIXED;PERBACKEND;CPUONLY" "" "BACKENDS;EXCLUDE;ALSO;REQUIRES" ${ARGN})
	if(NOT _t_PERBACKEND)
		set(_t_UNIFIED TRUE)
	endif()
	if(_t_UNPARSED_ARGUMENTS)
		message(FATAL_ERROR "skepu_add_test(${name}): unknown arguments: ${_t_UNPARSED_ARGUMENTS}")
	endif()
	if(_t_BACKENDS AND (_t_EXCLUDE OR _t_ALSO))
		message(FATAL_ERROR "skepu_add_test(${name}): BACKENDS is the whole set, it cannot be combined with EXCLUDE or ALSO")
	endif()

	if(_t_BACKENDS)
		set(_backends ${_t_BACKENDS})
	else()
		set(_backends ${SKEPU_TEST_DEFAULT_BACKENDS} ${_t_ALSO})
		if(_t_UNIFIED)
			list(APPEND _backends opencl_multi)
			list(REMOVE_DUPLICATES _backends)
		endif()
		foreach(_b IN LISTS _t_EXCLUDE)
			list(REMOVE_ITEM _backends ${_b})
		endforeach()
	endif()

	if(NOT _t_UNIFIED AND opencl_multi IN_LIST _backends)
		message(FATAL_ERROR "skepu_add_test(${name}): opencl_multi needs UNIFIED")
	endif()

	foreach(_b IN LISTS _t_BACKENDS _t_EXCLUDE _t_ALSO)
		if(NOT _b IN_LIST SKEPU_TEST_ALL_BACKENDS)
			message(FATAL_ERROR "skepu_add_test(${name}): unknown backend '${_b}' (backends: ${SKEPU_TEST_ALL_BACKENDS})")
		endif()
	endforeach()

	# REQUIRES: skipped on every backend where a capability is missing
	set(_missing)
	foreach(_c IN LISTS _t_REQUIRES)
		if(NOT DEFINED SKEPU_CAP_${_c})
			message(FATAL_ERROR "skepu_add_test(${name}): unknown capability '${_c}'")
		endif()
		if(NOT SKEPU_CAP_${_c})
			list(APPEND _missing ${_c})
		endif()
	endforeach()

	if(_t_UNIFIED AND NOT _missing)
		set(_program_backends ${_backends})
		list(REMOVE_ITEM _program_backends sequential)
		if(_t_CPUONLY)
			list(REMOVE_ITEM _program_backends cpu)
		endif()
		if(_program_backends)
			skepu_add_unified_program(${name} "${_program_backends}")
		endif()
	endif()

	foreach(_b IN LISTS _backends)
# [fp64] cases need a device with doubles; left out where there is none, a skipped test stands for them
		set(_test_args)
		set(_double_cap)
		if(_b MATCHES "^(opencl|opencl_multi|hybrid_opencl)$")
			set(_double_cap opencl_fp64)
		elseif(_b MATCHES "^metal")
			set(_double_cap metal_fp64)
		endif()
		if(_t_DOUBLES AND _double_cap AND NOT SKEPU_CAP_${_double_cap})
			set(_test_args "~[fp64]")
			skepu_add_skipped_test(${name}_${_b}_fp64 ${_double_cap})
		endif()
		if(_missing)
			if(_b STREQUAL sequential)
				skepu_add_skipped_test(${name}_seq ${_missing})
			else()
				skepu_add_skipped_test(${name}_${_b} ${_missing})
			endif()
		else()
			if(_t_UNIFIED AND NOT _b STREQUAL sequential AND NOT (_b STREQUAL cpu AND _t_CPUONLY))
				skepu_add_unified_test(${name} ${_b} "${_test_args}")
			else()
				cmake_language(CALL skepu_add_test_case_${_b} ${name})
			endif()
		endif()
	endforeach()
endfunction()
