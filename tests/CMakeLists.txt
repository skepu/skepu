if(SKEPU_CUDA)
	enable_language(CUDA)
endif()

# -O2 compiles the generated programs 13% faster than -O3 and runs as fast
string(REPLACE "-O3" "-O2" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REPLACE "-O3" "-O2" CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE}")

set(test_helpers_dir ${CMAKE_CURRENT_SOURCE_DIR}/helpers)

include(SkePUTests)

add_subdirectory(catch2_main)
add_subdirectory(call_checks)
add_subdirectory(backend)
add_subdirectory(codegen)
add_subdirectory(const_correctness)
add_subdirectory(containers)
add_subdirectory(map)
add_subdirectory(mapoverlap)
add_subdirectory(mappairs)
add_subdirectory(mapreduce)
add_subdirectory(random_value)
add_subdirectory(reduce)
add_subdirectory(skepu_lib)
add_subdirectory(tracing)

if(SKEPU_LSP)
	add_test(NAME language_server
		COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/lsp/check_language_server.sh ${SKEPU_TOOL_LLVM_DIR}/bin/clangd ${CMAKE_SOURCE_DIR}/skepu-headers/src)
endif()
set(_package_dir ${CMAKE_CURRENT_BINARY_DIR}/package)
add_test(NAME package
	COMMAND ${CMAKE_COMMAND} -E env TEST_CXX=${CMAKE_CXX_COMPILER}
		bash ${CMAKE_SOURCE_DIR}/packaging/make-package.sh --build-dir ${CMAKE_BINARY_DIR} --name skepu-test --output ${_package_dir})
set_tests_properties(package PROPERTIES FIXTURES_SETUP package)

# The same package used through CMake, with the parallel backends of this build
set(_backends)
foreach(backend OpenMP OpenCL CUDA Metal MPI)
	string(TOUPPER ${backend} _upper)
	if(SKEPU_${_upper})
		list(APPEND _backends ${backend})
	endif()
endforeach()
if(_backends)
	set(_run CPU)
	foreach(backend IN ITEMS "OpenMP openmp" "OpenCL opencl_device" "CUDA cuda" "Metal metal_device")
		separate_arguments(backend)
		list(GET backend 0 _name)
		list(GET backend 1 _capability)
		if(SKEPU_CAP_${_capability} AND _name IN_LIST _backends)
			list(APPEND _run ${_name})
		endif()
	endforeach()
	set(_options -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE})
	foreach(variable CMAKE_CUDA_COMPILER MPI_CXX_COMPILER OpenMP_ROOT)
		if(${variable})
			list(APPEND _options -D${variable}=${${variable}})
		endif()
	endforeach()
	list(JOIN _backends "|" _backends)
	list(JOIN _run "|" _run)
	list(JOIN _options "|" _options)
	add_test(NAME package_backends
		COMMAND ${CMAKE_COMMAND} -DWORK=${_package_dir} -DBACKENDS=${_backends} -DRUN=${_run} -DMPI_RUN=${SKEPU_CAP_mpi_run} -DOPTIONS=${_options}
			-P ${CMAKE_CURRENT_SOURCE_DIR}/package/run.cmake)
	set_tests_properties(package_backends PROPERTIES FIXTURES_REQUIRED package)
endif()
