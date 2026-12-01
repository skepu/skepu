cmake_minimum_required(VERSION 3.18)
find_package(Git REQUIRED)

project(SkePU VERSION 3.0.0.1
	DESCRIPTION
		"A C++17/CUDA/OpenCL skeleton framework with smart containers"
	LANGUAGES CXX)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
# Initialize CMAKE_CUDA_ARCHITECTURES automatically if cmake version >= 3.18
if(POLICY CMP0104)
	cmake_policy(SET CMP0104 NEW)
endif()

include(CMakePackageConfigHelpers)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/CMake)
include(skepu-options)
include(skepu-metal)
include(SkePUHelpers)

# The skepu-tool sources are shared with the LLVM tree by symbolic links. A link replaces anything else found at its place.
function(skepu_link link target)
	if(NOT IS_SYMLINK "${link}")
		file(REMOVE_RECURSE "${link}")
		file(CREATE_LINK "${target}" "${link}" SYMBOLIC RESULT result)
		if(NOT result EQUAL 0)
			message(FATAL_ERROR "[SkePU] Could not link ${link} to ${target}: ${result}")
		endif()
	endif()
endfunction()

# Whether a patch is applied is seen on a file that it changes.
function(skepu_patched file marker result)
	set(${result} FALSE PARENT_SCOPE)
	if(EXISTS "${file}")
		file(READ "${file}" content)
		if(content MATCHES "${marker}")
			set(${result} TRUE PARENT_SCOPE)
		endif()
	endif()
endfunction()

# Applies a patch to the llvm work tree, unless `file` already has `marker`, a text that the patch adds.
function(skepu_apply_patch patch file marker)
	set(llvm ${CMAKE_CURRENT_LIST_DIR}/llvm)
	skepu_patched(${llvm}/${file} ${marker} patched)
	if(patched)
		message(STATUS "[SkePU] ${patch} is applied")
		return()
	endif()
	message(STATUS "[SkePU] Applying ${patch}")
	# The ceiling keeps git to llvm: inside a surrounding repository, git apply would skip the files. -C1 tolerates changes in LLVM near the patched lines.
	execute_process(
		COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_LIST_DIR}
			${GIT_EXECUTABLE} apply -C1 ${CMAKE_CURRENT_LIST_DIR}/${patch}
		WORKING_DIRECTORY ${llvm}
		RESULT_VARIABLE result)
	skepu_patched(${llvm}/${file} ${marker} patched)
	if(NOT result EQUAL 0 OR NOT patched)
		message(FATAL_ERROR "[SkePU] Applying ${patch} failed")
	endif()
endfunction()

skepu_apply_patch(llvm.patch clang/tools/CMakeLists.txt "skepu-tool")
skepu_link(${CMAKE_CURRENT_LIST_DIR}/llvm/clang/tools/skepu-tool ../../../src/skepu-tool)

# The language server (a clangd with SkePU support, README.md) shares the LLVM build tree with skepu-tool. It is a separate target (clangd): tests and
# examples depend on skepu-tool-llvm, which is the precompiler and Clang's resource headers only.
if(SKEPU_LSP)
	skepu_apply_patch(clangd.patch clang-tools-extra/clangd/CMakeLists.txt "skepu.cpp")
	foreach(file data_structures.cpp data_structures.h globals.h kernel_builtins.h skepu.cpp visitor.cpp visitor.h)
		skepu_link(${CMAKE_CURRENT_LIST_DIR}/llvm/clang-tools-extra/clangd/${file} ../../../src/skepu-tool/${file})
	endforeach()
	foreach(file skepu_lsp.cpp skepu_lsp.h)
		skepu_link(${CMAKE_CURRENT_LIST_DIR}/llvm/clang-tools-extra/clangd/${file} ../../../src/skepu-lsp/${file})
	endforeach()
	set(SKEPU_LLVM_PROJECTS "clang|clang-tools-extra")
else()
	set(SKEPU_LLVM_PROJECTS clang)
endif()
set(SKEPU_LLVM_TARGETS skepu-tool clang-resource-headers)
set(SKEPU_LLVM_BYPRODUCTS llvm/bin/skepu-tool)

# LLVM targets built. skepu-tool and clangd only parse, but clangd links the target information of every built target (AllTargetsInfos), each with its own
# TableGen: LLVM's default (all) is 20 targets and 700 MB. The host suffices to parse programs for it; list more (X86;AArch64) for a language server used on other targets.
set(SKEPU_LLVM_TARGETS_TO_BUILD "host" CACHE STRING "The LLVM targets that are built for skepu-tool and the language server: host, all, or a list (X86;AArch64)")
string(REPLACE ";" "|" _skepu_llvm_targets_to_build "${SKEPU_LLVM_TARGETS_TO_BUILD}")

# Setting some convenience variables
set(SKEPU_TOOL_LLVM_DIR "${CMAKE_CURRENT_BINARY_DIR}/llvm")
set(SKEPU_TOOL_BINARY_DIR "${SKEPU_TOOL_LLVM_DIR}/bin")


# skepu-tool is built as an external project, for these reasons:
# 1.	If llvm is a subproject, all of its targets are added to make all.
# 2.	If llvm is a subproject with EXCLUDE_FROM_ALL, the skepu-tool target cannot be
#			added to all again in the CMake versions that this was written for (3.10);
#			reasons 1 and 3 hold in any case.
# 3.	If llvm and skepu-tool are separate subprojects, the linking information of
#			llvm is lost and skepu-tool cannot be built.
include(ExternalProject)
if(SKEPU_TOOL_STATIC)
	set(SKEPU_STATIC_FLAGS "-DCMAKE_EXE_LINKER_FLAGS=\"-static\"")
endif()
ExternalProject_Add(skepu-tool-llvm
	LIST_SEPARATOR |
	SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/llvm/llvm
	BINARY_DIR ${SKEPU_TOOL_LLVM_DIR}
	CMAKE_ARGS
		# LLVM warns about policies of newer CMake versions
		-Wno-dev
		-DLLVM_ENABLE_PROJECTS=${SKEPU_LLVM_PROJECTS}
		-DLLVM_TARGETS_TO_BUILD=${_skepu_llvm_targets_to_build}
		-DCMAKE_BUILD_TYPE=Release
		${SKEPU_STATIC_FLAGS}
		-DSKEPU_HASH_LIB_DIR=${CMAKE_CURRENT_LIST_DIR}/external/hash-library
	STEP_TARGETS configure
	BUILD_COMMAND $(MAKE) ${SKEPU_LLVM_TARGETS}
	BUILD_ALWAYS ON
	BUILD_BYPRODUCTS ${SKEPU_LLVM_BYPRODUCTS}
	INSTALL_COMMAND "")

if(SKEPU_LSP)
# The language server: ${SKEPU_TOOL_LLVM_DIR}/bin/clangd. Built by the default target and by make clangd, after skepu-tool-llvm (two makes in one LLVM
# build tree disturb each other); tests and examples do not build it.
	add_custom_target(clangd ALL
		COMMAND $(MAKE) -C ${SKEPU_TOOL_LLVM_DIR} clangd
		BYPRODUCTS ${SKEPU_TOOL_LLVM_DIR}/bin/clangd
		COMMENT "Building the SkePU language server (clangd)"
		USES_TERMINAL)
	add_dependencies(clangd skepu-tool-llvm)
endif()

# SkePUHelpers.cmake, which makes the targets of the examples and the tests,
# requires this variable. An installation sets it; the build has to set it too.
set(SKEPU_EXECUTABLE ${CMAKE_BINARY_DIR}/llvm/bin/skepu-tool)

# A SkePU source is precompiled again when the precompiler or a SkePU header changes (skepu_precompile). Not set in an installation, where the precompiler
# is not rebuilt.
file(GLOB_RECURSE SKEPU_HEADER_FILES CONFIGURE_DEPENDS
	${CMAKE_CURRENT_LIST_DIR}/skepu-headers/src/*)

add_executable(skepu-tool IMPORTED GLOBAL)
add_dependencies(skepu-tool skepu-tool-llvm)
add_executable(SkePU::skepu-tool IMPORTED GLOBAL)
add_dependencies(SkePU::skepu-tool skepu-tool-llvm)
# built by the external project; the targets give the build order, and CMP0111 wants a location
set_target_properties(skepu-tool SkePU::skepu-tool PROPERTIES IMPORTED_LOCATION ${SKEPU_EXECUTABLE})
# skepu-tool has no native target; the location of its binary is known, so it is
# installed as a program.
install(PROGRAMS ${SKEPU_TOOL_BINARY_DIR}/skepu-tool
	DESTINATION bin)

# The tracing support (SKEPU_TRACING) includes ../../external/nlohmann/json.hpp from
# skepu3/impl/tracing.h, which is include/external/nlohmann in an installation (and the hashes of the source files, external/hash-library).
install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/external/nlohmann ${CMAKE_CURRENT_LIST_DIR}/external/hash-library
	DESTINATION include/external)

# The target exports are installed too. CMake versions differ in where they write
# the export files (a fixed directory, or one named by a hash), so they are
# searched for at install time.
install(CODE "
	file(GLOB_RECURSE _skepu_tool_exports
		\"${SKEPU_TOOL_LLVM_DIR}/tools/clang/tools/skepu-tool/CMakeFiles/Export/*skepu-toolTargets*.cmake\")
	if(NOT _skepu_tool_exports)
		message(FATAL_ERROR \"Could not find the skepu-tool export files in ${SKEPU_TOOL_LLVM_DIR}\")
	endif()
	file(INSTALL \${_skepu_tool_exports}
		DESTINATION \"\${CMAKE_INSTALL_PREFIX}/lib/cmake/SkePU\")
")

# Clang's headers: skepu-tool and the language server find them in lib/clang, beside bin/.
install(DIRECTORY ${SKEPU_TOOL_LLVM_DIR}/lib/clang DESTINATION lib)
# TODO: install the Clang licence in that directory.

# Package for a course, lab or tutorial: skepu-tool, headers, the language server if built, and skepu.mk, by packaging/make-package.sh.
# SKEPU_PACKAGE_OVERLAY is a directory of the course's own files, added to it.
set(SKEPU_PACKAGE_OVERLAY "" CACHE PATH "What is added to the package that the target skepu-package makes: the programs, Makefiles and data of a course")
set(SKEPU_PACKAGE_VSIX "" CACHE STRING "The SkeVU extension put in extras/ of the package that the target skepu-package makes: a .vsix file, or AUTO to build it (make vsix in visualizer/) when it is out of date")
set(_package_args --build-dir ${CMAKE_BINARY_DIR} --output ${CMAKE_BINARY_DIR})
if(SKEPU_PACKAGE_VSIX STREQUAL "AUTO")
	list(APPEND _package_args --vsix auto)
elseif(SKEPU_PACKAGE_VSIX)
	list(APPEND _package_args --vsix ${SKEPU_PACKAGE_VSIX})
endif()
if(SKEPU_PACKAGE_OVERLAY)
	list(APPEND _package_args --overlay ${SKEPU_PACKAGE_OVERLAY})
endif()
add_custom_target(skepu-package
	COMMAND ${CMAKE_CURRENT_LIST_DIR}/packaging/make-package.sh ${_package_args}
	COMMENT "Making the SkePU package"
	USES_TERMINAL VERBATIM)
add_dependencies(skepu-package skepu-tool)
if(SKEPU_LSP)
	add_dependencies(skepu-package clangd)
endif()

# Enable testing first.
if(SKEPU_ENABLE_TESTING)
	enable_testing()
endif()

# The SkePU headers (skepu-headers/src): a library of headers only, that everything that uses SkePU links with.
add_library(SkePU INTERFACE)
add_library(SkePU::SkePU ALIAS SkePU)
target_compile_features(SkePU INTERFACE cxx_std_17)
# [[skepu::userconstant]] is read by the precompiler and unknown to the program's compiler, which warns. GCC 11 can exempt a namespace (-Wno-attributes=skepu::);
# Clang and older GCC cannot. make/skepu.mk uses -Wno-attributes.
target_compile_options(SkePU INTERFACE
	"$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,11>>:-Wno-attributes=skepu::>"
	"$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,11>>:-Wno-attributes>"
	"$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang,AppleClang>>:-Wno-unknown-attributes>"
	# nvcc: the attribute (its front end warns whatever the host compiler is told), and what the generated code does not use
	"$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcudafe \"--diag_suppress=2803 --diag_suppress=declared_but_not_referenced --diag_suppress=set_but_not_used\">")
target_include_directories(SkePU INTERFACE
	$<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/skepu-headers/src>
	$<INSTALL_INTERFACE:include>)
install(
	DIRECTORY
		${CMAKE_CURRENT_LIST_DIR}/skepu-headers/src/skepu3
		${CMAKE_CURRENT_LIST_DIR}/skepu-headers/src/skepu-lib
	DESTINATION include)
install(FILES ${CMAKE_CURRENT_LIST_DIR}/skepu-headers/src/skepu
	DESTINATION include)
if(SKEPU_METAL)
	install(TARGETS MetalRuntime
		EXPORT SkePUTargets
		DESTINATION lib)
endif()
install(TARGETS SkePU
	EXPORT SkePUTargets
	DESTINATION lib)
install(EXPORT SkePUTargets
	NAMESPACE SkePU::
	DESTINATION lib/cmake/SkePU)

# What the host has, for the tests and the examples that need it
if(SKEPU_ENABLE_TESTING OR SKEPU_BUILD_EXAMPLES)
	include(SkePUCapabilities)
endif()

# Now add the tests
if(SKEPU_ENABLE_TESTING)
	add_subdirectory(tests)
endif()


if(SKEPU_BUILD_EXAMPLES)
	add_subdirectory(examples)
endif()

if(SKEPU_ENABLE_TESTING OR SKEPU_BUILD_EXAMPLES)
	skepu_collect_capabilities()
endif()

configure_package_config_file(
	${CMAKE_CURRENT_LIST_DIR}/CMake/skepu-toolConfig.cmake.in
	${CMAKE_CURRENT_BINARY_DIR}/skepu-toolConfig.cmake
	INSTALL_DESTINATION lib/cmake/SkePU)
write_basic_package_version_file(
	${CMAKE_CURRENT_BINARY_DIR}/skepu-toolConfigVersion.cmake
	COMPATIBILITY SameMajorVersion)
install(
	FILES
		${CMAKE_CURRENT_BINARY_DIR}/skepu-toolConfig.cmake
		${CMAKE_CURRENT_BINARY_DIR}/skepu-toolConfigVersion.cmake
	DESTINATION
		lib/cmake/SkePU)
install(
	FILES ${CMAKE_CURRENT_LIST_DIR}/CMake/SkePUConfig.cmake.in
	DESTINATION lib/cmake/SkePU
	RENAME SkePUConfig.cmake)
write_basic_package_version_file(
	${CMAKE_CURRENT_BINARY_DIR}/SkePUConfigVersion.cmake
	COMPATIBILITY SameMajorVersion)
install(
	FILES ${CMAKE_CURRENT_BINARY_DIR}/SkePUConfigVersion.cmake
	DESTINATION lib/cmake/SkePU)
install(
	FILES ${CMAKE_CURRENT_LIST_DIR}/CMake/SkePUHelpers.cmake
	DESTINATION lib/cmake/SkePU)

skepu_print_config()
