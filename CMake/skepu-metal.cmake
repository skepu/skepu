# The Metal backend. Its runtime, metal_api.m, is built by Apple's clang whatever compiler builds the program, and a program with the backend links it as
# SkePU::MetalRuntime. Sets SKEPU_METAL if it can be built: SKEPU_ENABLE_METAL on a Mac with Apple silicon, whose unified memory the backend needs.

set(SKEPU_METAL OFF)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
	option(SKEPU_ENABLE_METAL "Build the Metal backend." ON)
	if(SKEPU_ENABLE_METAL)
		find_library(SKEPU_METAL_FRAMEWORK Metal)
		find_library(SKEPU_FOUNDATION_FRAMEWORK Foundation)
		if(SKEPU_METAL_FRAMEWORK AND SKEPU_FOUNDATION_FRAMEWORK)
			set(SKEPU_METAL ON)
		endif()
	endif()
endif()

if(SKEPU_METAL AND NOT TARGET MetalRuntime)
	if(NOT CMAKE_OBJC_COMPILER)
		find_program(SKEPU_OBJC_COMPILER clang PATHS /usr/bin NO_DEFAULT_PATH)
		if(SKEPU_OBJC_COMPILER)
			set(CMAKE_OBJC_COMPILER ${SKEPU_OBJC_COMPILER})
		endif()
	endif()
	enable_language(OBJC)
	add_library(MetalRuntime STATIC
		${CMAKE_CURRENT_LIST_DIR}/../skepu-headers/src/skepu3/backend/metal/metal_api.m)
	set_target_properties(MetalRuntime PROPERTIES OBJC_STANDARD 11)
	target_compile_options(MetalRuntime PRIVATE -fobjc-arc)
	# by name: the target is exported, and the path of a framework is that of the SDK of this machine
	target_link_libraries(MetalRuntime PUBLIC "-framework Metal" "-framework Foundation")
	add_library(SkePU::MetalRuntime ALIAS MetalRuntime)
endif()
