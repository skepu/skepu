#pragma once

#include <string>

#include "code_gen.h"
#include "data_structures.h"

// The Metal kernels of a skeleton instance. A function writes <name>_mtl_source.inl to dir and returns the name, or an empty string if the instance gets no
// Metal kernel, and its calls on Metal are errors.
// The OpenCL kernel of the instance, from whose wrapper class the Metal kernel set is derived; empty without OpenCL. The two names differ for some
// skeletons.
extern std::string OpenCLKernelOfMetalKernel;

std::string createMapKernelProgram_MTL(SkeletonInstance &instance, UserFunction &mapFunc, std::string dir);
std::string createMapReduceKernelProgram_MTL(SkeletonInstance &instance, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir, std::string clKernelName);
std::string createMapPairsKernelProgram_MTL(SkeletonInstance &instance, UserFunction &func, std::string dir);
std::string createMapPairsReduceKernelProgram_MTL(SkeletonInstance &instance, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir);
std::string createReduce2DKernelProgram_MTL(SkeletonInstance &instance, UserFunction &rowFunc, UserFunction &colFunc, std::string dir);
std::string createMapOverlapKernelProgram_MTL(SkeletonInstance &instance, UserFunction &func, std::string dir);
std::string createMapPool1DKernelProgram_MTL(SkeletonInstance &instance, UserFunction &func, std::string dir);
std::string createScanKernelProgram_MTL(SkeletonInstance &instance, UserFunction &scanFunc, std::string dir);
std::string createReduce1DKernelProgram_MTL(SkeletonInstance &instance, UserFunction &reduceFunc, std::string dir);
