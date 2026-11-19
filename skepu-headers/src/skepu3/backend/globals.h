#ifndef _GLOBAL_H_
#define _GLOBAL_H_

/*! \file globals.h
 *  \brief Contains some helper routines and typedefs that are shared by all classes.
 */

#include <string>
#include <iostream>
#include <array>

namespace skepu
{
namespace backend
{

/* timing is in µs per byte (i.e. slowness, inverse of bandwidth) */
typedef struct
{
   int cpu_id;
   double timing_htd;
   double latency_htd;
   double timing_dth;
   double latency_dth;
   double timing_dtd;
   double latency_dtd;
} DevTimingStruct;

#define SKEPU_MAX_EXEC_PLANS 10

#define SKEPU_MAX_PARAMS 10

#ifndef SKEPU_MAX_DEPTH
#define SKEPU_MAX_DEPTH 10
#endif

#define SKEPU_OVERSAMPLE false

#define SKEPU_MAX_PARAMS_MAP 3

/*!
 * The number of maxmimum devices that can be used in a system.
 * If more devices found, will need to change this number.
 */
#ifndef SKEPU_MAX_GPU_DEVICES
#define SKEPU_MAX_GPU_DEVICES 4
#endif

// based on CUDA programming guide v7.0
#define SKEPU_MAX_POSSIBLE_CUDA_STREAMS_PER_GPU 32

#ifndef SKEPU_NUMGPU
#define SKEPU_NUMGPU 1
#elif defined(SKEPU_CUDA) // Only when CUDA is enabled and multi-GPU is possible
//	#define USE_PINNED_MEMORY
#endif

// used when checking shared memory and overlap exceeding that in mapoverlap_cu.inl
#define SKEPU_SHMEM_SAFITY_BUFFER 30

// use it to specify threshold when reduction operation should shift to CPU instead of continuing it on GPU, used in 2D reduction specially.
#define SKEPU_REDUCE_GPU_THRESHOLD 50

// OpenCL additional code that can be supplied in a file. useful when using a custom type with skeletons
#define OPENCL_SOURCE_FILE_NAME "opencl_datatype_src.cl"


#ifndef SKEPU_CUDA_DEV_ID
#define SKEPU_CUDA_DEV_ID 0
#endif

constexpr std::array<int, 20> first_20_primes{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71};
}
}

#ifdef SKEPU_PRECOMPILED

#include "skepu3/backend/debug.h"
#include "skepu3/backend/skepu_cuda_helpers.h"
#include "skepu3/backend/device_allocations_cu.h"
#include "skepu3/backend/skepu_opencl_helpers.h"
#include "skepu3/backend/helper_methods.h"

#endif // SKEPU_PRECOMPILED



#endif

