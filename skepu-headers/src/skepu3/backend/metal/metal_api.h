/*! \file metal_api.h
 *  \brief The C interface to the Metal runtime of the Metal backend.
 *
 *  metal_api.m is Objective-C, compiled once by clang into an object file that a program with the Metal backend links with -framework Metal
 *  -framework Foundation. Only pointers, numbers and plain structs cross the interface, so the program can use any compiler and C++ library. The
 *  implementation must stay free of C++: linking libc++ beside libstdc++ breaks exception handling.
 */

#ifndef SKEPU_METAL_API_H
#define SKEPU_METAL_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct skepu_mtl_pipeline skepu_mtl_pipeline;
typedef struct skepu_mtl_buffer skepu_mtl_buffer;
typedef struct skepu_mtl_fence skepu_mtl_fence;

enum skepu_mtl_arg_kind { SKEPU_MTL_BUFFER = 0, SKEPU_MTL_BYTES = 1, SKEPU_MTL_THREADGROUP_MEMORY = 2 };

// A kernel argument: a buffer at a byte offset, a small constant copied at the launch, or a size of threadgroup memory
typedef struct
{
	int kind;
	unsigned index;
	skepu_mtl_buffer *buffer;
	size_t offset;
	const void *data;
	size_t size;
} skepu_mtl_arg;

// whether there is a Metal device that shares memory with the host, as on Apple silicon
int skepu_mtl_available(void);
const char *skepu_mtl_device_name(void);

// A function constant: an int, or a 64-bit unsigned integer if wide
typedef struct
{
	unsigned index;
	int wide;
	unsigned long long value;
} skepu_mtl_constant;

// The pipeline of a kernel function with these function constants set; null with a message in error on failure. The library of a source is compiled once.
skepu_mtl_pipeline *skepu_mtl_make_pipeline(const char *source, const char *entry, const skepu_mtl_constant *constants, unsigned count, char *error, size_t error_size);
size_t skepu_mtl_max_threads(skepu_mtl_pipeline *pipeline);
size_t skepu_mtl_max_threadgroup_memory(void);

// wraps host memory without a copy, or allocates shared memory; null if refused
skepu_mtl_buffer *skepu_mtl_wrap_host(void *ptr, size_t bytes);
skepu_mtl_buffer *skepu_mtl_create_shared(size_t bytes);
void *skepu_mtl_contents(skepu_mtl_buffer *buffer);
void skepu_mtl_release_buffer(skepu_mtl_buffer *buffer);

// Launches a kernel without waiting. threads_or_groups is the number of threads, with a partial last group, or if whole_groups is not 0 the number of
// groups of group_size threads. Launches that share a buffer run in order.
skepu_mtl_fence *skepu_mtl_dispatch(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
	size_t threads_or_groups, size_t group_size, int whole_groups);

// a grid of width by height threads; the last groups are partial
skepu_mtl_fence *skepu_mtl_dispatch2d(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
	size_t width, size_t height, size_t group_width, size_t group_height);
// plus threadgroup memory at threadgroup(0), in bytes
skepu_mtl_fence *skepu_mtl_dispatch2d_tile(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
	size_t width, size_t height, size_t group_width, size_t group_height, size_t threadgroup_bytes);

void skepu_mtl_wait(skepu_mtl_fence *fence);
// waits for all launches; does not initialize Metal
void skepu_mtl_wait_all(void);
// done or failed; does not wait
int skepu_mtl_fence_done(skepu_mtl_fence *fence);
// device start and end of the work, in seconds on the clock of skepu_mtl_now; waits
void skepu_mtl_fence_times(skepu_mtl_fence *fence, double *start, double *end);
// mach_absolute_time in seconds
double skepu_mtl_now(void);
void skepu_mtl_release_fence(skepu_mtl_fence *fence);

#ifdef __cplusplus
}
#endif

#endif // SKEPU_METAL_API_H
