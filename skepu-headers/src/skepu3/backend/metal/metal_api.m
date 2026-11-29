// Implements metal_api.h:
//   clang -fobjc-arc -c metal_api.m
// The opaque handles are the Metal objects, retained until the caller releases them.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <mach/mach_time.h>
#include "metal_api.h"

static id<MTLDevice> gDevice = nil;
static id<MTLCommandQueue> gQueue = nil;
static dispatch_group_t gPending = nil;   // the launches that are not done

static void initialize(void)
{
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		gPending = dispatch_group_create();
		gDevice = MTLCreateSystemDefaultDevice();
		if (gDevice && gDevice.hasUnifiedMemory)
			// the host blocks in a launch while this many are not done; the default is 64
			gQueue = [gDevice newCommandQueueWithMaxCommandBufferCount:1024];
	});
}

static void message(char *error, size_t size, const char *text)
{
	if (error && size)
		snprintf(error, size, "%s", text);
}

int skepu_mtl_available(void)
{
	initialize();
	return gQueue != nil;
}

const char *skepu_mtl_device_name(void)
{
	initialize();
	return gDevice ? [gDevice.name UTF8String] : "";
}

skepu_mtl_pipeline *skepu_mtl_make_pipeline(const char *source, const char *entry, const skepu_mtl_constant *constants, unsigned count, char *error, size_t error_size)
{
	initialize();
	if (!gQueue)
	{
		message(error, error_size, "no Metal device with unified memory");
		return NULL;
	}
	// sources are static strings: the address identifies one
	static NSMutableDictionary<NSValue *, id<MTLLibrary>> *libraries = nil;
	static NSObject *lock = nil;
	static dispatch_once_t once;
	dispatch_once(&once, ^{ libraries = [NSMutableDictionary new]; lock = [NSObject new]; });
	id<MTLLibrary> library = nil;
	@synchronized (lock)
	{
		NSValue *key = [NSValue valueWithPointer:source];
		library = libraries[key];
		if (!library)
		{
			NSError *library_error = nil;
			// the default, fast math, assumes no NaNs or infinities
			MTLCompileOptions *options = [MTLCompileOptions new];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
			if (@available(macOS 15.0, *))
				options.mathMode = MTLMathModeSafe;
			else
#endif
			{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
				options.fastMathEnabled = NO;
#pragma clang diagnostic pop
			}
			library = [gDevice newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&library_error];
			if (!library)
			{
				message(error, error_size, [[library_error localizedDescription] UTF8String]);
				return NULL;
			}
			libraries[key] = library;
		}
	}
	// required for every function of a library with function constants
	MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
	for (unsigned k = 0; k < count; ++k)
	{
		const int narrow = (int)constants[k].value;
		const uint64_t wide = constants[k].value;
		if (constants[k].wide)
			[values setConstantValue:&wide type:MTLDataTypeULong atIndex:constants[k].index];
		else
			[values setConstantValue:&narrow type:MTLDataTypeInt atIndex:constants[k].index];
	}
	NSError *function_error = nil;
	id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:entry] constantValues:values error:&function_error];
	if (!function)
	{
		message(error, error_size, function_error ? [[function_error localizedDescription] UTF8String] : "the kernel function is not in the source");
		return NULL;
	}
	NSError *pipeline_error = nil;
	id<MTLComputePipelineState> state = [gDevice newComputePipelineStateWithFunction:function error:&pipeline_error];
	if (!state)
	{
		message(error, error_size, [[pipeline_error localizedDescription] UTF8String]);
		return NULL;
	}
	return (skepu_mtl_pipeline *)CFBridgingRetain(state);
}

size_t skepu_mtl_max_threads(skepu_mtl_pipeline *pipeline)
{
	return ((__bridge id<MTLComputePipelineState>)pipeline).maxTotalThreadsPerThreadgroup;
}

skepu_mtl_buffer *skepu_mtl_wrap_host(void *ptr, size_t bytes)
{
	initialize();
	if (!gQueue) return NULL;
	id<MTLBuffer> buffer = [gDevice newBufferWithBytesNoCopy:ptr length:bytes options:MTLResourceStorageModeShared deallocator:nil];
	return buffer ? (skepu_mtl_buffer *)CFBridgingRetain(buffer) : NULL;
}

skepu_mtl_buffer *skepu_mtl_create_shared(size_t bytes)
{
	initialize();
	if (!gQueue) return NULL;
	id<MTLBuffer> buffer = [gDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared];
	return buffer ? (skepu_mtl_buffer *)CFBridgingRetain(buffer) : NULL;
}

void *skepu_mtl_contents(skepu_mtl_buffer *buffer)
{
	return [(__bridge id<MTLBuffer>)buffer contents];
}

void skepu_mtl_release_buffer(skepu_mtl_buffer *buffer)
{
	CFRelease(buffer);
}

static void commit(id<MTLCommandBuffer> commands)
{
	dispatch_group_t pending = gPending;
	dispatch_group_enter(pending);
	[commands addCompletedHandler:^(id<MTLCommandBuffer> done) { (void)done; dispatch_group_leave(pending); }];
	[commands commit];
}

skepu_mtl_fence *skepu_mtl_dispatch(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
	size_t threads_or_groups, size_t group_size, int whole_groups)
{
	id<MTLCommandBuffer> commands = [gQueue commandBuffer];
	if (label)
		commands.label = [NSString stringWithUTF8String:label]; // shown by Xcode's GPU tools and Instruments
	id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
	[encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
	for (unsigned i = 0; i < count; ++i)
	{
		const skepu_mtl_arg *a = &args[i];
		switch (a->kind)
		{
		case SKEPU_MTL_BUFFER:             [encoder setBuffer:(__bridge id<MTLBuffer>)a->buffer offset:a->offset atIndex:a->index]; break;
		case SKEPU_MTL_BYTES:              [encoder setBytes:a->data length:a->size atIndex:a->index]; break;
		case SKEPU_MTL_THREADGROUP_MEMORY: [encoder setThreadgroupMemoryLength:a->size atIndex:a->index]; break;
		}
	}
	if (whole_groups)
		[encoder dispatchThreadgroups:MTLSizeMake(threads_or_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
	else
		[encoder dispatchThreads:MTLSizeMake(threads_or_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
	[encoder endEncoding];
	commit(commands);
	return (skepu_mtl_fence *)CFBridgingRetain(commands);
}

static void bind_arguments(id<MTLComputeCommandEncoder> encoder, const skepu_mtl_arg *args, unsigned count)
{
	for (unsigned i = 0; i < count; ++i)
	{
		const skepu_mtl_arg *a = &args[i];
		switch (a->kind)
		{
		case SKEPU_MTL_BUFFER:             [encoder setBuffer:(__bridge id<MTLBuffer>)a->buffer offset:a->offset atIndex:a->index]; break;
		case SKEPU_MTL_BYTES:              [encoder setBytes:a->data length:a->size atIndex:a->index]; break;
		case SKEPU_MTL_THREADGROUP_MEMORY: [encoder setThreadgroupMemoryLength:a->size atIndex:a->index]; break;
		}
	}
}

size_t skepu_mtl_max_threadgroup_memory(void)
{
	initialize();
	return gDevice ? gDevice.maxThreadgroupMemoryLength : 0;
}

skepu_mtl_fence *skepu_mtl_dispatch2d(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
	size_t width, size_t height, size_t group_width, size_t group_height)
{
	return skepu_mtl_dispatch2d_tile(pipeline, label, args, count, width, height, group_width, group_height, 0);
}

skepu_mtl_fence *skepu_mtl_dispatch2d_tile(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
	size_t width, size_t height, size_t group_width, size_t group_height, size_t threadgroup_bytes)
{
	id<MTLCommandBuffer> commands = [gQueue commandBuffer];
	if (label)
		commands.label = [NSString stringWithUTF8String:label];
	id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
	[encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
	bind_arguments(encoder, args, count);
	if (threadgroup_bytes)
		[encoder setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
	[encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
	[encoder endEncoding];
	commit(commands);
	return (skepu_mtl_fence *)CFBridgingRetain(commands);
}

void skepu_mtl_wait(skepu_mtl_fence *fence)
{
	id<MTLCommandBuffer> commands = (__bridge id<MTLCommandBuffer>)fence;
	[commands waitUntilCompleted];
	if (commands.status == MTLCommandBufferStatusError)
		fprintf(stderr, "[SkePU] Metal command buffer \"%s\" failed: %s\n", [commands.label UTF8String] ?: "", [[commands.error localizedDescription] UTF8String]);
}

void skepu_mtl_wait_all(void)
{
	// nil if nothing has used Metal
	if (gPending)
		dispatch_group_wait(gPending, DISPATCH_TIME_FOREVER);
}

int skepu_mtl_fence_done(skepu_mtl_fence *fence)
{
	MTLCommandBufferStatus status = ((__bridge id<MTLCommandBuffer>)fence).status;
	return status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError;
}

void skepu_mtl_fence_times(skepu_mtl_fence *fence, double *start, double *end)
{
	id<MTLCommandBuffer> commands = (__bridge id<MTLCommandBuffer>)fence;
	[commands waitUntilCompleted];
	*start = commands.GPUStartTime;
	*end = commands.GPUEndTime;
}

double skepu_mtl_now(void)
{
	static mach_timebase_info_data_t timebase;
	if (!timebase.denom)
		mach_timebase_info(&timebase);
	return (double)mach_absolute_time() * timebase.numer / timebase.denom / 1e9;
}

void skepu_mtl_release_fence(skepu_mtl_fence *fence)
{
	CFRelease(fence);
}
