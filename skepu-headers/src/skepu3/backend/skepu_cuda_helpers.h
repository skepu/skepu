/*! \file skepu_cuda_helpers.h
 *  \brief Contains the definitions of some helper functions related to \em CUDA backend.
 */

#ifndef SKEPU_CUDA_HELPER_H
#define SKEPU_CUDA_HELPER_H

#ifdef SKEPU_CUDA

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include <cufft.h>
#include <curand.h>




// We define these calls here, so the user doesn't need to include __FILE__ and __LINE__
// The advantage is the developers gets to use the inline function so they can debug
#define SKEPU_CUTIL_SAFE_CALL_NO_SYNC(err)     __cudaSafeCallNoSync(err, __FILE__, __LINE__)
#define SKEPU_CUTIL_SAFE_CALL(err)           __cudaSafeCall      (err, __FILE__, __LINE__)
#define SKEPU_CUTIL_SAFE_THREAD_SYNC()        __cudaSafeThreadSync(__FILE__, __LINE__)
#define SKEPU_CUFFT_SAFE_CALL(err)           __cufftSafeCall     (err, __FILE__, __LINE__)
#define SKEPU_CURAND_SAFE_CALL(err)          __curandSafeCall    (err, __FILE__, __LINE__)
#define SKEPU_CUTIL_CHECK_ERROR(err)         __cutilCheckError   (err, __FILE__, __LINE__)
#define SKEPU_CUTIL_CHECK_MSG(msg)           __cutilGetLastError (msg, __FILE__, __LINE__)
#define SKEPU_CUTIL_CHECK_MSG_AND_SYNC(msg)    __cutilGetLastErrorAndSync (msg, __FILE__, __LINE__)
#define SKEPU_CUTIL_SAFE_MALLOC(mallocCall)  __cutilSafeMalloc   ((mallocCall), __FILE__, __LINE__)
#define SKEPU_CUTIL_CONDITION(val)          __cutilCondition    (val, __FILE__, __LINE__)
#define SKEPU_CUTIL_EXIT(argc, argv)        __cutilExit         (argc, argv)


#define SKEPU_CHECK_CUDA_ERROR(stmt) { cudaError_t err = stmt; __checkCudaError (err, __FILE__, __LINE__); }


// #define SKEPU_CHECK_CUDA_ERROR(stmt) {cudaError_t err = stmt; if(err != cudaSuccess){std::cerr<<"CUDA Error at " << __FILE__ << ":" << __LINE__ << " => " << cudaGetErrorString(err) << "\n"; }}
////////////////////////////////////////////////////////////////////////////
//! CUT bool type
////////////////////////////////////////////////////////////////////////////

#ifndef SKEPU_MIN
#define SKEPU_MIN(a,b) ((a < b) ? a : b)
#endif

#ifndef SKEPU_MAX
#define SKEPU_MAX(a,b) ((a > b) ? a : b)
#endif

namespace skepu {
namespace cuda {

template<typename T>
#ifdef SKEPU_CUDA
	__host__ __device__
#endif
T clamp(T d, T min, T max)
{
  const T t = d < min ? min : d;
  return t > max ? max : t;
}

}}


inline cudaError cutilDeviceSynchronize()
{
#if CUDART_VERSION >= 4000
   return cudaDeviceSynchronize();
#else
   return cudaThreadSynchronize();
#endif
}


////////////////////////////////////////////////////////////////////////////
//! CUT bool type
////////////////////////////////////////////////////////////////////////////
enum CUTBoolean
{
   CUTFalse = 0,
   CUTTrue = 1
};

#ifdef _WIN32
#define SKEPU_CUTIL_API __stdcall
#else
#define SKEPU_CUTIL_API
#endif





// Give a little more for Windows : the console window often disapears before we can read the message
#ifdef _WIN32
# if 1//ndef UNICODE
#  ifdef _DEBUG // Do this only in debug mode...
inline void VSPrintf(FILE *file, LPCSTR fmt, ...)
{
   size_t fmt2_sz	= 2048;
   char *fmt2		= (char*)malloc(fmt2_sz);
   va_list  vlist;
   va_start(vlist, fmt);
   while((_vsnprintf(fmt2, fmt2_sz, fmt, vlist)) < 0) // means there wasn't anough room
   {
      fmt2_sz *= 2;
      if(fmt2) free(fmt2);
      fmt2 = (char*)malloc(fmt2_sz);
   }
   OutputDebugStringA(fmt2);
   fprintf(file, fmt2);
   free(fmt2);
}
#	define SKEPU_FPRINTF(a) VSPrintf a
#  else //debug
#	define SKEPU_FPRINTF(a) fprintf a
// For other than Win32
#  endif //debug
# else //unicode
// Unicode case... let's give-up for now and keep basic printf
#	define SKEPU_FPRINTF(a) fprintf a
# endif //unicode
#else //win32
#	define SKEPU_FPRINTF(a) fprintf a
#endif //win32


// NOTE: "%s(%i) : " allows Visual Studio to directly jump to the file at the right line
// when the user double clicks on the error line in the Output pane. Like any compile error.

inline void __checkCudaError( cudaError_t err, const char *file, const int line )
{
   if( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "CUDA ERROR at %s: %i. Error is %d: %s.\n",file, line, (int)err, cudaGetErrorString(err)));
#ifdef SKEPU_ENABLE_EXCEPTIONS
      throw("CUDA error exception");
#else
      exit(1);
#endif
   }
}



inline void __cudaSafeCallNoSync( cudaError_t err, const char *file, const int line )
{
   if( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : cudaSafeCallNoSync() Runtime API error %d : %s.\n",
               file, line, (int)err, cudaGetErrorString( err ) ));
      exit(-1);
   }
}

inline void __cudaSafeCall( cudaError_t err, const char *file, const int line )
{
   if( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : cudaSafeCall() Runtime API error %d: %s.\n",
               file, line, (int)err, cudaGetErrorString( err ) ));
      exit(-1);
   }
}



inline void __cudaSafeThreadSync( const char *file, const int line )
{
   cudaError_t err = cutilDeviceSynchronize();
   if ( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : cudaDeviceSynchronize() Runtime API error %d: %s.\n",
               file, line, (int)err, cudaGetErrorString( err ) ));
      exit(-1);
   }
}

inline void __cufftSafeCall( cufftResult err, const char *file, const int line )
{
   if( CUFFT_SUCCESS != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : SKEPU_CUFFT_SAFE_CALL() CUFFT error %d: ",
               file, line, (int)err));
      switch (err)
      {
      case CUFFT_INVALID_PLAN:
         SKEPU_FPRINTF((stderr, "CUFFT_INVALID_PLAN\n"));
      case CUFFT_ALLOC_FAILED:
         SKEPU_FPRINTF((stderr, "CUFFT_ALLOC_FAILED\n"));
      case CUFFT_INVALID_TYPE:
         SKEPU_FPRINTF((stderr, "CUFFT_INVALID_TYPE\n"));
      case CUFFT_INVALID_VALUE:
         SKEPU_FPRINTF((stderr, "CUFFT_INVALID_VALUE\n"));
      case CUFFT_INTERNAL_ERROR:
         SKEPU_FPRINTF((stderr, "CUFFT_INTERNAL_ERROR\n"));
      case CUFFT_EXEC_FAILED:
         SKEPU_FPRINTF((stderr, "CUFFT_EXEC_FAILED\n"));
      case CUFFT_SETUP_FAILED:
         SKEPU_FPRINTF((stderr, "CUFFT_SETUP_FAILED\n"));
      case CUFFT_INVALID_SIZE:
         SKEPU_FPRINTF((stderr, "CUFFT_INVALID_SIZE\n"));
      case CUFFT_UNALIGNED_DATA:
         SKEPU_FPRINTF((stderr, "CUFFT_UNALIGNED_DATA\n"));
      default:
         SKEPU_FPRINTF((stderr, "CUFFT Unknown error code\n"));
      }
      exit(-1);
   }
}

inline void __curandSafeCall( curandStatus_t err, const char *file, const int line )
{
   if( CURAND_STATUS_SUCCESS != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : SKEPU_CURAND_SAFE_CALL() CURAND error %d: ",
               file, line, (int)err));
      switch (err)
      {
      case CURAND_STATUS_VERSION_MISMATCH:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_VERSION_MISMATCH"));
      case CURAND_STATUS_NOT_INITIALIZED:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_NOT_INITIALIZED"));
      case CURAND_STATUS_ALLOCATION_FAILED:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_ALLOCATION_FAILED"));
      case CURAND_STATUS_TYPE_ERROR:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_TYPE_ERROR"));
      case CURAND_STATUS_OUT_OF_RANGE:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_OUT_OF_RANGE"));
      case CURAND_STATUS_LENGTH_NOT_MULTIPLE:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_LENGTH_NOT_MULTIPLE"));
//             case CURAND_STATUS_DOUBLE_PRECISION_REQUIRED:
//                                                     SKEPU_FPRINTF((stderr, "CURAND_STATUS_DOUBLE_PRECISION_REQUIRED"));
      case CURAND_STATUS_LAUNCH_FAILURE:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_LAUNCH_FAILURE"));
      case CURAND_STATUS_PREEXISTING_FAILURE:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_PREEXISTING_FAILURE"));
      case CURAND_STATUS_INITIALIZATION_FAILED:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_INITIALIZATION_FAILED"));
      case CURAND_STATUS_ARCH_MISMATCH:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_ARCH_MISMATCH"));
      case CURAND_STATUS_INTERNAL_ERROR:
         SKEPU_FPRINTF((stderr, "CURAND_STATUS_INTERNAL_ERROR"));
      default:
         SKEPU_FPRINTF((stderr, "CURAND Unknown error code\n"));
      }
      exit(-1);
   }
}


inline void __cutilCheckError( CUTBoolean err, const char *file, const int line )
{
   if( CUTTrue != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : CUTIL CUDA error.\n",
               file, line));
      exit(-1);
   }
}

inline void __cutilGetLastError( const char *errorMessage, const char *file, const int line )
{
   cudaError_t err = cudaGetLastError();
   if( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : SKEPU_CUTIL_CHECK_MSG() CUTIL CUDA error : %s : (%d) %s.\n",
               file, line, errorMessage, (int)err, cudaGetErrorString( err ) ));
      exit(-1);
   }
}

inline void __cutilGetLastErrorAndSync( const char *errorMessage, const char *file, const int line )
{
   cudaError_t err = cudaGetLastError();
   if( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : SKEPU_CUTIL_CHECK_MSG() CUTIL CUDA error : %s : (%d) %s.\n",
               file, line, errorMessage, (int)err, cudaGetErrorString( err ) ));
      exit(-1);
   }

   err = cutilDeviceSynchronize();
   if( cudaSuccess != err)
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : SKEPU_CUTIL_CHECK_MSG cudaDeviceSynchronize error: %s : (%d) %s.\n",
               file, line, errorMessage, (int)err, cudaGetErrorString( err ) ));
      exit(-1);
   }
}

inline void __cutilSafeMalloc( void *pointer, const char *file, const int line )
{
   if( !(pointer))
   {
      SKEPU_FPRINTF((stderr, "%s(%i) : SKEPU_CUTIL_SAFE_MALLOC host malloc failure\n",
               file, line));
      exit(-1);
   }
}


// Beginning of GPU Architecture definitions
inline int _ConvertSMVer2Cores_local(int major, int minor)
{
   // Defines for GPU Architecture types (using the SM version to determine the # of cores per SM
   typedef struct
   {
      int SM; // 0xMm (hexidecimal notation), M = SM Major version, and m = SM minor version
      int Cores;
   } sSMtoCores;

   sSMtoCores nGpuArchCoresPerSM[] =
   {
      { 0x10,  8 }, // Tesla Generation (SM 1.0) G80 class
      { 0x11,  8 }, // Tesla Generation (SM 1.1) G8x class
      { 0x12,  8 }, // Tesla Generation (SM 1.2) G9x class
      { 0x13,  8 }, // Tesla Generation (SM 1.3) GT200 class
      { 0x20, 32 }, // Fermi Generation (SM 2.0) GF100 class
      { 0x21, 48 }, // Fermi Generation (SM 2.1) GF10x class
      { 0x30, 192}, // Fermi Generation (SM 3.0) GK10x class
      { 0x35, 192}, // ???
      {   -1, -1 }
   };

   int index = 0;
   while (nGpuArchCoresPerSM[index].SM != -1)
   {
      if (nGpuArchCoresPerSM[index].SM == ((major << 4) + minor) )
      {
         return nGpuArchCoresPerSM[index].Cores;
      }
      index++;
   }
   SKEPU_WARNING("MapSMtoCores undefined SMversion " << major << "." << minor << "\n");
   return -1;
}
// end of GPU Architecture definitions

// This function returns the best GPU (with maximum GFLOPS)
inline int cutGetMaxGflopsDeviceId()
{
   int current_device   = 0, sm_per_multiproc = 0;
   int max_compute_perf = 0, max_perf_device  = 0;
   int device_count     = 0, best_SM_arch     = 0;
   cudaDeviceProp deviceProp;

   cudaGetDeviceCount( &device_count );
   // Find the best major SM Architecture GPU device
   while ( current_device < device_count )
   {
      cudaGetDeviceProperties( &deviceProp, current_device );
      if (deviceProp.major > 0 && deviceProp.major < 9999)
      {
         best_SM_arch = SKEPU_MAX(best_SM_arch, deviceProp.major);
      }
      current_device++;
   }

   // Find the best CUDA capable GPU device
   current_device = 0;
   while( current_device < device_count )
   {
      cudaGetDeviceProperties( &deviceProp, current_device );
      if (deviceProp.major == 9999 && deviceProp.minor == 9999)
      {
         sm_per_multiproc = 1;
      }
      else
      {
         sm_per_multiproc = _ConvertSMVer2Cores_local(deviceProp.major, deviceProp.minor);
      }

      int compute_perf  = deviceProp.multiProcessorCount * sm_per_multiproc;// * deviceProp.clockRate;
      if( compute_perf  > max_compute_perf )
      {
         // If we find GPU with SM major > 2, search only these
         if ( best_SM_arch > 2 )
         {
            // If our device==dest_SM_arch, choose this, or else pass
            if (deviceProp.major == best_SM_arch)
            {
               max_compute_perf  = compute_perf;
               max_perf_device   = current_device;
            }
         }
         else
         {
            max_compute_perf  = compute_perf;
            max_perf_device   = current_device;
         }
      }
      ++current_device;
   }
   return max_perf_device;
}



// General initialization call to pick the best CUDA Device
inline int cutilChooseCudaDevice()
{
   cudaDeviceProp deviceProp;
   int devID = 0;

   // Otherwise pick the device with highest Gflops/s
   devID = cutGetMaxGflopsDeviceId();
   SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaSetDevice( devID ) );
   SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaGetDeviceProperties(&deviceProp, devID) );
   SKEPU_DEBUG_TEXT_LEVEL1("Best CUDA device [" << devID << "]: " << deviceProp.name << "\n");

   return devID;
}



#ifdef USE_PINNED_MEMORY
template <typename T>
void copyDeviceToHost(T *hostPtr, T *devPtr, int numElements, cudaStream_t &stream)
#else
template <typename T>
void copyDeviceToHost(T *hostPtr, T *devPtr, int numElements)
#endif
{
   if(devPtr != NULL && hostPtr != NULL)
   {
      SKEPU_DEBUG_TEXT_LEVEL2("** DEVICE_TO_HOST CUDA: "<< numElements <<"!!!\n")

      size_t sizeVec;

      sizeVec = numElements*sizeof(T);

#ifdef USE_PINNED_MEMORY
      SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaMemcpyAsync(hostPtr, devPtr, sizeVec, cudaMemcpyDeviceToHost, stream) );
#else
      SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaMemcpy(hostPtr, devPtr, sizeVec, cudaMemcpyDeviceToHost) );
#endif
   }
}



#ifdef USE_PINNED_MEMORY
template <typename T>
void copyHostToDevice(T *hostPtr, T *devPtr, int numElements, cudaStream_t &stream)
#else
template <typename T>
void copyHostToDevice(T *hostPtr, T *devPtr, int numElements)
#endif
{
   if(hostPtr != NULL && devPtr != NULL)
   {
      SKEPU_DEBUG_TEXT_LEVEL2("** HOST_TO_DEVICE CUDA: "<< numElements <<"!!!\n")

      size_t sizeVec;

      sizeVec = numElements*sizeof(T);

#ifdef USE_PINNED_MEMORY
      SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaMemcpyAsync(devPtr, hostPtr, sizeVec, cudaMemcpyHostToDevice, stream) );
#else
      SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaMemcpy(devPtr, hostPtr, sizeVec, cudaMemcpyHostToDevice) );
#endif
   }
}


#ifdef SKEPU_TRACING
// Defined in device_cu.h, after the tracer: a buffer on the current device without an owning object, and its release
template <typename T>
void skepuTraceRawBuffer_CU(T *pointer, size_t elements, char const *label);
inline void skepuTraceRawRelease_CU(void const *pointer);
#endif


template <typename T>
inline void allocateCudaMemory(T **devicePointer, unsigned int size, [[maybe_unused]] char const *label)
{
   SKEPU_DEBUG_TEXT_LEVEL2("** ALLOC CUDA: "<< size <<"!!!\n")

   size_t sizeVec = size*sizeof(T);

   SKEPU_CUTIL_SAFE_CALL_NO_SYNC( cudaMalloc((void**)devicePointer, sizeVec) );
#ifdef SKEPU_TRACING
   skepuTraceRawBuffer_CU(*devicePointer, size, label);
#endif
}


template <typename T>
inline void freeCudaMemory(T *d_pointer)
{
   SKEPU_DEBUG_TEXT_LEVEL2("** DE-ALLOC CUDA: !!!\n")

   if(d_pointer!=NULL)
      SKEPU_CUTIL_SAFE_CALL_NO_SYNC(cudaFree(d_pointer));
#ifdef SKEPU_TRACING
   skepuTraceRawRelease_CU(d_pointer);
#endif
}





#endif

#endif
