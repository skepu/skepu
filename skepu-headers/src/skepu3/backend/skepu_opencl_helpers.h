/*! \file skepu_opencl_helpers.h
 *  \brief Contains the definitions of some helper functions related to \em OpenCL backend.
 */

#ifndef SKEPU_OPENCL_HELPERS_H
#define SKEPU_OPENCL_HELPERS_H

#ifdef SKEPU_OPENCL

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

namespace skepu { namespace backend { namespace cl_helpers {
inline std::string printCLError(int err);
}}}

#define SKEPU_CL_CHECK_ERROR(err, skepu_macro_text) {\
	if (err != CL_SUCCESS) {\
		std::cerr << "[" << debug_timestamp() << "][SKEPU_CL_ERROR " << __FILE__ << ":" << __LINE__ << "] " << skepu_macro_text << ": " << skepu::backend::cl_helpers::printCLError(err) << "\n"; \
		exit(1);\
	}\
}

#include "device_cl.h"
#include "skepu3/impl/specialization.hpp"


namespace skepu
{
	template<typename T>
	class Vector;
	
	template<typename T>
	class Matrix;
	
	template<typename T>
	class SparseMatrix;
	
	template<typename T>
	class Tensor3;
	
	template<typename T>
	class Tensor4;
	
	namespace backend
	{
		template<typename T>
		class DeviceMemPointer_CL;
		
		namespace cl_helpers
		{

/*#ifndef SKEPU_MIN
#define SKEPU_MIN(a,b) ((a < b) ? a : b)
#endif

#ifndef SKEPU_MAX
#define SKEPU_MAX(a,b) ((a > b) ? a : b)
#endif*/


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
			
			/*!
			 * A helper function for OpenCL backends. It takes an OpenCL error code and prints the corresponding error message
			 *
			 * \param Err OpenCL error
			 * \param s Optional text string that may give more information on the error source
			 */
			inline std::string printCLError(cl_int Err)
			{
				std::string msg;
				if (Err != CL_SUCCESS)
				{
					switch(Err)
					{
					case CL_DEVICE_NOT_FOUND:
						msg = "Device not found"; break;
					case CL_DEVICE_NOT_AVAILABLE:
						msg = "Device not available"; break;
					case CL_COMPILER_NOT_AVAILABLE:
						msg = "Compiler not available"; break;
					case CL_MEM_OBJECT_ALLOCATION_FAILURE:
						msg = "Memory object allocation failure"; break;
					case CL_OUT_OF_RESOURCES:
						msg = "Out of resources"; break;
					case CL_OUT_OF_HOST_MEMORY:
						msg = "Out of host memory"; break;
					case CL_PROFILING_INFO_NOT_AVAILABLE:
						msg = "Profiling info not available"; break;
					case CL_MEM_COPY_OVERLAP:
						msg = "Memory copy overlap"; break;
					case CL_IMAGE_FORMAT_MISMATCH:
						msg = "Image format mismatch"; break;
					case CL_IMAGE_FORMAT_NOT_SUPPORTED:
						msg = "Image format not supported"; break;
					case CL_BUILD_PROGRAM_FAILURE:
						msg = "Build program failure"; break;
					case CL_MAP_FAILURE:
						msg = "Map failure"; break;
					case CL_MISALIGNED_SUB_BUFFER_OFFSET:
						msg = "Misaligned sub buffer offset"; break;
					case CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST:
						msg = "Exec status error for events in wait list"; break;
					case CL_INVALID_VALUE:
						msg = "Invalid value"; break;
					case CL_INVALID_DEVICE_TYPE:
						msg = "Invalid device type"; break;
					case CL_INVALID_PLATFORM:
						msg = "Invalid platform"; break;
					case CL_INVALID_DEVICE:
						msg = "Invalid device"; break;
					case CL_INVALID_CONTEXT:
						msg = "Invalid context"; break;
					case CL_INVALID_QUEUE_PROPERTIES:
						msg = "Invalid queue properties"; break;
					case CL_INVALID_COMMAND_QUEUE:
						msg = "Invalid command queue"; break;
					case CL_INVALID_HOST_PTR:
						msg = "Invalid host pointer"; break;
					case CL_INVALID_MEM_OBJECT:
						msg = "Invalid memory object"; break;
					case CL_INVALID_IMAGE_FORMAT_DESCRIPTOR:
						msg = "Invalid image format descriptor"; break;
					case CL_INVALID_IMAGE_SIZE:
						msg = "Invalid image size"; break;
					case CL_INVALID_SAMPLER:
						msg = "Invalid sampler"; break;
					case CL_INVALID_BINARY:
						msg = "Invalid binary"; break;
					case CL_INVALID_BUILD_OPTIONS:
						msg = "Invalid build options"; break;
					case CL_INVALID_PROGRAM:
						msg = "Invalid program"; break;
					case CL_INVALID_PROGRAM_EXECUTABLE:
						msg = "Invalid program executable"; break;
					case CL_INVALID_KERNEL_NAME:
						msg = "Invalid kernel name"; break;
					case CL_INVALID_KERNEL_DEFINITION:
						msg = "Invalid kernel definition"; break;
					case CL_INVALID_KERNEL:
						msg = "Invalid kernel"; break;
					case CL_INVALID_ARG_INDEX:
						msg = "Invalid argument index"; break;
					case CL_INVALID_ARG_VALUE:
						msg = "Invalid argument value"; break;
					case CL_INVALID_ARG_SIZE:
						msg = "Invalid argument size"; break;
					case CL_INVALID_KERNEL_ARGS:
						msg = "Invalid kernel arguments"; break;
					case CL_INVALID_WORK_DIMENSION:
						msg = "Invalid work dimension"; break;
					case CL_INVALID_WORK_GROUP_SIZE:
						msg = "Invalid work group size"; break;
					case CL_INVALID_WORK_ITEM_SIZE:
						msg = "Invalid work item size"; break;
					case CL_INVALID_GLOBAL_OFFSET:
						msg = "Invalid global offset"; break;
					case CL_INVALID_EVENT_WAIT_LIST:
						msg = "Invalid event wait list"; break;
					case CL_INVALID_EVENT:
						msg = "Invalid event"; break;
					case CL_INVALID_OPERATION:
						msg = "Invalid operation"; break;
					case CL_INVALID_GL_OBJECT:
						msg = "Invalid GL object"; break;
					case CL_INVALID_BUFFER_SIZE:
						msg = "Invalid buffer size"; break;
					case CL_INVALID_MIP_LEVEL:
						msg = "Invalid MIP level"; break;
					case CL_INVALID_GLOBAL_WORK_SIZE:
						msg = "Invalid global work size"; break;
					case CL_INVALID_PROPERTY:
						msg = "Invalid property"; break;
					default:
						msg = "Unknown error"; break;
					}
				}
				return msg;
			}
			
			
			
			template<size_t... I, typename... Args>
			inline void setKernelArgsHelper(cl_kernel kernel, pack_indices<I...>, Args&&... args)
			{
				auto tempStorage = std::make_tuple(std::forward<Args>(args)...); // copy is fine here
				cl_int errors[sizeof...(Args)] = 
				{
					clSetKernelArg(kernel, I, sizeof std::get<I>(tempStorage), &std::get<I>(tempStorage))...,
				};
				
				for (size_t e = 0; e < sizeof...(Args); ++e)
					SKEPU_CL_CHECK_ERROR(errors[e], "Error in OpenCL kernel argument nr " << e);
			}
			
			// The value of a kernel argument as skepu::KernelSpecialization needs it
			struct KernelArgValue
			{
				bool integral, is_signed;
				unsigned long long bits;
			};

			template<typename T>
			inline KernelArgValue kernelArgValue(T const &value)
			{
				using V = std::decay_t<T>;
				if constexpr (std::is_integral_v<V> || std::is_enum_v<V>)
					return {true, std::is_signed_v<V>, static_cast<unsigned long long>(value)};
				else
					return {false, false, 0};
			}

			inline cl_kernel selectKernel(cl_kernel kernel, KernelArgValue const *values, size_t count); // specialization_cl.h

			//! Sets the first arguments of a kernel, and returns the kernel that has them: the given one, or one specialized for them. The other
			//! arguments and the launch are for the returned kernel.
			template<typename... Args>
			[[nodiscard]] inline cl_kernel setKernelArgs(cl_kernel kernel, Args&&... args)
			{
				if (KernelSpecialization::active() || KernelSpecialization::built() > 0)
				{
					const KernelArgValue values[] = {kernelArgValue(args)...};
					kernel = selectKernel(kernel, values, sizeof...(Args));
				}
				setKernelArgsHelper(kernel, typename make_pack_indices<sizeof...(Args), 0>::type(), std::forward<Args>(args)...);
				return kernel;
			}
			
			template<typename T>
			inline std::tuple<Vector<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(Vector<T> &c, Device_CL *device, bool read)
			{
				auto memP = c.updateDevice_CL(c.getAddress(), c.size(), device, read);
				return std::make_tuple(&c, memP);
			}
			
			template<typename T>
			inline std::tuple<Matrix<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(Matrix<T> &c, Device_CL *device, bool read)
			{
				auto memP = c.updateDevice_CL(c.getAddress(), c.size(), device, read);
				return std::make_tuple(&c, memP);
			}
			
			template<typename T>
			inline std::tuple<Tensor3<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(Tensor3<T> &c, Device_CL *device, bool read)
			{
				auto memP = c.updateDevice_CL(c.getAddress(), c.size(), device, read);
				return std::make_tuple(&c, memP);
			}
			
			template<typename T>
			inline std::tuple<Tensor4<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(Tensor4<T> &c, Device_CL *device, bool read)
			{
				auto memP = c.updateDevice_CL(c.getAddress(), c.size(), device, read);
				return std::make_tuple(&c, memP);
			}
			
			template<typename T>
			inline std::tuple<Vector<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(const Vector<T> &c, Device_CL *device, bool read)
			{
				return randomAccessArg(const_cast<Vector<T> &>(c), device, read);
			}
			
			template<typename T>
			inline std::tuple<Matrix<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(const Matrix<T> &c, Device_CL *device, bool read)
			{
				return randomAccessArg(const_cast<Matrix<T> &>(c), device, read);
			}
			
			template<typename T>
			inline std::tuple<Tensor3<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(const Tensor3<T> &c, Device_CL *device, bool read)
			{
				return randomAccessArg(const_cast<Tensor3<T> &>(c), device, read);
			}
			
			template<typename T>
			inline std::tuple<Tensor4<T> *, DeviceMemPointer_CL<T> *>
			randomAccessArg(const Tensor4<T> &c, Device_CL *device, bool read)
			{
				return randomAccessArg(const_cast<Tensor4<T> &>(c), device, read);
			}
			
			// What a kernel needs of a slice argument besides its data: the dimensions of a slice (the data of slice r is at r times their product)
			struct SliceShape_CL
			{
				size_t d0 = 1, d1 = 1, d2 = 1;
				size_t org = 0; // the position of the first slice of a part of a distributed container
				size_t div = 1; // a Map without an index: the elements of the output for each slice
				size_t nl = 1, e1 = 1, e2 = 1; // the leading axes of the container that select the slice (a Map): their number, and the extents of the second and third
			};

			template<typename Container, typename Tag>
			inline SliceShape_CL sliceShape(const Container &c, Tag tag)
			{
				const auto shape = c.sliceShape(tag);
				const auto lead = c.sliceLead(tag);
				return SliceShape_CL{shape[0], shape[1], shape[2], c.indexOrigin() * (lead[0] > 1 ? lead[1] : 1) * (lead[0] > 2 ? lead[2] : 1), 1, lead[0], lead[1], lead[2]};
			}

			// A const container is passed as it is: its device copies are mutable state
			template<typename C>
			inline typename std::remove_const<C>::type *mutable_ptr(C &c)
			{
				return const_cast<typename std::remove_const<C>::type *>(&c);
			}

			// The memory of a proxy argument on the device, with the container for a proxy as it is, with the shape of a slice for a slice
			template<typename Container, typename MemP, typename Tag>
			inline auto kernelProxyArg(Container &c, MemP memp, Tag)
			{
				return std::make_tuple(const_cast<typename std::remove_const<Container>::type *>(&c), memp);
			}

			template<typename Container, typename MemP>
			inline auto kernelProxyArg(Container &c, MemP memp, ProxyTag::Slice1D tag)
			{
				return std::make_tuple(sliceShape(c, tag), memp);
			}

			template<typename Container, typename MemP>
			inline auto kernelProxyArg(Container &c, MemP memp, ProxyTag::Slice2D tag)
			{
				return std::make_tuple(sliceShape(c, tag), memp);
			}

			template<typename Container, typename MemP>
			inline auto kernelProxyArg(Container &c, MemP memp, ProxyTag::Slice3D tag)
			{
				return std::make_tuple(sliceShape(c, tag), memp);
			}

			// The memory of a random-access argument of a Map: a slice also has its shape. Without an index a slice is chosen by the element number: the
			// elements of the output for each slice are those of the part of the output (its rows and its elements) over the slices that the rows select
			template<typename Container, typename Tag>
			inline auto proxyArg(Container &c, Device_CL *device, bool read, Tag, size_t, size_t)
			{
				return randomAccessArg(c, device, read);
			}

			template<typename Container>
			inline auto proxyArg(Container &c, Device_CL *device, bool read, ProxyTag::Slice1D tag, size_t outputElements, size_t outputRows)
			{
				SliceShape_CL shape = sliceShape(c, tag);
				shape.div = std::max<size_t>(1, outputElements / std::max<size_t>(1, outputRows * (shape.nl > 1 ? shape.e1 : 1) * (shape.nl > 2 ? shape.e2 : 1)));
				return std::make_tuple(shape, std::get<1>(randomAccessArg(c, device, read)));
			}

			template<typename Container>
			inline auto proxyArg(Container &c, Device_CL *device, bool read, ProxyTag::Slice2D tag, size_t outputElements, size_t outputRows)
			{
				SliceShape_CL shape = sliceShape(c, tag);
				shape.div = std::max<size_t>(1, outputElements / std::max<size_t>(1, outputRows * (shape.nl > 1 ? shape.e1 : 1) * (shape.nl > 2 ? shape.e2 : 1)));
				return std::make_tuple(shape, std::get<1>(randomAccessArg(c, device, read)));
			}

			template<typename Container>
			inline auto proxyArg(Container &c, Device_CL *device, bool read, ProxyTag::Slice3D tag, size_t outputElements, size_t outputRows)
			{
				SliceShape_CL shape = sliceShape(c, tag);
				shape.div = std::max<size_t>(1, outputElements / std::max<size_t>(1, outputRows * (shape.nl > 1 ? shape.e1 : 1) * (shape.nl > 2 ? shape.e2 : 1)));
				return std::make_tuple(shape, std::get<1>(randomAccessArg(c, device, read)));
			}

			template <typename T>
			inline void copyDeviceToHost(T *hostPtr, cl_mem devPtr, size_t numElements, Device_CL* device, size_t offset)
			{
				if (devPtr != NULL && hostPtr != NULL)
				{
					SKEPU_DEBUG_TEXT_LEVEL2("** DEVICE_TO_HOST OpenCL: "<< numElements)
					
					cl_int err = clEnqueueReadBuffer(device->getQueue(), devPtr, CL_TRUE, offset, numElements*sizeof(T), hostPtr, 0, NULL, NULL);
					SKEPU_CL_CHECK_ERROR(err, "Error copying data from OpenCL device");
					SKEPU_TRACE_SYNC_CL(device, Temporary, UniqueIdentifier::null(), std::string())
				}
			}
			
			
			// traced if labeled and the buffer is from allocateDeviceMemory
			template <typename T>
			inline void copyHostToDevice(T *hostPtr, cl_mem devPtr, size_t numElements, Device_CL* device, size_t offset, [[maybe_unused]] const char *label = nullptr)
			{
				if (hostPtr != NULL && devPtr != NULL)
				{
					SKEPU_DEBUG_TEXT_LEVEL2("** HOST_TO_DEVICE OpenCL: " << numElements)
					
#ifdef SKEPU_TRACING
					tracing::DeviceBuffer *traced = label ? tracing::rawDeviceBuffers().find(devPtr) : nullptr;
					if (traced)
					{
						SKEPU_TRACE_COPY_BEGIN_CL(device)
						SKEPU_TRACE_START_EVENT(trace_handle);
						cl_event copied = nullptr;
						cl_int err = clEnqueueWriteBuffer(device->getQueue(), devPtr, CL_TRUE, offset, numElements * sizeof(T), hostPtr, 0, NULL, SKEPU_TRACE_COPY_EVENT_CL(copied));
						SKEPU_CL_CHECK_ERROR(err, "Error copying data to OpenCL device");
						SKEPU_TRACE_COPY_END_CL(trace_handle, device, copied)
						SKEPU_TRACE_SYNC_CL(device, Upload, UniqueIdentifier::null(), std::string(label))
						SKEPU_TRACE_TRANSFER(trace_handle, UniqueIdentifier::generate(), label, __LINE__, numElements, "host-to-device", "OpenCL", traced);
						traced->becomes(tracing::BufferState::Valid, label);
						return;
					}
#endif
					cl_int err = clEnqueueWriteBuffer(device->getQueue(), devPtr, CL_TRUE, offset, numElements * sizeof(T), hostPtr, 0, NULL, NULL);
					SKEPU_CL_CHECK_ERROR(err, "Error copying data to OpenCL device");
					SKEPU_TRACE_SYNC_CL(device, Upload, UniqueIdentifier::null(), std::string())
				}
			}
			
			
			template<typename T>
			inline cl_buffer_region makeBufferRegion(size_t origin, size_t size)
			{
				cl_buffer_region info;
				info.origin = origin * sizeof(T);
				info.size = size * sizeof(T);
				return info;
			}
			
			
			template <typename T>
			inline cl_mem allocateDeviceMemory(size_t size, Device_CL* device, [[maybe_unused]] char const *label)
			{
				SKEPU_DEBUG_TEXT_LEVEL2("** ALLOC OpenCL: " << size)
				
				cl_int err;
				cl_mem devicePointer = clCreateBuffer(device->getContext(), CL_MEM_READ_WRITE, size * sizeof(T), NULL, &err);
				SKEPU_CL_CHECK_ERROR(err, "Error allocating memory on OpenCL device");
#ifdef SKEPU_TRACING
				tracing::DeviceBuffer buffer;
				traceDeviceBuffer(buffer, device, {}, size, sizeof(T), tracing::type_name<T>(), label);
				tracing::rawDeviceBuffers().add(devicePointer, buffer, label);
#endif
				return devicePointer;
			}
			
			
			template <typename T>
			inline void freeDeviceMemory(cl_mem d_pointer)
			{
				SKEPU_DEBUG_TEXT_LEVEL2("** DE-ALLOC OpenCL")
				
				//	if(d_pointer!=NULL)
				{
					cl_int err = clReleaseMemObject(d_pointer);
					SKEPU_CL_CHECK_ERROR(err, "Error releasing memory on device");
#ifdef SKEPU_TRACING
					tracing::rawDeviceBuffers().release(d_pointer);
#endif
				}
			}
			
			
			/*!
			 *  A helper function used by createOpenCLProgram(). It finds all instances of a string in another string and replaces it with
			 *  a third string.
			 *
			 *  \param text A \p std::string which is searched.
			 *  \param find The \p std::string which is searched for and replaced.
			 *  \param replace The relpacement \p std::string.
			 */
			inline void replaceTextInString(std::string& text, std::string find, std::string replace)
			{
				std::string::size_type pos=0;
				while((pos = text.find(find, pos)) != std::string::npos)
				{
					text.erase(pos, find.length());
					text.insert(pos, replace);
					pos+=replace.length();
				}
			}
			
			
			inline std::string replaceSizeT(std::string const& source)
			{
				std::string replacedSource = source;
				
				// Replace usage of size_t to match host platform size
				if (sizeof(size_t) <= sizeof(unsigned int))
					replaceTextInString(replacedSource, std::string("size_t "), "unsigned int ");
				else if (sizeof(size_t) <= sizeof(unsigned long))
					replaceTextInString(replacedSource, std::string("size_t "), "unsigned long ");
				else
					SKEPU_ERROR("OpenCL code compilation issue: sizeof(size_t) is bigger than 8 bytes: " << sizeof(size_t));
				
				return replacedSource;
			}
			
			
			// Builds an OpenCL program for a device. With tracing the build is an event of the skeleton instance whose kernels SkeletonBase::prepareOpenCL
			// is building (a library kernel has none); `qualifier` says which of its kernels it is (empty if it has one).
			inline cl_program buildProgram(Device_CL *device, const std::string &source, const std::string &options = "", size_t deviceID = 0, const std::string &qualifier = "")
			{
				cl_int err;
				std::stringstream allOptionsStream;
				allOptionsStream << options << " -DSKEPU_INTERNAL_DEVICE_ID=" << deviceID;
				const std::string allOptions = allOptionsStream.str();
				
				const char *src = source.c_str();
				const char *opt = allOptions.c_str();
#ifdef SKEPU_TRACING
				const unsigned long trace_start = tracing::timestamp_now();
#endif
				cl_program program = clCreateProgramWithSource(device->getContext(), 1, &src, NULL, &err);
				SKEPU_CL_CHECK_ERROR(err, "Error creating OpenCL program");    
				
				err = clBuildProgram(program, 0, NULL, opt, NULL, NULL);
#ifdef SKEPU_TRACING
				// the build log of a failed build is what the event says
				std::string buildLog;
				if (err != CL_SUCCESS)
				{
					size_t log_size = 0;
					clGetProgramBuildInfo(program, device->getDeviceID(), CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
					buildLog.assign(log_size, '\0');
					clGetProgramBuildInfo(program, device->getDeviceID(), CL_PROGRAM_BUILD_LOG, log_size, &buildLog[0], NULL);
				}
				{
					char name[256] = "";
					clGetDeviceInfo(device->getDeviceID(), CL_DEVICE_NAME, sizeof(name), name, NULL);
					tracing::CompileScope *scope = tracing::CompileScope::current();
					if (scope)
						scope->add({trace_start, qualifier, name, options, source.size(), err == CL_SUCCESS, buildLog});
					else
						SKEPU_TRACE_COMPILE(trace_start, tracing::timestamp_now(), UniqueIdentifier::null(),
							qualifier.empty() ? std::string("OpenCL kernel") : qualifier, std::string(), name, options, source.size(), err == CL_SUCCESS, buildLog);
				}
#endif
				if (err != CL_SUCCESS)
				{
#ifdef SKEPU_TRACING
					// the build is an error that ends the program: the events are written first
					if (tracing::CompileScope *scope = tracing::CompileScope::current()) scope->finish();
					SKEPU_TRACE_FLUSH();
#endif
#if true
					cl_build_status build_status;
					clGetProgramBuildInfo(program, device->getDeviceID(), CL_PROGRAM_BUILD_STATUS, sizeof(cl_build_status), &build_status, NULL);
					if (build_status != CL_SUCCESS)
					{
						std::cerr
							<< "Source program:\n"
							<< "===============\n"
							<< source << "\n";
						size_t log_size;
						clGetProgramBuildInfo(program, device->getDeviceID(), CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
						std::string buildLog(log_size, '\0');
						clGetProgramBuildInfo(program, device->getDeviceID(), CL_PROGRAM_BUILD_LOG, log_size, &buildLog[0], NULL);
						SKEPU_ERROR("Error building OpenCL program: " << err << "\n" << buildLog);
					}
#else
					SKEPU_ERROR("Error building OpenCL program: " << err);
#endif
				}
				return program;
			}
			
		} // end namespace cl_helpers
		
	} // end namespace backend
	
} // end namespace skepu

#endif // SKEPU_OPENCL

#endif // SKEPU_OPENCL_HELPERS_H
