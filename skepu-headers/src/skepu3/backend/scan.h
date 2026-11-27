/*! \file scan.h
 *  \brief Contains a class declaration for the Scan skeleton.
 */

#ifndef SCAN_H
#define SCAN_H

namespace skepu
{
	namespace backend
	{
		/*!
		 *  \ingroup skeletons
		 */
		/*!
		 *  \class Scan
		 *
		 *  \brief A class representing the Scan skeleton.
		 *
		 *  This class defines the Scan skeleton, also known as prefix sum. It is related to the Scan operation
		 *  but instead of producing a single scalar result it produces an output vector of the same length as the
		 *  input with its elements being the reduction of itself all elements preceding it in the input. For example the
		 *  input vector [4 3 7 6 9] would produce the result vector [4 7 14 20 29]. The Scan operation can either include
		 *  or exclude the current element. It can be either inclusive or exclusive. In the previous example a inclusive
		 *  scan was performed, the exclusive result would be [0 4 7 14 20]. Exclusive scan is sometimes called prescan.
		 *  This Scan skeleton supports both variants by adding a parameter to the function calls, default is inclusive.
		 *
		 *  Once instantiated, it is meant to be used as a function and therefore overloading
		 *  \p operator(). There are a few overloaded variants of this operator depending on if a seperate output vector is provided
		 *  or if vectors or iterators are used as parameters.
		 */
		template <typename ScanFunc, typename CUDAScan, typename CUDAScanUpdate, typename CUDAScanAdd, typename CLKernel>
		class Scan : public SkeletonBase
		{
			
		public:
			SKEPU_CHAIN_SKELETON_SETTERS(SkeletonBase)
			using T = typename ScanFunc::Ret;
			
			static constexpr auto skeletonType = SkeletonType::Scan;
			using ResultArg = std::tuple<T>;
			using ElwiseArgs = std::tuple<T>;
			using ContainerArgs = std::tuple<>;
			using UniformArgs = std::tuple<>;
			static constexpr bool prefers_matrix = false;
			
			Scan(std::string label, CUDAScan scan, CUDAScanUpdate update, CUDAScanAdd add)
			: SkeletonBase(label), m_cuda_scan_kernel(scan), m_cuda_scan_update_kernel(update), m_cuda_scan_add_kernel(add)
			{
#ifdef SKEPU_OPENCL
				this->template prepareOpenCL<CLKernel>(any_uf_requires_double<ScanFunc>::value);
#endif
#ifdef SKEPU_METAL
				this->prepareMetal(any_uf_requires_double<ScanFunc>::value);
#endif
			}
			
			auto &setScanMode(ScanMode mode)
			{
				this->m_mode = mode;
				return *this;
			}
			
			auto &setStartValue(T initial)
			{
				this->m_initial = initial;
				return *this;
			}

			// Where the instance and its user functions are defined (for the tracer)
			void traceDefinition(tracing::Definition &definition) const override { definition.template describe<ScanFunc>(); }

			
			void traceParameters(tracing::Parameters &parameters) const override
			{
				if (this->m_mode == ScanMode::Exclusive)     // inclusive is the default
					parameters.add("mode", to_string(this->m_mode));
				parameters.addNumber("start_value", this->m_initial);
			}

			template<typename... Args>
			void tune(Args&&... args)
			{
				tuner::tune(*this, std::forward<Args>(args)...);
			}
			
		private:
			CUDAScan m_cuda_scan_kernel;
			CUDAScanUpdate m_cuda_scan_update_kernel;
			CUDAScanAdd m_cuda_scan_add_kernel;
			
			ScanMode m_mode {ScanMode::Inclusive};
			
			// Default initial value is a default-initialized value
			T m_initial {};

#ifdef SKEPU_METAL
			// block scans and totals of the levels, in device memory that is not a container
			metal::SharedBuffer m_metal_scratch;
#endif
			
		public:
			
			template<typename Iterator, typename In>
			Iterator operator()(Iterator res, Iterator res_end, In&& arg)
			{
				this->backendDispatch(res_end - res, res, arg.begin());
				return res;
			}
			
			template<template<class> class Container, typename In>
			Container<T>& operator()(Container<T>& res, In&& arg)
			{
				this->backendDispatch(res.size(), res.begin(), arg.begin());
				return res;
			}
			
		private:
			template<typename OutIterator, typename InIterator>
			void backendDispatch(size_t size, OutIterator res, InIterator arg)
			{
			//	assert(this->m_execPlan != NULL && this->m_execPlan->isCalibrated());
				
				if (arg.size() < size)
					SKEPU_ERROR("Map: Non-matching container sizes");
				
#ifdef SKEPU_METAL
				if constexpr (!metal::has_kernel<CLKernel>)
					this->m_metal_capable = this->metalNotCapable("no Metal kernel: unsupported user function");
				else if constexpr (!(metal::is_container_iterator<OutIterator>::value && metal::is_container_iterator<InIterator>::value))
					this->m_metal_capable = this->metalNotCapable("its containers are not vectors, matrices or tensors");
				else
					this->m_metal_capable = this->template metalKernelBuilds<metal::kernel_of_t<CLKernel>, 2>();
#endif
				this->selectBackend(size);
				
				switch (this->m_selected_spec->activateBackend())
				{
				case Backend::Type::Metal:
#ifdef SKEPU_METAL
					this->MTL(size, res, arg, this->m_mode, this->m_initial);
					break;
#endif
				case Backend::Type::Hybrid:
#ifdef SKEPU_HYBRID
					this->Hybrid(size, res, arg, this->m_mode, this->m_initial);
					break;
#endif
				case Backend::Type::CUDA:
#ifdef SKEPU_CUDA
					this->CU(size, res, arg, this->m_mode, this->m_initial);
					break;
#endif
				case Backend::Type::OpenCL:
#ifdef SKEPU_OPENCL
					this->CL(size, res, arg, this->m_mode, this->m_initial);
					break;
#endif
				case Backend::Type::OpenMP:
#ifdef SKEPU_OPENMP
					this->OMP(size, res, arg, this->m_mode, this->m_initial);
					break;
#endif
				default:
					this->CPU(size, res, arg, this->m_mode, this->m_initial);
					break;
				}
			}
			
			
			template<typename OutIterator, typename InIterator>
			void CPU(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);

#ifdef SKEPU_METAL
			template<typename OutIterator, typename InIterator>
			void MTL(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
#endif
			
			
#ifdef SKEPU_OPENMP
			template<typename OutIterator, typename InIterator>
			void OMP(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
			
#endif

#ifdef SKEPU_CUDA
			template<typename OutIterator, typename InIterator>
			void CU(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
		
			template<typename OutIterator, typename InIterator>
			void scanSingleThread_CU(size_t deviceID, size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
			
			template<typename OutIterator, typename InIterator>
			void scanMulti_CU(size_t numDevices, size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
				
			T scanLargeVectorRecursively_CU(size_t deviceID, DeviceMemPointer_CU<T>* input, DeviceMemPointer_CU<T>* output, const std::vector<DeviceMemPointer_CU<T>*>& blockSums, size_t numElements, ScanMode mode, T init, size_t level = 0);
			
			T scanLargeVectorRecursivelyM_CU(DeviceMemPointer_CU<T>* input, DeviceMemPointer_CU<T>* output, const std::vector<DeviceMemPointer_CU<T>*>& blockSums, size_t numElements, ScanMode mode, T init, Device_CU* device, size_t level = 0);
			
#endif
		
#ifdef SKEPU_OPENCL
			template<typename OutIterator, typename InIterator>
			void CL(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
			
			void scanLargeVectorRecursively_CL(DeviceMemPointer_CL<T>* res, size_t deviceID, DeviceMemPointer_CL<T>* input, DeviceMemPointer_CL<T>* output,
				const std::vector<DeviceMemPointer_CL<T>*>& blockSums, size_t numElements, ScanMode mode, T initial, size_t level = 0);
			
			template<typename OutIterator, typename InIterator>
			void scanSingle_CL(size_t deviceID, size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
			
			template<typename OutIterator, typename InIterator>
			void scanNumDevices_CL(size_t numDevices, size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
			
#endif
			
#ifdef SKEPU_HYBRID
			template<typename OutIterator, typename InIterator>
			void Hybrid(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial);
			
# ifdef SKEPU_CUDA
			template<typename OutIterator>
			void scanAddGPU_CU(size_t numDevices, size_t size, OutIterator res, T value);
#endif // SKEPU_HYBRID && SKEPU_CUDA
			
# ifdef SKEPU_OPENCL
			template<typename OutIterator>
			void scanAddGPU_CL(size_t numDevices, size_t size, OutIterator res, T value);
#endif // SKEPU_HYBRID && SKEPU_OPENCL
			
#endif // SKEPU_HYBRID
		
		}; // class Scan
	} // namespace backend

} // namespace skepu


#include "impl/scan/scan_cpu.inl"
#include "impl/scan/scan_omp.inl"
#include "impl/scan/scan_cl.inl"
#include "impl/scan/scan_cu.inl"
#include "impl/scan/scan_hy.inl"
#include "impl/scan/scan_mtl.inl"

#endif
