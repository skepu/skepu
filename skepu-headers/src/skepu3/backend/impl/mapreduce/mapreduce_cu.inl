/*! \file mapreduce_cu.inl
 *  \brief Contains the definitions of CUDA specific member functions for the MapReduce skeleton.
 */

#ifdef SKEPU_CUDA

#include <cuda.h>

#include "../../reduce_helpers.h"


namespace skepu
{
	namespace backend
	{
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs> 
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceSingleThread_CU(size_t deviceID, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CU(trace_handle);
			Ret startValue = res;
			// Setup parameters
			Device_CU *device = this->m_environment->m_devices_CU[deviceID];
			auto eArgs  = std::forward_as_tuple(get<EI>(std::forward<CallArgs>(args)...)...);
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			auto scArgs = std::forward_as_tuple(get<CI>(std::forward<CallArgs>(args)...)...);
			static constexpr auto proxy_tags = typename MapFunc::ProxyTags{};
			
			// Number of threads per block, taken from NVIDIA source
			size_t numBlocks, numThreads;
			std::tie(numThreads, numBlocks) = getNumBlocksAndThreads(size, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads());
			
			auto elwiseMemP = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst(std::get<EI>(eArgs).getAddress() + startIdx), size * abs(this->m_strides[EI]), deviceID, AccessMode::Read)...);
			auto anyMemP    = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(deviceID, MapFunc::anyAccessMode[AI-arity], std::get<AI-arity>(proxy_tags), Index1D{0})...);
			
			// Create the output memory
			DeviceMemPointer_CU<Ret> outMemP(&res, numBlocks, device, "Internal (reduce-temp)");
			Ret *d_odata = outMemP.getDeviceDataPointer();
			
			// PRNG support
			size_t prng_threads = std::min<size_t>(size, numBlocks * numThreads);
			auto random = this->template prepareRandom_CU<MapFunc::randomCount>(size, prng_threads);
			auto randomMemP = random.updateDevice_CU(random.getAddress(), prng_threads, deviceID, AccessMode::ReadWrite);
			
			// First map and reduce all elements blockwise so that each block produces one element. After this the mapping is complete
			const size_t sharedMemSize = (numThreads <= 32) ? 2 * numThreads * sizeof(Ret) : numThreads * sizeof(Ret);
			
			SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce: numBlocks = " << numBlocks << ", numThreads = " << numThreads);
			
#ifdef USE_PINNED_MEMORY
			this->m_cuda_kernel<<<numBlocks, numThreads, sharedMemSize, device->m_streams[0]>>>
#else
			this->m_cuda_kernel<<<numBlocks, numThreads, sharedMemSize>>>
#endif
			(
				d_odata,
				randomMemP->getDeviceDataPointer(),
				std::get<EI>(elwiseMemP)->getDeviceDataPointer()...,
				std::get<AI-arity>(anyMemP).second...,
				std::get<CI-arity-anyArity>(scArgs)...,
				(arity == 0) ? this->default_size_j : elwise_j(eArgs), (arity == 0) ? this->default_size_k : elwise_k(eArgs), (arity == 0) ? this->default_size_l : elwise_l(eArgs),
				size, startIdx, this->m_strides
			);
			
#ifdef USE_PINNED_MEMORY
			ReducePartialResultsOnDevice(numBlocks, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads(), d_odata, device->m_streams[0],
				[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel_WithStream(this->m_cuda_reduce_kernel, s, t, b, in, out, device->m_streams[0]); });
#else
			ReducePartialResultsOnDevice(numBlocks, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads(), d_odata, 0,
				[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel(this->m_cuda_reduce_kernel, s, t, b, in, out); });
#endif
			
			// Make sure the data is marked as changed by the device
			SKEPU_EXPAND(std::get<AI-arity>(anyMemP).first->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
			
			// Copy back result
			outMemP.changeDeviceData();
			outMemP.copyDeviceToHost(1);
			
			SKEPU_TRACE_DEVICE_END_CU(trace_handle, deviceID);
			auto scalar_result = scalar_wrapper_t<typename MapFunc::Ret>(ReduceFunc::CPU(res, startValue));
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(scalar_result),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>());
			return scalar_result;
		}
		
		
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs> 
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceMultiStream_CU(size_t deviceID, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CU(trace_handle);
			SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(deviceID));
			
			// Setup parameters
			Device_CU *device = this->m_environment->m_devices_CU[deviceID];
			const size_t numKernels = std::min<size_t>(device->getNoConcurrentKernels(), size);
			const size_t numElemPerSlice = size / numKernels;
			const size_t rest = size % numKernels;
			
			auto eArgs  = std::forward_as_tuple(get<EI>(std::forward<CallArgs>(args)...)...);
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			auto scArgs = std::forward_as_tuple(get<CI>(std::forward<CallArgs>(args)...)...);
			static constexpr auto proxy_tags = typename MapFunc::ProxyTags{};
			
			Ret result[numKernels];
			typename to_device_pointer_cu<decltype(eArgs)>::type elwiseMemP[numKernels];
			typename to_proxy_cu<typename MapFunc::ProxyTags, decltype(aArgs)>::type             anyMemP[numKernels];
			DeviceMemPointer_CU<Ret>* outMemP[numKernels];
			
			size_t numBlocks[numKernels];
			size_t numThreads[numKernels];
			
			// First create CUDA memory if not created already.
			for (size_t i = 0; i < numKernels; ++i)
			{
				const size_t numElem = numElemPerSlice + ((i == numKernels-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				std::tie(numThreads[i], numBlocks[i]) = getNumBlocksAndThreads(numElem, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads());
				
				SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce: Kernel " << i << ", numElem = " << numElem << ", numBlocks = " << numBlocks[i] << ", numThreads = " << numThreads[i]);
				
				elwiseMemP[i] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst(std::get<EI>(eArgs).getAddress() + baseIndex), numElem * abs(this->m_strides[EI]), deviceID, AccessMode::None, false, i)...);
				anyMemP[i]    = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(deviceID, AccessMode::None, std::get<AI-arity>(proxy_tags), Index1D{i})...);
				outMemP[i] = new DeviceMemPointer_CU<Ret>(&result[i], numBlocks[i], m_environment->m_devices_CU.at(deviceID), "Internal (reduce-temp)");
			}

			// Breadth-first memory transfers and kernel executions
			// First input memory transfer
			for (size_t i = 0; i < numKernels; ++i)
			{
				const size_t numElem = numElemPerSlice + ((i == numKernels-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
			
				elwiseMemP[i] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst(std::get<EI>(eArgs).getAddress() + baseIndex), numElem * abs(this->m_strides[EI]), deviceID, AccessMode::Read, false, i)...);
				anyMemP[i] = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(deviceID, MapFunc::anyAccessMode[AI-arity], std::get<AI-arity>(proxy_tags), Index1D{i})...);
			}

			// Kernel executions
			for (size_t i = 0; i < numKernels; ++i)
			{
				const size_t numElem = numElemPerSlice + ((i == numKernels-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				const size_t sharedMemSize = (numThreads[i] <= 32) ? 2 * numThreads[i] * sizeof(Ret) : numThreads[i] * sizeof(Ret);
				Ret *deviceOutMemP = outMemP[i]->getDeviceDataPointer();
				
				// PRNG support
				size_t prng_threads = std::min<size_t>(size, numBlocks[i] * numThreads[i]);
				auto random = this->template prepareRandom_CU<MapFunc::randomCount>(size, prng_threads);
				auto randomMemP = random.updateDevice_CU(random.getAddress(), prng_threads, deviceID, AccessMode::ReadWrite);

#ifdef USE_PINNED_MEMORY
				this->m_cuda_kernel<<<numBlocks[i], numThreads[i], sharedMemSize, device->m_streams[i]>>>
#else
				this->m_cuda_kernel<<<numBlocks[i], numThreads[i], sharedMemSize>>>
#endif
				(
					deviceOutMemP,
					randomMemP->getDeviceDataPointer(),
					std::get<EI>(elwiseMemP[i])->getDeviceDataPointer()...,
					std::get<AI-arity>(anyMemP[i]).second...,
					std::get<CI-arity-anyArity>(scArgs)...,
					(arity == 0) ? this->default_size_j : elwise_j(eArgs), (arity == 0) ? this->default_size_k : elwise_k(eArgs), (arity == 0) ? this->default_size_l : elwise_l(eArgs),
					numElem, baseIndex, this->m_strides
				);
				
#ifdef USE_PINNED_MEMORY
				ReducePartialResultsOnDevice(numBlocks[i], this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads(), deviceOutMemP, stream,
					[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel_WithStream(m_cuda_reduce_kernel, s, t, b, in, out, stream); });
#else
				ReducePartialResultsOnDevice(numBlocks[i], this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads(), deviceOutMemP, 0,
					[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel(m_cuda_reduce_kernel, s, t, b, in, out); });
#endif
				
				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<AI-arity>(anyMemP[i]).first->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
				
				//Copy back result
				outMemP[i]->changeDeviceData();
			}
			
			// Joins the threads and reduces the results on the CPU, yielding the total result.
			for (size_t i = 0; i < numKernels; ++i)
			{
				outMemP[i]->copyDeviceToHost(1);
				res = ReduceFunc::CPU(res, result[i]);
				delete outMemP[i];
			}
			
			SKEPU_TRACE_DEVICE_END_CU(trace_handle, deviceID);
			auto scalar_result = scalar_wrapper_t<typename MapFunc::Ret>(res);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(scalar_result),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>());
			return scalar_result;
		}
		
		
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs> 
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceMultiStreamMultiGPU_CU(size_t useNumGPU, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CU(trace_handle);
#ifdef USE_PINNED_MEMORY
			const size_t numElemPerDevice = size / useNumGPU;
			const size_t deviceRest = size % useNumGPU;
			size_t numKernels[SKEPU_MAX_GPU_DEVICES];
			size_t numElemPerStream[SKEPU_MAX_GPU_DEVICES];
			size_t streamRest[SKEPU_MAX_GPU_DEVICES];
			size_t maxKernels = 0;
			
			auto eArgs  = std::forward_as_tuple(get<EI>(std::forward<CallArgs>(args)...)...);
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			auto scArgs = std::forward_as_tuple(get<CI>(std::forward<CallArgs>(args)...)...);
			static constexpr auto proxy_tags = typename MapFunc::ProxyTags{};
			
			for (size_t i = 0; i < useNumGPU; ++i)
			{
				Device_CU *device = this->m_environment->m_devices_CU[i];
				SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(i));
				numKernels[i] = std::min<size_t>(device->getNoConcurrentKernels(), numElemPerDevice);
				maxKernels = std::max(maxKernels, numKernels[i]);
				
				size_t temp = numElemPerDevice + ((i == useNumGPU-1) ? deviceRest : 0);
				numElemPerStream[i] = temp / numKernels[i];
				streamRest[i] = temp % numKernels[i];
			}
			
			Ret result[SKEPU_MAX_GPU_DEVICES][maxKernels];
			typename to_device_pointer_cu<decltype(eArgs)>::type elwiseMemP[SKEPU_MAX_GPU_DEVICES][maxKernels];
			typename to_proxy_cu<typename MapFunc::ProxyTags, decltype(aArgs)>::type anyMemP[SKEPU_MAX_GPU_DEVICES][maxKernels];
			DeviceMemPointer_CU<Ret>* outMemP[SKEPU_MAX_GPU_DEVICES][maxKernels];
			
			size_t numBlocks[SKEPU_MAX_GPU_DEVICES][maxKernels];
			size_t numThreads[SKEPU_MAX_GPU_DEVICES][maxKernels];
			
			// First create CUDA memory if not created already.
			for (int i = 0; i < useNumGPU; ++i)
			{
				SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(i));
				for (int j = 0; j < numKernels[i]; ++j)
				{
					const size_t numElem = numElemPerStream[i] + ((j == numKernels[i]-1) ? streamRest[i] : 0);
					const size_t baseIndex = startIdx + i * numElemPerDevice + j * numElemPerStream[i];
					std::tie(numThreads[i][j], numBlocks[i][j]) = getNumBlocksAndThreads(numElem, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads());
					
					SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce: Device " << i << ", kernel = " << j << "numElem = " << numElem << ", numBlocks = " << numBlocks[i][j] << ", numThreads = " << numThreads[i][j]);
					
					elwiseMemP[i][j] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst((std::get<EI>(eArgs) + baseIndex).getAddress()), numElem * abs(this->m_strides[EI]), i, AccessMode::None, false, j)...);
					anyMemP[i][j] = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(i, AccessMode::None, , std::get<AI-arity>(proxy_tags), Index1D{j})...);
					outMemP[i][j] = new DeviceMemPointer_CU<Ret>(&result[i][j], numBlocks[i][j], m_environment->m_devices_CU.at(i), "Internal (reduce-temp)");
				}
			}
			
			// First input memory transfer
			for (size_t i = 0; i < useNumGPU; ++i)
			{
				SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(i));
				for (size_t j = 0; j < numKernels[i]; ++j)
				{
					const size_t numElem = numElemPerStream[i] + ((j == numKernels[i]-1) ? streamRest[i] : 0);
					const size_t baseIndex = startIdx + i * numElemPerDevice + j * numElemPerStream[i];
					
					elwiseMemP[i][j] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst((std::get<EI>(eArgs) + baseIndex).getAddress()), numElem * abs(this->m_strides[EI]), i, AccessMode::Read, false, j)...);
					anyMemP[i][j]    = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(i, MapFunc::anyAccessMode[AI-arity], std::get<AI-arity>(proxy_tags), Index1D{j})...);
				}
			}
			
			// Kernel executions
			for (size_t i = 0; i < useNumGPU; ++i)
			{
				SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(i));
				for (size_t j = 0; j < numKernels[i]; ++j)
				{
					const size_t numElem = numElemPerStream[i] + ((j == numKernels[i]-1) ? streamRest[i] : 0);
					const size_t baseIndex = startIdx + i * numElemPerDevice + j * numElemPerStream[i];
					const size_t sharedMemSize = (numThreads[i][j] <= 32) ? 2 * numThreads[i][j] * sizeof(Ret) : numThreads[i][j] * sizeof(Ret);
					Ret *deviceOutMemP = outMemP[i][j]->getDeviceDataPointer();
					
					// PRNG support
					size_t prng_threads = std::min<size_t>(size, numBlocks * numThreads);
					auto random = this->template prepareRandom_CU<MapFunc::randomCount>(size, prng_threads);
					auto randomMemP = random.updateDevice_CU(random.getAddress(), prng_threads, i, AccessMode::ReadWrite);
					
					this->m_cuda_kernel<<<numBlocks[i][j], numThreads[i][j], sharedMemSize, this->m_environment->m_devices_CU[i]->m_streams[j]>>>
					(
						deviceOutMemP,
						randomMemP->getDeviceDataPointer(),
						std::get<EI>(elwiseMemP[i][j])->getDeviceDataPointer()...,
						std::get<AI-arity>(anyMemP[i][j]).second...,
						std::get<CI-arity-anyArity>(scArgs)...,
						(arity == 0) ? this->default_size_j : elwise_j(eArgs), (arity == 0) ? this->default_size_k : elwise_k(eArgs), (arity == 0) ? this->default_size_l : elwise_l(eArgs),
						numElem, baseIndex, this->m_strides
					);
					
					ReducePartialResultsOnDevice(numBlocks[i][j], maxBlocks, maxThreads, deviceOutMemP, stream,
						[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel_WithStream(m_cuda_reduce_kernel, s, t, b, in, out, stream); });
					
					// Make sure the data is marked as changed by the device
					SKEPU_EXPAND(std::get<AI-arity>(anyMemP[i][j]).second->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
					
					// Copy back result
					outMemP[i][j]->changeDeviceData();
				}
			}
			
			// Joins the threads and reduces the results on the CPU, yielding the total result.
			for (size_t i = 0; i < useNumGPU; ++i)
			{
				for (size_t j = 0; j < numKernels[i]; ++j)
				{
					outMemP[i][j]->copyDeviceToHost(1);
					res = ReduceFunc::CPU(res, result[i][j]);
					delete outMemP[i][j];
				}
			}
#endif
			for (size_t d = 0; d < useNumGPU; ++d) { SKEPU_TRACE_DEVICE_END_CU(trace_handle, (int)d); }
			auto scalar_result = scalar_wrapper_t<typename MapFunc::Ret>(res);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(scalar_result),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>());
			return scalar_result;
		}
		
		
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs> 
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceSingleThreadMultiGPU_CU(size_t numDevices, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CU(trace_handle);
			// Divide elements among participating devices
			const size_t numElemPerSlice = size / numDevices;
			const size_t rest = size % numDevices;
			
			auto eArgs  = std::forward_as_tuple(get<EI>(std::forward<CallArgs>(args)...)...);
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			auto scArgs = std::forward_as_tuple(get<CI>(std::forward<CallArgs>(args)...)...);
			static constexpr auto proxy_tags = typename MapFunc::ProxyTags{};
			
			typename to_device_pointer_cu<decltype(eArgs)>::type elwiseMemP[SKEPU_MAX_GPU_DEVICES];
			typename to_proxy_cu<typename MapFunc::ProxyTags, decltype(aArgs)>::type anyMemP[SKEPU_MAX_GPU_DEVICES];
			
			Ret result[SKEPU_MAX_GPU_DEVICES];
			DeviceMemPointer_CU<Ret>* outMemP[SKEPU_MAX_GPU_DEVICES];
			
			// Setup parameters
			size_t numThreads[SKEPU_MAX_GPU_DEVICES];
			size_t numBlocks[SKEPU_MAX_GPU_DEVICES];
			
			// First create CUDA memory if not created already.
			for (size_t i = 0; i < numDevices; ++i)
			{
				const size_t numElem = numElemPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				std::tie(numThreads[i], numBlocks[i]) = getNumBlocksAndThreads(numElem, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads());
				
				SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce: device " << i << ", numElem = " << numElem << ", numBlocks = " << numBlocks[i] << ", numThreads = " << numThreads[i]);
				
				elwiseMemP[i] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst((std::get<EI>(eArgs) + baseIndex).getAddress()), numElem * abs(this->m_strides[EI]), i, AccessMode::None)...);
				anyMemP[i]    = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(i, AccessMode::None, std::get<AI-arity>(proxy_tags), Index1D{i})...);
				outMemP[i] = new DeviceMemPointer_CU<Ret>(&result[i], numBlocks[i], this->m_environment->m_devices_CU[i], "Internal (reduce-temp)");
			}
			
			// Fill out argument struct with right information and start threads.
			for (size_t i = 0; i < numDevices; ++i)
			{
				SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(i));
				const size_t numElem = numElemPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				const size_t sharedMemSize = (numThreads[i] <= 32) ? 2 * numThreads[i] * sizeof(Ret) : numThreads[i] * sizeof(Ret);
				Ret *deviceOutMemP = outMemP[i]->getDeviceDataPointer();
				
				// PRNG support
				size_t prng_threads = std::min<size_t>(size, numBlocks[i] * numThreads[i]);
				auto random = this->template prepareRandom_CU<MapFunc::randomCount>(size, prng_threads);
				auto randomMemP = random.updateDevice_CU(random.getAddress(), prng_threads, i, AccessMode::ReadWrite);
				
				// Copies the elements to the device
				elwiseMemP[i] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst((std::get<EI>(eArgs) + baseIndex).getAddress()), numElem * abs(this->m_strides[EI]), i, AccessMode::Read)...);
				anyMemP[i] = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(i, MapFunc::anyAccessMode[AI-arity], std::get<AI-arity>(proxy_tags), Index1D{i})...);
				
				// First map and reduce all elements blockwise so that each block produces one element. After this the mapping is complete
#ifdef USE_PINNED_MEMORY
				this->m_cuda_kernel<<<numBlocks[i], numThreads[i], sharedMemSize, this->m_environment->m_devices_CU.at(i)->m_streams[0]>>>
#else
				this->m_cuda_kernel<<<numBlocks[i], numThreads[i], sharedMemSize>>>
#endif
				(
					deviceOutMemP,
					randomMemP->getDeviceDataPointer(),
					std::get<EI>(elwiseMemP[i])->getDeviceDataPointer()...,
					std::get<AI-arity>(anyMemP[i]).second...,
					std::get<CI-arity-anyArity>(scArgs)...,
					(arity == 0) ? this->default_size_j : elwise_j(eArgs), (arity == 0) ? this->default_size_k : elwise_k(eArgs), (arity == 0) ? this->default_size_l : elwise_l(eArgs),
					numElem, baseIndex, this->m_strides
				);
				
#ifdef USE_PINNED_MEMORY
				ReducePartialResultsOnDevice(numBlocks[i], this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads(), deviceOutMemP, stream,
					[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel_WithStream(m_cuda_reduce_kernel, s, t, b, in, out, stream); });
#else
				ReducePartialResultsOnDevice(numBlocks[i], this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads(), deviceOutMemP, 0,
					[&](size_t s, size_t t, size_t b, Ret *in, Ret *out) { CallReduceKernel(m_cuda_reduce_kernel, s, t, b, in, out); });
#endif
				
				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<AI-arity>(anyMemP[i]).first->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
				outMemP[i]->changeDeviceData();
			}
			
			// Joins the threads and reduces the results on the CPU, yielding the total result.
			for (size_t i = 0; i < numDevices; ++i)
			{
				outMemP[i]->copyDeviceToHost(1);
				res = ReduceFunc::CPU(res, result[i]);
				delete outMemP[i];
			}
			
			SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(m_environment->m_best_cuda_device_id));
		
			for (size_t d = 0; d < numDevices; ++d) { SKEPU_TRACE_DEVICE_END_CU(trace_handle, (int)d); }
			auto scalar_result = scalar_wrapper_t<typename MapFunc::Ret>(res);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(scalar_result),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>());
			return scalar_result;
		}
		
		
		// Each value that the map function returns has its own partial results on the device, from the kernel (one for each block) and from the second kernel (in
		// place, one block). The kernel keeps an array of shared memory for each value, one after the other in the same buffer.
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceMultipleValues_CU(size_t firstDevice, size_t numDevices, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CU(trace_handle);
			const size_t numElemPerSlice = size / numDevices;
			const size_t rest = size % numDevices;
			
			auto eArgs  = std::forward_as_tuple(get<EI>(std::forward<CallArgs>(args)...)...);
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			auto scArgs = std::forward_as_tuple(get<CI>(std::forward<CallArgs>(args)...)...);
			static constexpr auto proxy_tags = typename MapFunc::ProxyTags{};
			
			typename to_device_pointer_cu<decltype(eArgs)>::type elwiseMemP[SKEPU_MAX_GPU_DEVICES];
			typename to_proxy_cu<typename MapFunc::ProxyTags, decltype(aArgs)>::type anyMemP[SKEPU_MAX_GPU_DEVICES];
			
			Ret result[SKEPU_MAX_GPU_DEVICES];
			std::tuple<DeviceMemPointer_CU<typename return_type_index<Ret, OI>::type>*...> outMemP[SKEPU_MAX_GPU_DEVICES];
			size_t numThreads[SKEPU_MAX_GPU_DEVICES];
			size_t numBlocks[SKEPU_MAX_GPU_DEVICES];
			
			// The shared memory of threads threads: an array for each value, each aligned as the kernel does
			auto sharedMemSize = [](size_t threads)
			{
				size_t bytes = 0;
				SKEPU_EXPAND(bytes = (bytes + alignof(typename return_type_index<Ret, OI>::type) - 1) / alignof(typename return_type_index<Ret, OI>::type)
					* alignof(typename return_type_index<Ret, OI>::type) + sizeof(typename return_type_index<Ret, OI>::type) * threads);
				return bytes;
			};
			
			for (size_t i = 0; i < numDevices; ++i)
			{
				const size_t device = firstDevice + i;
				const size_t numElem = numElemPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				std::tie(numThreads[i], numBlocks[i]) = getNumBlocksAndThreads(numElem, this->m_selected_spec->GPUBlocks(), this->m_selected_spec->GPUThreads());
				
				SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce (several values): device " << device << ", numElem = " << numElem << ", numBlocks = " << numBlocks[i] << ", numThreads = " << numThreads[i]);
				
				elwiseMemP[i] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst(std::get<EI>(eArgs).getAddress() + baseIndex), numElem * abs(this->m_strides[EI]), device, AccessMode::None)...);
				anyMemP[i]    = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(device, AccessMode::None, std::get<AI-arity>(proxy_tags), Index1D{i})...);
				outMemP[i] = std::make_tuple(new DeviceMemPointer_CU<typename return_type_index<Ret, OI>::type>(&get_or_return<OI>(result[i]), numBlocks[i], this->m_environment->m_devices_CU[device], "Internal (reduce-temp)")...);
			}
			
			for (size_t i = 0; i < numDevices; ++i)
			{
				const size_t device = firstDevice + i;
				SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(device));
				const size_t numElem = numElemPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				
				size_t prng_threads = std::min<size_t>(size, numBlocks[i] * numThreads[i]);
				auto random = this->template prepareRandom_CU<MapFunc::randomCount>(size, prng_threads);
				auto randomMemP = random.updateDevice_CU(random.getAddress(), prng_threads, device, AccessMode::ReadWrite);
				
				elwiseMemP[i] = std::make_tuple(std::get<EI>(eArgs).getParent().updateDevice_CU(cuda_unconst(std::get<EI>(eArgs).getAddress() + baseIndex), numElem * abs(this->m_strides[EI]), device, AccessMode::Read)...);
				anyMemP[i] = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(device, MapFunc::anyAccessMode[AI-arity], std::get<AI-arity>(proxy_tags), Index1D{i})...);
				
				this->m_cuda_kernel<<<numBlocks[i], numThreads[i], sharedMemSize(numThreads[i])>>>
				(
					std::get<OI>(outMemP[i])->getDeviceDataPointer()...,
					randomMemP->getDeviceDataPointer(),
					std::get<EI>(elwiseMemP[i])->getDeviceDataPointer()...,
					std::get<AI-arity>(anyMemP[i]).second...,
					std::get<CI-arity-anyArity>(scArgs)...,
					(arity == 0) ? this->default_size_j : elwise_j(eArgs), (arity == 0) ? this->default_size_k : elwise_k(eArgs), (arity == 0) ? this->default_size_l : elwise_l(eArgs),
					numElem, baseIndex, this->m_strides
				);
				
				// The partial results of the blocks, to one: a block, with as many threads as the partial results (a power of two, as the kernel needs)
				const size_t reduceThreads = nextPow2(std::min<size_t>(numBlocks[i], this->m_selected_spec->GPUThreads()));
				this->m_cuda_reduce_kernel<<<1, reduceThreads, sharedMemSize(reduceThreads)>>>(std::get<OI>(outMemP[i])->getDeviceDataPointer()..., numBlocks[i]);
				
				SKEPU_EXPAND(std::get<AI-arity>(anyMemP[i]).first->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
				SKEPU_EXPAND(std::get<OI>(outMemP[i])->changeDeviceData());
			}
			
			// The results of the devices are reduced on the host, from the start value
			for (size_t i = 0; i < numDevices; ++i)
			{
				SKEPU_EXPAND(std::get<OI>(outMemP[i])->copyDeviceToHost(1));
				SKEPU_EXPAND(delete std::get<OI>(outMemP[i]));
				if (i == 0 && !this->m_apply_start)
					res = result[0];
				else
					SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::CPU(get_or_return<OI>(res), get_or_return<OI>(result[i])));
			}
			
			SKEPU_CHECK_CUDA_ERROR(cudaSetDevice(this->m_environment->m_best_cuda_device_id));
			
			for (size_t d = 0; d < numDevices; ++d) { SKEPU_TRACE_DEVICE_END_CU(trace_handle, (int)(firstDevice + d)); }
			auto scalar_result = scalar_wrapper_t<typename MapFunc::Ret>(res);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(scalar_result),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>());
			return scalar_result;
		}
		
		
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs> 
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::CUDA(size_t startIdx, size_t size, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, Ret &res, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce: size = " << size << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			const size_t numDevices = std::min(this->m_selected_spec->devices(), this->m_environment->m_devices_CU.size());
			if constexpr (sliceArity > 0)
				if (numDevices > 1)
					SKEPU_ERROR("MapReduce over slices does not work on multiple CUDA devices yet; use one device");
			
			// the first member of the return type is not the return type itself if the map function returns several values
			if constexpr (!std::is_same<typename return_type_index<Ret, 0>::type, Ret>::value)
			{
				const bool onlyBest = numDevices <= 1;
				return mapReduceMultipleValues_CU(onlyBest ? this->m_environment->m_best_cuda_device_id : 0, onlyBest ? 1 : numDevices, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);
			}
			else
			{
			
#ifndef SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			
			if (numDevices <= 1)
			{
#ifdef USE_PINNED_MEMORY
				
				//Checks whether or not the GPU supports MemoryTransfer/KernelExec overlapping, if not call mapReduceSingleThread function
				if (this->m_environment->m_devices_CU.at(this->m_environment->m_best_cuda_device_id)->isOverlapSupported())
					return mapReduceMultiStream_CU(this->m_environment->m_best_cuda_device_id, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);
				
#endif
				return mapReduceSingleThread_CU(this->m_environment->m_best_cuda_device_id, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);
			}
			
#endif // SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			
#ifdef USE_PINNED_MEMORY
			
			// if pinned memory is used but the device does not support overlap the function continues with the previous implementation.
			// if the multistream version is being used the function will exit at this point.
			if (this->m_environment->supportsCUDAOverlap())
				return mapReduceMultiStreamMultiGPU_CU(numDevices, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);
			
#endif
			return mapReduceSingleThreadMultiGPU_CU(numDevices, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);
			}
		}
		// The reduction over the slices into the output (a partial reduction): a thread for each (element of the output, chunk of the slices) adds up its chunk,
		// and a second kernel adds up the chunks of each element, with the start value
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::PartialCUDA(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			if constexpr (std::is_same<CUDAPartialKernels, bool>::value)
			{
				SKEPU_ERROR("MapReduce over slices into containers: the program was not built with the kernels for it (this user function uses random numbers)");
			}
			else
			{
			const size_t numDevices = std::min(this->m_selected_spec->devices(), this->m_environment->m_devices_CU.size());
			if (numDevices > 1)
				SKEPU_ERROR("MapReduce over slices does not work on multiple CUDA devices yet; use one device");
			const size_t deviceID = this->m_environment->m_best_cuda_device_id;
			Device_CU *device = this->m_environment->m_devices_CU[deviceID];
			static constexpr auto proxy_tags = typename MapFunc::ProxyTags{};
			auto aArgs = std::forward_as_tuple(get<AI + outArity>(std::forward<CallArgs>(args)...)...);

			// Many threads for few elements: about 65536 threads, at least 256 and at most 4096 chunks
			const size_t chunks = std::max<size_t>(1, std::min(extent, std::clamp<size_t>(65536 / std::max<size_t>(total, 1), 256, 4096)));
			SKEPU_DEBUG_TEXT_LEVEL1("CUDA MapReduce into containers: " << total << " elements, " << extent << " slices each, " << chunks << " chunks");

			auto anyMemP = std::make_tuple(std::get<AI-arity>(aArgs).cudaProxy(deviceID, MapFunc::anyAccessMode[AI-arity], std::get<AI-arity>(proxy_tags), Index1D{0})...);
			auto outMemP = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).updateDevice_CU(get<OI>(std::forward<CallArgs>(args)...).getAddress(), total, deviceID, AccessMode::Write)...);

			// The partial results of each returned value, in host memory of their own
			// (arrays, not vectors: a vector of bool has no data())
			std::tuple<std::unique_ptr<PartialValue<OI>[]>...> backing{std::make_unique<PartialValue<OI>[]>(chunks * total)...};
			std::tuple<std::unique_ptr<DeviceMemPointer_CU<PartialValue<OI>>>...> partials{
				std::make_unique<DeviceMemPointer_CU<PartialValue<OI>>>(std::get<OI>(backing).get(), chunks * total, device, "Internal (reduce-temp)")...};

			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CU(trace_handle);
			const dim3 block(static_cast<unsigned>(std::min<size_t>(total, 64)), static_cast<unsigned>(std::min<size_t>(chunks, 4)));
			const dim3 grid(static_cast<unsigned>((total + block.x - 1) / block.x), static_cast<unsigned>((chunks + block.y - 1) / block.y));
			this->m_cuda_partial_kernels.partial<<<grid, block>>>(
				std::get<OI>(partials)->getDeviceDataPointer()...,
				std::get<AI-arity>(anyMemP).second...,
				get<CI + outArity>(std::forward<CallArgs>(args)...)...,
				std::get<1>(dims), std::get<2>(dims), std::get<3>(dims),
				total, extent, chunks, this->m_partial_origin
			);
			const unsigned combineThreads = static_cast<unsigned>(std::min<size_t>(total, 128));
			this->m_cuda_partial_kernels.combine<<<static_cast<unsigned>((total + combineThreads - 1) / combineThreads), combineThreads>>>(
				std::get<OI>(partials)->getDeviceDataPointer()...,
				std::get<OI>(outMemP)->getDeviceDataPointer()...,
				total, chunks, static_cast<int>(this->m_apply_start),
				get_or_return<OI>(this->m_start)...
			);
			SKEPU_CHECK_CUDA_ERROR(cudaGetLastError());

			SKEPU_EXPAND(std::get<AI-arity>(anyMemP).first->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
			SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			SKEPU_TRACE_DEVICE_END_CU(trace_handle, deviceID);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {total * extent},
				{get<OI>(std::forward<CallArgs>(args)...).getObjectID()...},
				{},
				{get<AI + outArity>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI + outArity>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);
			}
		}

	} // namespace backend
} // namespace skepu

#endif
