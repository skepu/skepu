/*! \file mapreduce_cl.inl
 *  \brief Contains the definitions of OpenCL specific member functions for the MapReduce skeleton.
 */

#ifdef SKEPU_OPENCL

namespace skepu
{
	namespace backend
	{
		template<size_t Varity, size_t Harity, typename MapPairsFunc, typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... VEI, size_t... HEI, size_t... AI, size_t... CI, typename... CallArgs> 
		void MapPairsReduce<Varity, Harity, MapPairsFunc, ReduceFunc, CUDAKernel, CLKernel>
		::mapPairsReduceNumDevices_CL(size_t numDevices, size_t startIdx, size_t Vsize, size_t Hsize, pack_indices<OI...>, pack_indices<VEI...>, pack_indices<HEI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			size_t majorSize = Vsize;
			size_t minorSize = Hsize;
			if (this->m_mode == ReduceMode::ColWise)
				std::swap(majorSize, minorSize);
			
			const size_t numRowsPerSlice = majorSize / numDevices;
			const size_t rest = majorSize % numDevices;
			
			for (size_t i = 0; i < numDevices; ++i)
			{
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t numElem = numRowsPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t baseIndex = /*startIdx +*/ i * numRowsPerSlice;
				
				size_t localVoffset = (this->m_mode == ReduceMode::RowWise) ? baseIndex : 0;
				size_t localVsize =   (this->m_mode == ReduceMode::RowWise) ? numElem   : Vsize;
				size_t localHoffset = (this->m_mode == ReduceMode::ColWise) ? baseIndex : 0;
				size_t localHsize =   (this->m_mode == ReduceMode::ColWise) ? numElem   : Hsize;
				
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + baseIndex + startIdx, numElem, device, false));
				SKEPU_EXPAND(get<VEI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<VEI>(std::forward<CallArgs>(args)...).getAddress() + localVoffset, localVsize, device, false));
				SKEPU_EXPAND(get<HEI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<HEI>(std::forward<CallArgs>(args)...).getAddress() + localHoffset, localHsize, device, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(), get<AI>(std::forward<CallArgs>(args)...).size(), device, false));
			}
			
			auto geometry = [&](size_t i)
			{
				const size_t numElem = numRowsPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t numThreads = std::min(this->m_selected_spec->GPUThreads(), closestPow2(minorSize));
				const size_t numBlocks = std::min(numElem, this->m_selected_spec->GPUBlocks()); // the kernel has a group for each row of the slice
				const size_t threads = std::min<size_t>(numElem * minorSize, numBlocks * minorSize); // FIX
				return std::make_tuple(numElem, numThreads, numBlocks, threads);
			};
			// the kernel gives each element its own stream, so there are as many substreams as elements
			auto random = this->template prepareDeviceSplit_CL<MapPairsFunc::randomCount>(numDevices, [&](size_t i)
			{
				const size_t elements = std::get<0>(geometry(i)) * minorSize;
				return std::make_pair(elements, elements);
			});
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			for (size_t i = 0; i < numDevices; ++i)
			{
				const auto [numElem, numThreads, numBlocks, threads] = geometry(i);
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t baseIndex = /*startIdx +*/ i * numRowsPerSlice;
				
				size_t localVoffset = (this->m_mode == ReduceMode::RowWise) ? baseIndex : 0;
				size_t localVsize =   (this->m_mode == ReduceMode::RowWise) ? numElem   : Vsize;
				size_t localHoffset = (this->m_mode == ReduceMode::ColWise) ? baseIndex : 0;
				size_t localHsize =   (this->m_mode == ReduceMode::ColWise) ? numElem   : Hsize;
				
				SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapPairsReduce: device " << i << ", numElem = " << 0 << ", numBlocks = " << numBlocks << ", numThreads = " << numThreads);
				
				// Copies the elements to the device
				auto outMemP     = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + baseIndex + startIdx, numElem, device, false)...);
				auto VelwiseMemP = std::make_tuple(get<VEI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<VEI>(std::forward<CallArgs>(args)...).getAddress() + localVoffset, localVsize, device, true)...);
				auto HelwiseMemP = std::make_tuple(get<HEI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<HEI>(std::forward<CallArgs>(args)...).getAddress() + localHoffset, localHsize, device, true)...);
				auto anyMemP = std::make_tuple(cl_helpers::randomAccessArg(get<AI>(std::forward<CallArgs>(args)...).getParent(), device, hasReadAccess(MapPairsFunc::anyAccessMode[AI-Varity-Harity-outArity]))...);
			
				CLKernel::mapPairsReduce(
					i, numThreads, numBlocks * numThreads,
					std::get<OI>(outMemP)...,
					random[i],
					std::get<VEI-outArity>(VelwiseMemP)...,
					std::get<HEI-Varity-outArity>(HelwiseMemP)...,
					std::get<AI-Varity-Harity-outArity>(anyMemP)...,
					get<CI>(std::forward<CallArgs>(args)...)...,
					numElem * minorSize,
					numElem, minorSize,
					baseIndex + startIdx,
					(this->m_mode == ReduceMode::ColWise) ? 1 : 0,
					this->m_row_origin,
					get_or_return<OI>(this->m_start)...,
					this->m_apply_start,
					sizeof(Ret) * numThreads * outArity
				);
				
				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<1>(std::get<AI-Varity-Harity-outArity>(anyMemP))->changeDeviceData(hasWriteAccess(MapPairsFunc::anyAccessMode[AI-Varity-Harity-outArity])));
				SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			}
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapPairsReduce", this, {Hsize, Vsize},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<VEI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...,
					get<HEI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapPairsFunc::randomCount>()
			);
		}
		
		
		template<size_t Varity, size_t Harity, typename MapPairsFunc, typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... VEI, size_t... HEI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapPairsReduce<Varity, Harity, MapPairsFunc, ReduceFunc, CUDAKernel, CLKernel>
		::CL(size_t startIdx, size_t Vsize, size_t Hsize, pack_indices<OI...> oi, pack_indices<VEI...> vei, pack_indices<HEI...> hei, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapPairsReduce: Vsize = " << Vsize << ", Hsize = " << Hsize << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			// the rows or columns are split: a device needs at least one
			const size_t outputs = this->m_mode == ReduceMode::RowWise ? Vsize : Hsize;
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, outputs)});
			
			// Same method is invoked no matter how many GPUs we use
			this->mapPairsReduceNumDevices_CL(numDevices, startIdx, Vsize, Hsize, oi, vei, hei, ai, ci, std::forward<CallArgs>(args)...);
		}
		
	} // end namespace backend
} // end namespace skepu

#endif
