/*! \file mapoverlap_4d_cl.inl
*  \brief Contains the definitions of OpenCL specific member functions for the MapOverlap4D skeleton.
 */

#ifdef SKEPU_OPENCL

namespace skepu
{
	namespace backend
	{

		/*!
		 *  Performs the 4D MapOverlap using a single OpenCL GPU.
		 *  The actual filter is specified in a user-function.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap4D<MapOverlapFunc, CUDAKernel, CLKernel>
		::mapOverlapSingleThread_CL(size_t deviceID, size_t row0, size_t out_rows, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			Device_CL *device = this->m_environment->m_devices_CL[deviceID];
			const size_t in_size_i  = arg.size_i();
			const size_t in_size_j  = arg.size_j();
			const size_t in_size_k  = arg.size_k();
			const size_t in_size_l  = arg.size_l();
			const size_t total_out_i = res.size_i();
			const size_t out_size_i = out_rows; // the rows of the output that this device computes, from row0
			const size_t out_size_j = res.size_j();
			const size_t out_size_k = res.size_k();
			const size_t out_size_l = res.size_l();
			
			// Mirror mode: only the rows of this slice that have the whole overlap are computed. For the random numbers they are numbered one after the other,
			// from the first computed row of the first device, and the numbers of the elements that are not computed are skipped after those of the last device.
			const size_t mirror_lo = std::max<size_t>(row0, this->m_overlap[0]);
			const size_t mirror_hi = std::min<size_t>(row0 + out_size_i, total_out_i > this->m_overlap[0] ? total_out_i - this->m_overlap[0] : 0);
			const size_t computed_rows = this->m_mirror_mode ? (mirror_hi > mirror_lo ? mirror_hi - mirror_lo : 0) : out_size_i;
			const size_t computed = computed_rows * (this->m_mirror_mode ? (out_size_j - 2 * this->m_overlap[1]) * (out_size_k - 2 * this->m_overlap[2]) * (out_size_l - 2 * this->m_overlap[3]) : out_size_j * out_size_k * out_size_l);
			const bool last_slice = row0 + out_size_i == total_out_i;
			const size_t skipped = this->m_mirror_mode ? total_out_i * (out_size_j * out_size_k * out_size_l) - (total_out_i - 2 * this->m_overlap[0]) * ((out_size_j - 2 * this->m_overlap[1]) * (out_size_k - 2 * this->m_overlap[2]) * (out_size_l - 2 * this->m_overlap[3])) : 0;
			if (computed == 0)
			{
				if (last_slice && skipped > 0)
					this->template skipRandom<MapOverlapFunc::randomCount>(skipped);
				return;
			}
			const size_t maxThreads = this->m_selected_spec->GPUThreads();
			
			const std::string name = this->isPool ? "MapPool" : "MapOverlap";
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int edge = static_cast<int>(this->m_edge);
			const T pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			auto elwiseMemP = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).updateDevice_CL(get<EI>(std::forward<CallArgs>(args)...).getAddress(), in_size_i * in_size_j * in_size_k * in_size_l, device, true)...);
			// in mirror mode and with the update modes Red and Black some elements are not computed: the output keeps their values, so it is copied to the device
			auto outMemP = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getParent().getAddress() + row0 * out_size_j * out_size_k * out_size_l, out_size_i * out_size_j * out_size_k * out_size_l, device, this->m_mirror_mode || p != Parity::None)...);
			auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
				get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
			
			
			size_t numThreads[3], numBlocks[3];
			size_t sizeLength = (size_t)std::sqrt(std::sqrt(maxThreads));

			// A block covers numThreads_0a values of the innermost dimension and numThreads[0] / numThreads_0a of the next: the first thread dimension packs the two
			size_t numThreads_0a = out_size_l, numBlocks_0a = out_size_l;
			numThreads[0] = out_size_k * out_size_l;
			numThreads[1] = out_size_j;
			numThreads[2] = out_size_i;
			numBlocks[0] = numBlocks[1] = numBlocks[2] = 1;

			if (!this->isPool)
			{
				size_t localMemory, kernelLimit;
				localMemory = device->getSharedMemPerBlock();
				kernelLimit = device->kernelThreadLimit(CLKernel::kernels(deviceID));

				const size_t tl = out_size_l;
				const size_t tk = std::min<size_t>(out_size_k, std::max<size_t>(1, std::min<size_t>(maxThreads / tl, sizeLength)));
				const size_t tj = std::min<size_t>(out_size_j, std::max<size_t>(1, std::min<size_t>(maxThreads / (tl * tk), sizeLength)));
				const size_t ti = std::min<size_t>(out_size_i, std::max<size_t>(1, maxThreads / (tl * tk * tj)));
				const auto fit = fitOverlapBlock<4>({tl, tk, tj, ti}, {(size_t)this->m_overlap[3], (size_t)this->m_overlap[2], (size_t)this->m_overlap[1], (size_t)this->m_overlap[0]}, kernelLimit, localMemory, sizeof(T), {std::max(in_size_l, out_size_l), 0, 0, 0}, {(size_t)this->m_strides[3], (size_t)this->m_strides[2], (size_t)this->m_strides[1], (size_t)this->m_strides[0]});

				numThreads_0a = fit[0];
				numThreads[0] = fit[1] * fit[0];
				numThreads[1] = fit[2];
				numThreads[2] = fit[3];
				// the blocks of the first dimension are the blocks of the innermost times the blocks of the next
				const size_t blocks_l = (out_size_l + fit[0] - 1) / fit[0], blocks_k = (out_size_k + fit[1] - 1) / fit[1];
				numBlocks_0a = blocks_l * fit[0];
				numBlocks[0] = blocks_l * blocks_k * numThreads[0];
				numBlocks[1] = (size_t)((out_size_j + numThreads[1] - 1) / numThreads[1]) * numThreads[1];
				numBlocks[2] = (size_t)((out_size_i + numThreads[2] - 1) / numThreads[2]) * numThreads[2];
			}

			// The tile has to hold the input extent a block reads, also when the output is larger than the input
			// (expanding), and all of the innermost dimension where it is not split between blocks (a function may read all of it).
			// A strided block of n threads spans (n - 1) * stride + 1 elements
			const auto span = [](size_t extent, size_t threads, size_t stride) { return stride > 1 ? (threads - 1) * stride + 1 : std::min(extent, threads); };
			size_t sharedL = (numThreads_0a == out_size_l ? std::max<size_t>({in_size_l, out_size_l, (out_size_l - 1) * this->m_strides[3] + 1}) : span(std::max<size_t>(in_size_l, out_size_l), numThreads_0a, this->m_strides[3])) + this->m_overlap[3] * 2;
			size_t sharedK = span(std::max<size_t>(in_size_k, out_size_k), numThreads[0] / numThreads_0a, this->m_strides[2]) + this->m_overlap[2] * 2;
			size_t sharedJ = span(std::max<size_t>(in_size_j, out_size_j), numThreads[1], this->m_strides[1]) + this->m_overlap[1] * 2;
			size_t sharedI = span(std::max<size_t>(in_size_i, out_size_i), numThreads[2], this->m_strides[0]) + this->m_overlap[0] * 2;
			size_t sharedMemSize =  sharedI * sharedJ * sharedK * sharedL * sizeof(T);
			


			if (this->isPool)
			{
				// the pool kernel strides over the flat output index: any one-dimensional grid is valid
				size_t max_threads_per_work_group;
				max_threads_per_work_group = device->kernelThreadLimit(CLKernel::kernels(deviceID));

				const size_t outputs = out_size_i * out_size_j * out_size_k * out_size_l;
				numThreads[0] = std::max<size_t>(1, std::min(max_threads_per_work_group, outputs));
				numThreads[1] = numThreads[2] = 1;
				numBlocks[0] = ((outputs + numThreads[0] - 1) / numThreads[0]) * numThreads[0];
				numBlocks[1] = numBlocks[2] = 1;
				sharedMemSize = 1;
			}
			
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL " << name << " 4D: device = " << deviceID << ", numThreads = "
				<< "[(" << numThreads_0a << ") " << numThreads[0] << " x " << numThreads[1] << " x " << numThreads[2] << "]" 
				<< ", numBlocks = " << "[(" << numBlocks_0a << ") " << numBlocks[0] << " x " << numBlocks[1] << " x " << numBlocks[2] << "], shmem = " << sharedMemSize);
				
			size_t threads = std::min<size_t>(computed, numBlocks[0] * numBlocks[1] * numBlocks[2] * numThreads[0] * numThreads[1] * numThreads[2]);
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom_CL<MapOverlapFunc::randomCount>(computed, threads);
			if (last_slice && skipped > 0)
				this->template skipRandom<MapOverlapFunc::randomCount>(skipped);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			auto randomMemP = random.updateDevice_CL(random.getAddress(), threads, device, true);
			cl_event event;
			
			CLKernel::mapOverlap4D(
				&event, deviceID, numThreads, numBlocks,
				std::get<OI>(outMemP)...,
				randomMemP,
				std::get<EI-OutArity>(elwiseMemP)...,
				std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
				get<CI>(std::forward<CallArgs>(args)...)...,
				get<0>(std::forward<CallArgs>(args)...).getParent().size_info(),
				out_size_i, out_size_j, out_size_k, out_size_l, 
				this->m_overlap[0], this->m_overlap[1], this->m_overlap[2], this->m_overlap[3],
                this->m_strides[0], this->m_strides[1], this->m_strides[2], this->m_strides[3],
				in_size_i, in_size_j, in_size_k, in_size_l, 
				sharedI, sharedJ, sharedK, sharedL,
				numThreads_0a, numBlocks_0a,
				(int)(this->isPool ? 1 : 0), edge, pad,
				get<0>(std::forward<CallArgs>(args)...).getParent().indexOrigin() + row0,
				parity_cl(p, row0),
				row0, total_out_i,
				sharedMemSize
			);
			
			// Make sure the data is marked as changed by the device
			SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
		    SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			if (row0 == 0) // one call of the skeleton, not one per device
				SKEPU_TRACE_CALL(trace_handle, "MapOverlap 4D", this, {total_out_i, out_size_j, out_size_k, out_size_l},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		/*!
		 *  Performs the 4D MapOverlap using multiple OpenCL GPUs.
		 *  The actual filter is specified in a user-function.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap4D<MapOverlapFunc, CUDAKernel, CLKernel>
		::mapOverlapMultipleThread_CL(size_t numDevices, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			// every device gets the whole input, so the edges and the halo are exact, and computes a slice of the rows of the output
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			const size_t rows = res.size_i();
			const size_t rowsPerSlice = rows / numDevices;
			const size_t restRows = rows % numDevices;
			
			for (size_t i = 0; i < numDevices; ++i)
				this->mapOverlapSingleThread_CL(i, i * rowsPerSlice, rowsPerSlice + ((i == numDevices - 1) ? restRows : 0), p, pack_indices<OI...>(), pack_indices<EI...>(), pack_indices<AI...>(), pack_indices<CI...>(), std::forward<CallArgs>(args)...);
		}
		
		
		template<typename MapOverlapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap4D<MapOverlapFunc, CUDAKernel, CLKernel>
		::helper_OpenCL(Parity p, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapOverlap 4D: size = " << arg.size() << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			// a device needs at least one row: no more devices than there are rows to split
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, get<0>(std::forward<CallArgs>(args)...).size_i())});
			
#ifndef SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			
			if (numDevices <= 1)
				return this->mapOverlapSingleThread_CL(0, 0, get<0>(std::forward<CallArgs>(args)...).size_i(), p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
			else
			
#endif // SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
				
				return this->mapOverlapMultipleThread_CL(numDevices, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
		}

    } // backend

} // skepu

#endif // SKEPU_OPENCL
