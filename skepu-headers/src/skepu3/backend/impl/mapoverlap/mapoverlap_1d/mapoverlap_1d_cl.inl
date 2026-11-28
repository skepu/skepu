/*! \file mapoverlap_1d_cl.inl
*  \brief Contains the definitions of OpenCL specific member functions for the MapOverlap1D skeleton.
 */

#ifdef SKEPU_OPENCL

namespace skepu
{
	namespace backend
	{

        /*!
		 *  Applies the MapOverlap skeleton to a range of elements specified by iterators. Result is saved to a seperate output range.
		 *  Argument startIdx tell from where to perform a partial MapOverlap. Set startIdx=0 for MapOverlap of entire input.
		 *  The function uses only \em one device which is decided by a parameter. Using \em OpenCL as backend.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::mapOverlapSingle_CL(size_t deviceID, size_t startIdx, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			// Setup parameters
			Device_CL *device = this->m_environment->m_devices_CL[deviceID];
			size_t numElem = arg.size() - startIdx;
			size_t overlap = (size_t)this->m_overlap[0];
			size_t n = numElem + std::min(startIdx, overlap);
			size_t out_offset = std::min(startIdx, overlap);

			size_t out_numelements;
			if (this->m_edge != skepu::Edge::None || this->m_mirror_mode)
				out_numelements = numElem;
			else
				out_numelements = numElem - overlap * 2;
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int _poly = this->m_mirror_mode ? 4 /* SKEPU_EDGE_MIRROR of the kernel */ : static_cast<int>(this->m_edge);
			const T _pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			// A cyclic edge is read by the kernel from an input that the device has whole and does not write; else from a wrap buffer, filled by the host.
			const bool in_place = ((static_cast<const void*>(get<OI>(std::forward<CallArgs>(args)...).getParent().getAddress()) == static_cast<const void*>(arg.getParent().getAddress())) || ...);
			const bool wrapped = this->m_edge == Edge::Cyclic && (startIdx != 0 || in_place);
			std::vector<T> wrap(wrapped ? 2 * overlap : 0);
			std::unique_ptr<DeviceMemPointer_CL<T>> wrap_mem_p;
			if (wrapped)
			{
				arg.updateHostAndInvalidateDevice();
				for (size_t i = 0; i < overlap; ++i)
				{
					wrap[i] = arg.end()(i - overlap);
					wrap[overlap+i] = arg(i);
				}
				wrap_mem_p.reset(new DeviceMemPointer_CL<T>(&wrap[0], wrap.size(), device, "Internal (overlap-wrap)", {}, true));
			}
			
			const size_t numThreads = vectorBlockSize(this->m_selected_spec->GPUThreads(), n, overlap, device->getSharedMemPerBlock(), sizeof(T));
			const size_t numBlocks = std::max<size_t>(1, std::min(n / numThreads + (n % numThreads == 0 ? 0 : 1), this->m_selected_spec->GPUBlocks()));
			// mirror mode skips the numbers of the edge elements that are not computed
			const size_t computed = this->m_mirror_mode ? out_numelements - 2 * overlap : out_numelements;
			size_t threads = std::min<size_t>(computed, numBlocks * numThreads);
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom_CL<MapOverlapFunc::randomCount>(computed, threads);
			if (this->m_mirror_mode)
				this->template skipRandom<MapOverlapFunc::randomCount>(out_numelements - computed);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			const size_t sharedMemSize = sizeof(T) * (numThreads + 2 * overlap);
			
			// Copy elements to device and allocate output memory.
			auto in_mem_p = arg.updateDevice_CL(arg.getAddress() + startIdx - out_offset, n, device, true);
			auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...)
					.getAddress(), get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
			auto outMemP    = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + startIdx, out_numelements, device, this->m_mirror_mode || p != Parity::None)...);
			
			auto randomMemP = random.updateDevice_CL(random.getAddress(), threads, device, true);
			
			CLKernel::mapOverlapVector(
				deviceID, numThreads, numBlocks * numThreads,
				std::get<OI>(outMemP)...,
				randomMemP,
				in_mem_p,
				std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
				get<CI>(std::forward<CallArgs>(args)...)...,
				get<0>(std::forward<CallArgs>(args)...).getParent().size_info(),
				wrap_mem_p.get(),
				n, overlap, out_offset, out_numelements, _poly, _pad,
				get<0>(std::forward<CallArgs>(args)...).getParent().indexOrigin(),
				parity_cl(p, startIdx),
				sharedMemSize
			);
			
			// Make sure the data is marked as changed by the device
			SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap 1D", this, {numElem},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}

		/*!
		 *  Applies the MapOverlap skeleton to a range of elements specified by iterators. Result is saved to a seperate output range.
		 *  Argument startIdx tell from where to perform a partial MapOverlap. Set startIdx=0 for MapOverlap of entire input.
		 *  The function uses a variable number of devices, dividing the range of elemets equally among the participating devices each mapping
		 *  its part. Using \em OpenCL as backend.
		 */
		template <typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::mapOverlapNumDevices_CL(size_t numDevices, size_t startIdx, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			// Divide the elements amongst the devices
			const size_t overlap = (size_t)this->m_overlap[0];
			const bool mirror = this->m_mirror_mode;
			const bool edgeNone = this->m_edge == Edge::None && !mirror;
			// Mirror mode: only the elements that have the whole overlap in the input are computed, the others keep their values; each device gets
			// a slice of those, and the input that it needs on each side, so that no edge is reached. 'first' is the index of the first element.
			const size_t first = mirror ? std::max(startIdx, overlap) : startIdx;
			// edge mode None: the output has no element for the first and last ones of the input
			const size_t size = mirror ? arg.size() - overlap - first : arg.size() - startIdx - (edgeNone ? 2 * overlap : 0);
			const size_t numElemPerSlice = size / numDevices;
			const size_t rest = size % numDevices;
			if (mirror && arg.size() <= first + overlap)
				return;
			if (mirror)
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateHost()); // the elements that are not computed are those on the host
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int _poly = mirror ? static_cast<int>(Edge::Duplicate) : static_cast<int>(this->m_edge);
			const T _pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			// Constructs a wrap vector, which is used if cyclic edge policy is specified.
			std::vector<T> wrap(2 * overlap);
			
			if (this->m_edge == Edge::Cyclic)
			{
				// Just update here to get latest values back.
				arg.updateHost();
				for (size_t i = 0; i < overlap; ++i)
				{
					wrap[i] = arg.end()(i - overlap);
					wrap[overlap + i] = arg(i);
				}
			}
			auto geometry = [&](size_t i)
			{
				const size_t numElem = numElemPerSlice + ((i == numDevices - 1) ? rest : 0);
				size_t out_offset, n;
				// the kernel of edge mode None reads the region of an element from the input element of the same index on
				if (mirror)                 { out_offset = overlap; n = numElem + overlap * 2; }
				else if (edgeNone)          { out_offset = 0; n = numElem + overlap * 2; }
				else if (i == 0)            { out_offset = std::min(overlap, startIdx); n = out_offset + numElem + overlap; }
				else if (i == numDevices-1) { out_offset = overlap; n = numElem + overlap; }
				else                        { out_offset = overlap; n = numElem + overlap * 2; }
				const size_t numThreads = vectorBlockSize(this->m_selected_spec->GPUThreads(), n, overlap, this->m_environment->m_devices_CL.at(i)->getSharedMemPerBlock(), sizeof(T));
				const size_t numBlocks = std::max<size_t>(1, std::min(n / numThreads + (n % numThreads == 0 ? 0:1), this->m_selected_spec->GPUBlocks()));
				const size_t threads = std::min<size_t>(numElem, numBlocks * numThreads);
				return std::make_tuple(numElem, numThreads, numBlocks, threads, out_offset, n);
			};
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareDeviceRandom_CL<MapOverlapFunc::randomCount>(numDevices, [&](size_t i)
			{
				const auto sizes = geometry(i);
				return std::make_pair(std::get<0>(sizes), std::get<3>(sizes));
			});
			// mirror mode: the numbers of the elements that are not computed are skipped, after those of the computed ones
			if (mirror)
				this->template skipRandom<MapOverlapFunc::randomCount>(arg.size() - startIdx - size);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			for (size_t i = 0; i < numDevices; ++i)
			{
				const auto [numElem, numThreads, numBlocks, threads, out_offset, n] = geometry(i);
				Device_CL *device = this->m_environment->m_devices_CL[i];
				
				std::unique_ptr<DeviceMemPointer_CL<T>> wrap_mem_p;
				if (this->m_edge == Edge::Cyclic)
					wrap_mem_p.reset(new DeviceMemPointer_CL<T>(&wrap[0], wrap.size(), device, "Internal (overlap-wrap)", {}, true));
				
				// Copy elements to the device
				size_t out_numelements = numElem;
				const size_t sliceStart = first + i * numElemPerSlice; // the index of the first element of the slice
				auto in_mem_p = arg.updateDevice_CL(arg.getAddress() + sliceStart - out_offset, n, device, true);
				
				// Setup parameters
				const size_t sharedMemSize = sizeof(T) * (numThreads + 2 * overlap);
				
				// Allocate memory for output.
				auto outMemP = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + sliceStart, numElem, device, p != Parity::None)...);
				auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...)
					.getAddress(), get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
					
				auto randomMemP = random[i].updateDevice_CL(random[i].getAddress(), threads, device, true);
				
				CLKernel::mapOverlapVector(
					i, numThreads, numBlocks * numThreads,
					std::get<OI>(outMemP)...,
					randomMemP,
					in_mem_p,
					std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
					get<CI>(std::forward<CallArgs>(args)...)...,
					get<0>(std::forward<CallArgs>(args)...).getParent().size_info(),
					wrap_mem_p.get(),
					n, overlap, out_offset, out_numelements, _poly, _pad,
					get<0>(std::forward<CallArgs>(args)...).getParent().indexOrigin() + sliceStart - startIdx, // the index of the first element of the slice
					parity_cl(p, sliceStart),
					sharedMemSize
				);
				
				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
				SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			}
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap 1D", this, {size},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		/*!
		 *  Performs the MapOverlap on a range of elements. With a seperate output range. The function decides whether to perform
		 *  the MapOverlap on one device, calling mapOverlapSingle_CL or
		 *  on multiple devices, calling mapOverlapNumDevices_CL.
		 *  Using \em OpenCL as backend.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::vector_OpenCL(size_t startIdx, Parity p, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapOverlap Vector: size = " << arg.size() << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			// a device needs at least one row: no more devices than there are rows to split
			// and each of them at least the overlap, for the halo of its neighbours
			const size_t overlapElems = (size_t)this->m_overlap[0];
			const size_t splitElems = arg.size() - startIdx - ((this->m_edge == Edge::None && arg.size() - startIdx > 2 * overlapElems) ? 2 * overlapElems : 0);
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, splitElems / std::max<size_t>(1, overlapElems))});
			
#ifndef SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			if (numDevices <= 1)
				return this->mapOverlapSingle_CL(0, startIdx, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
			else
#endif // SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
				return this->mapOverlapNumDevices_CL(numDevices, startIdx, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
		}
		
		
		/*!
		 * For Matrix overlap, we need to check whether overlap configuration is runnable considering total size of shared memory available on that system.
		 * This method is a helper funtion doing that. It is called by another helper \p getThreadNumber_CL() method.
		 *
		 * \param numThreads Number of threads in a thread block.
		 * \param deviceID The device ID.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<typename T>
		bool MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::sharedMemAvailable_CL(size_t &numThreads, size_t deviceID)
		{
			size_t overlap = (size_t)this->m_overlap[0];
			size_t maxShMem = this->m_environment->m_devices_CL.at(deviceID)->getSharedMemPerBlock() / sizeof(T) - SKEPU_SHMEM_SAFITY_BUFFER; // little buffer for other usage
			size_t orgThreads = numThreads;
			
			numThreads = (numThreads + 2 * overlap < maxShMem) ? numThreads : maxShMem - 2 * overlap;
			
			if (orgThreads == numThreads) // return true when nothing changed because of overlap constraint
				return true;
			
			if (numThreads < 8) // not original numThreads then atleast 8 threads should be there
				SKEPU_ERROR("Possibly overlap is too high for operation to be successful on this GPU. MapOverlap Aborted");
				
			return false;
		}
		
		
		/*!
		 * Helper method used for calculating optimal thread count. For row- or column-wise overlap,
		 * it determines a thread block size with perfect division of problem size.
		 *
		 * \param width The problem size.
		 * \param numThreads Number of threads in a thread block.
		 * \param deviceID The device ID.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<typename T>
		int MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::getThreadNumber_CL(size_t width, size_t numThreads, size_t deviceID)
		{
			// first check whether shared memory would be ok for this numThreads. Changes numThreads accordingly
			if (!sharedMemAvailable_CL<T>(numThreads, deviceID) && numThreads < 1)
				SKEPU_ERROR("Too low overlap size to continue.");
			
			if (width % numThreads == 0)
				return width / numThreads;
			
			for (size_t i = numThreads - 1; i >= 1; i--) // decreament numThreads and see which one is a perfect divisor
			{
				if (width % i == 0)
					return width / i;
			}
			return -1;
		}
		
		
		/*!
		 *  Performs the row-wise MapOverlap on a range of elements on the \em OpenCL with a seperate output range.
		 *  Performs MapOverlap on the first rows of the matrix, specified by the numrows argument.
		 *  Used internally by other methods to apply row-wise mapoverlap operation.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::mapOverlapSingle_CL_Row(size_t deviceID, size_t numrows, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			Device_CL *device = this->m_environment->m_devices_CL[deviceID];
			const size_t n = arg.total_cols()*numrows;
			const size_t overlap = (size_t)this->m_overlap[0];
			const size_t out_offset = 0;
			const size_t out_numelements = res.size();
			const size_t maxThreads = this->m_selected_spec->GPUThreads();
			const size_t maxBlocks = this->m_selected_spec->GPUBlocks();
			size_t rowWidth = arg.total_cols(); // same as numcols
			size_t colWidth = arg.total_rows(); // same as numcols
			size_t trdsize = rowWidth;
			size_t blocksPerRow = 1;
			
			if (rowWidth > this->m_selected_spec->GPUThreads())
			{
				int tmp = getThreadNumber_CL<T>(rowWidth, maxThreads, deviceID);
				if (tmp == -1 || tmp * numrows > maxBlocks)
					SKEPU_ERROR("Row width is larger than maximum thread size: " << rowWidth << " " << maxThreads);
				
				blocksPerRow = tmp;
				trdsize = rowWidth / blocksPerRow;
				
				if (trdsize < overlap)
					SKEPU_ERROR("Cannot execute overlap with current overlap width");
			}
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int _poly = this->m_mirror_mode ? 4 /* SKEPU_EDGE_MIRROR of the kernel */ : static_cast<int>(this->m_edge);
			const T _pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			// A cyclic edge is read by the kernel unless it writes the input; then from a wrap buffer, filled by the host
			const bool in_place = ((static_cast<const void*>(get<OI>(std::forward<CallArgs>(args)...).getParent().getAddress()) == static_cast<const void*>(arg.getParent().getAddress())) || ...);
			const bool wrapped = this->m_edge == Edge::Cyclic && in_place;
			std::vector<T> wrap(wrapped ? 2 * overlap * numrows : 0);
			
			if (wrapped)
			{
				// Just update here to get latest values back.
				arg.updateHost();
				auto inputBeginTemp = arg.begin();
				
				for (size_t row = 0; row < numrows; row++)
				{
					auto inputEndTemp = inputBeginTemp + rowWidth;
					for (size_t i = 0; i < overlap; ++i)
					{
						wrap[i + row * overlap * 2] = inputEndTemp(i - overlap);// inputEndMinusOverlap(i);
						wrap[i + row * overlap * 2 + overlap] = inputBeginTemp(i);
					}
					inputBeginTemp += rowWidth;
				}
			}
			
			std::unique_ptr<DeviceMemPointer_CL<T>> wrapMemP;
			if (wrapped)
				wrapMemP.reset(new DeviceMemPointer_CL<T>(&wrap[0], wrap.size(), device, "Internal (overlap-wrap)", {}, true));
			const size_t numThreads = trdsize; // std::min<size_t>(this->m_selected_spec->GPUThreads(), n);
			const size_t numBlocks = std::max<size_t>(1, std::min(blocksPerRow * numrows, this->m_selected_spec->GPUBlocks()));
			// mirror mode skips the numbers of the edge elements that are not computed
			const size_t computed = this->m_mirror_mode ? res.total_rows() * (res.total_cols() - 2 * overlap) : out_numelements;
			size_t threads = std::min<size_t>(computed, numBlocks * numThreads);
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom_CL<MapOverlapFunc::randomCount>(computed, threads);
			if (this->m_mirror_mode)
				this->template skipRandom<MapOverlapFunc::randomCount>(out_numelements - computed);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			const size_t sharedMemSize = sizeof(T) * (numThreads+2*overlap);
			
			// Copy elements to device and allocate output memory.
			auto inMemP  = arg.updateDevice_CL(arg.getAddress(), numrows, rowWidth, device, true);
			auto outMemP = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress(), res.total_rows(), res.total_cols(), device, this->m_mirror_mode || p != Parity::None)...);
			auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
				get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
				
			auto randomMemP = random.updateDevice_CL(random.getAddress(), threads, device, true);
			
			CLKernel::mapOverlapMatrixRowWise(
				deviceID, numThreads, numBlocks * numThreads,
				std::get<OI>(outMemP)...,
				randomMemP,
				inMemP,
				std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
				get<CI>(std::forward<CallArgs>(args)...)...,
				get<0>(std::forward<CallArgs>(args)...).getParent().row_size_info(),
				wrapMemP.get(), n,
				overlap, out_offset, out_numelements, _poly, _pad, blocksPerRow, rowWidth,
				parity_cl(p),
				sharedMemSize
			);
			
			// Make sure the data is marked as changed by the device
			SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap RowWise", this, {colWidth, rowWidth},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		/*!
		 *  Performs the row-wise MapOverlap on a range of elements on the \em OpenCL with a seperate output range.
		 *  Performs MapOverlap on the first rows of the matrix, specified by the numrows argument.
		 *  Used internally by other methods to apply row-wise mapoverlap operation.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::mapOverlapSingle_CL_RowMulti(size_t numDevices, size_t numrows, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			const size_t overlap = (size_t)this->m_overlap[0];
			size_t rowWidth = arg.total_cols();
			size_t colWidth = arg.total_rows();
			const size_t totalElems = rowWidth*numrows;
			size_t trdsize = rowWidth;
			size_t blocksPerRow = 1;
			const size_t maxThreads = this->m_selected_spec->GPUThreads();
			const size_t maxBlocks = this->m_selected_spec->GPUBlocks();
			
			if (rowWidth > maxThreads)
			{
				int tmp = getThreadNumber_CL<T>(rowWidth, maxThreads, 0);
				if (tmp == -1 || tmp * numrows > maxBlocks)
					SKEPU_ERROR("ERROR! Row width is larger than maximum thread size: " << rowWidth << " " << maxThreads);
				
				blocksPerRow = tmp;
				trdsize = rowWidth / blocksPerRow;
				
				if (trdsize < overlap)
					SKEPU_ERROR("ERROR! Cannot execute overlap with current overlap width.");
			}
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int _poly = this->m_mirror_mode ? 4 /* SKEPU_EDGE_MIRROR of the kernel */ : static_cast<int>(this->m_edge);
			const T _pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			const size_t numRowsPerSlice = numrows / numDevices;
			const size_t numElemPerSlice = numRowsPerSlice * rowWidth;
			const size_t outWidth = res.total_cols(); // shorter than the input with the edge mode None
			const size_t outElemPerSlice = numRowsPerSlice * outWidth;
			const size_t restRows = numrows % numDevices;
			
			//Need to get new values from other devices so that the overlap between devices is up to date.
			//Bad for performance since whole vector needs to be copied, fix so that only overlap is fetched and updated.
		//	inputBegin.getParent().updateHostAndInvalidateDevice();
			
			std::vector<T> wrap(std::max<size_t>(1, overlap * 2 * numrows));
			
			if (this->m_edge == Edge::Cyclic)
			{
				// Just update here to get latest values back.
				arg.updateHost();
				auto inputBeginTemp = arg.begin();
				
				for (size_t row = 0; row < numrows; row++)
				{
					auto inputEndTemp = inputBeginTemp+rowWidth;
					for (size_t i = 0; i < overlap; ++i)
					{
						wrap[i + row * overlap * 2] = inputEndTemp(i - overlap);// inputEndMinusOverlap(i);
						wrap[overlap + i + row * overlap * 2] = inputBeginTemp(i);
					}
					inputBeginTemp += rowWidth;
				}
			}
			
			DeviceMemPointer_CL<T> *in_mem_p[SKEPU_MAX_GPU_DEVICES], *wrap_mem_p[SKEPU_MAX_GPU_DEVICES];
			decltype(std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress(), 0, 0, 0, false)...)) outMemP[SKEPU_MAX_GPU_DEVICES];
			
			// First create OpenCL memory if not created already.
			for (size_t i = 0; i < numDevices; ++i)
			{
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t numRows = numRowsPerSlice + ((i == numDevices - 1) ? restRows : 0);
				
				wrap_mem_p[i] = this->m_edge != Edge::Cyclic ? nullptr
					: new DeviceMemPointer_CL<T>(&wrap[i * numRowsPerSlice * overlap * 2], &wrap[i * numRowsPerSlice * overlap * 2], std::max<size_t>(1, numRows * overlap * 2), device,
						"Internal (overlap-wrap)", {}, true);
				
				// Copy elements to device and allocate output memory.
				in_mem_p[i]  = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice, numRows, rowWidth, device, false);
				outMemP[i] = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + i * outElemPerSlice, numRows, outWidth, device, this->m_mirror_mode || p != Parity::None)...); // mirror mode: the elements that are not computed keep their values
			}
			
			size_t out_offset = 0;
			auto geometry = [&](size_t i)
			{
				const size_t numRows = numRowsPerSlice + ((i == numDevices - 1) ? restRows : 0);
				const size_t numThreads = trdsize;
				const size_t numBlocks = std::max<size_t>(1, std::min(blocksPerRow * numRows, maxBlocks));
				const size_t outElems = numRows * (this->m_mirror_mode ? outWidth - 2 * overlap : outWidth); // the numbers are for the elements that are computed
				const size_t threads = std::min<size_t>(outElems, numBlocks * numThreads);
				return std::make_tuple(numRows, numThreads, numBlocks, threads, outElems);
			};
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareDeviceRandom_CL<MapOverlapFunc::randomCount>(numDevices, [&](size_t i)
			{
				const auto sizes = geometry(i);
				return std::make_pair(std::get<4>(sizes), std::get<3>(sizes));
			});
			// mirror mode: the numbers of the elements that are not computed are skipped, after those of the computed ones
			if (this->m_mirror_mode)
				this->template skipRandom<MapOverlapFunc::randomCount>(numrows * 2 * overlap);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			// we will divide the computation row-wise... copy data and do operation
			for (size_t i = 0; i < numDevices; ++i)
			{
				const auto [numRows, numThreads, numBlocks, threads, outElems] = geometry(i);
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t numElems = numRows * rowWidth;
				
				const size_t sharedMemSize = sizeof(T) * (numThreads + 2 * overlap);
				
				// Copy elements to device and allocate output memory.
				in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice, numRows, rowWidth, device, true);
				
				auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
					get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
					
				auto randomMemP = random[i].updateDevice_CL(random[i].getAddress(), threads, device, true);
				
				CLKernel::mapOverlapMatrixRowWise(
					i, numThreads, numBlocks * numThreads,
					std::get<OI>(outMemP[i])...,
					randomMemP,
					in_mem_p[i],
					std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
					get<CI>(std::forward<CallArgs>(args)...)...,
					get<0>(std::forward<CallArgs>(args)...).getParent().row_size_info(),
					wrap_mem_p[i],
					numElems, overlap, out_offset, numElems, _poly, _pad,
					blocksPerRow, rowWidth,
					parity_cl(p),
					sharedMemSize
				);
				
				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
				SKEPU_EXPAND(std::get<OI>(outMemP[i])->changeDeviceData());
			}
			
			for (size_t i = 0; i < numDevices; ++i)
				delete wrap_mem_p[i];
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap RowWise", this, {colWidth, rowWidth},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::rowwise_OpenCL(size_t numrows, Parity p, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapOverlap 1D Matrix: size = " << arg.size() << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			// a device needs at least one row
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, numrows)});
			
#ifndef SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			if (numDevices <= 1)
				return this->mapOverlapSingle_CL_Row(0, numrows, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
			else
#endif // SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
				return this->mapOverlapSingle_CL_RowMulti(numDevices, numrows, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
		}
		
		
		/*!
		 *  Performs the column-wise MapOverlap on a range of elements on the \em OpenCL with a seperate output range.
		 *  Used internally by other methods to apply row-wise mapoverlap operation.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::mapOverlapSingle_CL_Col(size_t deviceID, size_t _numcols, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			Device_CL *device = this->m_environment->m_devices_CL[deviceID];
			const size_t n = arg.size();
			const size_t overlap = (size_t)this->m_overlap[0];
			const size_t out_offset = 0;
			const size_t out_numelements = res.size();
			const size_t colWidth = arg.total_rows();
			const size_t numcols = arg.total_cols();
			const size_t maxThreads = this->m_selected_spec->GPUThreads();
			const size_t maxBlocks = this->m_selected_spec->GPUBlocks();
			size_t trdsize = colWidth;
			size_t blocksPerCol = 1;
			
			if (colWidth > maxThreads)
			{
				int tmp = getThreadNumber_CL<T>(colWidth, maxThreads, deviceID);
				if (tmp == -1 || (size_t)tmp * numcols > maxBlocks)
					SKEPU_ERROR("Col width is larger than maximum thread size: " << colWidth << " " << maxThreads);
				
				blocksPerCol = tmp;
				trdsize = colWidth / blocksPerCol;
				if (trdsize < overlap)
					SKEPU_ERROR("Thread size should be larger than overlap width");
			}
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int _poly = this->m_mirror_mode ? 4 /* SKEPU_EDGE_MIRROR of the kernel */ : static_cast<int>(this->m_edge);
			const T _pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			// A cyclic edge is read by the kernel unless it writes the input; then from a wrap buffer, filled by the host
			const bool in_place = ((static_cast<const void*>(get<OI>(std::forward<CallArgs>(args)...).getParent().getAddress()) == static_cast<const void*>(arg.getParent().getAddress())) || ...);
			const bool wrapped = this->m_edge == Edge::Cyclic && in_place;
			std::vector<T> wrap(wrapped ? overlap * 2 * (n / colWidth) : 0);
			
			if (wrapped)
			{
				arg.updateHost();
				auto inputBeginTemp = arg.begin();
				
				for (size_t col=0; col< numcols; col++)
				{
					auto inputEndTemp = inputBeginTemp + numcols * (colWidth - 1);
					auto inputEndMinusOverlap = (inputEndTemp - (overlap - 1) * numcols);
					
					for (size_t i = 0; i < overlap; ++i)
					{
						wrap[i + col * overlap * 2] = inputEndMinusOverlap(i * numcols);
						wrap[overlap + i + col * overlap * 2] = inputBeginTemp(i * numcols);
					}
					inputBeginTemp++;
				}
			}
			std::unique_ptr<DeviceMemPointer_CL<T>> wrapMemP;
			if (wrapped)
				wrapMemP.reset(new DeviceMemPointer_CL<T>(&wrap[0], wrap.size(), device, "Internal (overlap-wrap)", {}, true));
			const size_t numThreads = trdsize; //std::min(maxThreads, rowWidth);
			const size_t numBlocks = std::max<size_t>(1, std::min(blocksPerCol * numcols, maxBlocks));
			// mirror mode skips the numbers of the edge elements that are not computed
			const size_t computed = this->m_mirror_mode ? (res.total_rows() - 2 * overlap) * res.total_cols() : out_numelements;
			size_t threads = std::min<size_t>(computed, numBlocks * numThreads);
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom_CL<MapOverlapFunc::randomCount>(computed, threads);
			if (this->m_mirror_mode)
				this->template skipRandom<MapOverlapFunc::randomCount>(out_numelements - computed);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			const size_t sharedMemSize = sizeof(T) * (numThreads+2*overlap);
			
			// Copy elements to device and allocate output memory.
			auto inMemP  = arg.updateDevice_CL(arg.getAddress(), colWidth, numcols, device, true);
			auto outMemP = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress(), res.total_rows(), res.total_cols(), device, this->m_mirror_mode || p != Parity::None)...);
			auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
				get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
					
			auto randomMemP = random.updateDevice_CL(random.getAddress(), threads, device, true);
			
			CLKernel::mapOverlapMatrixColWise(
				deviceID, numThreads, numBlocks * numThreads,
				std::get<OI>(outMemP)...,
				randomMemP,
				inMemP,
				std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
				get<CI>(std::forward<CallArgs>(args)...)...,
				get<0>(std::forward<CallArgs>(args)...).getParent().col_size_info(),
				wrapMemP.get(),
				n, overlap, out_offset, out_numelements, _poly, _pad,
				blocksPerCol, numcols, colWidth,
				get<0>(std::forward<CallArgs>(args)...).getParent().indexOrigin(),
				parity_cl(p),
				sharedMemSize
			);
			
			// Make sure the data is marked as changed by the device
			SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap ColWise", this, {colWidth, numcols},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		/*!
		*  Performs the column-wise MapOverlap on a range of elements on the \em OpenCL with a seperate output range.
		*  Used internally by other methods to apply column-wise mapoverlap operation.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::mapOverlapSingle_CL_ColMulti(size_t numDevices, size_t _numcols, Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			const size_t totalElems = arg.size();
			const size_t overlap = (size_t)this->m_overlap[0];
			const size_t colWidth = arg.total_rows();
			const size_t numCols = arg.total_cols();
			// Edge mode None, also in mirror mode: the rows that are computed are those that have the whole overlap in the input, and a device gets a
			// slice of them and the rows of the input that it needs on each side, like a device in the middle with the other edge modes.
			const bool none = this->m_edge == Edge::None;
			const bool mirror = this->m_mirror_mode;
			const size_t outShift = mirror ? overlap : 0; // the first computed row in the output
			if (none && colWidth <= 2 * overlap)
				return;
			const size_t computedRows = none ? colWidth - 2 * overlap : colWidth;
			const size_t numRowsPerSlice = computedRows / numDevices;
			const size_t numElemPerSlice = numRowsPerSlice * numCols;
			const size_t restRows = computedRows % numDevices;
			if (mirror)
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateHost()); // the elements that are not computed are those on the host
			const size_t maxThreads = this->m_selected_spec->GPUThreads();
			const size_t maxBlocks = this->m_selected_spec->GPUBlocks();
			
			std::vector<T> wrapStartDev(overlap * numCols), wrapEndDev(overlap * numCols);
			
			if (this->m_edge == Edge::Cyclic)
			{
				arg.updateHost();
				auto inputBeginTemp = arg.begin();
				
				for (size_t col = 0; col < numCols; col++)
				{
					auto inputEndTemp = inputBeginTemp + numCols * (colWidth - 1);
					auto inputEndMinusOverlap = inputEndTemp - (overlap - 1) * numCols;
					
					for (size_t i = 0; i < overlap; ++i)
					{
						wrapStartDev[i + col * overlap] = inputEndMinusOverlap(i * numCols);
						wrapEndDev[i + col * overlap] = inputBeginTemp(i * numCols);
					}
					inputBeginTemp++;
				}
			}
			
			DeviceMemPointer_CL<T> *in_mem_p[SKEPU_MAX_GPU_DEVICES];
			decltype(std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress(), 0, 0, 0, false)...)) outMemP[SKEPU_MAX_GPU_DEVICES];
			DeviceMemPointer_CL<T> *wrapStartDev_mem_p[SKEPU_MAX_GPU_DEVICES], *wrapEndDev_mem_p[SKEPU_MAX_GPU_DEVICES];
			
			size_t trdsize[SKEPU_MAX_GPU_DEVICES];
			size_t blocksPerCol[SKEPU_MAX_GPU_DEVICES];
			
			// First create OpenCL memory if not created already.
			for (size_t i = 0; i < numDevices; ++i)
			{
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t numRows = numRowsPerSlice + ((i == numDevices - 1) ? restRows : 0);
				
				trdsize[i] = numRows;
				blocksPerCol[i] = 1;
				
				if (numRows > maxThreads)
				{
					int tmp = getThreadNumber_CL<T>(numRows, maxThreads, i);
					if (tmp == -1 || tmp * numCols > maxBlocks)
						SKEPU_ERROR("Col width is larger than maximum thread size: " << colWidth << " " << maxThreads);
					
					blocksPerCol[i] = tmp;
					trdsize[i] = numRows / blocksPerCol[i];
					
					if (trdsize[i] < overlap)
						SKEPU_ERROR("Cannot execute overlap with current overlap width.");
				}
				
				size_t overlapElems = overlap*numCols;
				
				if (none)                   in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice,                numRows + overlap * 2, numCols, device, false);
				else if (i == 0)            in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice,                numRows + overlap,     numCols, device, false);
				else if (i == numDevices-1) in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice - overlapElems, numRows + overlap,     numCols, device, false);
				else                        in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice - overlapElems, numRows + overlap * 2, numCols, device, false);
				
				outMemP[i] = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + i * numElemPerSlice + outShift * numCols, numRows, numCols, device, p != Parity::None)...);
				
				// cyclic: only the first and last devices copy data to their buffers
				const bool cyclic = this->m_edge == Edge::Cyclic;
				wrapStartDev_mem_p[i] = !cyclic ? nullptr
					: new DeviceMemPointer_CL<T>(&wrapStartDev[0], &wrapStartDev[0], wrapStartDev.size(), device, "Internal (overlap-wrap)", {}, i == 0);
				wrapEndDev_mem_p[i] = !cyclic ? nullptr
					: new DeviceMemPointer_CL<T>(&wrapEndDev[0], &wrapEndDev[0], wrapEndDev.size(), device, "Internal (overlap-wrap)", {}, i == numDevices - 1);
			}
			
			int _deviceType[SKEPU_MAX_GPU_DEVICES];
			auto geometry = [&](size_t i)
			{
				const size_t numRows = numRowsPerSlice + ((i == numDevices - 1) ? restRows : 0);
				const size_t numThreads = trdsize[i];
				const size_t numBlocks = std::max<size_t>(1, std::min(blocksPerCol[i] * numCols, maxBlocks));
				const size_t threads = numRows * numCols; // a number for each element
				return std::make_tuple(numRows, numThreads, numBlocks, threads);
			};
			
			// Sets the pad and edge policy values that are sent to the kernel
			const int _poly = static_cast<int>(this->m_edge);
			const T _pad = (this->m_edge == Edge::Pad) ? this->m_pad : T{};
			
			// The number of an element is its position in the column-major order of the output, as with one device; the part of a device is not
			// a part of that order, so each device gets the numbers of its elements from those of all of them.
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto allRandom = this->template prepareRandom_CL<MapOverlapFunc::randomCount>(computedRows * numCols, computedRows * numCols);
			auto randomOfDevice = [&](size_t i)
			{
				const auto sizes = geometry(i);
				const size_t firstRow = i * numRowsPerSlice, rows = std::get<0>(sizes);
				if constexpr (MapOverlapFunc::randomCount != SKEPU_NO_RANDOM)
				{
					std::remove_reference_t<decltype(allRandom)> own(rows * numCols, "[Internal PRNG]");
					for (size_t col = 0; col < numCols; ++col)
						for (size_t row = 0; row < rows; ++row)
							own[col * rows + row] = allRandom[col * computedRows + firstRow + row];
					return own;
				}
				else
					return this->template prepareRandom_CL<MapOverlapFunc::randomCount>(rows * numCols, std::get<3>(sizes));
			};
			std::vector<decltype(randomOfDevice(0))> random;
			random.reserve(numDevices);
			for (size_t i = 0; i < numDevices; ++i)
				random.push_back(randomOfDevice(i));
			// mirror mode: the numbers of the elements that are not computed are skipped, after those of the computed ones
			if (mirror)
				this->template skipRandom<MapOverlapFunc::randomCount>(colWidth * numCols - computedRows * numCols);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			// we will divide the computation row-wise... copy data and do operation
			for (size_t i = 0; i < numDevices; i++)
			{
				const auto [numRows, numThreads, numBlocks, threads] = geometry(i);
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t numElems = numRows * numCols;
				size_t in_offset, overlapElems = overlap * numCols;
				
				// Copy elemets to device and set other kernel parameters depending on which device it is, first, last or a middle device.
				if (none)
				{
					_deviceType[i] = 0;
					in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice, numRows + 2 * overlap, numCols, device, true);
					in_offset = overlapElems;
				}
				else if (i == 0)
				{
					_deviceType[i] = -1;
					
					in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice, numRows + overlap, numCols, device, true);
					in_offset = 0;
				}
				else if (i == numDevices-1)
				{
					_deviceType[i] = 1;
					
					in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice - overlapElems, numRows + overlap, numCols, device, true);
					in_offset = overlapElems;
				}
				else
				{
					_deviceType[i] = 0;
					in_mem_p[i] = arg.updateDevice_CL(arg.getAddress() + i * numElemPerSlice - overlapElems, numRows + 2 * overlap, numCols, device, true);
					in_offset = overlapElems;
				}
				
				const size_t sharedMemSize = sizeof(T) * (numThreads + 2 * overlap);
				
				DeviceMemPointer_CL<T> *useWrapMemP = (this->m_edge == Edge::Cyclic && i == numDevices - 1)
					? wrapEndDev_mem_p[i] : wrapStartDev_mem_p[i]; 
				
				auto anyMemP = std::make_tuple(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
					get<AI>(std::forward<CallArgs>(args)...).getParent().size(), device, hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity]))...);
					
				auto randomMemP = random[i].updateDevice_CL(random[i].getAddress(), threads, device, true);
				
				CLKernel::mapOverlapMatrixColWiseMulti(
					i, numThreads, numBlocks * numThreads,
					std::get<OI>(outMemP[i])...,
					randomMemP,
					in_mem_p[i],
					std::make_tuple(cl_helpers::mutable_ptr(get<AI>(std::forward<CallArgs>(args)...).getParent()), std::get<AI-InArity-OutArity>(anyMemP))...,
					get<CI>(std::forward<CallArgs>(args)...)...,
					get<0>(std::forward<CallArgs>(args)...).getParent().col_size_info(),
					useWrapMemP,
					numElems, overlap, in_offset,
					numElems, _poly, _deviceType[i], _pad,
					blocksPerCol[i], numCols, numRows,
					get<0>(std::forward<CallArgs>(args)...).getParent().indexOrigin() + outShift + i * numRowsPerSlice, // the index of the first row of the slice
					parity_cl(p, outShift + i * numRowsPerSlice),
					sharedMemSize
				);
				
				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<AI-InArity-OutArity>(anyMemP)->changeDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
				SKEPU_EXPAND(std::get<OI>(outMemP[i])->changeDeviceData());
			}
			
			// Properly de-allocate the memory
			for (size_t i = 0; i < numDevices; ++i)
			{
				delete wrapStartDev_mem_p[i];
				delete wrapEndDev_mem_p[i];
			}
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap ColWise", this, {colWidth, numCols},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		/*!
		 *  Performs the MapOverlap on a range of elements. With a seperate output range. The function decides whether to perform
		 *  the MapOverlap on one device, calling mapOverlapSingle_CL or
		 *  on multiple devices, calling mapOverlapNumDevices_CL.
		 *  Using \em OpenCL as backend.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::colwise_OpenCL(size_t numcols, Parity p, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			auto &res = get<0>(std::forward<CallArgs>(args)...);
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapOverlap 1D Matrix: size = " << arg.size() << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			// a device needs at least the overlap rows: the threads of a column load the halo; with the edge mode None, of the rows that are computed
			const size_t rows = arg.total_rows(), overlapRows = (size_t)this->m_overlap[0];
			const size_t splitRows = (this->m_edge == Edge::None ? (rows > 2 * overlapRows ? rows - 2 * overlapRows : 1) : rows) / std::max<size_t>(1, overlapRows);
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, splitRows)});
			
#ifndef SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			
			if (numDevices <= 1)
				return this->mapOverlapSingle_CL_Col(0, numcols, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
			else
			
#endif // SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
				
				return this->mapOverlapSingle_CL_ColMulti(numDevices, numcols, p, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
		}

    } // backend

} // skepu

#endif // SKEPU_OPENCL