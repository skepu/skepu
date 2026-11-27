/*! \file mapoverlap_1d_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the MapOverlap1D skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  One launch with a thread for each computed element of the result, whose region lies along a line of the input: the vector, or a row or column of the matrix.
		 *  In skepu_overlap, [0] describes the lines: their number, and the distance between two lines in the result and in the input. [1] describes the axis: its
		 *  length, overlap and first computed element, and the distance between elements, see code_gen_mtl.cpp. The kernel arguments are those of MapOverlap2D.
		 *
		 *  \param mode 0 for a vector, 1 for the rows of a matrix, 2 for the columns.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::helper_Metal(Parity p, int mode, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>...,
					std::decay_t<decltype(get<EI>(std::forward<CallArgs>(args)...))>..., std::decay_t<decltype(get<AI>(std::forward<CallArgs>(args)...))>...>::value
				&& OutArity + InArity + 2 * Base::anyArity + sizeof...(CI) + (MapOverlapFunc::usesPRNG ? 1 : 0) + 2 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				auto &first = get<0>(std::forward<CallArgs>(args)...);
				auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);

				int64_t lines = 1, outLength, inLength, outLine = 0, outAxis = 1, inLine = 0, inAxis = 1, origin = first.indexOrigin();
				size_t outTotal;
				if constexpr (is_skepu_vector<std::decay_t<decltype(first)>>::value)
				{
					outLength = first.size();
					inLength = arg.size();
					outTotal = first.size();
				}
				else
				{
					const int64_t outRows = first.total_rows(), outCols = first.total_cols(), inRows = arg.total_rows(), inCols = arg.total_cols();
					outTotal = static_cast<size_t>(outRows * outCols);
					if (mode == 1)
					{
						lines = outRows; outLength = outCols; inLength = inCols;
						outLine = outCols; outAxis = 1; inLine = inCols; inAxis = 1;
						origin = 0; // a row-wise index is the column
					}
					else
					{
						lines = outCols; outLength = outRows; inLength = inRows;
						outLine = 1; outAxis = outCols; inLine = 1; inAxis = inCols;
					}
				}
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapOverlap1D: mode = " << mode << ", lines = " << lines << ", length = " << outLength << ", parity = " << static_cast<int>(p));

				const int64_t overlap = this->m_overlap[0];
				metal::OverlapInfo info{};
				info.out[0] = lines;                info.out[1] = outLength;
				info.in[0] = lines;                 info.in[1] = inLength;
				info.overlap[1] = overlap;
				info.first[1] = this->m_mirror_mode ? overlap : 0;
				info.computed[0] = lines;
				info.computed[1] = outLength - 2 * info.first[1];
				// Edge::None: the input extends the overlap beyond both ends of the result
				info.offset[1] = (this->m_edge == Edge::None && !this->m_mirror_mode) ? overlap : 0;
				info.stride[0] = outLine;           info.stride[1] = outAxis;
				info.stride[2] = inLine;            info.stride[3] = inAxis;
				info.edge = static_cast<int64_t>(this->m_edge);
				info.parity = static_cast<int64_t>(p);
				info.origin = origin;

				if (info.computed[1] <= 0 || lines <= 0)
					return;

				constexpr unsigned inputSlot = OutArity;
				constexpr unsigned anySlot = OutArity + InArity;
				constexpr unsigned uniformSlot = anySlot + 2 * Base::anyArity;
				constexpr unsigned randomSlot = uniformSlot + sizeof...(CI);
				constexpr unsigned padSlot = randomSlot + (MapOverlapFunc::usesPRNG ? 1 : 0);
				constexpr size_t firstUniform = OutArity + InArity + Base::anyArity;

				metal::Launch launch;
				SKEPU_EXPAND(launch.whole(OI, get<OI>(std::forward<CallArgs>(args)...)));
				launch.whole(inputSlot, arg);
				SKEPU_EXPAND(launch.container(anySlot + 2 * (AI - OutArity - InArity), get<AI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.uniform(uniformSlot + (CI - firstUniform),
					static_cast<std::decay_t<std::tuple_element_t<CI - firstUniform, typename MapOverlapFunc::UniformArgs>>>(get<CI>(std::forward<CallArgs>(args)...))));
				if constexpr (MapOverlapFunc::usesPRNG)
				{
					// one random stream for the result; elements that mirror mode does not compute use none
					auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(outTotal);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				launch.uniform(padSlot, static_cast<T>(this->m_pad));
				launch.uniform(padSlot + 1, info);

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>(this->metalKey(true));
				const size_t maxThreads = skepu_mtl_max_threads(pipeline);
				size_t groupWidth = 32, groupHeight = std::max<size_t>(1, std::min<size_t>(8, maxThreads / groupWidth));
				if (lines == 1)
				{
					groupWidth = std::min<size_t>(256, maxThreads);
					groupHeight = 1;
				}

				std::vector<size_t> traceSizes;
				if constexpr (is_skepu_vector<std::decay_t<decltype(first)>>::value)
					traceSizes = {static_cast<size_t>(outLength)};
				else
					traceSizes = {static_cast<size_t>(first.total_rows()), static_cast<size_t>(first.total_cols())};

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch2d(pipeline, this->getLabel().c_str(), launch.args(), launch.count(),
					static_cast<size_t>(info.computed[1]), static_cast<size_t>(lines), groupWidth, groupHeight));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, true));
				arg.getParent().metalBinding().use(fence, false);
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, hasWriteAccess(MapOverlapFunc::anyAccessMode[AI - InArity - OutArity])));

				SKEPU_TRACE_CALL(trace_handle, mode == 0 ? "MapOverlap 1D" : (mode == 1 ? "MapOverlap RowWise" : "MapOverlap ColWise"), this,
					std::move(traceSizes),
					{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
					tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
					this->template randomID<MapOverlapFunc::randomCount>()
				);
			}
		}

	} // namespace backend
} // namespace skepu

#endif // SKEPU_METAL
