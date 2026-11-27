/*! \file mapoverlap_2d_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the MapOverlap2D and MapPool2D skeletons.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  One launch with a thread for each computed element of the result, over its region of the input with the edge handling of the region, or over its pool window.
		 *  An update mode makes one launch for each parity.
		 *
		 *  Kernel arguments, as code_gen_mtl.cpp declares them: the results, the input, the containers of random access, the uniform arguments, the random state, the
		 *  pad value, the settings of the call.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap2D<MapOverlapFunc, CUDAKernel, CLKernel>
		::helper_Metal(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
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
				const int64_t out_rows = first.size_i(), out_cols = first.size_j();
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapOverlap2D: size = " << out_rows << " x " << out_cols << ", parity = " << static_cast<int>(p));

				// The input position of result element (0, 0), as in the other backends: the overlap with Edge::None, else half the size difference. A pool starts at its first
				// window; in mirror mode the result and the input are aligned.
				metal::OverlapInfo info{};
				info.out[0] = out_rows;                     info.out[1] = out_cols;
				info.in[0] = arg.size_i();                  info.in[1] = arg.size_j();
				for (int d = 0; d < 2; ++d)
				{
					info.overlap[d] = this->m_overlap[d];
					info.stride[d] = this->m_strides[d];
					info.first[d] = this->m_mirror_mode ? this->m_overlap[d] : 0;
					info.computed[d] = info.out[d] - 2 * info.first[d];
					if (!this->isPool && !this->m_mirror_mode)
					{
						// unsigned as in the other backends: index * stride + offset is the same modulo 2^64
						const size_t shift = this->m_edge == Edge::None ? static_cast<size_t>(this->m_overlap[d]) : (static_cast<size_t>(info.in[d]) - static_cast<size_t>(info.out[d])) / 2;
						info.offset[d] = static_cast<int64_t>(shift * static_cast<size_t>(this->m_strides[d]));
					}
				}
				info.edge = static_cast<int64_t>(this->m_edge);
				info.parity = static_cast<int64_t>(p);
				info.origin = first.indexOrigin();   // the first row of this part in the whole distributed matrix

				if (info.computed[0] <= 0 || info.computed[1] <= 0)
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
					auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(out_rows * out_cols);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				launch.uniform(padSlot, static_cast<T>(this->m_pad));
				launch.uniform(padSlot + 1, info);

				// The tiled kernel, in which a threadgroup loads its input and halo into threadgroup memory, is used for large regions at consecutive positions.
				// SKEPU_METAL_TILE=0 disables it; 1 uses it whenever possible.
				skepu_mtl_pipeline *pipeline = nullptr;
				size_t groupWidth = 32, groupHeight = 8, tileBytes = 0;
				if constexpr (metal::has_tiled<Kernel>::value)
				{
					const char *mode = std::getenv("SKEPU_METAL_TILE");
					const bool forced = mode && mode[0] == '1', off = mode && mode[0] == '0';
					const int64_t taps = (2 * info.overlap[0] + 1) * (2 * info.overlap[1] + 1);
					if (!off && !this->isPool && info.stride[0] == 1 && info.stride[1] == 1 && (forced || taps >= 81))
					{
						// the tallest group whose tile fits
						for (size_t height = 8; height >= 1; height /= 2)
						{
							const size_t bytes = (height + 2 * info.overlap[0]) * (groupWidth + 2 * info.overlap[1]) * sizeof(T);
							if (bytes <= skepu_mtl_max_threadgroup_memory())
							{
								tracing::CompileScope compile_scope(this->getObjectIDForTrace(), this->getLabel());
								skepu_mtl_pipeline *tiled = metal::pipeline<Kernel, 3>(this->metalKey(false));
								if (tiled && groupWidth * height <= skepu_mtl_max_threads(tiled))
								{
									pipeline = tiled;
									groupHeight = height;
									tileBytes = bytes;
								}
								break;
							}
						}
					}
				}
				if (!pipeline)
				{
					pipeline = metal::pipeline<Kernel>(this->metalKey(false));
					groupHeight = std::max<size_t>(1, std::min<size_t>(8, skepu_mtl_max_threads(pipeline) / groupWidth));
				}

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch2dTile(pipeline, this->getLabel().c_str(), launch.args(), launch.count(),
					static_cast<size_t>(info.computed[1]), static_cast<size_t>(info.computed[0]), groupWidth, groupHeight, tileBytes));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, true));
				arg.metalBinding().use(fence, false);
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapOverlapFunc::anyAccessMode[AI - InArity - OutArity])));

				SKEPU_TRACE_CALL(trace_handle, "MapOverlap 2D", this, {static_cast<size_t>(out_rows), static_cast<size_t>(out_cols)},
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
