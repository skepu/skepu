/*! \file mapoverlap_4d_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the MapOverlap4D and MapPool4D skeletons.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  As MapOverlap2D, see mapoverlap_2d_mtl.inl.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap4D<MapOverlapFunc, CUDAKernel, CLKernel>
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
				const int64_t out_i = first.size_i(), out_j = first.size_j(), out_k = first.size_k(), out_l = first.size_l();
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapOverlap4D: size = " << out_i << " x " << out_j << " x " << out_k << " x " << out_l << ", parity = " << static_cast<int>(p));

				metal::OverlapInfo info{};
				info.out[0] = out_i;
				info.out[1] = out_j;
				info.out[2] = out_k;
				info.out[3] = out_l;
								info.in[0] = arg.size_i();
				info.in[1] = arg.size_j();
				info.in[2] = arg.size_k();
				info.in[3] = arg.size_l();
								for (int d = 0; d < 4; ++d)
				{
					info.overlap[d] = this->m_overlap[d];
					info.stride[d] = this->m_strides[d];
					info.first[d] = this->m_mirror_mode ? this->m_overlap[d] : 0;
					info.computed[d] = info.out[d] - 2 * info.first[d];
					if (!this->isPool && !this->m_mirror_mode)
						info.offset[d] = region_offset(static_cast<size_t>(info.out[d]), static_cast<size_t>(info.in[d]), this->m_overlap[d], this->m_edge);
				}
				info.edge = static_cast<int64_t>(this->m_edge);
				info.parity = static_cast<int64_t>(p);
				info.origin = first.indexOrigin();

				if (info.computed[0] <= 0 || info.computed[1] <= 0 || info.computed[2] <= 0 || info.computed[3] <= 0)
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
					auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(out_i * out_j * out_k * out_l);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				launch.uniform(padSlot, static_cast<T>(this->m_pad));
				launch.uniform(padSlot + 1, info);

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>(this->metalKey(false));
				const size_t group = metal::mapGroupSize(pipeline);
				size_t threads = 1;
				for (int d = 0; d < 4; ++d)
					threads *= static_cast<size_t>(info.computed[d]);

				SKEPU_TRACE_START_EVENT(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), threads, group, 0));

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, true));
				arg.getParent().metalBinding().use(fence, false);
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, hasWriteAccess(MapOverlapFunc::anyAccessMode[AI - InArity - OutArity])));

#ifdef SKEPU_TRACING
				metal::wait(fence); // (a traced call has its time measured: it is waited for)
#endif
				SKEPU_TRACE_CALL(trace_handle, "MapOverlap 4D", this, {static_cast<size_t>(out_i), static_cast<size_t>(out_j), static_cast<size_t>(out_k), static_cast<size_t>(out_l)},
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
