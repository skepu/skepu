#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  One launch with a thread for each element of the result, over its window of the input.
		 *
		 *  Kernel arguments, as code_gen_mtl.cpp declares them: the results, the input, the containers of random access, the uniform arguments, the random state, the
		 *  sizes of the call, the pool size and stride.
		 */
		template<typename MapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapPool1D<MapFunc, CUDAKernel, CLKernel>
		::MTL(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container_iterator, std::decay_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>...,
					std::decay_t<decltype(get<EI>(std::forward<CallArgs>(args)...))>...>::value
				&& outArity + 1 + 2 * anyArity + sizeof...(CI) + (MapFunc::usesPRNG ? 1 : 0) + 2 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapPool1D: size = " << size);
				if (size == 0)
					return;

				constexpr unsigned anySlot = outArity + 1;
				constexpr unsigned uniformSlot = anySlot + 2 * anyArity;
				constexpr unsigned randomSlot = uniformSlot + sizeof...(CI);
				constexpr unsigned infoSlot = randomSlot + (MapFunc::usesPRNG ? 1 : 0);
				constexpr size_t firstUniform = outArity + 1 + anyArity;

				metal::Launch launch;
				SKEPU_EXPAND(launch.iterator(OI, get<OI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.iterator(EI, get<EI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.container(anySlot + 2 * (AI - outArity - 1), get<AI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.uniform(uniformSlot + (CI - firstUniform),
					static_cast<std::decay_t<std::tuple_element_t<CI - firstUniform, typename MapFunc::UniformArgs>>>(get<CI>(std::forward<CallArgs>(args)...))));
				if constexpr (MapFunc::usesPRNG)
				{
					auto random = this->template prepareRandom<MapFunc::randomCount>(size);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				launch.info(infoSlot, iterator_index_base(get<0>(std::forward<CallArgs>(args)...)), size, get<0>(std::forward<CallArgs>(args)...).getParent().size_info());
				launch.uniform(infoSlot + 1, std::array<uint64_t, 2>{static_cast<uint64_t>(this->m_pool_size), static_cast<uint64_t>(this->m_stride)});

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>();

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), size, metal::mapGroupSize(pipeline), 0));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, true));
				SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapFunc::anyAccessMode[AI - 1 - outArity])));

				SKEPU_TRACE_CALL(trace_handle, "MapPool 1D", this, {size},
					{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
					tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
					this->template randomID<MapFunc::randomCount>()
				);
			}
		}
	}
}

#endif // SKEPU_METAL
