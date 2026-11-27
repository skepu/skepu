/*! \file map_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the Map skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  One launch, which is not waited for.
		 *
		 *  Kernel arguments, as code_gen_mtl.cpp declares them: the results, the element-wise vectors and matrices, each container of random access with its sizes
		 *  or its slice shape, the uniform arguments, the sizes of the call.
		 */
		template<size_t arity, typename MapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void Map<arity, MapFunc, CUDAKernel, CLKernel>
		::MTL(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container_iterator, MetalIterator<std::remove_reference_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>>...,
					MetalIterator<std::remove_reference_t<decltype(get<EI>(std::forward<CallArgs>(args)...))>>...>::value
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<AI>(std::forward<CallArgs>(args)...))>...>::value
				&& outArity + arity + 2 * anyArity + sizeof...(CI) + (MapFunc::usesPRNG ? 1 : 0) + 1 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				if (size == 0)
					return;
				using Kernel = metal::kernel_of_t<CLKernel>;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal Map: label = '" << this->getLabel() << "'  size = " << size);

				// the results and the element-wise arguments take the slots of their indices
				constexpr unsigned anySlot = outArity + arity;
				constexpr unsigned uniformSlot = anySlot + 2 * anyArity;
				constexpr unsigned randomSlot = uniformSlot + sizeof...(CI);
				constexpr unsigned infoSlot = randomSlot + (MapFunc::usesPRNG ? 1 : 0);
				constexpr size_t firstUniform = outArity + arity + anyArity;

				metal::Launch launch;
				SKEPU_EXPAND(launch.iterator(OI, get<OI>(std::forward<CallArgs>(args)...), this->m_strides[OI], size));
				SKEPU_EXPAND(launch.iterator(EI, get<EI>(std::forward<CallArgs>(args)...), this->m_strides[EI], size));
				SKEPU_EXPAND(launch.proxy(anySlot + 2 * (AI - outArity - arity), get<AI>(std::forward<CallArgs>(args)...),
					std::tuple_element_t<AI - arity - outArity, typename MapFunc::ProxyTags>{}, size, std::get<0>(get<0>(std::forward<CallArgs>(args)...).getParent().size_info())));
				SKEPU_EXPAND(launch.uniform(uniformSlot + (CI - firstUniform),
					static_cast<std::decay_t<std::tuple_element_t<CI - firstUniform, typename MapFunc::UniformArgs>>>(get<CI>(std::forward<CallArgs>(args)...))));
				// the random stream of the call starts at that of the program, which advances by what the call uses
				if constexpr (MapFunc::usesPRNG)
				{
					auto random = this->template prepareRandom<MapFunc::randomCount>(size);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				launch.info(infoSlot, iterator_index_base(get<0>(std::forward<CallArgs>(args)...)), size, get<0>(std::forward<CallArgs>(args)...).getParent().size_info());
				launch.strides(infoSlot + 1, this->m_strides);

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>();
				const size_t group = metal::mapGroupSize(pipeline);

				SKEPU_TRACE_START_EVENT(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), size, group, 0));

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, true));
				SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapFunc::anyAccessMode[AI - arity - outArity])));

#ifdef SKEPU_TRACING
				metal::wait(fence); // (a traced call has its time measured: it is waited for)
#endif
				SKEPU_TRACE_CALL(trace_handle, "Map", this, {size},
					{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
					tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
					this->template randomID<MapFunc::randomCount>()
				);
			}
		}

	} // namespace backend
} // namespace skepu

#endif // SKEPU_METAL
