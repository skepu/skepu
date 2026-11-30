/*! \file mapreduce_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the MapReduce skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		// the reduction of the partial results of value I and, with apply, the start value
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t I, typename Partial>
		auto MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::combinePartials_MTL(const Partial *partial, size_t groups, const Ret &startValue, bool apply)
		{
			Partial result = partial[0];
			for (size_t g = 1; g < groups; ++g)
				result = ReduceFunc::CPU(result, partial[g]);
			if (apply)
				result = ReduceFunc::CPU(result, get_or_return<I>(startValue));
			return result;
		}

		/*!
		 *  One launch of threadgroups: each thread maps and reduces the elements from its index in strides of the grid size, each group reduces the results of its
		 *  threads to a partial result, and the host reduces the partial results and the start value when the result is read.
		 *
		 *  Kernel arguments as for Map (map_mtl.inl), with the partial results in place of the results, and the threadgroup memory of a group for each result.
		 */
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::MTL(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container_iterator, MetalIterator<std::remove_reference_t<decltype(get<EI>(std::forward<CallArgs>(args)...))>>...>::value
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<AI>(std::forward<CallArgs>(args)...))>...>::value
				&& outArity + arity + 2 * anyArity + sizeof...(CI) + (MapFunc::usesPRNG ? 1 : 0) + 2 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
				return scalar_wrapper_t<Ret>(res);
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				constexpr size_t maxGroups = 1024;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapReduce: label = '" << this->getLabel() << "'  size = " << size);

				const Ret startValue = res;
				if (size == 0)
					return scalar_wrapper_t<Ret>(res);

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>();
				const size_t group = metal::reductionGroupSize(pipeline);
				const size_t groups = std::min((size + group - 1) / group, maxGroups);

				// each container of random access takes two slots
				constexpr unsigned anySlot = outArity + arity;
				constexpr unsigned uniformSlot = anySlot + 2 * anyArity;
				constexpr unsigned randomSlot = uniformSlot + sizeof...(CI);
				constexpr unsigned infoSlot = randomSlot + (MapFunc::usesPRNG ? 1 : 0);
				constexpr size_t firstUniform = arity + anyArity;

				// the bytes of the partial result of a group, for each value and up to it: the values follow each other in one buffer
				constexpr std::array<size_t, outArity> widths{sizeof(ReducedValue<OI>)...};
				std::array<size_t, outArity + 1> offsets{};
				for (size_t k = 0; k < outArity; ++k)
					offsets[k + 1] = offsets[k] + widths[k];
				const size_t bytes = maxGroups * offsets[outArity];

				metal::Launch launch;
				const std::shared_ptr<metal::ResultBuffer> partials = this->m_metal_results.take(bytes);
				skepu_mtl_buffer *memory = partials->memory.get(bytes);
				SKEPU_EXPAND(launch.buffer(OI, memory, maxGroups * offsets[OI]));
				SKEPU_EXPAND(launch.iterator(outArity + EI, get<EI>(std::forward<CallArgs>(args)...), this->m_strides[EI], size));
				SKEPU_EXPAND(launch.proxy(anySlot + 2 * (AI - arity), get<AI>(std::forward<CallArgs>(args)...), std::tuple_element_t<AI - arity, typename MapFunc::ProxyTags>{}));
				SKEPU_EXPAND(launch.uniform(uniformSlot + (CI - firstUniform),
					static_cast<std::decay_t<std::tuple_element_t<CI - firstUniform, typename MapFunc::UniformArgs>>>(get<CI>(std::forward<CallArgs>(args)...))));
				if constexpr (MapFunc::usesPRNG)
				{
					auto random = this->template prepareRandom<MapFunc::randomCount>(size);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				launch.info(infoSlot, index_base_of_first_elwise<sizeof...(EI)>(std::forward<CallArgs>(args)...) + this->m_default_origin, size,
					size_info(defaultDim{}, this->default_size_i, this->default_size_j, this->default_size_k, this->default_size_l, get<EI>(std::forward<CallArgs>(args)...)...));
				if constexpr (arity > 0)
					launch.strides(infoSlot + 1, this->m_strides);
				SKEPU_EXPAND(launch.threadgroupMemory(OI, group * sizeof(ReducedValue<OI>)));

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), groups, group, 1));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapFunc::anyAccessMode[AI - arity])));

				auto scalar = [&]
				{
					// only a single result can be pending
					if constexpr (std::is_same_v<scalar_wrapper_t<Ret>, Scalar<Ret>>)
						return pendingScalar_MTL<Ret, RedType>(this->m_metal_results, partials, fence,
							[groups, startValue, apply = this->m_apply_start](const RedType *partial) -> Ret
							{
								return combinePartials_MTL<0>(partial, groups, startValue, apply);
							});
					else
					{
						metal::wait(fence);
						const char *contents = static_cast<const char *>(partials->memory.contents());
						Ret result = startValue;
						SKEPU_EXPAND(get_or_return<OI>(result) = combinePartials_MTL<OI>(reinterpret_cast<const ReducedValue<OI> *>(contents + maxGroups * offsets[OI]),
							groups, startValue, this->m_apply_start));
						return scalar_wrapper_t<Ret>(result);
					}
				}();
				SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(scalar),
					{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
					tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
					this->template randomID<MapFunc::randomCount>()
				);
				return scalar;
			}
		}

		/*!
		 *  A reduction over slices into containers, see PartialCL: one kernel reduces the chunks of the slices for each element of the outputs, a second combines the
		 *  chunks with the start value. Neither launch is waited for.
		 *
		 *  Arguments of the first kernel: a buffer of chunks for each result, the containers of random access, the uniform arguments, the sizes of the call, the
		 *  chunking. Of the second: those buffers, the outputs, the numbers of elements and chunks, whether to use the start values, the start values.
		 */
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::PartialMTL(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...> oi, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>...,
					std::decay_t<decltype(get<AI + outArity>(std::forward<CallArgs>(args)...))>...>::value
				&& outArity + 2 * anyArity + sizeof...(CI) + 2 <= 31 && 3 * outArity + 3 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				if (total == 0)
					return;
				// without slices the outputs are the start values
				if (extent == 0)
					return this->PartialCPU(total, extent, dims, oi, ai, ci, std::forward<CallArgs>(args)...);
				using Kernel = metal::kernel_of_t<CLKernel>;
				const size_t chunks = partialReductionChunks(total, extent);
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapReduce into containers: label = '" << this->getLabel() << "'  " << total << " elements, " << extent << " slices each, " << chunks << " chunks");

				constexpr unsigned uniformSlot = outArity + 2 * anyArity;
				constexpr unsigned infoSlot = uniformSlot + sizeof...(CI);

				skepu_mtl_buffer *chunkResults[] = {this->m_metal_chunks[OI].get(chunks * total * sizeof(PartialValue<OI>))...};

				metal::Launch launch;
				SKEPU_EXPAND(launch.buffer(OI, chunkResults[OI]));
				SKEPU_EXPAND(launch.proxy(outArity + 2 * (AI - arity), get<AI + outArity>(std::forward<CallArgs>(args)...), std::tuple_element_t<AI - arity, typename MapFunc::ProxyTags>{}));
				SKEPU_EXPAND(launch.uniform(uniformSlot + (CI - anyArity),
					static_cast<std::decay_t<std::tuple_element_t<CI - anyArity, typename MapFunc::UniformArgs>>>(get<CI + outArity>(std::forward<CallArgs>(args)...))));
				launch.info(infoSlot, this->m_partial_origin, total, dims);
				launch.uniform(infoSlot + 1, metal::Chunking{extent, chunks});

				metal::Launch combine;
				SKEPU_EXPAND(combine.buffer(OI, chunkResults[OI]));
				SKEPU_EXPAND(combine.whole(outArity + OI, get<OI>(std::forward<CallArgs>(args)...)));
				combine.uniform(2 * outArity, static_cast<uint64_t>(total));
				combine.uniform(2 * outArity + 1, static_cast<uint64_t>(chunks));
				combine.uniform(2 * outArity + 2, static_cast<uint32_t>(this->m_apply_start));
				SKEPU_EXPAND(combine.uniform(2 * outArity + 3 + OI, static_cast<PartialValue<OI>>(get_or_return<OI>(this->m_start))));

				skepu_mtl_pipeline *reduce = metal::pipeline<Kernel, 1>(), *add = metal::pipeline<Kernel, 2>();
				// the threadgroups: along the elements, then the chunks
				const size_t group = metal::mapGroupSize(reduce);
				const size_t width = std::min(group, total);

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch2d(reduce, this->getLabel().c_str(), launch.args(), launch.count(),
					total, chunks, width, std::min(group / width, chunks)));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				fence = metal::makeFence(metal::dispatch(add, this->getLabel().c_str(), combine.args(), combine.count(), total, metal::mapGroupSize(add), 0));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, true));
				SKEPU_EXPAND(get<AI + outArity>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapFunc::anyAccessMode[AI - arity])));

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

#endif // SKEPU_METAL
