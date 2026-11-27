/*! \file scan_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the Scan skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  Launches that follow each other without the host waiting: each threadgroup scans its block of elements and gives the block's total; the totals are scanned
		 *  the same way, level by level, until one block has them; then each element gets the scanned total of the blocks before its own. An exclusive scan takes the
		 *  preceding element, with the initial value in front. The block scans are kept in scratch memory, so the result can be the input container.
		 */
		template<typename ScanFunc, typename CUDAScan, typename CUDAScanUpdate, typename CUDAScanAdd, typename CLKernel>
		template<typename OutIterator, typename InIterator>
		void Scan<ScanFunc, CUDAScan, CUDAScanUpdate, CUDAScanAdd, CLKernel>
		::MTL(size_t size, OutIterator res, InIterator arg, ScanMode mode, T initial)
		{
			if constexpr (!(metal::has_kernel<CLKernel> && metal::is_container_iterator<OutIterator>::value && metal::is_container_iterator<InIterator>::value))
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal Scan: label = '" << this->getLabel() << "'  size = " << size);
				if (size == 0)
					return;

				skepu_mtl_pipeline *scan = metal::pipeline<Kernel, 0>(), *add = metal::pipeline<Kernel, 1>();
				size_t group = 256;
				while (group > std::min(skepu_mtl_max_threads(scan), skepu_mtl_max_threads(add)))
					group >>= 1;

				// element counts of the levels: the elements, then the totals of the blocks, until there is one block
				std::vector<size_t> counts{size};
				while (counts.back() > group)
					counts.push_back((counts.back() + group - 1) / group);
				const size_t top = counts.size() - 1;

				// for each level, its block scans and its block totals; the totals are the elements of the next level
				auto aligned = [] (size_t bytes) { return (bytes + 255) & ~static_cast<size_t>(255); };
				std::vector<size_t> blockOffset(counts.size()), sumsOffset(counts.size());
				size_t offset = 0;
				for (size_t level = 0; level <= top; ++level)
				{
					blockOffset[level] = offset;
					offset = aligned(offset + counts[level] * sizeof(T));
					sumsOffset[level] = offset;
					offset = aligned(offset + ((counts[level] + group - 1) / group) * sizeof(T));
				}
				skepu_mtl_buffer *scratch = this->m_metal_scratch.get(offset);

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				const char *label = this->getLabel().c_str();
				metal::Fence fence;

				// scan the blocks, up the levels
				for (size_t level = 0; level <= top; ++level)
				{
					metal::Launch launch;
					if (level == 0)
						launch.iterator(0, arg);
					else
						launch.buffer(0, scratch, sumsOffset[level - 1]);
					launch.buffer(1, scratch, blockOffset[level]);
					launch.buffer(2, scratch, sumsOffset[level]);
					launch.uniform(3, static_cast<uint64_t>(counts[level]));
					launch.threadgroupMemory(0, group * sizeof(T));
					fence = metal::makeFence(metal::dispatch(scan, label, launch.args(), launch.count(), (counts[level] + group - 1) / group, group, 1));
					SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				}

				// add the totals, down the levels; the first level writes the result. A single top block is done unless it is also the first.
				auto addLevel = [&] (size_t level)
				{
					const bool first = level == 0;
					metal::Launch launch;
					launch.buffer(0, scratch, blockOffset[level]);
					launch.buffer(1, scratch, level < top ? blockOffset[level + 1] : blockOffset[level]);   // unused for a single block
					if (first)
						launch.iterator(2, res);
					else
						launch.buffer(2, scratch, blockOffset[level]);
					launch.uniform(3, static_cast<uint64_t>(counts[level]));
					launch.uniform(4, initial);
					launch.uniform(5, static_cast<uint32_t>(first && mode == ScanMode::Exclusive ? 1 : 0));
					fence = metal::makeFence(metal::dispatch(add, label, launch.args(), launch.count(), counts[level], group, 0));
					SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				};
				if (top == 0)
					addLevel(0);
				else
					for (size_t level = top; level-- > 0; )
						addLevel(level);

				res.getParent().metalBinding().use(fence, true);
				arg.getParent().metalBinding().use(fence, false);

				SKEPU_TRACE_CALL(trace_handle, "Scan", this, {size}, {res.getParent().getObjectID()}, {arg.getParent().getObjectID()}, {}, {});
			}
		}

	} // namespace backend
} // namespace skepu

#endif // SKEPU_METAL
