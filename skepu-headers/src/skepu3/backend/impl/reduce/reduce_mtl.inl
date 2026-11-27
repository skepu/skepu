/*! \file reduce_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the Reduce skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  Reduction of a vector: one launch of threadgroups of up to 256 threads. A thread reduces the elements from its index in strides of the grid size, its group
		 *  reduces the threads in a tree to a partial result, and the host reduces the partial results and the start value when the result is read.
		 *
		 *  Kernel arguments: [[buffer(0)]] the vector, [[buffer(1)]] the partial results, [[buffer(2)]] the number of elements (uint),
		 *  [[threadgroup(0)]] a value for each thread of a group.
		 */
		template<typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		template<typename Iterator>
		Scalar<typename ReduceFunc::Ret> Reduce1D<ReduceFunc, CUDAKernel, CLKernel>
		::MTL(size_t size, T &res, Iterator arg)
		{
			if constexpr (!(metal::has_kernel<CLKernel> && metal::is_vector_iterator<Iterator>::value))
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
				return Scalar<T>(res);
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				constexpr size_t maxGroups = 1024;
				const size_t group = metal::reductionGroupSize(metal::pipeline<Kernel>());
				SKEPU_DEBUG_TEXT_LEVEL1("Metal Reduce: label = '" << this->getLabel() << "'  size = " << size);

				auto &parent = arg.getParent();
				const size_t groups = std::min((size + group - 1) / group, maxGroups);
				const uint32_t count = static_cast<uint32_t>(size);

				skepu_mtl_arg launchArgs[4] = {};
				launchArgs[0].kind = SKEPU_MTL_BUFFER;
				launchArgs[0].index = 0;
				launchArgs[0].buffer = parent.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(parent.data())), parent.size() * sizeof(T));
				launchArgs[0].offset = (arg.getAddress() - parent.data()) * sizeof(T);
				launchArgs[1].kind = SKEPU_MTL_BUFFER;
				launchArgs[1].index = 1;
				const std::shared_ptr<metal::ResultBuffer> partials = this->m_metal_results.take(maxGroups * sizeof(T));
				launchArgs[1].buffer = partials->memory.get(maxGroups * sizeof(T));
				launchArgs[2].kind = SKEPU_MTL_BYTES;
				launchArgs[2].index = 2;
				launchArgs[2].data = &count;
				launchArgs[2].size = sizeof(count);
				launchArgs[3].kind = SKEPU_MTL_THREADGROUP_MEMORY;
				launchArgs[3].index = 0;
				launchArgs[3].size = group * sizeof(T);

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(metal::pipeline<Kernel>(), this->getLabel().c_str(), launchArgs, 4, groups, group, 1));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				parent.metalBinding().use(fence, false);

				auto scalar_res = pendingScalar_MTL<T, T>(this->m_metal_results, partials, fence, [groups, start = res](const T *partial)
				{
					T result = start;
					for (size_t g = 0; g < groups; ++g)
						result = ReduceFunc::CPU(result, partial[g]);
					return result;
				});
				SKEPU_TRACE_CALL(trace_handle, "Reduce 1D-Full", this, {size}, tracing::scalar_labels(scalar_res), {parent.getObjectID()}, {}, {});
				return scalar_res;
			}
		}

		/*!
		 *  The rows of a matrix, or its columns in column mode, reduced to the elements of a vector by the second kernel of the type: a threadgroup for each row,
		 *  reducing in a tree. The start value is not an operand.
		 */
		template<typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		void Reduce1D<ReduceFunc, CUDAKernel, CLKernel>
		::MTLAxis(Vector<T> &res, Matrix<T> &arg)
		{
			if constexpr (!metal::has_kernel<CLKernel>)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				const size_t rows = arg.total_rows(), cols = arg.total_cols();
				const bool columns = this->m_mode == ReduceMode::ColWise;
				const size_t count = columns ? cols : rows, length = columns ? rows : cols;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal Reduce (Matrix 1D): rows = " << rows << ", cols = " << cols);
				if (count == 0 || length == 0)
					return;

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel, 1>();
				size_t group = metal::reductionGroupSize(pipeline);
				while (group > 32 && group / 2 >= length)
					group /= 2;

				metal::Launch launch;
				launch.whole(0, arg);
				launch.whole(1, res);
				launch.uniform(2, static_cast<uint64_t>(rows));
				launch.uniform(3, static_cast<uint64_t>(cols));
				launch.uniform(4, static_cast<uint32_t>(columns ? 1 : 0));
				launch.threadgroupMemory(0, group * sizeof(T));

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), count, group, 1));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				res.metalBinding().use(fence, true);
				arg.metalBinding().use(fence, false);

				SKEPU_TRACE_CALL(trace_handle, "Reduce 1D-Partial", this, {count, length}, {res.getParent().getObjectID()}, {arg.getParent().getTraceObjectID()}, {}, {});
			}
		}


		/*!
		 *  2D reduction, which waits for the device: the rows, or columns, are reduced to a vector in scratch memory, and the host applies the start value of the rows
		 *  to its elements. The vector is then reduced with the column function, with the start value of the columns as the first operand.
		 */
		template<typename ReduceFuncRowWise, typename ReduceFuncColWise, typename CUDARowWise, typename CUDAColWise, typename CLKernel>
		typename ReduceFuncRowWise::Ret Reduce2D<ReduceFuncRowWise, ReduceFuncColWise, CUDARowWise, CUDAColWise, CLKernel>
		::MTL2D(T &res, Matrix<T> &arg)
		{
			if constexpr (!metal::has_kernel<CLKernel>)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
				return res;
			}
			else
			{
				using Kernel = metal::kernel_of_t<CLKernel>;
				constexpr size_t maxGroups = 1024;
				const size_t rows = arg.total_rows(), cols = arg.total_cols();
				const bool columns = this->m_mode == ReduceMode::ColWise;
				const size_t count = columns ? cols : rows, length = columns ? rows : cols;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal Reduce (2D): rows = " << rows << ", cols = " << cols);
				const T startValue = res;
				if (count == 0 || length == 0)
					return res;

				SKEPU_TRACE_START_EVENT(trace_handle);
				SKEPU_TRACE_DEVICE_BEGIN_MTL(trace_handle);
				skepu_mtl_buffer *scratch = this->m_metal_scratch.get(count * sizeof(T));

				{
					skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel, 1>();
					size_t group = metal::reductionGroupSize(pipeline);
					while (group > 32 && group / 2 >= length)
						group /= 2;

					metal::Launch launch;
					launch.whole(0, arg);
					launch.buffer(1, scratch);
					launch.uniform(2, static_cast<uint64_t>(rows));
					launch.uniform(3, static_cast<uint64_t>(cols));
					launch.uniform(4, static_cast<uint32_t>(columns ? 1 : 0));
					launch.threadgroupMemory(0, group * sizeof(T));
					metal::Fence first = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), count, group, 1));
					SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, first);
					metal::wait(first);
				}

				T *lines = static_cast<T *>(this->m_metal_scratch.contents());
				for (size_t i = 0; i < count; ++i)
					lines[i] = ReduceFuncRowWise::CPU(this->m_row_start, lines[i]);

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel, 2>();
				const size_t group = metal::reductionGroupSize(pipeline);
				const size_t groups = std::min((count + group - 1) / group, maxGroups);

				metal::Launch launch;
				launch.buffer(0, scratch);
				launch.buffer(1, this->m_metal_partials.get(maxGroups * sizeof(T)));
				launch.uniform(2, static_cast<uint32_t>(count));
				launch.threadgroupMemory(0, group * sizeof(T));
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), groups, group, 1));
				SKEPU_TRACE_DEVICE_FENCE_MTL(trace_handle, fence);
				arg.metalBinding().use(fence, false);
				metal::wait(fence);

				const T *partial = static_cast<const T *>(this->m_metal_partials.contents());
				T result = partial[0];
				for (size_t g = 1; g < groups; ++g)
					result = ReduceFuncColWise::CPU(result, partial[g]);
				res = ReduceFuncColWise::CPU(startValue, result);

				auto scalar = Scalar<T>(res);
				SKEPU_TRACE_CALL(trace_handle, "Reduce 2D", this, {rows, cols}, tracing::scalar_labels(scalar), {arg.getParent().getObjectID()}, {}, {});
				return res;
			}
		}

	} // namespace backend
} // namespace skepu

#endif // SKEPU_METAL
