/*! \file mapreduce.h
 *  \brief Contains a class declaration for the MapReduce skeleton.
 */

#ifndef MAPREDUCE_H
#define MAPREDUCE_H

namespace skepu
{
	namespace backend
	{
		/*!
		*  \ingroup skeletons
		*/
		/*!
		*  \class MapReduce
		*
		*  \brief A class representing the MapReduce skeleton.
		*
		*  This class defines the MapReduce skeleton which is a combination of the Map and Reduce operations. It produces
		*  the same result as if one would first Map one or more vectors (matrices) to a result vector (matrix), then do a reduction on that result.
		*  It is provided since it combines the mapping and reduction in the same computation kernel and therefore avoids some
		*  synchronization, which speeds up the calculation. Once instantiated, it is meant to be used as a function and therefore overloading
		*  \p operator(). There are several overloaded versions of this operator that can be used depending on how many elements
		*  the mapping function uses (one, two or three). There are also variants which takes iterators as inputs and those that
		*  takes whole containers (vectors, matrices).
		*/
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		class MapReduce : public SkeletonBase
		{
		public:
			SKEPU_CHAIN_SKELETON_SETTERS(SkeletonBase)
			MapReduce(std::string label, CUDAKernel mapreduce, CUDAReduceKernel reduce, CUDAPartialKernels partial)
			: SkeletonBase{label}, m_cuda_kernel(mapreduce), m_cuda_reduce_kernel(reduce), m_cuda_partial_kernels(partial)
			{
#ifdef SKEPU_OPENCL
				this->template prepareOpenCL<CLKernel>(any_uf_requires_double<MapFunc, ReduceFunc>::value);
#endif
#ifdef SKEPU_METAL
				this->prepareMetal(any_uf_requires_double<MapFunc, ReduceFunc>::value);
#endif
			}

			static constexpr auto skeletonType = SkeletonType::MapReduce;
			using ResultArg = std::tuple<>;
			using ElwiseArgs = typename MapFunc::ElwiseArgs;
			using ContainerArgs = typename MapFunc::ContainerArgs;
			using UniformArgs = typename MapFunc::UniformArgs;
			static constexpr bool prefers_matrix = MapFunc::prefersMatrix;

		private:
			CUDAKernel m_cuda_kernel;
			CUDAReduceKernel m_cuda_reduce_kernel;
			CUDAPartialKernels m_cuda_partial_kernels; // the kernels of the reduction over slices into containers (skepu::backend::PartialKernels_CU), or false
			size_t default_size_i = 0;
			size_t default_size_j = 0;
			size_t default_size_k = 0;
			size_t default_size_l = 0;
			StrideList<arity> m_strides{};

			static constexpr size_t outArity = MapFunc::outArity;
			static constexpr size_t numArgs = MapFunc::totalArity - (MapFunc::indexed ? 1 : 0)  - (MapFunc::usesPRNG ? 1 : 0);
			static constexpr size_t anyArity = std::tuple_size<typename MapFunc::ContainerArgs>::value;
			static constexpr size_t sliceArity = count_slice_tags<typename MapFunc::ProxyTags>::value;
			static constexpr typename make_pack_indices<outArity, 0>::type out_indices{};
			static constexpr typename make_pack_indices<arity, 0>::type elwise_indices{};
			static constexpr typename make_pack_indices<arity + anyArity, arity>::type any_indices{};
			static constexpr typename make_pack_indices<numArgs, arity + anyArity>::type const_indices{};
			
			using TempIndexType = typename std::conditional<MapFunc::indexed, typename MapFunc::IndexType, skepu::Index1D>::type;
			using defaultDim = index_dimension<TempIndexType>;

			using F = ConditionalIndexForwarder<MapFunc::indexed, MapFunc::usesPRNG, decltype(&MapFunc::CPU)>;
			using Ret = typename MapFunc::Ret;
			using RedType = typename ReduceFunc::Ret;

#ifdef SKEPU_METAL
			// the partial results of the groups, which the host reads
			metal::ResultBuffers m_metal_results;
			// the chunk results of a reduction over slices, a buffer for each result
			std::array<metal::SharedBuffer, outArity> m_metal_chunks;
#endif

			Ret m_start{};
			bool m_apply_start = true;
			SparsePolicy m_sparse_policy = SparsePolicy::SamePattern;
			double m_implicit_zero = 0;
			ReduceMode m_reduce_mode = ReduceMode::RowWise;
			size_t m_default_origin = 0;

		public:
			auto &setStartValue(Ret val)
			{
				this->m_start = val;
				return *this;
			}

			const Ret &startValue() const { return this->m_start; }

			// With false, the result of the skeleton is the reduction of the mapped elements alone: the start value is not
			// an operand. (A process of a distributed reduction that is not the one that has the start value.)
			auto &setApplyStartValue(bool apply)
			{
				this->m_apply_start = apply;
				return *this;
			}

			// The number, in the sequence of the indices of the default size, of the first index (of a part of an index space that
			// is distributed over processes)
			auto &setDefaultOrigin(size_t origin)
			{
				this->m_default_origin = origin;
				return *this;
			}

			// How sparse inputs of different patterns are combined (see Map)
			auto &setSparsePolicy(SparsePolicy policy)
			{
				this->m_sparse_policy = policy;
				return *this;
			}

			auto &setImplicitZero(double zero)
			{
				this->m_implicit_zero = zero;
				return *this;
			}

			// For a sparse input and an output Vector: the direction of the reduction (only the rows, so far)
			auto &setReduceMode(ReduceMode mode)
			{
				this->m_reduce_mode = mode;
				return *this;
			}

			auto &setDefaultSize(size_t i, size_t j = 0, size_t k = 0, size_t l = 0)
			{
				this->default_size_i = i;
				this->default_size_j = j;
				this->default_size_k = k;
				this->default_size_l = l;
				return *this;
			}

			template<typename... S>
			auto &setStride(S... strides)
			{
				this->m_strides = StrideList<arity>(strides...);
				return *this;
			}

			// Where the instance and its user functions are defined (for the tracer)
			void traceDefinition(tracing::Definition &definition) const override { definition.template describe<MapFunc, ReduceFunc>(); }


			void traceParameters(tracing::Parameters &parameters) const override
			{
				if constexpr (arity > 0)
				{
					int strides[arity];
					bool strided = false;
					for (size_t i = 0; i < arity; ++i)
						strided |= (strides[i] = this->m_strides[i]) != 1;
					if (strided)
						parameters.add("strides", strides, arity);
				}
				parameters.addNumber("start_value", this->m_start);
			}

			template<typename... Args>
			void tune(Args&&... args)
			{
				tuner::tune(*this, std::forward<Args>(args)...);
			}

			// With sparse input(s): the mapped entries of each row are reduced, to an element of the output Vector for each row
			template<typename R, typename S, typename... CallArgs, SKEPU_REQUIRES(arity > 0 && sizeof...(CallArgs) + 2 == numArgs + 1)>
			Vector<R> &operator()(Vector<R> &out, SparseMatrix<S> &arg1, CallArgs&&... args)
			{
				return this->sparseRowsCall(out, arg1, std::forward<CallArgs>(args)...);
			}

			template<typename R, typename S, typename... CallArgs, SKEPU_REQUIRES(arity > 0 && sizeof...(CallArgs) + 2 == numArgs + 1)>
			Vector<R> &operator()(Vector<R> &out, const SparseMatrix<S> &arg1, CallArgs&&... args)
			{
				return this->sparseRowsCall(out, arg1, std::forward<CallArgs>(args)...);
			}

			template<typename R, typename S, typename... CallArgs>
			Vector<R> &sparseRowsCall(Vector<R> &out, const SparseMatrix<S> &arg1, CallArgs&&... args)
			{
				static_assert(outArity == 1, "MapReduce of the rows of sparse matrices: the map function must have one return value");
				static_assert(!MapFunc::usesPRNG, "MapReduce of the rows of sparse matrices: the map function cannot use random numbers");
				if (this->m_reduce_mode != ReduceMode::RowWise)
					SKEPU_ERROR("MapReduce of a sparse matrix: only the reduction of the rows is supported (use the transpose for columns)");
				auto sparse_guard = sparse_prepare<0, arity>(this->m_sparse_policy, this->m_implicit_zero, arg1, args...);
				return this->sparseRows(elwise_indices, any_indices, const_indices, out, arg1, std::forward<CallArgs>(args)...);
			}

			template<size_t... EI, size_t... AI, size_t... CI, typename R, typename... CallArgs>
			Vector<R> &sparseRows(pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Vector<R> &out, CallArgs&&... args)
			{
				const SparsePatternPtr &pattern = get<0>(std::forward<CallArgs>(args)...).pattern();
				const size_t rows = pattern->rows();
				if (out.size() != rows)
					SKEPU_ERROR("MapReduce: the output Vector has " << out.size() << " elements, and the sparse matrix " << rows << " rows");
				SKEPU_DEBUG_TEXT_LEVEL1("MapReduce of sparse rows: rows = " << rows << " nnz = " << pattern->nnz());

				this->selectBackend(pattern->nnz());
				SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().updateHost());
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapFunc::anyAccessMode[AI-arity])));
				out.invalidateDeviceData();

				auto random = this->template prepareRandom<MapFunc::randomCount>(rows);
				SKEPU_TRACE_START_EVENT(trace_handle);
				auto elwise = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).begin()...);
				const SparseIndex *offsets = pattern->row_offsets().data(), *columns = pattern->col_indices().data();
				R *result = out.getAddress();

				auto row = [&](size_t r)
				{
					Ret res = this->m_start;
					for (SparseIndex k = offsets[r]; k < offsets[r + 1]; ++k)
					{
						const Index2D index{r, (size_t)columns[k]};
						Ret temp = F::forward(MapFunc::CPU, index, random,
							std::get<EI>(elwise)(k)...,
							get<AI>(std::forward<CallArgs>(args)...).hostProxy(std::get<AI-arity>(typename MapFunc::ProxyTags{}), index)...,
							get<CI>(std::forward<CallArgs>(args)...)...
						);
						res = ReduceFunc::CPU(res, temp);
					}
					result[r] = res;
				};

#ifdef SKEPU_OPENMP
				if (this->m_selected_spec->activateBackend() == Backend::Type::OpenMP)
				{
#pragma omp parallel for schedule(runtime)
					for (size_t r = 0; r < rows; ++r)
						row(r);
				}
				else
#endif
				{
					for (size_t r = 0; r < rows; ++r)
						row(r);
				}

				SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {pattern->nnz()},
					{out.getObjectID()},
					{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
					tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
					this->template randomID<MapFunc::randomCount>()
				);
				return out;
			}

			// For first elwise argument as container
			template<typename First, template<class> class Container, typename... CallArgs, SKEPU_REQUIRES(arity > 0 && is_skepu_container<Container<First>>::value)>
			scalar_wrapper_t<Ret> operator()(Container<First> &arg1, CallArgs&&... args)
			{
				auto sparse_guard = sparse_prepare<0, arity>(this->m_sparse_policy, this->m_implicit_zero, arg1, args...);
				return backendDispatch(
					out_indices, elwise_indices, any_indices, const_indices,
					arg1.size() / this->m_strides[0], arg1,
					std::forward<CallArgs>(args)...
				);
			}

			template<typename First, template<class> class Container, typename... CallArgs, SKEPU_REQUIRES(arity > 0 && is_skepu_container<Container<First>>::value)>
			scalar_wrapper_t<Ret> operator()(const Container<First> &arg1, CallArgs&&... args)
			{
				return (*this)(const_cast<Container<First> &>(arg1), std::forward<CallArgs>(args)...);
			}

			// For first elwise argument as iterator
			template<typename Iterator, typename... CallArgs, SKEPU_REQUIRES(arity > 0 && sizeof...(CallArgs) + 1 == numArgs)>
			scalar_wrapper_t<Ret> operator()(Iterator arg1, Iterator arg1_end, CallArgs&&... args)
			{
				return backendDispatch(
					out_indices, elwise_indices, any_indices, const_indices,
					(arg1_end - arg1) / this->m_strides[0], arg1,
					std::forward<CallArgs>(args)...
				);
			}

			// For no elwise arguments
			template<typename... CallArgs, SKEPU_REQUIRES(sizeof...(CallArgs) == numArgs)>
			scalar_wrapper_t<Ret> operator()(CallArgs&&... args)
			{
				size_t size = this->default_size_i;
				if constexpr (sliceArity > 0)
				{
					// the reduction is over the slices of the slice arguments; an index of the function is the number of the slice
					static_assert(!MapFunc::indexed || defaultDim::value == 1, "A MapReduce with slice arguments and no output container has an Index1D: the number of the slice");
					size = this->template sliceExtent<0>(any_indices, std::forward<CallArgs>(args)...);
				}
				else
				{
					if (defaultDim::value >= 2) size *= this->default_size_j;
					if (defaultDim::value >= 3) size *= this->default_size_k;
					if (defaultDim::value >= 4) size *= this->default_size_l;

					if (size == 0)
						SKEPU_WARNING("MapReduce<0> default size not set or set to 0.")
				}

				return this->backendDispatch(
					out_indices, elwise_indices, any_indices, const_indices,
					size,
					std::forward<CallArgs>(args)...
				);
			}

			// With slice arguments and the output containers first: the reduction over the slices into the containers (a partial reduction). For each element of
			// the outputs the function is called for each slice, with the index of the element, and the results are combined in the order of the slices.
			template<typename... CallArgs, SKEPU_REQUIRES(arity == 0 && (sliceArity > 0) && sizeof...(CallArgs) == numArgs + outArity)>
			auto &operator()(CallArgs&&... args)
			{
				return this->partialSlices(out_indices, any_indices, const_indices, std::forward<CallArgs>(args)...);
			}

		private:
			// The number of slices of the slice arguments, which must agree: the extent of the reduction over them. `Offset` is the number of arguments before the proxies.
			template<size_t Offset, size_t... AI, typename... CallArgs>
			size_t sliceExtent(pack_indices<AI...>, CallArgs&&... args)
			{
				size_t extent = 0;
				bool first = true;
				auto note = [&](size_t n)
				{
					if (first) { extent = n; first = false; }
					else if (n != extent)
						SKEPU_ERROR("MapReduce: the slice arguments have " << extent << " and " << n << " slices (the leading extents that the slices are along must agree)");
				};
				(void)std::initializer_list<int>{ ([&] {
					using Tag = std::tuple_element_t<AI - arity, typename MapFunc::ProxyTags>;
					if constexpr (is_slice_tag<Tag>::value)
						note(get<Offset + AI>(std::forward<CallArgs>(args)...).sliceCount(Tag{}));
				}(), 0)... };
				return extent;
			}

			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			auto &partialSlices(pack_indices<OI...> oi, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
			{
				static_assert(MapFunc::indexed, "A MapReduce that reduces into containers has an index parameter: the element of the output that a call is for");
				static_assert(!MapFunc::usesPRNG, "A MapReduce that reduces into containers cannot use random numbers yet");
				auto &first_out = get<0>(std::forward<CallArgs>(args)...);
				const auto dims = first_out.size_info();
				const size_t total = first_out.size();
				this->m_partial_origin = first_out.linearIndexOrigin();
				if (((get<OI>(std::forward<CallArgs>(args)...).size() != total) || ...))
					SKEPU_ERROR("MapReduce: the output containers have different sizes");
				const size_t extent = sliceExtent<outArity>(pack_indices<AI...>{}, std::forward<CallArgs>(args)...);
				SKEPU_DEBUG_TEXT_LEVEL1("MapReduce into containers: " << total << " elements, " << extent << " slices each");

#ifdef SKEPU_METAL
				this->m_metal_capable = this->metalPartialCapable(oi, ai, ci, std::forward<CallArgs>(args)...);
#endif
				this->selectBackend(total * extent);

				switch (this->m_selected_spec->activateBackend())
				{
#ifdef SKEPU_METAL
				case Backend::Type::Metal:
					this->PartialMTL(total, extent, dims, oi, ai, ci, std::forward<CallArgs>(args)...);
					return first_out;
#endif
				case Backend::Type::Hybrid:
					SKEPU_ERROR("MapReduce into containers over slices is not supported by the Hybrid backend yet");
					return first_out;
				case Backend::Type::CUDA:
#ifdef SKEPU_CUDA
					this->PartialCUDA(total, extent, dims, oi, ai, ci, std::forward<CallArgs>(args)...);
					return first_out;
#else
					SKEPU_ERROR("MapReduce into containers over slices: this program was not built for CUDA");
					return first_out;
#endif
				case Backend::Type::OpenCL:
#ifdef SKEPU_OPENCL
					this->PartialCL(total, extent, dims, oi, ai, ci, std::forward<CallArgs>(args)...);
					return first_out;
#else
					SKEPU_ERROR("MapReduce into containers over slices: this program was not built for OpenCL");
					return first_out;
#endif
				case Backend::Type::OpenMP:
#ifdef SKEPU_OPENMP
					this->PartialOMP(total, extent, dims, oi, ai, ci, std::forward<CallArgs>(args)...);
					return first_out;
#endif
				default:
					this->PartialCPU(total, extent, dims, oi, ai, ci, std::forward<CallArgs>(args)...);
					return first_out;
				}
			}

			// The result of the function for the element `index` of the outputs and the slice r
			template<size_t... AI, size_t... CI, typename Random, typename Index, typename... CallArgs>
			Ret partialTerm(const Index &index, size_t r, pack_indices<AI...>, pack_indices<CI...>, Random &random, CallArgs&&... args)
			{
				return F::forward(MapFunc::CPU, index, random,
					reduction_proxy(get<AI + outArity>(std::forward<CallArgs>(args)...), std::tuple_element_t<AI - arity, typename MapFunc::ProxyTags>{}, index, r)...,
					get<CI + outArity>(std::forward<CallArgs>(args)...)...
				);
			}

			// The index of the first element of the outputs (they are a part of a distributed container)
			size_t m_partial_origin = 0;

			// The type of the value k that the function returns (the type of the Ret itself with one value)
			template<size_t K>
			using PartialValue = std::decay_t<decltype(get_or_return<K>(std::declval<Ret &>()))>;

			// The element o of the outputs: the results of the slices in order, combined (the same on the CPU and OpenMP backends)
			template<size_t... OI, size_t... AI, size_t... CI, typename Random, typename... CallArgs>
			void partialElement(size_t o, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...> ai, pack_indices<CI...> ci, Random &random, CallArgs&&... args)
			{
				const auto index = make_index(defaultDim{}, o + this->m_partial_origin, std::get<1>(dims), std::get<2>(dims), std::get<3>(dims));
				Ret res = this->m_start;
				bool seeded = this->m_apply_start; // without the start value the first term is the start of the reduction
				for (size_t r = 0; r < extent; ++r)
				{
					Ret temp = this->partialTerm(index, r, ai, ci, random, std::forward<CallArgs>(args)...);
					if (!seeded)
					{
						res = temp;
						seeded = true;
					}
					else
						SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::CPU(get_or_return<OI>(res), get_or_return<OI>(temp)));
				}
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getAddress()[o] = get_or_return<OI>(res));
			}

			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			void PartialCPU(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args);

#ifdef SKEPU_OPENMP
			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			void PartialOMP(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args);
#endif

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> backendDispatch(pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, size_t size, CallArgs&&... args)
			{
			//	assert(this->m_execPlan != NULL && this->m_execPlan->isCalibrated());

				Ret res = this->m_start;

				if (((get<EI>(std::forward<CallArgs>(args)...).size() < size) || ...))
					SKEPU_ERROR("Non-matching container sizes");

				{
					// a function with an index gets that of the element (its row, for a Matrix); one without gets the number of the element in the sequence
					[[maybe_unused]] size_t rows = size;
					if constexpr (MapFunc::indexed && sizeof...(EI) > 0)
					{
						const auto &first = get<0>(std::forward<CallArgs>(args)...).getParent();
						if (proxy_rules::data_dimension<remove_cvref_t<decltype(first)>>::value >= 2)
							rows = proxy_bounds::extents(first)[0];
					}
					else if constexpr (MapFunc::indexed && defaultDim::value >= 2)
						rows = this->default_size_i;
					(proxy_bounds::mapreduce("MapReduce", get<AI>(std::forward<CallArgs>(args)...), std::get<AI-arity>(typename MapFunc::ProxyTags{}), rows), ..., (void)0);
				}

#ifdef SKEPU_METAL
				this->m_metal_capable = this->metalCapable(oi, ei, ai, ci,
					get<EI>(std::forward<CallArgs>(args)...)..., get<AI>(std::forward<CallArgs>(args)...)..., get<CI>(std::forward<CallArgs>(args)...)...);
#endif
				this->selectBackend(size);

				switch (this->m_selected_spec->activateBackend())
				{
				case Backend::Type::Metal:
#ifdef SKEPU_METAL
					return this->MTL(size, oi, ei, ai, ci, res,
						get<EI>(std::forward<CallArgs>(args)...).begin()...,
						get<AI>(std::forward<CallArgs>(args)...)...,
						get<CI>(std::forward<CallArgs>(args)...)...
					);
#endif
				case Backend::Type::Hybrid:
#ifdef SKEPU_HYBRID
					if constexpr (sliceArity > 0)
					{
						SKEPU_ERROR("MapReduce over slices is not supported by the Hybrid backend yet");
					}
					else
						return this->Hybrid(size, oi, ei, ai, ci, res,
							get<EI>(std::forward<CallArgs>(args)...).begin()...,
							get<AI>(std::forward<CallArgs>(args)...)...,
							get<CI>(std::forward<CallArgs>(args)...)...
						);
#endif
				case Backend::Type::CUDA:
#ifdef SKEPU_CUDA
					return this->CUDA(0, size, oi, ei, ai, ci, res,
						get<EI>(std::forward<CallArgs>(args)...).begin()...,
						get<AI>(std::forward<CallArgs>(args)...)...,
						get<CI>(std::forward<CallArgs>(args)...)...
					);
#endif
				case Backend::Type::OpenCL:
#ifdef SKEPU_OPENCL
					return this->CL(0, size, oi, ei, ai, ci, res,
						get<EI>(std::forward<CallArgs>(args)...).begin()...,
						get<AI>(std::forward<CallArgs>(args)...)...,
						get<CI>(std::forward<CallArgs>(args)...)...
					);
#endif
				case Backend::Type::OpenMP:
#ifdef SKEPU_OPENMP
					return this->OMP(size, oi, ei, ai, ci, res,
						get<EI>(std::forward<CallArgs>(args)...).stridedBegin(size, this->m_strides[EI])...,
						get<AI>(std::forward<CallArgs>(args)...)...,
						get<CI>(std::forward<CallArgs>(args)...)...
					);
#endif
				default:
					return this->CPU(size, oi, ei, ai, ci, res,
						get<EI>(std::forward<CallArgs>(args)...).stridedBegin(size, this->m_strides[EI])...,
						get<AI>(std::forward<CallArgs>(args)...)...,
						get<CI>(std::forward<CallArgs>(args)...)...
					);
				}
			}


#ifdef SKEPU_METAL

			// a container becomes its iterator
			template<typename T>
			using MetalIterator = std::decay_t<decltype(std::declval<T &>().begin())>;

			// Whether a call can run on Metal; records the reason if not
			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			bool metalCapable(pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
			{
				constexpr bool containers = metal::all_of_type<metal::is_container_iterator, MetalIterator<std::remove_reference_t<decltype(get<EI>(std::forward<CallArgs>(args)...))>>...>::value
					&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<AI>(std::forward<CallArgs>(args)...))>...>::value;

				if constexpr (!metal::has_kernel<CLKernel>)
					return this->metalNotCapable("no Metal kernel: unsupported user function");
				else if constexpr (!containers)
					return this->metalNotCapable("its containers are not vectors or matrices");
				else if constexpr (outArity + arity + 2 * anyArity + sizeof...(CI) + (MapFunc::usesPRNG ? 1 : 0) + 2 > 31)
					return this->metalNotCapable("too many arguments for a Metal kernel");
				else
					return this->template metalKernelBuilds<metal::kernel_of_t<CLKernel>>();
			}

			// the type that the kernel accumulates for result I: the reduction's, or that of one of several results
			template<size_t I>
			using ReducedValue = std::conditional_t<outArity == 1, RedType, typename return_type_index<Ret, I>::type>;

			template<size_t I, typename Partial>
			static auto combinePartials_MTL(const Partial *partial, size_t groups, const Ret &startValue, bool apply);

			// a reduction over slices into containers uses the second and third kernel: the chunks, then their combination
			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			bool metalPartialCapable(pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
			{
				constexpr bool containers = metal::all_of_type<metal::is_container, std::decay_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>...,
						std::decay_t<decltype(get<AI + outArity>(std::forward<CallArgs>(args)...))>...>::value;

				if constexpr (!metal::has_kernel<CLKernel>)
					return this->metalNotCapable("no Metal kernel: unsupported user function");
				else if constexpr (!containers)
					return this->metalNotCapable("its containers are not vectors or matrices");
				else if constexpr (outArity + 2 * anyArity + sizeof...(CI) + 2 > 31 || 3 * outArity + 3 > 31)
					return this->metalNotCapable("too many arguments for a Metal kernel");
				else
					return this->template metalKernelBuilds<metal::kernel_of_t<CLKernel>, 2, 1>();
			}

			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			void PartialMTL(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> MTL(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

#endif // SKEPU_METAL

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> CPU(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);


#ifdef SKEPU_OPENMP

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
			scalar_wrapper_t<Ret> OMP(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

#endif // SKEPU_OPENMP

#ifdef SKEPU_CUDA

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> CUDA(size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
			scalar_wrapper_t<Ret> mapReduceSingleThread_CU(size_t deviceID, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
			scalar_wrapper_t<Ret> mapReduceMultiStream_CU(size_t deviceID, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> mapReduceSingleThreadMultiGPU_CU(size_t useNumGPU, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
			scalar_wrapper_t<Ret> mapReduceMultiStreamMultiGPU_CU(size_t useNumGPU, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			// the map function returns several values, which are reduced separately: one or more devices, no streams
			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			void PartialCUDA(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> mapReduceMultipleValues_CU(size_t firstDevice, size_t numDevices, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

#endif // SKEPU_CUDA

#ifdef SKEPU_OPENCL

			template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
			void PartialCL(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> CL(size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> mapReduceNumDevices_CL(size_t numDevices, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> mapReduceSingle_CL(size_t deviceID, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

#endif // SKEPU_OPENCL


#ifdef SKEPU_HYBRID

			template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
			scalar_wrapper_t<Ret> Hybrid(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args);

#endif // SKEPU_HYBRID

		}; // class MapReduce

	} // end namespace backend

} // end namespace skepu


#include "impl/mapreduce/mapreduce_cpu.inl"
#include "impl/mapreduce/mapreduce_omp.inl"
#include "pending_result_cl.h"
#include "pending_result_mtl.h"
#include "impl/mapreduce/mapreduce_cl.inl"
#include "impl/mapreduce/mapreduce_cu.inl"
#include "impl/mapreduce/mapreduce_hy.inl"
#include "impl/mapreduce/mapreduce_mtl.inl"

#endif
