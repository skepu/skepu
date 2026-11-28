#pragma once

#include "skepu3/impl/common.hpp"

namespace skepu
{
	template<int, int, typename, typename, typename...>
	class MapReduceImpl;

	template<int GivenArity, typename RetType, typename RedType, typename... Args>
	MapReduceImpl<resolve_map_arity<GivenArity, Args...>::value, GivenArity, RetType, RedType, Args...>
	MapReduceWrapper(std::function<RetType(Args...)> map, std::function<RedType(RedType, RedType)> red)
	{
		return MapReduceImpl<resolve_map_arity<GivenArity, Args...>::value, GivenArity, RetType, RedType, Args...>(map, red);
	}

	// For function pointers
	template<int GivenArity = unset_arity, typename RetType, typename RedType, typename... Args>
	auto MapReduce(RetType(*map)(Args...), RedType(*red)(RedType, RedType))
		-> decltype(MapReduceWrapper<GivenArity>((std::function<RetType(Args...)>)map, (std::function<RedType(RedType, RedType)>)red))
	{
		return MapReduceWrapper<GivenArity>((std::function<RetType(Args...)>)map, (std::function<RedType(RedType, RedType)>)red);
	}

	// For lambdas and functors
	template<int GivenArity = unset_arity, typename T1, typename T2>
	auto MapReduce(T1 map, T2 red)
		-> decltype(MapReduceWrapper<GivenArity>(lambda_cast(map), lambda_cast(red)))
	{
		return MapReduceWrapper<GivenArity>(lambda_cast(map), lambda_cast(red));
	}



	/* MapReduce "semantic guide" for the SkePU precompiler.
	 * Sequential implementation when used with any C++ compiler.
	 * Works with any number of variable arguments > 0.
	 * Works with any number of constant arguments >= 0.
	 */
	template<int InArity, int GivenArity, typename RetType, typename RedType, typename... Args>
	class MapReduceImpl: public SeqSkeletonBase
	{
		using MapFunc = std::function<RetType(Args...)>;
		using RedFunc = std::function<RedType(RedType, RedType)>;

		static constexpr bool indexed = is_indexed<Args...>::value;
		static constexpr bool randomized = has_random<Args...>::value;
		static constexpr size_t randomCount = get_random_count<Args...>::value;
		static constexpr size_t OutArity = out_size<RetType>::value;
		static constexpr size_t numArgs = sizeof...(Args) - (indexed ? 1 : 0) - (randomized ? 1 : 0);
		static constexpr size_t anyCont = trait_count_all<is_skepu_container_proxy, Args...>::value;
		static constexpr size_t sliceCount = trait_count_all<is_skepu_slice_proxy, Args...>::value;

		using defaultDim = typename std::conditional<indexed, index_dimension<typename first_element<Args...>::type>, std::integral_constant<int, 1>>::type;

		// Supports the "index trick": using a variant of tag dispatching to index template parameter packs
		static constexpr typename make_pack_indices<OutArity, 0>::type out_indices{};
		static constexpr typename make_pack_indices<InArity, 0>::type elwise_indices{};
		static constexpr typename make_pack_indices<InArity + anyCont, InArity>::type any_indices{};
		static constexpr typename make_pack_indices<numArgs, InArity + anyCont>::type const_indices{};
		// With the output containers first in the call (the slice form), the sections are shifted by them
		using partial_any_indices_type = typename make_pack_indices<OutArity + anyCont, OutArity>::type;
		using partial_const_indices_type = typename make_pack_indices<numArgs + OutArity, OutArity + anyCont>::type;

		using F = ConditionalIndexForwarder<indexed, randomized, MapFunc>;


		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		RetType apply(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("Native C++ MapReduce: size = " << size);

			auto elwise = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).stridedBegin(size, this->m_strides[EI])...);

			if (((std::get<EI>(elwise).size() < size) || ...))
				SKEPU_ERROR("MapReduce: Non-matching container sizes");

			{
				// the index of the element is that of the first container: its row, for a Matrix
				[[maybe_unused]] size_t rows = size;
				if constexpr (sizeof...(EI) > 0)
				{
					const auto &first = std::get<0>(elwise).getParent();
					if (proxy_rules::data_dimension<remove_cvref_t<decltype(first)>>::value >= 2)
						rows = proxy_bounds::extents(first)[0];
				}
				(proxy_bounds::mapreduce("MapReduce", get<AI>(std::forward<CallArgs>(args)...),
					typename pack_element<AI + (indexed ? 1 : 0) + (randomized ? 1 : 0), typename proxy_tag<Args>::type...>::type{}, rows), ..., (void)0);
			}

			SKEPU_TRACE_START_EVENT(trace_handle);
			auto random = this->template prepareRandom<randomCount>(size);

			RetType res = this->m_start;
			for (size_t i = 0; i < size; ++i)
			{
				auto index = std::get<0>(elwise).getIndex();
				RetType temp = F::forward(mapFunc, index, random,
					*std::get<EI>(elwise)++...,
					get<AI>(std::forward<CallArgs>(args)...).hostProxy(typename pack_element<AI + (indexed ? 1 : 0) + (randomized ? 1 : 0), typename proxy_tag<Args>::type...>::type{}, index)...,
					get<CI>(std::forward<CallArgs>(args)...)...
				);
				SKEPU_EXPAND(get_or_return<OI>(res) = redFunc(get_or_return<OI>(res), get_or_return<OI>(temp)));
			}

			return res;
		}

		// The tag of the proxy argument AI
		template<size_t AI>
		using proxy_tag_of = typename pack_element<AI + (indexed ? 1 : 0) + (randomized ? 1 : 0), typename proxy_tag<Args>::type...>::type;

		// The number of slices of the slice arguments, which must agree: the extent of the reduction over them. `Offset` is the number of arguments before the proxies.
		template<size_t Offset, size_t... AI, typename... CallArgs>
		size_t slice_extent(pack_indices<AI...>, CallArgs&&... args)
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
				if constexpr (is_slice_tag<proxy_tag_of<AI>>::value)
					note(get<Offset + AI>(std::forward<CallArgs>(args)...).sliceCount(proxy_tag_of<AI>{}));
			}(), 0)... };
			return extent;
		}

		template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
		RetType zero_apply(pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			size_t size = this->default_size_i;
			if constexpr (sliceCount > 0)
			{
				// the reduction is over the slices of the slice arguments; an index of the function is the number of the slice
				static_assert(!indexed || defaultDim::value == 1, "A MapReduce with slice arguments and no output container has an Index1D: the number of the slice");
				size = slice_extent<0>(pack_indices<AI...>{}, std::forward<CallArgs>(args)...);
			}
			else
			{
				if (defaultDim::value >= 2) size *= this->default_size_j;
				if (defaultDim::value >= 3) size *= this->default_size_k;
				if (defaultDim::value >= 4) size *= this->default_size_l;
			}
			SKEPU_DEBUG_TEXT_LEVEL1("Native C++ MapReduce: size = " << size);

			if constexpr (sliceCount == 0)
				(proxy_bounds::mapreduce("MapReduce", get<AI>(std::forward<CallArgs>(args)...), proxy_tag_of<AI>{}, defaultDim::value >= 2 ? this->default_size_i : size), ..., (void)0);

			auto random = this->template prepareRandom<randomCount>(size);

			RetType res = this->m_start;
			for (size_t i = 0; i < size; ++i)
			{
				auto index = make_index(defaultDim{}, i, this->default_size_j, this->default_size_k, this->default_size_l);
				RetType temp = F::forward(mapFunc, index, random,
					reduction_proxy(get<AI>(std::forward<CallArgs>(args)...), proxy_tag_of<AI>{}, index, i)...,
					get<CI>(std::forward<CallArgs>(args)...)...
				);
				SKEPU_EXPAND(get_or_return<OI>(res) = redFunc(get_or_return<OI>(res), get_or_return<OI>(temp)));
			}
			return res;
		}

		// A reduction into containers: for each element of the outputs (the first OutArity arguments, one for each returned value) the function is called for each
		// slice of the slice arguments, with the index of the element, and the results are combined by the reduction function, in the order of the slices
		template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
		auto &partial_apply(pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			static_assert((!std::is_const_v<std::remove_reference_t<typename pack_element<OI, CallArgs...>::type>> && ...), "MapReduce: an output container cannot be const");
			static_assert(indexed, "A MapReduce that reduces into containers has an index parameter: the element of the output that a call is for");
			auto &first_out = get<0>(std::forward<CallArgs>(args)...);
			const auto dims = first_out.size_info();
			const size_t total = first_out.size();
			if (((get<OI>(std::forward<CallArgs>(args)...).size() != total) || ...))
				SKEPU_ERROR("MapReduce: the output containers have different sizes");
			const size_t extent = slice_extent<OutArity>(pack_indices<AI...>{}, std::forward<CallArgs>(args)...);
			SKEPU_DEBUG_TEXT_LEVEL1("Native C++ MapReduce into containers: " << total << " elements, " << extent << " slices each");

			SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).invalidateDeviceData());
			auto random = this->template prepareRandom<randomCount>(total * extent);

			for (size_t o = 0; o < total; ++o)
			{
				auto index = make_index(defaultDim{}, o, std::get<1>(dims), std::get<2>(dims), std::get<3>(dims));
				RetType res = this->m_start;
				for (size_t r = 0; r < extent; ++r)
				{
					RetType temp = F::forward(mapFunc, index, random,
						reduction_proxy(get<OutArity + AI>(std::forward<CallArgs>(args)...), proxy_tag_of<AI>{}, index, r)...,
						get<OutArity + CI>(std::forward<CallArgs>(args)...)...
					);
					SKEPU_EXPAND(get_or_return<OI>(res) = redFunc(get_or_return<OI>(res), get_or_return<OI>(temp)));
				}
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getAddress()[o] = get_or_return<OI>(res));
			}
			return first_out;
		}

		int returnsOne()
		{
			return 1;
		}

	public:
		SKEPU_CHAIN_SKELETON_SETTERS(SeqSkeletonBase)

		auto &setStartValue(RetType val)
		{
			this->m_start = val;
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
			this->m_strides = StrideList<InArity>(strides...);
			return *this;
		}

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

		auto &setReduceMode(ReduceMode mode)
		{
			this->m_reduce_mode = mode;
			return *this;
		}

		// With sparse input(s): the mapped entries of each row are reduced, to an element of the output Vector for each row
		template<typename R, typename Sparse, typename... CallArgs, SKEPU_REQUIRES(InArity > 0 && sizeof...(CallArgs) + 2 == numArgs + 1 && is_sparse_matrix<std::decay_t<Sparse>>::value)>
		Vector<R> &operator()(Vector<R> &out, Sparse &&arg1, CallArgs&&... args)
		{
			if (this->m_reduce_mode != ReduceMode::RowWise)
				SKEPU_ERROR("MapReduce of a sparse matrix: only the reduction of the rows is supported (use the transpose for columns)");
			auto sparse_guard = sparse_prepare<0, InArity>(this->m_sparse_policy, this->m_implicit_zero, arg1, args...);
			return this->sparse_rows(elwise_indices, any_indices, const_indices, out, std::forward<Sparse>(arg1), std::forward<CallArgs>(args)...);
		}

		template<size_t... EI, size_t... AI, size_t... CI, typename R, typename... CallArgs>
		Vector<R> &sparse_rows(pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Vector<R> &out, CallArgs&&... args)
		{
			const SparsePatternPtr &pattern = get<0>(std::forward<CallArgs>(args)...).pattern();
			const size_t rows = pattern->rows();
			if (out.size() != rows)
				SKEPU_ERROR("MapReduce: the output Vector has " << out.size() << " elements, and the sparse matrix " << rows << " rows");

			SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).updateHost());
			out.invalidateDeviceData();
			auto random = this->template prepareRandom<randomCount>(rows);
			auto elwise = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).begin()...);
			const SparseIndex *offsets = pattern->row_offsets().data(), *columns = pattern->col_indices().data();
			R *result = out.getAddress();

			for (size_t r = 0; r < rows; ++r)
			{
				RetType res = this->m_start;
				for (SparseIndex k = offsets[r]; k < offsets[r + 1]; ++k)
				{
					const Index2D index{r, (size_t)columns[k]};
					RetType temp = F::forward(mapFunc, index, random,
						std::get<EI>(elwise)(k)...,
						get<AI>(std::forward<CallArgs>(args)...).hostProxy(typename pack_element<AI + (indexed ? 1 : 0) + (randomized ? 1 : 0), typename proxy_tag<Args>::type...>::type{}, index)...,
						get<CI>(std::forward<CallArgs>(args)...)...
					);
					res = redFunc(res, temp);
				}
				result[r] = res;
			}
			return out;
		}

		// For first elwise argument as container
		template<typename... CallArgs, SKEPU_REQUIRES(InArity > 0 && sizeof...(CallArgs) == numArgs)>
		RetType operator()(CallArgs&&... args)
		{
			SKEPU_CHECK_CALL(::skepu::proxy_rules::skeleton::mapreduce, true, RetType, (indexed ? 1 : 0) + (randomized ? 1 : 0), 0, numArgs, pack_indices<>, decltype(elwise_indices), decltype(any_indices), decltype(const_indices), CallArgs);
			auto sparse_guard = sparse_prepare<0, InArity>(this->m_sparse_policy, this->m_implicit_zero, args...);
			return apply(
				get<0>(std::forward<CallArgs>(args)...).size() / this->m_strides[0],
				out_indices, elwise_indices, any_indices, const_indices,
				std::forward<CallArgs>(args)...
			);
		}

		// For first elwise argument as iterator
		template<typename Iterator, typename... CallArgs, SKEPU_REQUIRES(InArity > 0 && sizeof...(CallArgs) + 1 == numArgs)>
		RetType operator()(Iterator arg1, Iterator arg1_end, CallArgs&&... args)
		{
			using call_types = std::tuple<Iterator, CallArgs...>; // the end of the range is not an argument of the user function
			SKEPU_CHECK_CALL_TUPLE(::skepu::proxy_rules::skeleton::mapreduce, true, RetType, (indexed ? 1 : 0) + (randomized ? 1 : 0), 0, numArgs, pack_indices<>, decltype(elwise_indices), decltype(any_indices), decltype(const_indices), call_types);
			return apply(
				(arg1_end - arg1) / this->m_strides[0],
				out_indices, elwise_indices, any_indices, const_indices,
				arg1, std::forward<CallArgs>(args)...
			);
		}

		// For no elwise arguments
		template<typename... CallArgs, SKEPU_REQUIRES(InArity == 0 && sizeof...(CallArgs) == numArgs)>
		RetType operator()(CallArgs&&... args)
		{
			SKEPU_CHECK_CALL(::skepu::proxy_rules::skeleton::mapreduce, true, RetType, (indexed ? 1 : 0) + (randomized ? 1 : 0), 0, numArgs, pack_indices<>, pack_indices<>, decltype(any_indices), decltype(const_indices), CallArgs);
			return this->zero_apply(out_indices, any_indices, const_indices, std::forward<CallArgs>(args)...);
		}

		// With slice arguments and the output containers first: the reduction over the slices into the containers (a partial reduction)
		template<typename... CallArgs, SKEPU_REQUIRES(InArity == 0 && (sliceCount > 0) && sizeof...(CallArgs) == numArgs + OutArity)>
		auto &operator()(CallArgs&&... args)
		{
			SKEPU_CHECK_CALL(::skepu::proxy_rules::skeleton::mapreduce, true, RetType, (indexed ? 1 : 0) + (randomized ? 1 : 0), OutArity, numArgs + OutArity, decltype(out_indices), pack_indices<>, partial_any_indices_type, partial_const_indices_type, CallArgs);
			return this->partial_apply(out_indices, any_indices, const_indices, std::forward<CallArgs>(args)...);
		}

//	private:
		MapFunc mapFunc;
		RedFunc redFunc;
		MapReduceImpl(MapFunc map, RedFunc red): mapFunc(map), redFunc(red) {}

		RetType m_start{};
		size_t default_size_i = 0;
		size_t default_size_j = 0;
		size_t default_size_k = 0;
		size_t default_size_l = 0;

		StrideList<InArity> m_strides{};
		SparsePolicy m_sparse_policy = SparsePolicy::SamePattern;
		double m_implicit_zero = 0;
		ReduceMode m_reduce_mode = ReduceMode::RowWise;

		friend MapReduceImpl<InArity, GivenArity, RetType, RedType, Args...> MapReduceWrapper<GivenArity, RetType, RedType, Args...>(MapFunc, RedFunc);

	}; // end class MapReduce

} // end namespace skepu
