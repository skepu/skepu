#pragma once

// Needs the containers: included by common.hpp after them

namespace skepu
{

	// The sizes of the first element-wise argument, or 0 if there is none
	template<typename Tuple>
	inline size_t elwise_i(Tuple &&t)
	{
		if constexpr (std::tuple_size<std::decay_t<Tuple>>::value == 0) return 0;
		else return std::get<0>(t).getParent().size_i();
	}

	template<typename Tuple>
	inline size_t elwise_j(Tuple &&t)
	{
		if constexpr (std::tuple_size<std::decay_t<Tuple>>::value == 0) return 0;
		else return std::get<0>(t).getParent().size_j();
	}

	template<typename Tuple>
	inline size_t elwise_k(Tuple &&t)
	{
		if constexpr (std::tuple_size<std::decay_t<Tuple>>::value == 0) return 0;
		else return std::get<0>(t).getParent().size_k();
	}

	template<typename Tuple>
	inline size_t elwise_l(Tuple &&t)
	{
		if constexpr (std::tuple_size<std::decay_t<Tuple>>::value == 0) return 0;
		else return std::get<0>(t).getParent().size_l();
	}

	template<typename T>
	using remove_cvref_t = std::remove_cv_t<std::remove_reference_t<T>>;

	template<typename T>
	using is_skepu_vector = is_instance_of<Vector, remove_cvref_t<T>>;

	template<typename T>
	using is_skepu_matrix = std::disjunction<is_instance_of<Matrix, remove_cvref_t<T>>, is_instance_of<SparseMatrix, remove_cvref_t<T>>>;

	template<typename T>
	using is_skepu_tensor3 = is_instance_of<Tensor3, remove_cvref_t<T>>;

	template<typename T>
	using is_skepu_tensor4 = is_instance_of<Tensor4, remove_cvref_t<T>>;

	template<typename T>
	using is_skepu_container = std::disjunction<is_skepu_vector<T>, is_skepu_matrix<T>, is_skepu_tensor3<T>, is_skepu_tensor4<T>>;

	// What the stream operators of skepu-lib/io.hpp treat as a container: those of the library, and the distributed ones of the MPI backend
	// (skepu3/mpi/container.hpp)
	template<typename T, typename = void>
	struct is_skepu_io_container: is_skepu_container<T> {};

	template<typename T>
	using is_skepu_vector_proxy = is_instance_of<Vec, remove_cvref_t<T>>;

	template<typename T>
	using is_skepu_matrix_proxy = std::disjunction<is_instance_of<Mat, remove_cvref_t<T>>, is_instance_of<MatRow, remove_cvref_t<T>>,
		is_instance_of<MatCol, remove_cvref_t<T>>, is_instance_of<SparseMat, remove_cvref_t<T>>>;

	template<typename T>
	using is_skepu_tensor3_proxy = is_instance_of<Ten3, remove_cvref_t<T>>;

	template<typename T>
	using is_skepu_tensor4_proxy = is_instance_of<Ten4, remove_cvref_t<T>>;

	template<typename T>
	using is_skepu_slice_proxy = std::disjunction<is_instance_of<Slice1D, remove_cvref_t<T>>, is_instance_of<Slice2D, remove_cvref_t<T>>,
		is_instance_of<Slice3D, remove_cvref_t<T>>>;

	template<typename T>
	using is_skepu_container_proxy = std::disjunction<is_skepu_vector_proxy<T>, is_skepu_matrix_proxy<T>, is_skepu_tensor3_proxy<T>, is_skepu_tensor4_proxy<T>,
		is_skepu_slice_proxy<T>>;

	// What a skeleton call can take as a data argument: a container, or an iterator of one
	template<typename T, typename = void>
	struct is_iterator_argument: std::false_type {};

	template<typename T>
	struct is_iterator_argument<T, std::void_t<decltype(std::declval<remove_cvref_t<T> &>().getParent())>>: std::true_type {};

	template<typename T>
	using is_data_argument = std::disjunction<is_skepu_container<remove_cvref_t<T>>, is_iterator_argument<T>>;

	// The element type of a data argument converts to To: only a container has its element type known in the call
	template<typename Arg, typename To, typename = void>
	struct data_converts_to: std::true_type {};

	template<typename Arg, typename To>
	struct data_converts_to<Arg, To, std::enable_if_t<is_skepu_container<remove_cvref_t<Arg>>::value>>: std::is_convertible<typename remove_cvref_t<Arg>::value_type, To> {};

	template<typename From, typename Arg, typename = void>
	struct converts_to_data: std::true_type {};

	template<typename From, typename Arg>
	struct converts_to_data<From, Arg, std::enable_if_t<is_skepu_container<remove_cvref_t<Arg>>::value>>: std::is_convertible<From, typename remove_cvref_t<Arg>::value_type> {};

	template<typename T, typename Ret>
	struct is_skepu_iterator: bool_constant<
		std::is_same<T, typename Vector<Ret>::iterator>::value ||
		std::is_same<T, typename Vector<Ret>::const_iterator>::value ||
		std::is_same<T, typename Matrix<Ret>::iterator>::value ||
		std::is_same<T, typename Matrix<Ret>::const_iterator>::value>
	{};


	// N for skepu::IndexND, else 0
	template<typename T>
	struct index_dimension: std::integral_constant<int, 0>{};

	template<>
	struct index_dimension<Index1D>: std::integral_constant<int, 1>{};

	template<>
	struct index_dimension<Index2D>: std::integral_constant<int, 2>{};

	template<>
	struct index_dimension<Index3D>: std::integral_constant<int, 3>{};

	template<>
	struct index_dimension<Index4D>: std::integral_constant<int, 4>{};

	template<typename T>
	struct is_skepu_index: bool_constant<index_dimension<T>::value != 0>{};

	template<typename... Args>
	struct is_indexed: bool_constant<is_skepu_index<typename first_element<Args...>::type>::value>{};

	template<typename T>
	struct proxy_tag {
		using type = ProxyTag::Default;
	};

	template<typename T>
	struct proxy_tag<MatRow<T>> {
		using type = ProxyTag::MatRow;
	};

	template<typename T>
	struct proxy_tag<MatCol<T>> {
		using type = ProxyTag::MatCol;
	};

	template<typename T>
	struct proxy_tag<Slice1D<T>> {
		using type = ProxyTag::Slice1D;
	};

	template<typename T>
	struct proxy_tag<Slice2D<T>> {
		using type = ProxyTag::Slice2D;
	};

	template<typename T>
	struct proxy_tag<Slice3D<T>> {
		using type = ProxyTag::Slice3D;
	};

	template<typename Tag>
	struct is_slice_tag: std::false_type {};
	template<> struct is_slice_tag<ProxyTag::Slice1D>: std::true_type {};
	template<> struct is_slice_tag<ProxyTag::Slice2D>: std::true_type {};
	template<> struct is_slice_tag<ProxyTag::Slice3D>: std::true_type {};

	// The number of slice tags in a tuple of proxy tags
	template<typename Tags>
	struct count_slice_tags;

	template<typename... Tags>
	struct count_slice_tags<std::tuple<Tags...>>: std::integral_constant<size_t, (0 + ... + (is_slice_tag<Tags>::value ? 1 : 0))> {};

	// The proxy of an argument in a call that reduces over the slices of the arguments: a slice is the one at the reduction index, the others are
	// as in a Map, at the index
	template<typename Container, typename Tag, typename Index>
	auto reduction_proxy(Container &c, Tag tag, const Index &index, size_t r)
	{
		if constexpr (is_slice_tag<Tag>::value)
			return c.hostProxy(tag, ReductionIndex{r});
		else
			return c.hostProxy(tag, index);
	}

	// The sizes of the first argument (a container or an iterator); without arguments, those that Dim::value and the sizes give
	template<typename Dim, typename... Args>
	inline auto size_info(Dim, [[maybe_unused]] size_t i, [[maybe_unused]] size_t j, [[maybe_unused]] size_t k, [[maybe_unused]] size_t l, [[maybe_unused]] Args&&... args)
	{
		if constexpr (sizeof...(Args) != 0)
		{
			return get<0>(std::forward<Args>(args)...).getParent().size_info();
		}
		else
		{
			static_assert(Dim::value >= 1 && Dim::value <= 4, "size_info: the dimension must be 1 to 4");
			if constexpr (Dim::value == 1) return std::tuple<size_t, size_t, size_t, size_t>{i, 1, 1, 1};
			else if constexpr (Dim::value == 2) return std::tuple<size_t, size_t, size_t, size_t>{i, j, 1, 1};
			else if constexpr (Dim::value == 3) return std::tuple<size_t, size_t, size_t, size_t>{i, j, k, 1};
			else return std::tuple<size_t, size_t, size_t, size_t>{i, j, k, l};
		}
	}



	inline constexpr int unset_arity = -1;

	template<int DA, typename... Args>
	struct resolve_map_arity: index_constant<
		DA != unset_arity
		? DA
		: trait_count_first_not<is_skepu_container_proxy, Args...>::value
			- (is_indexed<Args...>::value ? 1 : 0)
			- (has_random<Args...>::value ? 1 : 0)
	> {};


	template<FlushMode mode = FlushMode::Default, typename... Args>
	void flush(Args&&... args)
	{
		SKEPU_EXPAND(args.flush(mode));
	}


	template<bool indexed, bool randomized, typename Func>
	struct ConditionalIndexForwarder
	{
		using Ret = typename return_type<Func>::type;

		template<typename Index, typename Rnd, typename... CallArgs,
			SKEPU_REQUIRES(is_skepu_index<Index>::value)>
		static Ret forward(const Func &func, [[maybe_unused]] Index i, [[maybe_unused]] Rnd &&r, CallArgs&&... args)
		{
			// Copy for the element, then move on by its N draws
			if constexpr (randomized && random_by_value_in<typename function_traits<Func>::parameters>::value)
			{
				if constexpr (indexed)
				{
					Ret result = func(i, r, std::forward<CallArgs>(args)...);
					r.skip();
					return result;
				}
				else
				{
					Ret result = func(r, std::forward<CallArgs>(args)...);
					r.skip();
					return result;
				}
			}
			// [deprecated-random-reference]
			else if constexpr (indexed && randomized)
			{
				deprecated_random::warn<Func>();
				return func(i, std::forward<Rnd>(r), std::forward<CallArgs>(args)...);
			}
			else if constexpr (indexed)
				return func(i, std::forward<CallArgs>(args)...);
			else if constexpr (randomized)
			{
				deprecated_random::warn<Func>();
				return func(std::forward<Rnd>(r), std::forward<CallArgs>(args)...);
			}
			else
				return func(std::forward<CallArgs>(args)...);
		}
	};

}
