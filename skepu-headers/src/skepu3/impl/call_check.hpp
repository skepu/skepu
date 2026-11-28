#pragma once

// The arguments of a call of a skeleton of the Map family, checked against the user function where the call is made: the messages are the first errors.
// The arguments come in sections: the output containers, the element-wise containers (more than one group in MapPairs), the random-access
// containers and the uniforms. A skeleton gives the index of each argument in its section, as the packs of its "index trick".

namespace skepu
{
	// The indices of two sections that follow each other, as one
	template<typename A, typename B>
	struct concat_indices;

	template<size_t... A, size_t... B>
	struct concat_indices<pack_indices<A...>, pack_indices<B...>>
	{
		using type = pack_indices<A..., B...>;
	};

	template<typename A, typename B>
	using concat_indices_t = typename concat_indices<std::decay_t<A>, std::decay_t<B>>::type;

	// Which proxy types a skeleton takes as random-access parameters of its user function. The class of a parameter, the rule of a skeleton, and the dimension of the
	// index space where the rule depends on it.
	namespace proxy_rules
	{
		// What a random-access parameter of a user function is, from the traits of skeleton_traits.hpp: `whole` (Vec, Mat, Ten3, Ten4, SparseMat), a MatRow, a MatCol, a slice of
		// 1 to 3 axes, or `none` (not a container proxy: a window, a scalar)
		enum class proxy_class { whole, matrow, matcol, slice1, slice2, slice3, none };

		// The rule of a skeleton: the Map family calls its function with the index of an output element (map), a MapReduce with the position in the reduction (mapreduce),
		// a MapOverlap or a MapPool with a window and the whole proxies (window), a MapPairs or a MapPairsReduce with the whole proxies, MatRow and MatCol, the row and column of a pair (pairs). Reduce and Scan have no random-access
		// arguments.
		enum class skeleton { map, mapreduce, window, pairs };

		template<typename P>
		constexpr proxy_class class_of()
		{
			using tag = typename proxy_tag<remove_cvref_t<P>>::type;
			if constexpr (std::is_same<tag, ProxyTag::MatRow>::value) return proxy_class::matrow;
			else if constexpr (std::is_same<tag, ProxyTag::MatCol>::value) return proxy_class::matcol;
			else if constexpr (std::is_same<tag, ProxyTag::Slice1D>::value) return proxy_class::slice1;
			else if constexpr (std::is_same<tag, ProxyTag::Slice2D>::value) return proxy_class::slice2;
			else if constexpr (std::is_same<tag, ProxyTag::Slice3D>::value) return proxy_class::slice3;
			else if constexpr (is_skepu_container_proxy<remove_cvref_t<P>>::value) return proxy_class::whole;
			else return proxy_class::none;
		}

		// The dimension of a data argument (a container, or an iterator of one); 0 if it is not known
		template<typename T, typename = void> struct data_dimension: std::integral_constant<int, 0> {};
		template<typename T> struct data_dimension<T, std::enable_if_t<is_skepu_vector<T>::value>>: std::integral_constant<int, 1> {};
		template<typename T> struct data_dimension<T, std::enable_if_t<is_skepu_matrix<T>::value>>: std::integral_constant<int, 2> {};
		template<typename T> struct data_dimension<T, std::enable_if_t<is_skepu_tensor3<T>::value>>: std::integral_constant<int, 3> {};
		template<typename T> struct data_dimension<T, std::enable_if_t<is_skepu_tensor4<T>::value>>: std::integral_constant<int, 4> {};
		template<typename T> struct data_dimension<T, std::enable_if_t<!is_skepu_container<T>::value && is_iterator_argument<T>::value>>
			: data_dimension<remove_cvref_t<decltype(std::declval<remove_cvref_t<T> &>().getParent())>> {};

		// Whether skeleton `s` takes a random-access parameter of class `c`, for an argument container of `rank` dimensions (0: not known). `dim`: the dimension of the
		// index space of a Map, which is that of its output (0: not known). A MatRow or a MatCol in a Map: an index space of 1 or 2 dimensions, as the proxies of the headers
		// are selected by an Index1D or an Index2D (the user guide: a Map over vectors, a matrix with as many rows as the vector has elements). A slice of `k` axes of a
		// container of `rank` dimensions: in a Map the first rank - k components of the index select it, so the index space has at least that many dimensions; in a
		// MapReduce the position in the reduction does, so any. A window (Region, Pool) is not a container proxy, so it is refused here: it is the first parameter after the index and the stream, and one (mapoverlap_dimensionality, region.hpp).
		constexpr bool takes(skeleton s, proxy_class c, int dim, int rank)
		{
			const auto slice = [&](int k) { return (rank == 0 || rank > k) && (s == skeleton::mapreduce || (s == skeleton::map && (dim == 0 || rank == 0 || dim >= rank - k))); };
			switch (c)
			{
			case proxy_class::whole: return true;
			case proxy_class::matrow: return s == skeleton::pairs || s == skeleton::mapreduce || (s == skeleton::map && dim <= 2);
			case proxy_class::matcol: return s == skeleton::pairs || (s == skeleton::map && dim <= 2);
			case proxy_class::slice1: return slice(1);
			case proxy_class::slice2: return slice(2);
			case proxy_class::slice3: return slice(3);
			default: return false;
			}
		}

		// The class of parameter I of a user function; `other` if there is none
		template<size_t I, typename Tuple, bool InRange = (I < std::tuple_size<Tuple>::value)> struct param_class: std::integral_constant<proxy_class, proxy_class::none> {};
		template<size_t I, typename... P> struct param_class<I, std::tuple<P...>, true>: std::integral_constant<proxy_class, class_of<std::tuple_element_t<I, std::tuple<P...>>>()> {};

		// The number of dimensions of the container of an argument; 0 if it is not known
		template<typename Arg> inline constexpr int rank_v = data_dimension<remove_cvref_t<Arg>>::value;

		// The dimension of the index space of a Map: that of its first output
		template<typename... OutTypes> struct output_dimension: std::integral_constant<int, 0> {};
		template<typename First, typename... Rest> struct output_dimension<First, Rest...>: data_dimension<remove_cvref_t<First>> {};
	}

	// Ret: what the user function returns. Params: the types of its parameters, as a tuple. Prefix: the number of its parameters before the first container
	// (the index and the stream). InputTypes: the element-wise containers have parameters of their own, and their element types are checked against them. The
	// input of MapOverlap and MapPool is typed by the region instead.
	template<proxy_rules::skeleton Rule, typename Ret, typename Params, size_t Prefix, size_t OutArity, typename OutIdx, typename ElwiseIdx, typename AnyIdx, typename ConstIdx, typename CallTuple, bool InputTypes>
	struct CallCheck;

	template<proxy_rules::skeleton Rule, typename Ret, typename... Params, size_t Prefix, size_t OutArity, size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs, bool InputTypes>
	struct CallCheck<Rule, Ret, std::tuple<Params...>, Prefix, OutArity, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, std::tuple<CallArgs...>, InputTypes>
	{
		using skeleton = proxy_rules::skeleton;
		static constexpr int index_dim = proxy_rules::output_dimension<typename pack_element<OI, CallArgs...>::type...>::value;

		static_assert((is_data_argument<typename pack_element<OI, CallArgs...>::type>::value && ...),
			"an output argument is not a container: the output containers come first");
		static_assert((is_data_argument<typename pack_element<EI, CallArgs...>::type>::value && ...),
			"an element-wise argument is not a container");
		static_assert((is_data_argument<typename pack_element<AI, CallArgs...>::type>::value && ...),
			"a random-access argument is not a container");
		static_assert((!is_data_argument<typename pack_element<CI, CallArgs...>::type>::value && ...),
			"a uniform argument is a container: the uniforms come after the containers");

		static_assert((has_element_type<typename pack_element<OI, CallArgs...>::type, typename return_type_index<Ret, OI>::type>::value && ...),
			"the element type of an output container differs from the return type of the user function: is it before the inputs?");
		static_assert(!InputTypes || (has_element_type<typename pack_element<EI, CallArgs...>::type, std::decay_t<typename pack_element<EI + Prefix - OutArity, Params...>::type>>::value && ...),
			"the element type of an input container differs from the type of its parameter");

		// the proxy types of the random-access parameters (the position of a parameter is that of its argument, less the outputs, plus the prefix)
		template<size_t A> static constexpr bool takes_at(skeleton s, int dim)
		{
			return proxy_rules::takes(s, proxy_rules::param_class<A + Prefix - OutArity, std::tuple<Params...>>::value, dim, proxy_rules::rank_v<typename pack_element<A, CallArgs...>::type>);
		}
		static_assert(Rule != skeleton::map || (takes_at<AI>(skeleton::map, index_dim) && ...),
			"Map takes the random-access parameter types Vec, Mat, Ten3 and Ten4, MatRow and MatCol on an index space of one or two dimensions, and Slice1D, Slice2D and Slice3D if the output index has at least as many components as the container has axes outside the slice");
		static_assert(Rule != skeleton::mapreduce || (takes_at<AI>(skeleton::mapreduce, 0) && ...),
			"MapReduce takes the random-access parameter types Vec, Mat, Ten3 and Ten4, MatRow, and Slice1D, Slice2D and Slice3D of a container with more axes than the slice");
		static_assert(Rule != skeleton::pairs || (takes_at<AI>(skeleton::pairs, 0) && ...),
			"MapPairs and MapPairsReduce take the random-access parameter types Vec, Mat, Ten3 and Ten4, MatRow and MatCol");
		static_assert(Rule != skeleton::window || (takes_at<AI>(skeleton::window, 0) && ...),
			"MapOverlap and MapPool take the random-access parameter types Vec, Mat, Ten3 and Ten4; a window (a Region or a Pool) is the first parameter after the index and the stream, and only one");
	};
}

// Inside a skeleton with the parameter pack Args of the user function. RULE: the `proxy_rules::skeleton` of the skeleton (the proxy types it takes). CALL_TYPES is the tuple of the types of the arguments of the call, NUM_ARGS the number of
// arguments that the call takes; the sections are the types of the index packs. The sections are only checked when the number is right
#define SKEPU_CHECK_CALL_TUPLE(RULE, INPUT_TYPES, RET, PREFIX, OUT_ARITY, NUM_ARGS, OUT, ELWISE, ANY, CONST, CALL_TYPES) \
	static_assert(std::tuple_size<CALL_TYPES>::value == (NUM_ARGS), "wrong number of arguments: the order is output containers, element-wise containers, random-access containers, uniforms"); \
	if constexpr (std::tuple_size<CALL_TYPES>::value == (NUM_ARGS)) \
		static_assert(sizeof(::skepu::CallCheck<RULE, RET, std::tuple<Args...>, PREFIX, OUT_ARITY, std::decay_t<OUT>, std::decay_t<ELWISE>, std::decay_t<ANY>, std::decay_t<CONST>, CALL_TYPES, INPUT_TYPES>) > 0)

// The same, with the unexpanded pack of the types of the arguments as the last argument
#define SKEPU_CHECK_CALL(RULE, INPUT_TYPES, RET, PREFIX, OUT_ARITY, NUM_ARGS, OUT, ELWISE, ANY, CONST, ...) \
	SKEPU_CHECK_CALL_TUPLE(RULE, INPUT_TYPES, RET, PREFIX, OUT_ARITY, NUM_ARGS, OUT, ELWISE, ANY, CONST, std::tuple<__VA_ARGS__...>)
