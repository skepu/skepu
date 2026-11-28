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

	// Ret: what the user function returns. Params: the types of its parameters, as a tuple. Prefix: the number of its parameters before the first container
	// (the index and the stream). InputTypes: the element-wise containers have parameters of their own, and their element types are checked against them. The
	// input of MapOverlap and MapPool is typed by the region instead.
	template<typename Ret, typename Params, size_t Prefix, size_t OutArity, typename OutIdx, typename ElwiseIdx, typename AnyIdx, typename ConstIdx, typename CallTuple, bool InputTypes>
	struct CallCheck;

	template<typename Ret, typename... Params, size_t Prefix, size_t OutArity, size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs, bool InputTypes>
	struct CallCheck<Ret, std::tuple<Params...>, Prefix, OutArity, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, std::tuple<CallArgs...>, InputTypes>
	{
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
	};
}

// Inside a skeleton with the parameter pack Args of the user function. CALL_TYPES is the tuple of the types of the arguments of the call, NUM_ARGS the number of
// arguments that the call takes; the sections are the types of the index packs. The sections are only checked when the number is right
#define SKEPU_CHECK_CALL_TUPLE(INPUT_TYPES, RET, PREFIX, OUT_ARITY, NUM_ARGS, OUT, ELWISE, ANY, CONST, CALL_TYPES) \
	static_assert(std::tuple_size<CALL_TYPES>::value == (NUM_ARGS), "wrong number of arguments: the order is output containers, element-wise containers, random-access containers, uniforms"); \
	if constexpr (std::tuple_size<CALL_TYPES>::value == (NUM_ARGS)) \
		static_assert(sizeof(::skepu::CallCheck<RET, std::tuple<Args...>, PREFIX, OUT_ARITY, std::decay_t<OUT>, std::decay_t<ELWISE>, std::decay_t<ANY>, std::decay_t<CONST>, CALL_TYPES, INPUT_TYPES>) > 0)

// The same, with the unexpanded pack of the types of the arguments as the last argument
#define SKEPU_CHECK_CALL(INPUT_TYPES, RET, PREFIX, OUT_ARITY, NUM_ARGS, OUT, ELWISE, ANY, CONST, ...) \
	SKEPU_CHECK_CALL_TUPLE(INPUT_TYPES, RET, PREFIX, OUT_ARITY, NUM_ARGS, OUT, ELWISE, ANY, CONST, std::tuple<__VA_ARGS__...>)
