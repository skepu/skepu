#pragma once

#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace skepu
{

	// For multiple return Map variants
	template<typename... Types>
	using multiple = std::tuple<Types...>;

	template<typename T>
	struct is_multiple : std::false_type {};

	template<typename... Types>
	struct is_multiple<multiple<Types...>> : std::true_type {};

	// The number of values that a user function returns
	template<typename T>
	struct out_size : std::integral_constant<size_t, 1> {};

	template<typename... Types>
	struct out_size<multiple<Types...>> : std::integral_constant<size_t, sizeof...(Types)> {};

	template<typename T, size_t I>
	struct return_type_index
	{
		static_assert(I == 0, "return_type_index: a single value has no value number but 0");
		using type = T;
	};

	template<typename... Types, size_t I>
	struct return_type_index<multiple<Types...>, I> : std::tuple_element<I, multiple<Types...>> {};

	template<template<typename...> class Template, typename T>
	struct is_instance_of : std::false_type {};

	template<template<typename...> class Template, typename... Args>
	struct is_instance_of<Template, Template<Args...>> : std::true_type {};

	template<bool B>
	using bool_constant = std::bool_constant<B>;

	template<size_t I>
	using index_constant = std::integral_constant<size_t, I>;


	template<template<typename> class Pred, typename... Types>
	struct trait_count_first: index_constant<0> {};

	template<template<typename> class Pred, typename First, typename... Rest>
	struct trait_count_first<Pred, First, Rest...> :
	index_constant<Pred<First>::value ? 1 + trait_count_first<Pred, Rest...>::value : 0> {};

	template<template<typename> class Pred, typename... Types>
	struct trait_count_all : index_constant<(0 + ... + (Pred<Types>::value ? 1 : 0))> {};

	template<template<typename> class Pred, typename... Types>
	struct trait_count_first_not: index_constant<0> {};

	template<template<typename> class Pred, typename First, typename... Rest>
	struct trait_count_first_not<Pred, First, Rest...> :
	index_constant<!Pred<First>::value ? 1 + trait_count_first_not<Pred, Rest...>::value : 0> {};


	template<size_t I, typename... Types>
	struct pack_element : std::tuple_element<I, std::tuple<Types...>> {};

	struct empty_pack_error {};

	template<typename... Args>
	struct first_element: pack_element<0, Args...>{};

	template<>
	struct first_element<> { using type = empty_pack_error; };

	// get<I>(args...) is the I:th argument, as passed. It is a function object in a variable template, not a function template: a function
	// named get in skepu is found by the argument-dependent lookup of the structured bindings of a std::pair or std::tuple that holds a
	// SkePU type, and breaks them.

	namespace meta
	{
		template<size_t I>
		struct get_fn
		{
			template<typename... Args, typename std::enable_if<sizeof...(Args) != 0, bool>::type = 0>
			constexpr auto operator()(Args&&... as) const noexcept -> decltype(std::get<I>(std::forward_as_tuple(std::forward<Args>(as)...)))
			{
				return std::get<I>(std::forward_as_tuple(std::forward<Args>(as)...));
			}

			constexpr std::tuple<> operator()() const noexcept
			{
				return std::tuple<>{};
			}
		};
	}

	template<size_t I>
	inline constexpr meta::get_fn<I> get{};

	template<size_t... Indices>
	using pack_indices = std::index_sequence<Indices...>;

	namespace meta
	{
		template<size_t Start, size_t... Offsets>
		constexpr pack_indices<(Start + Offsets)...> shifted_indices(std::index_sequence<Offsets...>)
		{
			return {};
		}
	}

	// The indices Sp, Sp+1, ..., Ep-1
	template<size_t Ep, size_t Sp = 0>
	struct make_pack_indices
	{
		static_assert(Sp <= Ep, "make_pack_indices: the start is after the end");
		using type = decltype(meta::shifted_indices<Sp>(std::make_index_sequence<Ep - Sp>{}));
	};


	// For functions, pointers to them, std::function and the call operator of a lambda, with or without noexcept
	template<typename F>
	struct function_traits;

	template<typename R, typename... A>
	struct function_traits<R(A...)>
	{
		using return_type = R;
		using parameters = std::tuple<A...>;
		using function_type = std::function<R(A...)>;
	};

	template<typename R, typename... A>
	struct function_traits<R(A...) noexcept> : function_traits<R(A...)> {};

	template<typename R, typename... A>
	struct function_traits<R(*)(A...)> : function_traits<R(A...)> {};

	template<typename R, typename... A>
	struct function_traits<R(*)(A...) noexcept> : function_traits<R(A...)> {};

	template<typename R, typename... A>
	struct function_traits<std::function<R(A...)>> : function_traits<R(A...)> {};

	template<typename C, typename R, typename... A>
	struct function_traits<R(C::*)(A...)> : function_traits<R(A...)> {};

	template<typename C, typename R, typename... A>
	struct function_traits<R(C::*)(A...) const> : function_traits<R(A...)> {};

	template<typename C, typename R, typename... A>
	struct function_traits<R(C::*)(A...) noexcept> : function_traits<R(A...)> {};

	template<typename C, typename R, typename... A>
	struct function_traits<R(C::*)(A...) const noexcept> : function_traits<R(A...)> {};

	template<typename F>
	struct return_type
	{
		using type = typename function_traits<F>::return_type;
	};

	template<size_t I, typename F>
	struct parameter_type
	{
		using type = std::tuple_element_t<I, typename function_traits<F>::parameters>;
	};


	// Whether the I:th argument of a user function is a pointer to const: the access mode of the "any" containers of Map and MapReduce

	template<size_t I, typename UserFunctionStruct>
	struct is_arg_ptr_to_constant
	: bool_constant<std::is_const<typename std::remove_pointer<std::tuple_element_t<
		I + (UserFunctionStruct::indexed ? 1 : 0), typename function_traits<decltype(&UserFunctionStruct::CPU)>::parameters>>::type>::value> {};


	template<typename F>
	typename function_traits<decltype(&std::decay_t<F>::operator())>::function_type
	lambda_cast(F &&func)
	{
		return std::forward<F>(func);
	}

	// Also for a function pointer, so that a MapReduce can have a lambda for one user function and a function for the other
	template<typename Ret, typename... Args>
	std::function<Ret(Args...)> lambda_cast(Ret (*func)(Args...))
	{
		return func;
	}


	template<template<class> class Container, typename T>
	struct add_container_layer
	{};

	template<template<class> class Container, typename... Types>
	struct add_container_layer<Container, std::tuple<Types...>>
	{
		using type = std::tuple<Container<typename std::decay<Types>::type>...>;
	};


	// The I:th element if the argument is a tuple of the outputs, else the argument itself
	template<size_t Index, typename T>
	decltype(auto) get_or_return(T &&arg)
	{
		if constexpr (is_multiple<std::decay_t<T>>::value)
			return std::get<Index>(arg);
		else
			return std::forward<T>(arg);
	}

}


// Evaluates the expression for each element of the parameter pack in it, in order
#define SKEPU_EXPAND(...) ((void)(__VA_ARGS__), ...)
