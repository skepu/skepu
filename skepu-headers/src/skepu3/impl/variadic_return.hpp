#pragma once

namespace skepu::variadic_return
{
	// In-place accumulation needs operator+=, which a plain struct as output lacks: the call is then an error at run time
	template<typename A, typename B, typename = void>
	struct has_plus_assign : std::false_type {};
	template<typename A, typename B>
	struct has_plus_assign<A, B, std::void_t<decltype(std::declval<A &>() += std::declval<B const &>())>> : std::true_type {};

	template<typename A, typename B>
	inline void accumulate(A &a, B const &b)
	{
		if constexpr (has_plus_assign<A, B>::value)
			a += b;
		else
			SKEPU_ERROR("In-place accumulation needs operator+= on the output type");
	}

	template<typename Out, typename Res, std::size_t... Is>
	void add_tuple(Out &out, Res const &res, std::index_sequence<Is...>)
	{
		SKEPU_EXPAND(accumulate(std::get<Is>(out), std::get<Is>(res)));
	}

	template<bool Inplace, typename... Out, typename Res>
	inline void assign(std::tuple<Out...> &&out, Res &&res)
	{
		if constexpr (is_multiple<std::decay_t<Res>>::value)
		{
			static_assert(sizeof...(Out) == std::tuple_size<std::decay_t<Res>>::value, "Error in tuple return system");
			if constexpr (Inplace)
				add_tuple(out, res, std::index_sequence_for<Out...>{});
			else
				out = std::forward<Res>(res);
		}
		else
		{
			static_assert(sizeof...(Out) == 1, "Error in tuple return system");
			if constexpr (Inplace)
				accumulate(std::get<0>(out), res);
			else
				std::get<0>(out) = std::forward<Res>(res);
		}
	}
}

// lhs: references to the outputs, rhs: the value or the tuple that a user function returned
#define SKEPU_VARIADIC_RETURN(lhs, rhs) skepu::variadic_return::assign<false>(std::tie(lhs), (rhs))

// With inplace, the values are added to the outputs
#define SKEPU_VARIADIC_RETURN_INPLACE(inplace, lhs, rhs) \
	do \
	{ \
		if (!(inplace)) \
			skepu::variadic_return::assign<false>(std::tie(lhs), (rhs)); \
		else \
			skepu::variadic_return::assign<true>(std::tie(lhs), (rhs)); \
	} while (0)
