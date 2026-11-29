#pragma once
#ifndef SKEPU_EXTERNAL_HPP
#define SKEPU_EXTERNAL_HPP 1

#include "common.hpp"
#include "meta_helpers.hpp"

namespace skepu {
namespace label {

/** A label to mark that a tuple contains SkePU containers that will be read in
 *	in an skepu::external call.
 */
struct read {};

/** A label to mark that a tuple contains SkePU containers that will be written
 * to in an skepu::external call.
 */
struct write {};

} // namespace label

// What read and write need of a container: flush() before a read, invalidateDeviceData() after a write
template<typename C, typename = void>
struct is_external_container : std::false_type {};

template<typename C>
struct is_external_container<C, std::void_t<decltype(std::declval<C &>().flush()), decltype(std::declval<C &>().invalidateDeviceData())>>
: std::true_type {};

template<typename... Cs>
using are_external_containers = std::conjunction<is_external_container<remove_cvref_t<Cs>>...>;

/** Specify a list of containers that will be read during an external call. */
template<
	typename ... Containers,
	SKEPU_REQUIRES_VALUE(are_external_containers<Containers...>)>
auto inline constexpr
read(Containers && ... cs) noexcept
-> std::tuple<label::read, Containers...>
{
	return std::tuple<label::read, Containers...>(label::read{}, cs...);
}

/** Specify a list of continaers that will be written to during an external
 * call */
template<
	typename ... Containers,
	SKEPU_REQUIRES_VALUE(are_external_containers<Containers...>)>
auto inline constexpr
write(
	Containers && ... cs) noexcept
-> std::tuple<label::write, Containers...>
{
	return std::tuple<label::write, Containers...>(label::write{}, cs...);
}

/** Run an operation which under no circumstance can be executed in prarallel.
 *
 * \tparam ContR	The types of the readable containers.
 * \tparam OP			The operator.
 * \tparam ContW	The types of the writeable containers.
 *
 * \param cr	The list of readable containers.
 * \param op	The operator to call.
 * \param cw	The list of writeable containers.
 */
/*
template<
	typename ... ContR,
	typename OP,
	typename ... ContW>
auto inline
external(
	std::tuple<label::read, ContR...> cr,
	OP && op,
	std::tuple<label::write, ContW...> cw) noexcept
	-> void;*/

template<
	size_t ... CI,
	typename ... Containers>
auto inline
prepare_read(
	pack_indices<CI...>,
	std::tuple<Containers...> & cs) noexcept
-> void
{
	SKEPU_EXPAND(std::get<CI>(cs).flush());
}

#ifdef SKEPU_METAL
// The Metal device uses the host memory: its launches end before the host writes
template<
	size_t ... CI,
	typename ... Containers>
auto inline
prepare_write(
	pack_indices<CI...>,
	std::tuple<Containers...> & cs) noexcept
-> void
{
	SKEPU_EXPAND(std::get<CI>(cs).metalBinding().sync());
}
#endif

template<
	size_t ... CI,
	typename ... Containers>
auto inline
complete_write(
	pack_indices<CI...>,
	std::tuple<Containers...> & cs) noexcept
-> void
{
	SKEPU_EXPAND(std::get<CI>(cs).invalidateDeviceData());
}




template<typename OP>
void inline
external(
    OP && op
    SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	op();
}

template<typename ... ContR, typename OP>
void inline
external(
    std::tuple<label::read, ContR...> cr,
    OP && op
    SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	auto constexpr read_indices = typename make_pack_indices<sizeof...(ContR) +1, 1>::type{};

	SKEPU_TRACE_START_EVENT(trace_handle);
	prepare_read(read_indices, cr);
	op();
	SKEPU_TRACE_EXTERNAL(trace_handle, "[external]", SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, {}, tracing::get_all_addresses_tuple(cr));
}

template<typename OP, typename ... ContW>
void inline
external(
    OP && op,
    std::tuple<label::write, ContW...> cw
    SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	auto constexpr write_indices = typename make_pack_indices<sizeof...(ContW) +1, 1>::type{};
	SKEPU_TRACE_START_EVENT(trace_handle);
#ifdef SKEPU_METAL
	prepare_write(write_indices, cw);
#endif
	op();
	complete_write(write_indices, cw);
	SKEPU_TRACE_EXTERNAL(trace_handle, "[external]", SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, tracing::get_all_addresses_tuple(cw), {});
}

template<typename ... ContR, typename OP, typename ... ContW>
void inline
external(
	std::tuple<label::read, ContR...> cr,
	OP && op,
	std::tuple<label::write, ContW...> cw
	SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	auto constexpr read_indices = typename make_pack_indices<sizeof...(ContR) +1, 1>::type{};
	auto constexpr write_indices = typename make_pack_indices<sizeof...(ContW) +1, 1>::type{};

	SKEPU_TRACE_START_EVENT(trace_handle);
	prepare_read(read_indices, cr);
#ifdef SKEPU_METAL
	prepare_write(write_indices, cw);
#endif
	op();
	complete_write(write_indices, cw);
	SKEPU_TRACE_EXTERNAL(trace_handle, "[external]", SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS,
		tracing::get_all_addresses_tuple(cw),
		tracing::get_all_addresses_tuple(cr)
	);
}





template<typename OP>
void inline
external(
    [[maybe_unused]] std::string label,
    OP && op
    SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	SKEPU_TRACE_START_EVENT(trace_handle);
	op();
	SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, {}, {});
}

template<typename ... ContR, typename OP>
void inline
external(
    [[maybe_unused]] std::string label,
    std::tuple<label::read, ContR...> cr,
    OP && op
    SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	auto constexpr read_indices = typename make_pack_indices<sizeof...(ContR) +1, 1>::type{};

	SKEPU_TRACE_START_EVENT(trace_handle);
	prepare_read(read_indices, cr);
	op();
	SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, {}, tracing::get_all_addresses_tuple(cr));
}

template<typename OP, typename ... ContW>
void inline
external(
    [[maybe_unused]] std::string label,
    OP && op,
    std::tuple<label::write, ContW...> cw
    SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	auto constexpr write_indices = typename make_pack_indices<sizeof...(ContW) +1, 1>::type{};

	SKEPU_TRACE_START_EVENT(trace_handle);
#ifdef SKEPU_METAL
	prepare_write(write_indices, cw);
#endif
	op();
	complete_write(write_indices, cw);
	SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, tracing::get_all_addresses_tuple(cw), {});
}

template<typename ... ContR, typename OP, typename ... ContW>
void inline
external(
	[[maybe_unused]] std::string label,
	std::tuple<label::read, ContR...> cr,
	OP && op,
	std::tuple<label::write, ContW...> cw
	SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM) noexcept
{
	auto constexpr read_indices = typename make_pack_indices<sizeof...(ContR) +1, 1>::type{};
	auto constexpr write_indices = typename make_pack_indices<sizeof...(ContW) +1, 1>::type{};

	SKEPU_TRACE_START_EVENT(trace_handle);
	prepare_read(read_indices, cr);
#ifdef SKEPU_METAL
	prepare_write(write_indices, cw);
#endif
	op();
	complete_write(write_indices, cw);
	SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS,
		tracing::get_all_addresses_tuple(cw),
		tracing::get_all_addresses_tuple(cr)
	);
}

namespace backend
{

template<typename T>
struct is_result_tuple: std::false_type {};

template<typename... Ts>
struct is_result_tuple<std::tuple<Ts...>>: std::true_type {};

template<typename T, typename = void>
struct is_result_container: std::false_type {};

template<typename T>
struct is_result_container<T, std::void_t<decltype(std::declval<T &>().getObjectID())>>: std::true_type {};

// Waits for a Scalar, also for each in a tuple; returns references to the containers, as a tuple. Other values are on the host
// already: a reduction returns plain ones in the sequential implementation.
template<typename T>
auto collect_scalars(T &result)
{
	if constexpr (skepu::is_skepu_scalar<std::remove_cv_t<T>>::value)
	{
		static_cast<void>(result.value());
		return std::tuple<>{};
	}
	else if constexpr (is_result_tuple<std::remove_cv_t<T>>::value)
		return std::apply([](auto &... parts) { return std::tuple_cat(collect_scalars(parts)...); }, result);
	else if constexpr (is_result_container<T>::value)
		return std::tie(result);
	else
		return std::tuple<>{};
}

// read: reads the containers it is given in one external call
template<typename Read, typename... Ts>
void collect_through(Read read, Ts &... results)
{
	auto containers = std::tuple_cat(collect_scalars(results)...);
	if constexpr (std::tuple_size_v<decltype(containers)> > 0)
		std::apply(read, containers);
}

// Waits for the results of skeleton calls and brings the containers among them up to date on the host.
// Does not wait for other work, as synchronize does.
template<typename... Ts>
void collect(Ts &&... results)
{
	collect_through([](auto &... cs) { skepu::external("collect", skepu::read(cs...), [] {}); }, results...);
}

} // namespace backend
} // namespace skepu

#endif // SKEPU_EXTERNAL_HPP
