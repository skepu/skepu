#pragma once

#include <exception>
#include <tuple>

#include "skepu3/mpi/vector.hpp"

namespace skepu
{
	// Code that cannot be run in parallel, for example with files or with data in a structure of the program. It runs on
	// the first process only, and the others wait for it, with the containers that it reads brought to that process
	// and the containers that it writes given back to their owners afterwards. A container that the code uses must be
	// listed: in skepu::read(...) if the code only reads it, in skepu::write(...) if it changes it.

	template<typename... Containers>
	auto inline read(Containers &&... cs) noexcept -> std::tuple<label::read, Containers...>
	{
		return std::tuple<label::read, Containers...>(label::read{}, cs...);
	}

	template<typename... Containers>
	auto inline write(Containers &&... cs) noexcept -> std::tuple<label::write, Containers...>
	{
		return std::tuple<label::write, Containers...>(label::write{}, cs...);
	}

	namespace mpi
	{
		template<typename Tuple, size_t... I>
		auto external_begin(Tuple &cs, std::index_sequence<I...>)
		{
			return std::make_tuple(std::get<I + 1>(cs).external_begin()...);
		}

		template<typename Tuple, typename States, size_t... I>
		void external_end_read(Tuple &cs, States &states, std::index_sequence<I...>)
		{
			(std::get<I + 1>(cs).external_end_read(std::get<I>(states)), ...);
		}

		template<typename Tuple, size_t... I>
		void external_end_write(Tuple &cs, std::index_sequence<I...>)
		{
			(std::get<I + 1>(cs).external_end_write(), ...);
		}

		// The code runs on the first process; the others wait for it, so that what it writes (a file) can be read by all processes.
		// An exception that leaves the code stops all processes: the others would wait for the first one.
		template<typename OP>
		void run_on_root(OP &&op)
		{
			if (mpi::rank() == 0)
			{
				++external_depth();
				try
				{
					op();
				}
				catch (const std::exception &e) { mpi::fatal(std::string("skepu::external: ") + e.what()); }
				catch (...) { mpi::fatal("skepu::external: unknown exception"); }
				--external_depth();
			}
			MPI_Barrier(mpi::comm());
		}

		template<typename Tuple, size_t... I>
		std::vector<int> ids_of(Tuple &cs, std::index_sequence<I...>)
		{
			return std::vector<int>{std::get<I + 1>(cs).getObjectID()...};
		}

		// What all the forms of external do: the containers that are read are brought to the first process, which runs the code, the
		// containers that are written are given back to their owners, and the call is recorded in the trace (as a call, with its
		// number: the processes make the same calls in the same order; the gather is before the code and the scatter after it).
		template<typename... ContR, typename OP, typename... ContW>
		void external_core(const std::string &label, const char *file, int line, std::tuple<label::read, ContR...> &cr, OP &&op, std::tuple<label::write, ContW...> &cw)
		{
			constexpr auto read_indices = std::index_sequence_for<ContR...>{};
			constexpr auto write_indices = std::index_sequence_for<ContW...>{};
			trace::CallScope scope("external");
			auto states = mpi::external_begin(cr, read_indices);
			mpi::external_begin(cw, write_indices);
			if (mpi::rank() == 0)
				scope.work_begin();
			mpi::run_on_root(op);
			if (mpi::rank() == 0)
				scope.work_finish();
			scope.work_finished();
			mpi::external_end_read(cr, states, read_indices);
			mpi::external_end_write(cw, write_indices);
			scope.finish_external(label, file, line, mpi::ids_of(cw, write_indices), mpi::ids_of(cr, read_indices));
		}
		// ---- external_chunks ----

		template<bool Write, typename Container>
		auto part_chunk(Container &c)
		{
			return ::skepu_node::node_chunk<Write>(c.tile_for_read(), c.local_first_offset());
		}

		// Collective: replicated containers become blocks, and the tiles are current. A container that an skepu::external call wrote
		// is scattered to its owners here.
		template<typename Tuple, size_t... I>
		void chunks_prepare(Tuple &cs, std::index_sequence<I...>)
		{
			mpi::detail::use_blocks(std::get<I + 1>(cs)...);
			(std::get<I + 1>(cs).tile_for_read(), ...);
		}

		template<typename Tuple, size_t... I>
		void chunks_leading_extents(Tuple &cs, std::index_sequence<I...>, std::vector<size_t> &extents)
		{
			(extents.push_back(std::get<I + 1>(cs).first_dimension()), ...);
		}

		template<typename Tuple, size_t... I>
		void chunks_release(Tuple &cs, std::index_sequence<I...>)
		{
			auto one = [](auto &c)
			{
				if (c.local_size() > 0)
					c.tile_for_write().invalidateDeviceData();
				c.tile_written();
			};
			(one(std::get<I + 1>(cs)), ...);
		}

		template<typename ReadTuple, typename WriteTuple, typename OP, size_t... RI, size_t... WI>
		void chunks_call(OP &&op, ReadTuple &cr, WriteTuple &cw, std::index_sequence<RI...>, std::index_sequence<WI...>)
		{
			op(part_chunk<false>(std::get<RI + 1>(cr))..., part_chunk<true>(std::get<WI + 1>(cw))...);
		}

		// The code is called on every process for the rows that it owns, and not at all for none. An error (SKEPU_ERROR) or an exception
		// that leaves the code stops all processes: one that went on alone would block the others in the next collective.
		template<typename... ContR, typename OP, typename... ContW>
		void external_chunks_core(const std::string &label, const char *file, int line, std::tuple<label::read, ContR...> &cr, OP &&op, std::tuple<label::write, ContW...> &cw)
		{
			constexpr auto read_indices = std::index_sequence_for<ContR...>{};
			constexpr auto write_indices = std::index_sequence_for<ContW...>{};
			trace::CallScope scope("external");
			mpi::chunks_prepare(cr, read_indices);
			mpi::chunks_prepare(cw, write_indices);

			std::vector<size_t> leading;
			mpi::chunks_leading_extents(cr, read_indices, leading);
			mpi::chunks_leading_extents(cw, write_indices, leading);
			for (size_t extent : leading)
				if (extent != leading[0])
					mpi::fatal("skepu::external_chunks (" + label + "): the containers must have the same number of rows");
			const bool has_rows = leading.empty() || mpi::BlockDistribution{leading[0], mpi::size(), 1}.count(mpi::rank()) > 0;

			scope.work_begin();
			++external_depth(); // a container that is not listed cannot be used: that would be a collective operation on some processes only
			try
			{
				if (has_rows)
					mpi::chunks_call(op, cr, cw, read_indices, write_indices);
			}
			catch (const std::exception &e) { mpi::fatal(std::string("skepu::external_chunks (") + label + "): " + e.what()); }
			catch (...) { mpi::fatal("skepu::external_chunks (" + label + "): unknown exception"); }
			--external_depth();
			scope.work_finish();
			scope.work_finished();

			mpi::chunks_release(cw, write_indices);
			scope.finish_external(label, file, line, mpi::ids_of(cw, write_indices), mpi::ids_of(cr, read_indices));
		}
	}

	// the single node library does not record the call of an external that has no label and no container
	template<typename OP>
	void inline external(OP &&op)
	{
		mpi::run_on_root(op);
	}

	template<typename... ContR, typename OP>
	void inline external(std::tuple<label::read, ContR...> cr, OP &&op SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::write> no_writes{label::write{}};
		mpi::external_core("[external]", SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, cr, op, no_writes);
	}

	template<typename OP, typename... ContW>
	void inline external(OP &&op, std::tuple<label::write, ContW...> cw SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::read> no_reads{label::read{}};
		mpi::external_core("[external]", SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, no_reads, op, cw);
	}

	template<typename... ContR, typename OP, typename... ContW>
	void inline external(std::tuple<label::read, ContR...> cr, OP &&op, std::tuple<label::write, ContW...> cw SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		mpi::external_core("[external]", SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, cr, op, cw);
	}

	// With a description of the code: the label of the call in the trace

	template<typename OP>
	void inline external(std::string label, OP &&op SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::read> no_reads{label::read{}};
		std::tuple<label::write> no_writes{label::write{}};
		mpi::external_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, no_reads, op, no_writes);
	}

	template<typename... ContR, typename OP>
	void inline external(std::string label, std::tuple<label::read, ContR...> cr, OP &&op SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::write> no_writes{label::write{}};
		mpi::external_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, cr, op, no_writes);
	}

	template<typename OP, typename... ContW>
	void inline external(std::string label, OP &&op, std::tuple<label::write, ContW...> cw SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::read> no_reads{label::read{}};
		mpi::external_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, no_reads, op, cw);
	}

	template<typename... ContR, typename OP, typename... ContW>
	void inline external(std::string label, std::tuple<label::read, ContR...> cr, OP &&op, std::tuple<label::write, ContW...> cw SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		mpi::external_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, cr, op, cw);
	}

	template<typename OP, typename... ContW>
	void inline external_chunks(std::string label, OP &&op, std::tuple<label::write, ContW...> cw SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::read> no_reads{label::read{}};
		mpi::external_chunks_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, no_reads, op, cw);
	}

	template<typename... ContR, typename OP>
	void inline external_chunks(std::string label, std::tuple<label::read, ContR...> cr, OP &&op SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::write> no_writes{label::write{}};
		mpi::external_chunks_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, cr, op, no_writes);
	}

	template<typename... ContR, typename OP, typename... ContW>
	void inline external_chunks(std::string label, std::tuple<label::read, ContR...> cr, OP &&op, std::tuple<label::write, ContW...> cw SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		mpi::external_chunks_core(label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, cr, op, cw);
	}

	namespace backend
	{
		// As in the node-level library, but through the external above: collective, with the data where external has it
		template<typename... Ts>
		void collect(Ts &&... results)
		{
			::skepu_node::backend::collect_through([](auto &... cs) { skepu::external("collect", skepu::read(cs...), [] {}); }, results...);
		}
	}
}
