#pragma once

#include <istream>
#include <string>
#include <type_traits>
#include <vector>

#include "skepu3/mpi/external.hpp"

namespace skepu
{
	namespace mpi
	{
		// Reads a value from a stream on the first process and gives it to all, with the state of the stream: standard input reaches the first
		// process only, and every process must take the same branch on a failed read or the end of the input. In an skepu::external call
		// there is no communication: the code runs on the first process only and reads directly.
		template<typename T>
		void read_replicated(std::istream &s, T &arg)
		{
			static_assert(std::is_same<T, std::string>::value || std::is_trivially_copyable<T>::value,
				"skepu::io::cin under MPI reads a std::string or a trivially copyable type");

			if (external_depth() > 0 || size() == 1)
			{
				s >> arg;
				return;
			}

			int state = 0;
			if (rank() == 0)
			{
				s >> arg;
				state = (int)s.rdstate();
			}
			MPI_Bcast(&state, 1, MPI_INT, 0, comm());

			if constexpr (std::is_same<T, std::string>::value)
			{
				unsigned long long length = arg.size();
				MPI_Bcast(&length, 1, MPI_UNSIGNED_LONG_LONG, 0, comm());
				std::vector<char> bytes(length);
				if (rank() == 0)
					std::copy(arg.begin(), arg.end(), bytes.begin());
				if (length > 0)
					broadcast_from_root(bytes.data(), length);
				if (rank() != 0)
					arg.assign(bytes.begin(), bytes.end());
			}
			else
				broadcast_from_root(&arg, 1);

			if (rank() != 0)
				s.clear((std::ios::iostate)state);
		}

		// The state of the stream after a container is read in an skepu::external call, which does not reach the other processes
		inline void replicate_state(std::istream &s)
		{
			if (external_depth() > 0 || size() == 1)
				return;
			int state = (int)s.rdstate();
			MPI_Bcast(&state, 1, MPI_INT, 0, comm());
			if (rank() != 0)
				s.clear((std::ios::iostate)state);
		}
	}
}
