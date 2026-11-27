#pragma once

#include <atomic>
#include <cstddef>

namespace skepu
{
	/*!
	 *  While one exists on a thread, the OpenCL and Metal kernels of its skeleton calls are built for the values of their configuration arguments: sizes,
	 *  extents, overlaps, strides and modes. Pointers and values of the program are arguments as always. A build is kept: later calls with the
	 *  same values use it, with or without a KernelSpecialization. No effect on other backends.
	 */
	class KernelSpecialization
	{
	public:
		KernelSpecialization() { ++depth(); }
		~KernelSpecialization() { --depth(); }
		KernelSpecialization(KernelSpecialization const &) = delete;
		KernelSpecialization &operator=(KernelSpecialization const &) = delete;

		static bool active() { return depth() > 0; }

		//! How many kernels have been built, in the whole program
		static std::atomic<size_t> &built()
		{
			static std::atomic<size_t> count{0};
			return count;
		}

	private:
		static size_t &depth()
		{
			static thread_local size_t d = 0;
			return d;
		}
	};
}
