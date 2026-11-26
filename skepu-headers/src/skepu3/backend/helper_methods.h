/*! \file helper_methods.h
 *  \brief Contains few helper methods that are used globally by different classes.
 */

/*!
 *  \ingroup helpers
 */

#ifndef _HELPER_METHODS_H
#define _HELPER_METHODS_H

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <string>
#include <algorithm>
#include <fstream>
#include <sstream>

namespace skepu
{
	namespace backend
	{
		/*!
		 * Method to remove leading and trailing spaces from a string.
		 */
		inline const std::string trimSpaces(const std::string& pString, const std::string& pWhitespace = " \t")
		{
			const size_t beginStr = pString.find_first_not_of(pWhitespace);
			if (beginStr == std::string::npos)
				return "";
			
			const size_t endStr = pString.find_last_not_of(pWhitespace);
			const size_t range = endStr - beginStr + 1;
			
			return pString.substr(beginStr, range);
		}
		
		
		/*!
		 * Method to get a random number between a given range.
		 */
		template <typename T>
		inline T get_random_number(T min, T max)
		{
			return (T)(rand() % (int)(max-min+1) + min);
		}
		
		
		// calloc: zeroed, and pages cost nothing until used. Other types use new[]: destruction needs the count, and calloc may not meet their alignment.
		template<typename T>
		inline constexpr bool host_memory_from_calloc =
			std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T> && alignof(T) <= alignof(std::max_align_t);

		template<typename T>
		bool all_zero_bytes(T const &value)
		{
			static const unsigned char zero[sizeof(T)] = {};
			return std::memcmp(static_cast<void const *>(&value), zero, sizeof(T)) == 0;
		}

		/*!
		 * Allocates value-initialized host memory, pinned if enabled.
		 */
		template<typename T>
		void allocateHostMemory(T* &data, const size_t numElems)
		{
#if defined(SKEPU_CUDA) && defined(USE_PINNED_MEMORY)
			cudaError_t status = cudaMallocHost((void**)&data, numElems*sizeof(T));
			if (status != cudaSuccess)
			{
				SKEPU_ERROR("Error allocating pinned host memory\n");
			}
			std::memset(static_cast<void*>(data), 0, numElems*sizeof(T));
			if constexpr (!std::is_trivially_default_constructible_v<T>)
				std::uninitialized_value_construct_n(data, numElems);
#else
			if constexpr (host_memory_from_calloc<T>)
			{
				data = static_cast<T*>(std::calloc(numElems, sizeof(T)));
				if constexpr (!std::is_trivially_default_constructible_v<T>)
					if (data)
						std::uninitialized_value_construct_n(data, numElems);
			}
			else
				data = new T[numElems]();
			if (!data)
				SKEPU_ERROR("Memory allocation failed\n");
#endif   
		}
		
		
		/*!
		 * \param allocated From allocateHostMemory, else from new[] of the program.
		 */
		template<typename T>
		void deallocateHostMemory(T *data, [[maybe_unused]] bool allocated)
		{
			if (!data)
				return;
			   
#if defined(SKEPU_CUDA) && defined(USE_PINNED_MEMORY)
			cudaError_t status = cudaFreeHost(data);
			if (status != cudaSuccess)
				SKEPU_ERROR("Error de-allocating pinned host memory.\n");
#else
			if constexpr (host_memory_from_calloc<T>)
				if (allocated)
				{
					std::free(data);
					return;
				}
			delete[] data;
#endif
		}
		
	} // end namespace backend
} // end namespace skepu

#endif
