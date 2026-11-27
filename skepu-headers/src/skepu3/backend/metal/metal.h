/*! \file metal.h
 *  \brief The C++ side of the Metal backend: kernels, the Metal state of a container, and the pending work of a launch.
 */

#ifndef SKEPU_METAL_H
#define SKEPU_METAL_H

#ifdef SKEPU_METAL

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>
#include <string>
#include <type_traits>

#include "metal_api.h"

namespace skepu
{
	template<typename T> class Vector;
	template<typename T> class Matrix;
	template<typename T> class VectorIterator;
	template<typename T> class MatrixIterator;
	template<typename T> class Tensor3;
	template<typename T> class Tensor4;
	template<typename T> class Tensor3Iterator;
	template<typename T> class Tensor4Iterator;
}

namespace skepu
{
namespace backend
{
namespace metal
{
	/*!
	 *  The Metal kernel of an instance that has none: its calls on Metal are errors.
	 *  A Metal kernel type has the Shading Language source and the name of its kernel function:
	 *    static const char *source();
	 *    static const char *entry();
	 */
	struct NoKernel {};

	// The Metal kernel type of an instance is nested in its OpenCL kernel type, as `Metal`
	template<typename K, typename = void>
	struct kernel_of { using type = NoKernel; };

	template<typename K>
	struct kernel_of<K, typename std::enable_if<!std::is_void<typename K::Metal>::value>::type> { using type = typename K::Metal; };

	template<typename K>
	using kernel_of_t = typename kernel_of<K>::type;

	template<typename K>
	constexpr bool has_kernel = !std::is_same<kernel_of_t<K>, NoKernel>::value;

	inline bool available()
	{
		static const bool result = skepu_mtl_available() != 0;
		return result;
	}


	/*!
	 *  The pending work of a launch, shared by the containers that it used. The host waits for it before it reads.
	 */
	using Fence = std::shared_ptr<skepu_mtl_fence>;

	inline Fence makeFence(skepu_mtl_fence *fence)
	{
		return Fence(fence, [](skepu_mtl_fence *f) { skepu_mtl_release_fence(f); });
	}

	inline void wait(const Fence &fence)
	{
		if (fence)
			skepu_mtl_wait(fence.get());
	}


	// A pipeline build as a trace event that starts with the object; the definitions are in backend/tracing_metal.h. A build outside a tracing::CompileScope
	// is an event of its own, and the first build also traces the initialization of Metal.
	struct BuildTrace
	{
#ifdef SKEPU_TRACING
		BuildTrace();
		void finish(const char *qualifier, const std::string &options, size_t sourceBytes, bool ok, const std::string &error);
		unsigned long m_start;
#else
		void finish(const char *, const std::string &, size_t, bool, const std::string &) {}
#endif
	};

} // namespace metal
} // namespace backend
} // namespace skepu

#include "specialization_mtl.h"

namespace skepu
{
namespace backend
{
namespace metal
{
	/*!
	 *  The pipeline of a kernel type, built at first use. Null if the build fails, for example for a function that Metal lacks, such as erf; see pipelineError.
	 */
	template<typename K, int Index>
	struct Pipeline
	{
		skepu_mtl_pipeline *pipeline = nullptr;
		std::string error;

		// names the kernel among those of an instance in the trace
		static const char *qualifier()
		{
			if constexpr (Index == 0)
				return "";
			else if constexpr (Index == 3)
				return "tiled";
			else
				return Index == 1 ? "second kernel" : "third kernel";
		}

		static const char *entry()
		{
			if constexpr (Index == 3)
				return K::tiled_entry();
			else if constexpr (Index == 0)
				return K::entry();
			else if constexpr (Index == 1)
				return K::entry1();
			else
				return K::entry2();
		}

		static Pipeline &get()
		{
			static std::once_flag once;
			static Pipeline instance;
			std::call_once(once, []
			{
				char message[4096] = "";
				BuildTrace build;
				instance.pipeline = skepu_mtl_make_pipeline(K::source(), entry(), nullptr, 0, message, sizeof(message));
				registerKernel(instance.pipeline, K::source(), entry());
				if (!instance.pipeline)
				{
					instance.error = message;
					instance.error = instance.error.substr(0, instance.error.find('\n'));
				}
				build.finish(qualifier(), "", std::strlen(K::source()), instance.pipeline != nullptr, instance.error);
			});
			return instance;
		}
	};

	template<typename K, int Index = 0>
	skepu_mtl_pipeline *pipeline() { return Pipeline<K, Index>::get().pipeline; }

	// The function constants of a MapOverlap kernel: the edge mode, then the overlap of each dimension, or the window sizes of a pool
	using OverlapKey = std::array<int, 5>;

	/*!
	 *  The pipelines of a kernel with function constants 0 to 4, one for each key, built at first use. A constant edge mode and overlaps let the compiler unroll
	 *  the loops over a region.
	 */
	template<typename K, int Index>
	struct KeyedPipelines
	{
		struct Entry { skepu_mtl_pipeline *pipeline = nullptr; std::string error; };
		std::mutex mutex;
		std::map<OverlapKey, Entry> entries;

		static const char *source()
		{
			if constexpr (Index == 3)
				return K::tiled_source();
			else
				return K::source();
		}

		// the constants as the options of a build in the trace
		static std::string constantsText(const OverlapKey &key)
		{
			std::string text = "edge=" + std::to_string(key[0]) + " overlap=";
			for (size_t d = 1; d < key.size(); ++d)
				text += (d > 1 ? "," : "") + std::to_string(key[d]);
			return text;
		}

		static KeyedPipelines &instance() { static KeyedPipelines cache; return cache; }

		Entry &get(const OverlapKey &key)
		{
			std::lock_guard<std::mutex> lock(mutex);
			auto found = entries.find(key);
			if (found != entries.end())
				return found->second;
			Entry &entry = entries[key];
			char message[4096] = "";
			BuildTrace build;
			std::vector<skepu_mtl_constant> constants;
			for (size_t k = 0; k < key.size(); ++k)
				constants.push_back({static_cast<unsigned>(k), 0, static_cast<unsigned long long>(key[k])});
			entry.pipeline = skepu_mtl_make_pipeline(source(), Pipeline<K, Index>::entry(), constants.data(), static_cast<unsigned>(constants.size()), message, sizeof(message));
			registerKernel(entry.pipeline, source(), Pipeline<K, Index>::entry(), std::move(constants));
			if (!entry.pipeline)
			{
				entry.error = message;
				entry.error = entry.error.substr(0, entry.error.find('\n'));
			}
			build.finish(Pipeline<K, Index>::qualifier(), constantsText(key), std::strlen(source()), entry.pipeline != nullptr, entry.error);
			return entry;
		}
	};

	// Whether a kernel type has a tiled variant, pipeline index 3: MapOverlap 2D only
	template<typename K, typename = void>
	struct has_tiled: std::false_type {};
	template<typename K>
	struct has_tiled<K, std::void_t<decltype(K::tiled_source())>>: std::true_type {};

	template<typename K, int Index = 0>
	skepu_mtl_pipeline *pipeline(const OverlapKey &key) { return KeyedPipelines<K, Index>::instance().get(key).pipeline; }

	template<typename K, int Index = 0>
	std::string pipelineError(const OverlapKey &key) { return KeyedPipelines<K, Index>::instance().get(key).error; }

	template<typename K, int Index = 0>
	const std::string &pipelineError() { return Pipeline<K, Index>::get().error; }


	/*!
	 *  A buffer allocated by the device that the host can read and write.
	 */
	class SharedBuffer
	{
		skepu_mtl_buffer *m_buffer = nullptr;
		size_t m_bytes = 0;
	public:
		SharedBuffer() = default;
		SharedBuffer(const SharedBuffer &) {}
		SharedBuffer &operator=(const SharedBuffer &) { return *this; }
		~SharedBuffer() { if (m_buffer) skepu_mtl_release_buffer(m_buffer); }

		skepu_mtl_buffer *get(size_t bytes)
		{
			if (!m_buffer || m_bytes < bytes)
			{
				if (m_buffer) skepu_mtl_release_buffer(m_buffer);
				m_buffer = skepu_mtl_create_shared(bytes);
				m_bytes = bytes;
				if (!m_buffer)
					SKEPU_ERROR("The Metal device could not allocate " << bytes << " bytes");
			}
			return m_buffer;
		}

		void *contents() { return skepu_mtl_contents(m_buffer); }
	};


	// The partial results of a reduction whose value is read later
	struct ResultBuffer
	{
		SharedBuffer memory;
		Fence fence;                  // of the launch that writes it
		std::function<void()> settle; // makes the pending value read the buffer and release it
	};

	/*!
	 *  The result buffers of a skeleton instance. A call takes one that no pending value holds and the device is done with, so there are about as many as
	 *  launches under way.
	 */
	class ResultBuffers
	{
		std::mutex m_mutex;
		std::vector<std::shared_ptr<ResultBuffer>> m_buffers;

		static bool done(const ResultBuffer &buffer) { return !buffer.fence || skepu_mtl_fence_done(buffer.fence.get()); }

	public:
		ResultBuffers() = default;
		// a copy of an instance has its own buffers
		ResultBuffers(const ResultBuffers &) {}
		ResultBuffers &operator=(const ResultBuffers &) { return *this; }

		std::shared_ptr<ResultBuffer> take(size_t bytes)
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			for (auto &buffer : m_buffers)
			{
				if (buffer.use_count() > 1 && buffer->settle && done(*buffer))
					buffer->settle();
				// a result dropped unread can leave its fence pending
				if (buffer.use_count() > 1 || !done(*buffer))
					continue;
				buffer->settle = nullptr;
				buffer->fence.reset();
				buffer->memory.get(bytes);
				return buffer;
			}
			m_buffers.push_back(std::make_shared<ResultBuffer>());
			m_buffers.back()->memory.get(bytes);
			return m_buffers.back();
		}

		void pending(ResultBuffer &buffer, const Fence &fence, std::function<void()> settle)
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			buffer.fence = fence;
			buffer.settle = std::move(settle);
		}
	};


	/*!
	 *  The Metal state of a container: its memory as a buffer, and the last launch that used it. The buffer is the host memory itself, so the host only waits for
	 *  that launch before it reads or writes.
	 *
	 *  If Metal refuses the memory as a buffer, which its documented page alignment allows, or if SKEPU_METAL_COPY is set, the buffer is a copy: updated before a
	 *  launch if the host has newer data, and copied back when the host waits.
	 */
	class Binding
	{
		mutable skepu_mtl_buffer *m_buffer = nullptr;
		mutable void *m_pointer = nullptr;
		mutable size_t m_bytes = 0;
		mutable Fence m_pending;
		mutable bool m_copy = false;          // the buffer is a copy of the memory
		mutable bool m_device_newer = false;  // copy mode: a launch has written the buffer since it was copied from the memory
		mutable bool m_written = false;       // a launch has written the container since OpenCL last used it

		static bool forcedCopy()
		{
			static const bool forced = [] { const char *v = std::getenv("SKEPU_METAL_COPY"); return v && *v && std::string(v) != "0"; }();
			return forced;
		}

	public:
		Binding() = default;
		// a copy of a container has its own memory
		Binding(const Binding &) {}
		Binding &operator=(const Binding &) { return *this; }
		~Binding() { reset(); }

		// remade if the memory changes
		skepu_mtl_buffer *buffer(void *pointer, size_t bytes) const
		{
			if (m_buffer && (m_pointer != pointer || m_bytes != bytes))
				reset();
			if (!m_buffer)
			{
				m_buffer = forcedCopy() ? nullptr : skepu_mtl_wrap_host(pointer, bytes);
				m_copy = !m_buffer;
				if (m_copy)
				{
					m_buffer = skepu_mtl_create_shared(bytes);
					if (!m_buffer)
						SKEPU_ERROR("The Metal device could not allocate " << bytes << " bytes for a container");
					m_device_newer = false;
					SKEPU_DEBUG_TEXT_LEVEL1("Metal: the memory of a container of " << bytes << " bytes is copied to the device");
				}
				m_pointer = pointer;
				m_bytes = bytes;
			}
			if (m_copy && !m_device_newer)
				std::memcpy(skepu_mtl_contents(m_buffer), pointer, bytes);
			return m_buffer;
		}

		// for containers that swap their memory
		void swap(Binding &other)
		{
			std::swap(m_buffer, other.m_buffer);
			std::swap(m_pointer, other.m_pointer);
			std::swap(m_bytes, other.m_bytes);
			std::swap(m_pending, other.m_pending);
			std::swap(m_copy, other.m_copy);
			std::swap(m_device_newer, other.m_device_newer);
			std::swap(m_written, other.m_written);
		}

		// After a read, a wait must not overwrite what the host has since written to the memory
		void use(const Fence &fence, bool writes) const
		{
			m_pending = fence;
			if (writes)
			{
				m_device_newer = m_copy;
				m_written = true;
			}
		}

		bool takeWritten() const
		{
			const bool written = m_written;
			m_written = false;
			return written;
		}

		// before the host reads or writes
		void sync() const
		{
			if (m_pending)
			{
				wait(m_pending);
				m_pending.reset();
			}
			if (m_copy && m_device_newer)
			{
				std::memcpy(m_pointer, skepu_mtl_contents(m_buffer), m_bytes);
				m_device_newer = false;
			}
		}

		// before the memory is freed or replaced
		void reset() const
		{
			sync();
			if (m_buffer)
				skepu_mtl_release_buffer(m_buffer);
			m_buffer = nullptr;
			m_pointer = nullptr;
			m_bytes = 0;
			m_copy = false;
			m_device_newer = false;
		}
	};


	// ------------------------------
	// Containers and their iterators
	// ------------------------------

	template<typename Iterator>
	struct is_container_iterator : std::false_type {};
	template<typename T>
	struct is_container_iterator<VectorIterator<T>> : std::true_type {};
	template<typename T>
	struct is_container_iterator<MatrixIterator<T>> : std::true_type {};
	template<typename T>
	struct is_container_iterator<Tensor3Iterator<T>> : std::true_type {};
	template<typename T>
	struct is_container_iterator<Tensor4Iterator<T>> : std::true_type {};

	template<typename C>
	struct is_container : std::false_type {};
	template<typename T>
	struct is_container<Vector<T>> : std::true_type {};
	template<typename T>
	struct is_container<Matrix<T>> : std::true_type {};
	template<typename T>
	struct is_container<Tensor3<T>> : std::true_type {};
	template<typename T>
	struct is_container<Tensor4<T>> : std::true_type {};

	template<typename Iterator>
	using is_vector_iterator = is_container_iterator<Iterator>;

	template<template<typename> class Trait, typename... Ts>
	struct all_of_type : std::true_type {};
	template<template<typename> class Trait, typename T, typename... Ts>
	struct all_of_type<Trait, T, Ts...> : std::integral_constant<bool, Trait<T>::value && all_of_type<Trait, Ts...>::value> {};


	// ------------------------------
	// The launch of a kernel
	// ------------------------------

	inline size_t mapGroupSize(skepu_mtl_pipeline *pipeline)
	{
		return std::min<size_t>(256, skepu_mtl_max_threads(pipeline));
	}

	// a power of two, for the reduction tree of a threadgroup
	inline size_t reductionGroupSize(skepu_mtl_pipeline *pipeline)
	{
		size_t group = 256;
		while (group > skepu_mtl_max_threads(pipeline))
			group >>= 1;
		return group;
	}

	// Kernel argument layouts; they match code_gen_mtl.cpp
	struct Dims { uint64_t d0, d1, d2, d3; };
	struct Info { uint64_t base, n, w1, w2, w3, w4; };
	struct Chunking { uint64_t slices, chunks; };

	// Matches skepu_overlap in code_gen_mtl.cpp
	struct OverlapInfo
	{
		int64_t out[4], in[4], first[4], offset[4], stride[4], overlap[4];
		int64_t edge, parity, origin, computed[4];
	};

	/*!
	 *  The arguments of a kernel launch. A slot is the position of the argument in the kernel. The object has to live until the launch is made.
	 */
	class Launch
	{
		static constexpr size_t maxSlots = 31;
		// buffers and threadgroup memory have slots of their own
		std::array<skepu_mtl_arg, 2 * maxSlots> m_args{};
		unsigned m_count = 0;
		std::array<Dims, maxSlots> m_dims{};
		unsigned m_dims_count = 0;
		std::vector<std::vector<unsigned char>> m_values;
		Info m_info{};

		skepu_mtl_arg &next(unsigned slot)
		{
			skepu_mtl_arg &a = m_args[m_count++];
			a = skepu_mtl_arg{};
			a.index = slot;
			return a;
		}

	public:
		const skepu_mtl_arg *args() const { return m_args.data(); }
		unsigned count() const { return m_count; }

		// From the element at the iterator. A negative stride goes down from the last of the n elements, which is at the iterator.
		template<typename Iterator>
		void iterator(unsigned slot, Iterator iterator, int stride = 1, size_t n = 0)
		{
			using Element = std::remove_cv_t<std::remove_pointer_t<decltype(iterator.getAddress())>>;
			auto &parent = iterator.getParent();
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = parent.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(parent.data())), parent.size() * sizeof(Element));
			const size_t first = stride < 0 ? (n - 1) * static_cast<size_t>(-stride) : 0;
			a.offset = (iterator.getAddress() - parent.data() + first) * sizeof(Element);
		}

		// the strides of a Map or MapReduce kernel, which has none of them without strided arguments
		template<typename Strides>
		void strides(unsigned slot, const Strides &list)
		{
			constexpr size_t count = sizeof(Strides) / sizeof(list[0]);
			std::array<int64_t, count> values;
			for (size_t i = 0; i < count; ++i)
				values[i] = list[i];
			uniform(slot, values);
		}

		// the whole container, for a result that the kernel indexes itself
		template<typename Container>
		void whole(unsigned slot, Container &container)
		{
			using Element = std::remove_cv_t<std::remove_pointer_t<decltype(container.data())>>;
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = container.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(container.data())), container.size() * sizeof(Element));
		}

		// memory at the slot, sizes at the next one
		template<typename T>
		void container(unsigned slot, const Vector<T> &container)
		{
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = container.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(container.data())), container.size() * sizeof(T));
			sizes(slot + 1, Dims{container.size(), 0, 0, 0});
		}

		template<typename T>
		void container(unsigned slot, const Matrix<T> &container)
		{
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = container.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(container.data())), container.size() * sizeof(T));
			sizes(slot + 1, Dims{container.total_rows(), container.total_cols(), container.indexOrigin(), 0});
		}

		void buffer(unsigned slot, skepu_mtl_buffer *buffer, size_t offset = 0)
		{
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = buffer;
			a.offset = offset;
		}

		template<typename T>
		void container(unsigned slot, const Tensor3<T> &container)
		{
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = container.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(container.data())), container.size() * sizeof(T));
			sizes(slot + 1, Dims{container.size_i(), container.size_j(), container.size_k(), 0});
		}

		template<typename T>
		void container(unsigned slot, const Tensor4<T> &container)
		{
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BUFFER;
			a.buffer = container.metalBinding().buffer(const_cast<void *>(static_cast<const void *>(container.data())), container.size() * sizeof(T));
			sizes(slot + 1, Dims{container.size_i(), container.size_j(), container.size_k(), container.size_l()});
		}

		// A slice passes the whole container at the slot and its shape at the next one. Map also passes the elements and rows of its output.
		template<typename Container, typename Tag, typename... Output>
		void proxy(unsigned slot, const Container &c, [[maybe_unused]] Tag tag, [[maybe_unused]] Output... output)
		{
			if constexpr (is_slice_tag<Tag>::value)
			{
				whole(slot, c);
				uniform(slot + 1, sliceShape(c, tag, output...));
			}
			else
				container(slot, c);
		}

		void sizes(unsigned slot, const Dims &dims)
		{
			m_dims[m_dims_count] = dims;
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BYTES;
			a.data = &m_dims[m_dims_count++];
			a.size = sizeof(Dims);
		}

		// by value, as the parameter type of the user function
		template<typename T>
		void uniform(unsigned slot, T value)
		{
			static_assert(std::is_trivially_copyable<T>::value && sizeof(T) <= 4096, "Metal backend: a uniform argument must be trivially copyable and at most 4096 bytes");
			m_values.emplace_back(sizeof(T));
			std::memcpy(m_values.back().data(), &value, sizeof(T));
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BYTES;
			a.data = m_values.back().data();
			a.size = sizeof(T);
		}

		// first element index, element count, result sizes
		void info(unsigned slot, size_t base, size_t n, const std::tuple<size_t, size_t, size_t, size_t> &sizes)
		{
			m_info = Info{base, n, std::get<0>(sizes), std::get<1>(sizes), std::get<2>(sizes), std::get<3>(sizes)};
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_BYTES;
			a.data = &m_info;
			a.size = sizeof(Info);
		}

		void threadgroupMemory(unsigned slot, size_t bytes)
		{
			skepu_mtl_arg &a = next(slot);
			a.kind = SKEPU_MTL_THREADGROUP_MEMORY;
			a.size = bytes;
		}
	};

} // namespace metal
} // namespace backend
} // namespace skepu

#endif // SKEPU_METAL

#endif // SKEPU_METAL_H
