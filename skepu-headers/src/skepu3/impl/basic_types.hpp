#pragma once

// Does not depend on the containers

#define SKEPU_REQUIRES(...) std::enable_if_t<(__VA_ARGS__), bool> = 0
#define SKEPU_REQUIRES_B(...) std::enable_if_t<(__VA_ARGS__), bool>
#define SKEPU_REQUIRES_VALUE(...) std::enable_if_t<__VA_ARGS__::value, bool> = 0
#define SKEPU_REQUIRES_DEF(...) std::enable_if_t<(__VA_ARGS__), bool>

#define SKEPU_MAX_SIZE ((size_t)-1)

#define VARIANT_OPENCL(block)
#define VARIANT_CUDA(block)
#define VARIANT_OPENMP(block)
#define VARIANT_CPU(block) block

// omp_set_nested (deprecated in OpenMP 5.0) and the master construct (5.1) warn on newer compilers. SKEPU_OMP_ALLOW_NESTED() allows nested regions with
// omp_set_max_active_levels (3.0); `#pragma omp masked` (5.1: GCC 12, Clang 13) is master without a filter clause (use when SKEPU_OMP_HAS_MASKED).
// Without a known OpenMP version, the old forms.
#if defined(_OPENMP) && _OPENMP >= 200805
#include <climits>
#define SKEPU_OMP_ALLOW_NESTED() omp_set_max_active_levels(INT_MAX)
#else
#define SKEPU_OMP_ALLOW_NESTED() omp_set_nested(true)
#endif
// GCC reports an older _OPENMP than it implements
#if defined(_OPENMP) && (_OPENMP >= 202011 || (defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER)))
#define SKEPU_OMP_HAS_MASKED 1
#else
#define SKEPU_OMP_HAS_MASKED 0
#endif

#define SKEPU_STRINGIFY(x) #x
#define SKEPU_STRINGIFY_NESTED(x) SKEPU_STRINGIFY(x)

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "skepu3/impl/chain.hpp"
#include "skepu3/impl/meta_helpers.hpp"



namespace skepu
{
	constexpr bool no_dealloc = false;

	struct PrecompilerMarker {};

	// The smallest power of two that is at least x, or the largest one that size_t has if there is none
	inline size_t closestPow2(size_t x)
	{
		constexpr size_t largest = ~(~size_t(0) >> 1);
		size_t guess = 1;
		while (guess < x && guess != largest) { guess *= 2; }
		return guess;
	}


	class UniqueIdentifier
	{
	public:

		using ID = int;

		static ID generate()
		{
			static std::atomic<ID> id_counter{1000};
			return (ID)id_counter++;
		}
		
		static ID null()
		{
			return (ID)0;
		}
	};


	#define SKEPU_DEBUG_REG(var) skepu::debug.registerObjectName(&var, #var);
	#define SKEPU_DEBUG_REG_C(var) skepu::debug.registerObjectName(var.getAddress(), #var);

	class DebugInfo
	{
		std::unordered_map<const void*, std::string> objectNames;

	public:

		void registerObjectName(const void *object, std::string name)
		{
			std::cout << "registered object " << object << " with name " << name << "\n";
			this->objectNames[object] = name;
		}

		std::string getObjectName(const void *object, std::string const& fallback)
		{
			auto it = this->objectNames.find(object);
			return (it == this->objectNames.end()) ? fallback : (*it).second;
		}

		std::string getObjectName(const void *object)
		{
			auto it = this->objectNames.find(object);
			if (it == this->objectNames.end())
			{
				std::stringstream ss;
				ss << object;
				return ss.str();
			}
			else
				return (*it).second;
		}
	};

	inline DebugInfo debug;

	struct Index1D
	{
		size_t i;
	};

	// The number, in the sequence of the elements of the whole container, of the element that an iterator points at: the
	// base for the indices that a GPU kernel computes (the part of a distributed container has an index origin)
	template<typename Iterator>
	size_t iterator_index_base(const Iterator &it)
	{
		auto &parent = it.getParent();
		return (size_t)(it - parent.begin()) + parent.linearIndexOrigin();
	}

	struct Index2D
	{
		size_t row, col;
	};

	struct Index3D
	{
		size_t i, j, k;
	};

	struct Index4D
	{
		size_t i, j, k, l;
	};

	struct ProxyTag
	{
		struct Default {};
		struct MatRow {};
		struct MatCol {};
		struct Slice1D {};
		struct Slice2D {};
		struct Slice3D {};
	};

	template<typename Tag>
	struct is_slice_tag: std::false_type {};
	template<> struct is_slice_tag<ProxyTag::Slice1D>: std::true_type {};
	template<> struct is_slice_tag<ProxyTag::Slice2D>: std::true_type {};
	template<> struct is_slice_tag<ProxyTag::Slice3D>: std::true_type {};

	// The position of a slice along the reduction axes of a skeleton that reduces over them (MapReduce with an output container, or without one with
	// slice arguments): the linear index of the slice among the slices of the container.
	struct ReductionIndex
	{
		size_t r;
	};

	// Slice proxies for user functions: the K-dimensional slice of a container of rank N > K along its N - K leading axes. Dense and contiguous: the
	// leading axis is the one that is distributed. In a Map, the slice is that of the first N - K components of the output index; in a MapReduce,
	// that of the reduction index.
	template<typename T>
	struct Slice1D
	{
		const T *data;
		size_t size;

#ifdef SKEPU_CUDA
		__host__ __device__
#endif
		T  operator[](size_t i) const { return this->data[i]; }
#ifdef SKEPU_CUDA
		__host__ __device__
#endif
		T  operator()(size_t i) const { return this->data[i]; }
	};

	template<typename T>
	struct Slice2D
	{
		const T *data;
		size_t size_i, size_j;

#ifdef SKEPU_CUDA
		__host__ __device__
#endif
		T  operator()(size_t i, size_t j) const { return this->data[i * this->size_j + j]; }
	};

	template<typename T>
	struct Slice3D
	{
		const T *data;
		size_t size_i, size_j, size_k;

#ifdef SKEPU_CUDA
		__host__ __device__
#endif
		T  operator()(size_t i, size_t j, size_t k) const { return this->data[(i * this->size_j + j) * this->size_k + k]; }
	};

	namespace backend
	{
		// What a GPU kernel gets of a slice argument besides the data of the container; the kernel sources declare the same fields in this order
		struct SliceShape
		{
			size_t d0 = 1, d1 = 1, d2 = 1; // the dimensions of a slice
			size_t org = 0;                // the position of the first slice of a part of a distributed container
			size_t div = 1;                // a Map without an index: the elements of the output for each slice
			size_t nl = 1, e1 = 1, e2 = 1; // the leading axes that select the slice in a Map: their number, and the extents of the second and third
		};

		template<typename Container, typename Tag>
		inline SliceShape sliceShape(const Container &c, Tag tag)
		{
			const auto shape = c.sliceShape(tag);
			const auto lead = c.sliceLead(tag);
			return SliceShape{shape[0], shape[1], shape[2], c.indexOrigin() * (lead[0] > 1 ? lead[1] : 1) * (lead[0] > 2 ? lead[2] : 1), 1, lead[0], lead[1], lead[2]};
		}

		// For a Map: without an index the elements of a row of the output are shared evenly between the slices that the row selects
		template<typename Container, typename Tag>
		inline SliceShape sliceShape(const Container &c, Tag tag, size_t outputElements, size_t outputRows)
		{
			SliceShape shape = sliceShape(c, tag);
			const size_t slices = outputRows * (shape.nl > 1 ? shape.e1 : 1) * (shape.nl > 2 ? shape.e2 : 1);
			shape.div = std::max<size_t>(1, outputElements / std::max<size_t>(1, slices));
			return shape;
		}

		// Results that threads write, one slot each. Not std::vector<bool>, which packs its elements: two threads that write neighbours write the same word, and a
		// result is lost now and then.
		template<typename T>
		using ThreadSlots = std::vector<std::conditional_t<std::is_same<T, bool>::value, unsigned char, T>>;

		// The proxy type of a slice tag, for the element type T
		template<typename Tag, typename T>
		struct slice_proxy_of;
		template<typename T> struct slice_proxy_of<ProxyTag::Slice1D, T> { using type = Slice1D<T>; };
		template<typename T> struct slice_proxy_of<ProxyTag::Slice2D, T> { using type = Slice2D<T>; };
		template<typename T> struct slice_proxy_of<ProxyTag::Slice3D, T> { using type = Slice3D<T>; };

		// A slice argument of a CUDA kernel: the proxy, with the data of the container on the device and the dimensions of a slice, and the fields that select the
		// slice of an element or of a number (the kernel sets the data of the proxy to that of the slice it has)
		template<typename SliceProxy>
		struct SliceArg_CU
		{
			SliceProxy slice;
			SliceShape shape;
		};

		template<typename T> inline void set_slice_dimensions(Slice1D<T> &s, const SliceShape &shape) { s.size = shape.d0; }
		template<typename T> inline void set_slice_dimensions(Slice2D<T> &s, const SliceShape &shape) { s.size_i = shape.d0; s.size_j = shape.d1; }
		template<typename T> inline void set_slice_dimensions(Slice3D<T> &s, const SliceShape &shape) { s.size_i = shape.d0; s.size_j = shape.d1; s.size_k = shape.d2; }

		// The slice argument for a container whose memory is `devptr` on the device (a DeviceMemPointer_CU)
		template<typename Container, typename DevPtr, typename Tag>
		inline std::pair<DevPtr, SliceArg_CU<typename slice_proxy_of<Tag, typename Container::value_type>::type>>
		cuda_slice_proxy(const Container &c, DevPtr devptr, Tag tag)
		{
			SliceArg_CU<typename slice_proxy_of<Tag, typename Container::value_type>::type> arg;
			arg.shape = sliceShape(c, tag);
			arg.slice.data = devptr->getDeviceDataPointer();
			set_slice_dimensions(arg.slice, arg.shape);
			return {devptr, arg};
		}

		// The kernels of a reduction over slices into containers (a MapReduce with slice arguments and an index): the partial results of chunks of the slices, and their combination
		template<typename Partial, typename Combine>
		struct PartialKernels_CU
		{
			Partial partial;
			Combine combine;
		};

		// The elements of a container that is const are uploaded to a device without being changed: the device memory is a copy
		template<typename T>
		inline T *cuda_unconst(const T *pointer) { return const_cast<T *>(pointer); }

		// The proxy argument of a Map for a container: a slice also has the elements of the output for each slice
		template<typename Container, typename Mode, typename Tag>
		inline auto cuda_map_proxy(Container &c, size_t deviceID, Mode access, Tag tag, size_t outputElements, size_t outputRows)
		{
			auto proxy = c.cudaProxy(deviceID, access, tag, Index1D{0});
			if constexpr (is_slice_tag<Tag>::value)
				proxy.second.shape = sliceShape(c, tag, outputElements, outputRows);
			return proxy;
		}

		// A partial reduction on a GPU runs a work item for each element of the output and chunk of the slices, then combines the chunks of an element one after
		// another: 4 sqrt(slices) chunks, at most about 65536 work items and no more chunks than slices. Measured on an Apple GPU.
		inline size_t partialReductionChunks(size_t elements, size_t slices)
		{
			const size_t balanced = static_cast<size_t>(std::ceil(4 * std::sqrt(static_cast<double>(slices))));
			const size_t most = 65536 / std::max<size_t>(elements, 1);
			return std::max<size_t>(1, std::min({slices, balanced, most}));
		}
	}

	// Component n of an index (the slice of a container is selected by the leading components)
	inline size_t index_component(const Index1D &x, std::integral_constant<int, 0>) { return x.i; }
	inline size_t index_component(const Index2D &x, std::integral_constant<int, 0>) { return x.row; }
	inline size_t index_component(const Index2D &x, std::integral_constant<int, 1>) { return x.col; }
	inline size_t index_component(const Index3D &x, std::integral_constant<int, 0>) { return x.i; }
	inline size_t index_component(const Index3D &x, std::integral_constant<int, 1>) { return x.j; }
	inline size_t index_component(const Index3D &x, std::integral_constant<int, 2>) { return x.k; }
	inline size_t index_component(const Index4D &x, std::integral_constant<int, 0>) { return x.i; }
	inline size_t index_component(const Index4D &x, std::integral_constant<int, 1>) { return x.j; }
	inline size_t index_component(const Index4D &x, std::integral_constant<int, 2>) { return x.k; }
	inline size_t index_component(const Index4D &x, std::integral_constant<int, 3>) { return x.l; }

	// The position, among the slices of a container, of the slice that the first `Axes` components of an index select; sj and sk are the sizes of the
	// container's second and third axes. An index with fewer than `Axes` components does not compile.
	template<int Axes, typename Index>
	size_t slice_position(const Index &x, size_t sj, size_t sk)
	{
		static_assert(Axes >= 1 && Axes <= 3, "A slice consumes one to three leading axes");
		size_t pos = index_component(x, std::integral_constant<int, 0>{});
		if constexpr (Axes >= 2) pos = pos * sj + index_component(x, std::integral_constant<int, 1>{});
		if constexpr (Axes >= 3) pos = pos * sk + index_component(x, std::integral_constant<int, 2>{});
		return pos;
	}

	// The index of the element with the number 'index' in a container with these sizes (those of the dimensions after the first)
	template<int N>
	inline auto make_index(std::integral_constant<int, N>, size_t index, [[maybe_unused]] size_t size_j, [[maybe_unused]] size_t size_k, [[maybe_unused]] size_t size_l)
	{
		static_assert(N >= 1 && N <= 4, "make_index: the dimension must be 1 to 4");
		if constexpr (N == 1)
		{
			return Index1D{index};
		}
		else if constexpr (N == 2)
		{
			return Index2D{ index / size_j, index % size_j };
		}
		else if constexpr (N == 3)
		{
			size_t ci = index / (size_j * size_k);
			index = index % (size_j * size_k);
			size_t cj = index / (size_k);
			index = index % (size_k);
			return Index3D{ ci, cj, index };
		}
		else
		{
			size_t ci = index / (size_j * size_k * size_l);
			index = index % (size_j * size_k * size_l);
			size_t cj = index / (size_k * size_l);
			index = index % (size_k * size_l);
			size_t ck = index / (size_l);
			index = index % (size_l);
			return Index4D{ ci, cj, ck, index };
		}
	}

	inline std::ostream & operator<<(std::ostream &o, Index1D idx)
	{
		return o << "Index1D(" << idx.i << ")";
	}

	inline std::ostream & operator<<(std::ostream &o, Index2D idx)
	{
		return o << "Index2D(" << idx.row << ", " << idx.col << ")";
	}

	inline std::ostream & operator<<(std::ostream &o, Index3D idx)
	{
		return o << "Index3D(" << idx.i << ", "  << idx.j << ", " << idx.k << ")";
	}

	inline std::ostream & operator<<(std::ostream &o, Index4D idx)
	{
		return o << "Index4D(" << idx.i << ", "  << idx.j << ", " << idx.k << ", " << idx.l << ")";
	}


	// What a read outside the container gives, in MapOverlap
	enum class Edge
	{
		None, Cyclic, Duplicate, Pad
	};

	inline std::string to_string(Edge e)
	{
		switch (e)
		{
			case Edge::None:      return "None";
			case Edge::Cyclic:    return "Cyclic";
			case Edge::Duplicate: return "Duplicate";
			case Edge::Pad:       return "Pad";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, Edge e)
	{
		return o << to_string(e);
	}

	enum class Overlap
	{
		RowWise, ColWise
	};

	inline std::string to_string(Overlap o)
	{
		switch (o)
		{
			case Overlap::RowWise: return "RowWise";
			case Overlap::ColWise: return "ColWise";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, Overlap overlap)
	{
		return o << to_string(overlap);
	}

	enum class UpdateMode
	{
		Normal, RedBlack, Red, Black
	};

	inline std::string to_string(UpdateMode m)
	{
		switch (m)
		{
			case UpdateMode::Normal:   return "Normal";
			case UpdateMode::RedBlack: return "RedBlack";
			case UpdateMode::Red:      return "Red";
			case UpdateMode::Black:    return "Black";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, UpdateMode m)
	{
		return o << to_string(m);
	}

	enum class ReduceMode
	{
		RowWise, ColWise
	};

	inline std::string to_string(ReduceMode m)
	{
		switch (m)
		{
			case ReduceMode::RowWise: return "RowWise";
			case ReduceMode::ColWise: return "ColWise";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, ReduceMode m)
	{
		return o << to_string(m);
	}

	enum class ScanMode
	{
		Inclusive, Exclusive
	};

	inline std::string to_string(ScanMode m)
	{
		switch (m)
		{
			case ScanMode::Inclusive: return "Inclusive";
			case ScanMode::Exclusive: return "Exclusive";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, ScanMode m)
	{
		return o << to_string(m);
	}

	enum class AccessMode
	{
		Read,
		Write,
		ReadWrite,
		None
	};

	inline std::string to_string(AccessMode m)
	{
		switch (m)
		{
			case AccessMode::Read:      return "Read";
			case AccessMode::Write:     return "Write";
			case AccessMode::ReadWrite: return "ReadWrite";
			case AccessMode::None:      return "None";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, AccessMode m)
	{
		return o << to_string(m);
	}

	inline constexpr bool hasReadAccess(AccessMode m)
	{
		return m == AccessMode::Read || m == AccessMode::ReadWrite;
	}

	inline constexpr bool hasWriteAccess(AccessMode m)
	{
		return m == AccessMode::Write || m == AccessMode::ReadWrite;
	}

	enum class SkeletonType
	{
		Map,
		MapReduce,
		MapPairs,
		MapPairsReduce,
		Reduce1D,
		Reduce2D,
		Scan,
		MapOverlap1D,
		MapOverlap2D,
		MapOverlap3D,
		MapOverlap4D,
	};

	inline std::string to_string(SkeletonType t)
	{
		switch (t)
		{
			case SkeletonType::Map:            return "Map";
			case SkeletonType::MapReduce:      return "MapReduce";
			case SkeletonType::MapPairs:       return "MapPairs";
			case SkeletonType::MapPairsReduce: return "MapPairsReduce";
			case SkeletonType::Reduce1D:       return "Reduce1D";
			case SkeletonType::Reduce2D:       return "Reduce2D";
			case SkeletonType::Scan:           return "Scan";
			case SkeletonType::MapOverlap1D:   return "MapOverlap1D";
			case SkeletonType::MapOverlap2D:   return "MapOverlap2D";
			case SkeletonType::MapOverlap3D:   return "MapOverlap3D";
			case SkeletonType::MapOverlap4D:   return "MapOverlap4D";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, SkeletonType t)
	{
		return o << to_string(t);
	}

	template <typename... Args>
	auto ret(Args&&... args)
	{
		return std::make_tuple(std::forward<Args>(args)...);
	}

	enum class Parity: int
	{
		None = -1, Even = 0, Odd = 1
	};

	inline std::string to_string(Parity p)
	{
		switch (p)
		{
			case Parity::None: return "None";
			case Parity::Even: return "Even";
			case Parity::Odd:  return "Odd";
		}
		return "";
	}

	inline std::ostream &operator<<(std::ostream &o, Parity p)
	{
		return o << to_string(p);
	}

	inline constexpr bool index_is_odd(size_t i, size_t j = 0, size_t k = 0, size_t l = 0)
	{
		return ((i + j + k + l) % 2) != 0;
	}

	inline constexpr bool index_parity(Parity p, size_t i, size_t j = 0, size_t k = 0, size_t l = 0)
	{
		return ((i + j + k + l) % 2) == static_cast<size_t>(p);
	}

	// The offset into a strided argument of the memory of the elements first..first+count of a Map of 'total' elements. With a negative
	// stride the elements go backwards through the memory: the first element is at the end.
	inline constexpr size_t strided_slice_offset(int stride, size_t first, size_t count, size_t total)
	{
		const size_t magnitude = stride < 0 ? -stride : stride;
		return (stride < 0 ? total - first - count : first) * magnitude;
	}

	// The parity argument of the OpenCL MapOverlap kernels: -1 for all the elements, else the parity of the sum of the indices that the
	// kernel tests. The kernel counts from the start of the part (e.g. the slice of a device) it works on, which begins at a sum of
	// indices that is 'offset'.
	inline constexpr int parity_cl(Parity p, size_t offset = 0)
	{
		return (p == Parity::None) ? -1 : (static_cast<int>(p) ^ static_cast<int>(offset % 2));
	}


#ifdef SKEPU_OPENCL

	template<typename T>
	inline std::string getDataTypeCL()
	{
		static_assert(sizeof(T) == 0, "getDataTypeCL: no OpenCL C type is known for this element type");
		return {};
	}

	template<> inline std::string getDataTypeCL<char>          () { return "char";           }
	template<> inline std::string getDataTypeCL<signed char>   () { return "signed char";    }
	template<> inline std::string getDataTypeCL<unsigned char> () { return "unsigned char";  }
	template<> inline std::string getDataTypeCL<short>         () { return "short";          }
	template<> inline std::string getDataTypeCL<unsigned short>() { return "unsigned short"; }
	template<> inline std::string getDataTypeCL<int>           () { return "int";            }
	template<> inline std::string getDataTypeCL<unsigned int>  () { return "unsigned int";   }
	template<> inline std::string getDataTypeCL<long>          () { return "long";           }
	template<> inline std::string getDataTypeCL<unsigned long> () { return "unsigned long";  }
	// OpenCL C has no long long: its long is 64 bits
	template<> inline std::string getDataTypeCL<long long>          () { return "long";           }
	template<> inline std::string getDataTypeCL<unsigned long long> () { return "unsigned long";  }
	template<> inline std::string getDataTypeCL<float>         () { return "float";          }
	template<> inline std::string getDataTypeCL<double>        () { return "double";         }

	template<typename T>
	inline std::string getDataTypeDefCL()
	{
		return "";
	}

#endif

	// Whether two containers (of any kind and element type) are the same object. Containers never share memory: a pointer given to a
	// container is its own memory, and comparing host pointers would gather a distributed container.
	template<typename A, typename B>
	inline bool sameContainer(A &a, B &b)
	{
		return static_cast<const void *>(&a) == static_cast<const void *>(&b);
	}
}
