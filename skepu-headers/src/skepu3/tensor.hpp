/*! \file vector.h
*  \brief Contains a class declaration for the Vector container.
 */

#pragma once

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cstddef>
#include <map>
#include <iomanip>

#include "backend/malloc_allocator.h"

#ifdef SKEPU_PRECOMPILED

#include "backend/environment.h"
#include "backend/device_mem_pointer_cl.h"
#include "backend/device_mem_pointer_cu.h"

#endif // SKEPU_PRECOMPILED


namespace skepu
{
	// TENSOR 3
	
	template<typename T> struct Region3D;
	template<typename T> struct Region4D;
	template<typename T> struct Pool3D;
	template<typename T> struct Pool4D;
	
	template<typename T>
	class Tensor3;
	
	// Proxy vector for user functions
	template<typename T>
	struct Ten3
	{
		using ContainerType = Tensor3<T>;
		
		Ten3(const T *dataptr, size_t si, size_t sj, size_t sk)
		: data{dataptr},
		size_i{si}, size_j{sj}, size_k{sk},
		stride_1{sj * sk}, stride_2{sk}
		{}
		
		Ten3(): data{nullptr}, size_i{0}, size_j{0}, size_k{0}, stride_1{0}, stride_2{0} {}
		
		T  operator[](size_t index) const { return this->data[index]; }
		
#ifdef SKEPU_CUDA
		__host__ __device__
#endif
		T  operator()(size_t i, size_t j, size_t k) const { return this->data[i * this->stride_1 + j * this->stride_2 + k]; }
		
		const T *data;
		size_t size_i, size_j, size_k;
		size_t stride_1, stride_2;
	};

	template<typename T>
	std::ostream &operator<<(std::ostream &os, const Ten3<T> &t)
	{
		os << "Ten3[" << t.size_i << "×" << t.size_j << "×" << t.size_k << "]:\n";
		for (size_t j = 0; j < t.size_j; ++j)
		{
			for (size_t i = 0; i < t.size_i; ++i)
			{
				for (size_t k = 0; k < t.size_k; ++k)
					os << std::setw(5) << t(i, j, k) << " ";
				os << " | ";
			}
			os << "\n";
		}
		return os << "\n";
	}
	
	
	template <typename T>
	class Tensor3Iterator;
	
	template<typename T>
	class Tensor3 : public Vector<T>
	{
	public:
		using size_type = typename Vector<T>::size_type;
		using proxy_type = Ten3<T>;
		
#ifdef SKEPU_CUDA
		using device_pointer_type_cu = typename Vector<T>::device_pointer_type_cu;
#endif
		
		typedef Tensor3Iterator<T> iterator;
		typedef Tensor3Iterator<const T> const_iterator;
		
		friend class Tensor3Iterator<T>;
		
		explicit Tensor3()
		: Vector<T>{},
		m_size_i(0), m_size_j(0), m_size_k(0),
		m_stride_1(0), m_stride_2(0)
		{}
			
		explicit Tensor3(size_type si, size_type sj, size_type sk, std::string label = "")
		: Vector<T>(si * sj * sk, label),
		m_size_i(si), m_size_j(sj), m_size_k(sk),
		m_stride_1(sj * sk), m_stride_2(sk)
		{}
		
		// Legacy: fills on the host, sequentially. Use skepu::fill::value.
		explicit Tensor3(size_type si, size_type sj, size_type sk, std::string label, const T& val)
		: Vector<T>(si * sj * sk, label, val),
		m_size_i(si), m_size_j(sj), m_size_k(sk),
		m_stride_1(sj * sk), m_stride_2(sk)
		{}
			
		// Construct from pointer
		Tensor3(T * const ptr, size_type si, size_type sj, size_type sk, bool deallocEnabled = true)
		: Vector<T>(ptr, si * sj * sk, deallocEnabled),
		m_size_i(si), m_size_j(sj), m_size_k(sk),
		m_stride_1(sj * sk), m_stride_2(sk)
		{}
		
		// Copy constructor	
		Tensor3(const Tensor3& c)
		: Vector<T>(c),
		m_size_i(c.m_size_i), m_size_j(c.m_size_j), m_size_k(c.m_size_k),
		m_stride_1(c.m_stride_1), m_stride_2(c.m_stride_2)
		{}
		
		// Move constructor	
		Tensor3(Tensor3&& c)
		: Vector<T>(),
		m_size_i(0), m_size_j(0), m_size_k(0),
		m_stride_1(0), m_stride_2(0)
		{
			this->swap(c);
		}

		// Copy assignment: the tensor gets the shape and the elements of the other
		Tensor3& operator=(const Tensor3& other)
		{
			if (this != &other)
			{
				Tensor3 copy(other);
				this->swap(copy);
			}
			return *this;
		}

		// Move assignment: the tensors exchange their memory, nothing is copied (so that std::swap works)
		Tensor3& operator=(Tensor3&& other)
		{
			if (this != &other)
				this->swap(other);
			return *this;
		}
			
		void swap(Tensor3<T>& from)
		{
			static_cast<Vector<T>&>(*this).swap(static_cast<Vector<T>&>(from));
			std::swap(m_size_i, from.m_size_i);
			std::swap(m_size_j, from.m_size_j);
			std::swap(m_size_k, from.m_size_k);
			std::swap(m_stride_1, from.m_stride_1);
			std::swap(m_stride_2, from.m_stride_2);
		}
	
		void init(size_type si, size_type sj, size_type sk)
		{
			Vector<T>::init(si * sj * sk);
			this->m_size_i = si;
			this->m_size_j = sj;
			this->m_size_k = sk;
			this->m_stride_1 = sj * sk;
			this->m_stride_2 = sk;
		}
		
		// legacy
		void init(size_type si, size_type sj, size_type sk, const T& val)
		{
			Vector<T>::init(si * sj * sk, val);
			this->m_size_i = si;
			this->m_size_j = sj;
			this->m_size_k = sk;
			this->m_stride_1 = sj * sk;
			this->m_stride_2 = sk;
		}
		
		iterator begin()
		{
			return iterator(*this, &Vector<T>::m_data[0]);
		}
		
		iterator end()
		{
			return iterator(*this, &Vector<T>::m_data[this->m_size]);
		}
		
		const_iterator begin() const
		{
			return const_iterator(*this, &Vector<T>::m_data[0]);
		}
		
		const_iterator end() const
		{
			return const_iterator(*this, &Vector<T>::m_data[this->m_size]);
		}
		
		const_iterator cbegin() const { return this->begin(); }
		const_iterator cend() const { return this->end(); }
		
		// These do nothing special for now
		iterator stridedBegin(size_t, int) { return this->begin(); };
		const_iterator stridedBegin(size_t, int) const
		{
			return const_iterator(*this, &Vector<T>::m_data[0]);
		}
		
		template<typename Ignore>
		proxy_type hostProxy(ProxyTag::Default, Ignore) const
		{
			return { this->m_data, this->m_size_i, this->m_size_j, this->m_size_k };
		}
		
		proxy_type hostProxy() const { return this->hostProxy(ProxyTag::Default{}, 0); }
		
		// Slices along the leading axes (see Slice1D in common.hpp): by an index, which selects with its first components, or by a reduction index. The rows
		// that a part of a distributed container does not have are not there: the origin is subtracted.
		template<typename Index>
		Slice2D<T> hostProxy(ProxyTag::Slice2D, const Index &index) const
		{ return this->slice2d(slice_position<1>(index, this->m_size_j, this->m_size_k)); }
		Slice2D<T> hostProxy(ProxyTag::Slice2D, ReductionIndex r) const { return this->slice2d(r.r + this->indexOrigin()); }
		
		template<typename Index>
		Slice1D<T> hostProxy(ProxyTag::Slice1D, const Index &index) const
		{ return this->slice1d(slice_position<2>(index, this->m_size_j, this->m_size_k)); }
		Slice1D<T> hostProxy(ProxyTag::Slice1D, ReductionIndex r) const { return this->slice1d(r.r + this->indexOrigin() * this->m_size_j); }
		
		// The number of slices of each kind
		size_t sliceCount(ProxyTag::Slice2D) const { return this->m_size_i; }
		size_t sliceCount(ProxyTag::Slice1D) const { return this->m_size_i * this->m_size_j; }
		// the dimensions of a slice, in a fixed array: the unused ones are 1
		std::array<size_t, 3> sliceShape(ProxyTag::Slice2D) const { return {this->m_size_j, this->m_size_k, 1}; }
		std::array<size_t, 3> sliceShape(ProxyTag::Slice1D) const { return {this->m_size_k, 1, 1}; }
		std::array<size_t, 3> sliceLead(ProxyTag::Slice2D) const { return {1, 1, 1}; }
		std::array<size_t, 3> sliceLead(ProxyTag::Slice1D) const { return {2, this->m_size_j, 1}; }
		
	private:
		Slice2D<T> slice2d(size_t pos) const { return { this->m_data + (pos - this->indexOrigin()) * this->m_size_j * this->m_size_k, this->m_size_j, this->m_size_k }; }
		Slice1D<T> slice1d(size_t pos) const { return { this->m_data + (pos - this->indexOrigin() * this->m_size_j) * this->m_size_k, this->m_size_k }; }
	public:
		
		size_type size() const
		{
			return Vector<T>::m_size;
		}
		
		// The origin as an offset in the sequence of elements (what a kernel adds to the number of an element)
		size_t linearIndexOrigin() const { return this->indexOrigin() * this->m_size_j * this->m_size_k; }

		size_type size_i() const
		{
			return m_size_i;
		}
		
		size_type size_j() const
		{
			return m_size_j;
		}
		
		size_type size_k() const
		{
			return m_size_k;
		}
		
		size_type size_l() const
		{
			return 0;
		}
		
		// All dimensions
		std::tuple<size_type, size_type, size_type, size_type> size_info() const
		{
			return {this->m_size_i, this->m_size_j, this->m_size_k, 1};
		}
		
		T& operator()(size_type i, size_type j, size_type k)
		{
			return Vector<T>::m_data[i * this->m_stride_1 + j * this->m_stride_2 + k];
		}
		
		const T& operator()(size_type i, size_type j, size_type k) const
		{
			return Vector<T>::m_data[i * this->m_stride_1 + j * this->m_stride_2 + k];
		}
		
		// coherent access, as Vector::at
		using Vector<T>::at;

		const T& at(size_type i, size_type j, size_type k) const
		{
			return Vector<T>::at(i * this->m_stride_1 + j * this->m_stride_2 + k);
		}

#ifdef SKEPU_PRECOMPILED
		typename Vector<T>::proxy_elem at(size_type i, size_type j, size_type k)
#else
		T& at(size_type i, size_type j, size_type k)
#endif // SKEPU_PRECOMPILED
		{
			return Vector<T>::at(i * this->m_stride_1 + j * this->m_stride_2 + k);
		}
		
		const Tensor3<T>& getParent() const { return *this; }
		Tensor3<T>& getParent() { return *this; }
		
#ifdef SKEPU_CUDA
		template<typename Ignore>
		std::pair<device_pointer_type_cu, proxy_type>
		cudaProxy(size_t deviceID, AccessMode accessMode, ProxyTag::Default, Ignore) const
		{
			device_pointer_type_cu devptr = this->updateDevice_CU(this->m_data, this->size(), deviceID, accessMode);
			// the constructor also sets the strides, which the element access uses
			proxy_type proxy(devptr->getDeviceDataPointer(), this->m_size_i, this->m_size_j, this->m_size_k);
			return {devptr, proxy};
		}
		
		std::pair<device_pointer_type_cu, proxy_type>
		cudaProxy(size_t deviceID, AccessMode accessMode) const
		{
			return this->cudaProxy(deviceID, accessMode, ProxyTag::Default{}, 0);
		}
		// A slice argument of a kernel: the proxy of a slice (its data is set by the kernel) with the fields that select it
		template<typename Tag, typename Ignore, std::enable_if_t<is_slice_tag<Tag>::value, int> = 0>
		auto cudaProxy(size_t deviceID, AccessMode accessMode, Tag tag, Ignore) const
		{
			return backend::cuda_slice_proxy(*this, this->updateDevice_CU(this->m_data, this->size(), deviceID, accessMode), tag);
		}
#endif // SKEPU_CUDA
		
		friend std::ostream& operator<<(std::ostream &os, Tensor3<T>& ten)
		{
			os << "Tensor3[" << ten.size_i()
				<< "×" << ten.size_j()
				<< "×" << ten.size_k() << "]:\n";
			
			for (size_t j = 0; j < ten.size_j(); ++j)
			{
				for (size_t i = 0; i < ten.size_i(); ++i)
				{
					for (size_t k = 0; k < ten.size_k(); ++k)
					{
						auto val = ten(i,j,k);
						os << std::setw(5) << val << " ";
					}
					os << " | ";
				}
				os << "\n";
			}
			return os << "\n";
		}
		
		friend struct Region3D<T>;
		friend struct Pool3D<T>;
		
	private:
		
		size_type m_size_i, m_size_j, m_size_k;
		size_type m_stride_1, m_stride_2;
		
	};
	
	
	template <typename T>
	class Tensor3Iterator
	{
	public:
		typedef Tensor3Iterator<T> iterator;
		typedef Tensor3Iterator<const T> const_iterator;
	   typedef typename std::conditional<std::is_const<T>::value,
						const Tensor3<typename std::remove_const<T>::type>, Tensor3<T>>::type parent_type;
		
		using proxy_type = typename parent_type::proxy_type;
	
	public: //-- Constructors & Destructor --//
		
		Tensor3Iterator(parent_type& vec, T *std_iterator);
		
	public: //-- Types --//
		
#ifdef SKEPU_CUDA
		typedef typename parent_type::device_pointer_type_cu device_pointer_type_cu;
#endif
		
#ifdef SKEPU_OPENCL
		typedef typename parent_type::device_pointer_type_cl device_pointer_type_cl;
#endif
		
	public: //-- Extras --//
		
		Index3D getIndex() const;
		
		parent_type& getParent() const;
		iterator& begin(); // returns itself
		iterator stridedBegin(size_t, int) { return this->begin(); };
		size_t size(); // returns number of elements "left" in parent container from this index
		
		T* getAddress();
		T* data();
		
		template<typename Ignore>
		proxy_type hostProxy(ProxyTag::Default, Ignore) const
		{ return {this->m_std_iterator, this->size()}; }
		
		proxy_type hostProxy() const { return this->hostProxy(ProxyTag::Default{}, 0); }
		
		// Does not care about device data, use with care...sometimes pass negative indices...
		T& operator()(const ssize_t index = 0);
		const T& operator()(const ssize_t index) const;
		
	public: //-- Operators --//
		
		T& operator[](const ssize_t index);
		const T& operator[](const ssize_t index) const;
		
		bool operator==(const iterator& i);
		bool operator!=(const iterator& i);
		bool operator<(const iterator& i);
		bool operator>(const iterator& i);
		bool operator<=(const iterator& i);
		bool operator>=(const iterator& i);
		
		const iterator& operator++();
		iterator operator++(int);
		const iterator& operator--();
		iterator operator--(int);
		
		const iterator& operator+=(const ssize_t i);
		const iterator& operator-=(const ssize_t i);
		
		iterator operator-(const ssize_t i) const;
		iterator operator+(const ssize_t i) const;
		
		typename parent_type::difference_type operator-(const iterator& i) const;
		
		T& operator *();
		const T& operator* () const;
		
		const T& operator-> () const;
		T& operator-> ();
		
	protected: //-- Data --//
		
		parent_type& m_parent;
		T *m_std_iterator;
	};
	
	
	
	
	
	
	// TENSOR 4
	
	template<typename T>
	class Tensor4;
	
	// Proxy vector for user functions
	template<typename T>
	struct Ten4
	{
		using ContainerType = Tensor4<T>;
		
		Ten4(const T *dataptr, size_t si, size_t sj, size_t sk, size_t sl)
		: data{dataptr},
		size_i{si}, size_j{sj}, size_k{sk}, size_l{sl},
		stride_1{sj * sk * sl}, stride_2{sk * sl}, stride_3{sl}
		{}
		
		Ten4(): data{nullptr}, size_i{0}, size_j{0}, size_k{0}, size_l{0},
		stride_1{0}, stride_2{0}, stride_3{0}
		{}
		
		T  operator[](size_t index) const { return this->data[index]; }
		
#ifdef SKEPU_CUDA
		__host__ __device__
#endif
		T  operator()(size_t i, size_t j, size_t k, size_t l) const
		{ return this->data[i * this->stride_1 + j * this->stride_2 + k * this->stride_3 + l]; }
		
		const T *data;
		size_t size_i, size_j, size_k, size_l;
		size_t stride_1, stride_2, stride_3;
	};
	
	
	template <typename T>
	class Tensor4Iterator;
	
	template<typename T>
	class Tensor4 : public Vector<T>
	{
	public:
		using size_type = typename Vector<T>::size_type;
		using proxy_type = Ten4<T>;
		
#ifdef SKEPU_CUDA
		using device_pointer_type_cu = typename Vector<T>::device_pointer_type_cu;
#endif
		
		typedef Tensor4Iterator<T> iterator;
		typedef Tensor4Iterator<const T> const_iterator;
		
		friend class Tensor4Iterator<T>;
		
		explicit Tensor4()
		: Vector<T>(),
		m_size_i(0), m_size_j(0), m_size_k(0), m_size_l(0),
		m_stride_1(0), m_stride_2(0), m_stride_3(0)
		{}
		
		explicit Tensor4(size_type si, size_type sj, size_type sk, size_type sl, std::string label = "")
		: Vector<T>(si * sj * sk * sl, label),
		m_size_i(si), m_size_j(sj), m_size_k(sk), m_size_l(sl),
		m_stride_1(sj * sk * sl), m_stride_2(sk * sl), m_stride_3(sl)
		{}
		
		// Legacy: fills on the host, sequentially. Use skepu::fill::value.
		explicit Tensor4(size_type si, size_type sj, size_type sk, size_type sl, std::string label, const T& val)
		: Vector<T>(si * sj * sk * sl, label, val),
		m_size_i(si), m_size_j(sj), m_size_k(sk), m_size_l(sl),
		m_stride_1(sj * sk * sl), m_stride_2(sk * sl), m_stride_3(sl)
		{}
			
		// Construct from pointer
		Tensor4(T * const ptr, size_type si, size_type sj, size_type sk, size_type sl, bool deallocEnabled = true)
		: Vector<T>(ptr, si * sj * sk * sl, deallocEnabled),
		m_size_i(si), m_size_j(sj), m_size_k(sk), m_size_l(sl),
		m_stride_1(sj * sk * sl), m_stride_2(sk * sl), m_stride_3(sl)
		{}
		
		// Copy constructor	
		Tensor4(const Tensor4& c)
		: Vector<T>(c),
		m_size_i(c.m_size_i), m_size_j(c.m_size_j), m_size_k(c.m_size_k), m_size_l(c.m_size_l),
		m_stride_1(c.m_stride_1), m_stride_2(c.m_stride_2), m_stride_3(c.m_stride_3)
		{}
		
		// Move constructor	
		Tensor4(Tensor4&& c)
		: Vector<T>(),
		m_size_i(0), m_size_j(0), m_size_k(0), m_size_l(0),
		m_stride_1(0), m_stride_2(0), m_stride_3(0)
		{
			this->swap(c);
		}

		// Copy assignment: the tensor gets the shape and the elements of the other
		Tensor4& operator=(const Tensor4& other)
		{
			if (this != &other)
			{
				Tensor4 copy(other);
				this->swap(copy);
			}
			return *this;
		}

		Tensor4& operator=(Tensor4&& other)
		{
			this->swap(other);
			return *this;
		}
		
		void swap(Tensor4<T>& from)
		{
			static_cast<Vector<T>&>(*this).swap(static_cast<Vector<T>&>(from));
			std::swap(m_size_i, from.m_size_i);
			std::swap(m_size_j, from.m_size_j);
			std::swap(m_size_k, from.m_size_k);
			std::swap(m_size_l, from.m_size_l);
			std::swap(m_stride_1, from.m_stride_1);
			std::swap(m_stride_2, from.m_stride_2);
			std::swap(m_stride_3, from.m_stride_3);
		}
		
		void init(size_type si, size_type sj, size_type sk, size_type sl)
		{
			Vector<T>::init(si * sj * sk * sl);
			this->m_size_i = si;
			this->m_size_j = sj;
			this->m_size_k = sk;
			this->m_size_l = sl;
			this->m_stride_1 = sj * sk * sl;
			this->m_stride_2 = sk * sl;
			this->m_stride_3 = sl;
		}
		
		// legacy
		void init(size_type si, size_type sj, size_type sk, size_type sl, const T& val)
		{
			Vector<T>::init(si * sj * sk * sl, val);
			this->m_size_i = si;
			this->m_size_j = sj;
			this->m_size_k = sk;
			this->m_size_l = sl;
			this->m_stride_1 = sj * sk * sl;
			this->m_stride_2 = sk * sl;
			this->m_stride_3 = sl;
		}
		
		iterator begin()
		{
			return iterator(*this, &Vector<T>::m_data[0]);
		}
		
		iterator end()
		{
			return iterator(*this, &Vector<T>::m_data[this->m_size]);
		}
		
		const_iterator begin() const
		{
			return const_iterator(*this, &Vector<T>::m_data[0]);
		}
		
		const_iterator end() const
		{
			return const_iterator(*this, &Vector<T>::m_data[this->m_size]);
		}
		
		const_iterator cbegin() const { return this->begin(); }
		const_iterator cend() const { return this->end(); }
		
		// These do nothing special for now
		iterator stridedBegin(size_t, int) { return this->begin(); };
		const_iterator stridedBegin(size_t, int) const
		{
			return const_iterator(*this, &Vector<T>::m_data[0]);
		};
		
		template<typename Ignore>
		proxy_type hostProxy(ProxyTag::Default, Ignore) const
		{
			return { this->m_data, this->m_size_i, this->m_size_j, this->m_size_k, this->m_size_l };
		}
		
		proxy_type hostProxy() const { return this->hostProxy(ProxyTag::Default{}, 0); }
		
		// Slices along the leading axes, see Tensor3
		template<typename Index>
		Slice3D<T> hostProxy(ProxyTag::Slice3D, const Index &index) const
		{ return this->slice3d(slice_position<1>(index, this->m_size_j, this->m_size_k)); }
		Slice3D<T> hostProxy(ProxyTag::Slice3D, ReductionIndex r) const { return this->slice3d(r.r + this->indexOrigin()); }
		
		template<typename Index>
		Slice2D<T> hostProxy(ProxyTag::Slice2D, const Index &index) const
		{ return this->slice2d(slice_position<2>(index, this->m_size_j, this->m_size_k)); }
		Slice2D<T> hostProxy(ProxyTag::Slice2D, ReductionIndex r) const { return this->slice2d(r.r + this->indexOrigin() * this->m_size_j); }
		
		template<typename Index>
		Slice1D<T> hostProxy(ProxyTag::Slice1D, const Index &index) const
		{ return this->slice1d(slice_position<3>(index, this->m_size_j, this->m_size_k)); }
		Slice1D<T> hostProxy(ProxyTag::Slice1D, ReductionIndex r) const { return this->slice1d(r.r + this->indexOrigin() * this->m_size_j * this->m_size_k); }
		
		size_t sliceCount(ProxyTag::Slice3D) const { return this->m_size_i; }
		size_t sliceCount(ProxyTag::Slice2D) const { return this->m_size_i * this->m_size_j; }
		size_t sliceCount(ProxyTag::Slice1D) const { return this->m_size_i * this->m_size_j * this->m_size_k; }
		std::array<size_t, 3> sliceShape(ProxyTag::Slice3D) const { return {this->m_size_j, this->m_size_k, this->m_size_l}; }
		std::array<size_t, 3> sliceShape(ProxyTag::Slice2D) const { return {this->m_size_k, this->m_size_l, 1}; }
		std::array<size_t, 3> sliceShape(ProxyTag::Slice1D) const { return {this->m_size_l, 1, 1}; }
		std::array<size_t, 3> sliceLead(ProxyTag::Slice3D) const { return {1, 1, 1}; }
		std::array<size_t, 3> sliceLead(ProxyTag::Slice2D) const { return {2, this->m_size_j, 1}; }
		std::array<size_t, 3> sliceLead(ProxyTag::Slice1D) const { return {3, this->m_size_j, this->m_size_k}; }
		
	private:
		Slice3D<T> slice3d(size_t pos) const { return { this->m_data + (pos - this->indexOrigin()) * this->m_size_j * this->m_size_k * this->m_size_l, this->m_size_j, this->m_size_k, this->m_size_l }; }
		Slice2D<T> slice2d(size_t pos) const { return { this->m_data + (pos - this->indexOrigin() * this->m_size_j) * this->m_size_k * this->m_size_l, this->m_size_k, this->m_size_l }; }
		Slice1D<T> slice1d(size_t pos) const { return { this->m_data + (pos - this->indexOrigin() * this->m_size_j * this->m_size_k) * this->m_size_l, this->m_size_l }; }
	public:
		
		size_type size() const
		{
			return Vector<T>::m_size;
		}
		
		// The origin as an offset in the sequence of elements (what a kernel adds to the number of an element)
		size_t linearIndexOrigin() const { return this->indexOrigin() * this->m_size_j * this->m_size_k * this->m_size_l; }

		size_type size_i() const
		{
			return m_size_i;
		}
		
		size_type size_j() const
		{
			return m_size_j;
		}
		
		size_type size_k() const
		{
			return m_size_k;
		}
		
		size_type size_l() const
		{
			return m_size_l;
		}
		
		// All dimensions
		std::tuple<size_type, size_type, size_type, size_type> size_info() const
		{
			return {this->m_size_i, this->m_size_j, this->m_size_k, this->m_size_l};
		}
		
		T& operator()(size_type i, size_type j, size_type k, size_type l)
		{
			return Vector<T>::m_data[i * this->m_stride_1 + j * this->m_stride_2 + k * this->m_stride_3 + l];
		}
		
		const T& operator()(size_type i, size_type j, size_type k, size_type l) const
		{
			return Vector<T>::m_data[i * this->m_stride_1 + j * this->m_stride_2 + k * this->m_stride_3 + l];
		}
		
		// coherent access, as Vector::at
		using Vector<T>::at;

		const T& at(size_type i, size_type j, size_type k, size_type l) const
		{
			return Vector<T>::at(i * this->m_stride_1 + j * this->m_stride_2 + k * this->m_stride_3 + l);
		}

#ifdef SKEPU_PRECOMPILED
		typename Vector<T>::proxy_elem at(size_type i, size_type j, size_type k, size_type l)
#else
		T& at(size_type i, size_type j, size_type k, size_type l)
#endif // SKEPU_PRECOMPILED
		{
			return Vector<T>::at(i * this->m_stride_1 + j * this->m_stride_2 + k * this->m_stride_3 + l);
		}
		
		const Tensor4<T>& getParent() const { return *this; }
		Tensor4<T>& getParent() { return *this; }
		
#ifdef SKEPU_CUDA
		template<typename Ignore>
		std::pair<device_pointer_type_cu, proxy_type>
		cudaProxy(size_t deviceID, AccessMode accessMode, ProxyTag::Default, Ignore) const
		{
			device_pointer_type_cu devptr = this->updateDevice_CU(this->m_data, this->size(), deviceID, accessMode);
			// the constructor also sets the strides, which the element access uses
			proxy_type proxy(devptr->getDeviceDataPointer(), this->m_size_i, this->m_size_j, this->m_size_k, this->m_size_l);
			return {devptr, proxy};
		}
		
		std::pair<device_pointer_type_cu, proxy_type>
		cudaProxy(size_t deviceID, AccessMode accessMode) const
		{
			return this->cudaProxy(deviceID, accessMode, ProxyTag::Default{}, 0);
		}
		// A slice argument of a kernel: the proxy of a slice (its data is set by the kernel) with the fields that select it
		template<typename Tag, typename Ignore, std::enable_if_t<is_slice_tag<Tag>::value, int> = 0>
		auto cudaProxy(size_t deviceID, AccessMode accessMode, Tag tag, Ignore) const
		{
			return backend::cuda_slice_proxy(*this, this->updateDevice_CU(this->m_data, this->size(), deviceID, accessMode), tag);
		}
#endif // SKEPU_CUDA

		friend std::ostream& operator<<(std::ostream &os, Tensor4<T>& ten4)
		{
			ten4.updateHost();
			os << "Tensor4[" << ten4.size_i() << "×" << ten4.size_j() << "×" << ten4.size_k() << "×" << ten4.size_l() << "]:\n";
			
			for (size_t i = 0; i < ten4.size_i(); ++i)
			{
				for (size_t j = 0; j < ten4.size_j(); ++j)
				{
					for (size_t k = 0; k < ten4.size_k(); ++k)
					{
						for (size_t l = 0; l < ten4.size_l(); ++l)
						{
							os << std::setw(12) << std::fixed << ten4(i,j,k,l) << " ";
						}
						os << "| ";
					}
					os << "\n";
				}
				os << "---------------------------------\n";
			}
			return os << "\n";
		}
		
		friend struct Region4D<T>;
		friend struct Pool4D<T>;
		
	private:
		
		size_type m_size_i, m_size_j, m_size_k, m_size_l;
		size_type m_stride_1, m_stride_2, m_stride_3;
		
	};
	
	
	
	template <typename T>
	class Tensor4Iterator
	{
	public:
		typedef Tensor4Iterator<T> iterator;
		typedef Tensor4Iterator<const T> const_iterator;
	   typedef typename std::conditional<std::is_const<T>::value,
						const Tensor4<typename std::remove_const<T>::type>, Tensor4<T>>::type parent_type;
		
		using proxy_type = typename parent_type::proxy_type;
	
	public: //-- Constructors & Destructor --//
		
		Tensor4Iterator(parent_type& vec, T *std_iterator);
		
	public: //-- Types --//
		
#ifdef SKEPU_CUDA
		typedef typename parent_type::device_pointer_type_cu device_pointer_type_cu;
#endif
		
#ifdef SKEPU_OPENCL
		typedef typename parent_type::device_pointer_type_cl device_pointer_type_cl;
#endif
		
	public: //-- Extras --//
		
		Index4D getIndex() const;
		
		parent_type& getParent() const;
		iterator stridedBegin(size_t, int) { return *this; };
		iterator& begin(); // returns itself
		size_t size(); // returns number of elements "left" in parent container from this index
		
		T* getAddress();
		T* data();
		
		template<typename Ignore>
		proxy_type hostProxy(ProxyTag::Default, Ignore) const
		{ return {this->m_std_iterator, this->size()}; }
		
		proxy_type hostProxy() const { return this->hostProxy(ProxyTag::Default{}, 0); }
		
		// Does not care about device data, use with care...sometimes pass negative indices...
		T& operator()(const ssize_t index = 0);
		const T& operator()(const ssize_t index) const;
		
	public: //-- Operators --//
		
		T& operator[](const ssize_t index);
		const T& operator[](const ssize_t index) const;
		
		bool operator==(const iterator& i);
		bool operator!=(const iterator& i);
		bool operator<(const iterator& i);
		bool operator>(const iterator& i);
		bool operator<=(const iterator& i);
		bool operator>=(const iterator& i);
		
		const iterator& operator++();
		iterator operator++(int);
		const iterator& operator--();
		iterator operator--(int);
		
		const iterator& operator+=(const ssize_t i);
		const iterator& operator-=(const ssize_t i);
		
		iterator operator-(const ssize_t i) const;
		iterator operator+(const ssize_t i) const;
		
		typename parent_type::difference_type operator-(const iterator& i) const;
		
		T& operator *();
		const T& operator* () const;
		
		const T& operator-> () const;
		T& operator-> ();
		
	protected: //-- Data --//
		
		parent_type& m_parent;
		T *m_std_iterator;
	};
	
	template<typename T>
	std::ostream& operator<<(std::ostream &os, Ten4<T>& ten4)
	{
		os << "Ten4[" << ten4.size_i << "×" << ten4.size_j << "×" << ten4.size_k << "×" << ten4.size_l << "]:\n";
		
		for (size_t i = 0; i < ten4.size_i; ++i)
		{
			for (size_t j = 0; j < ten4.size_j; ++j)
			{
				for (size_t k = 0; k < ten4.size_k; ++k)
				{
					for (size_t l = 0; l < ten4.size_l; ++l)
					{
						os << std::setw(12) << std::fixed << ten4(i,j,k,l) << " ";
					}
					os << "| ";
				}
				os << "\n";
			}
			os << "---------------------------------\n";
		}
		return os << "\n";
	}
}

#include "backend/impl/tensor/tensor_iterator.inl"
