#pragma once

#include "skepu3/impl/common.hpp"

namespace skepu
{
	
	namespace impl
	{
		template<typename>
		class ScanImpl;
	}
	
	template<typename T>
	impl::ScanImpl<T> ScanWrapper(std::function<T(T, T)> scan)
	{
		return impl::ScanImpl<T>(scan);
	}
	
	// For function pointers
	template<typename T>
	impl::ScanImpl<T> Scan(T(*scan)(T, T))
	{
		return ScanWrapper((std::function<T(T, T)>)scan);
	}
	
	// For lambdas and functors
	template<typename T>
	auto Scan(T scan) -> decltype(ScanWrapper(lambda_cast(scan)))
	{
		return ScanWrapper(lambda_cast(scan));
	}
	
	namespace impl
	{
		template<typename T>
		class ScanImpl: public SeqSkeletonBase
		{
			using ScanFunc = std::function<T(T, T)>;
		
			ScanMode m_mode {ScanMode::Inclusive};
			
			// Default initial value is a default-initialized value
			T m_initial {};
			
			ScanFunc m_scanFunc;
			
			ScanImpl(ScanFunc scan): m_scanFunc(scan) {}
			
			
			
			template<typename OutIterator, typename InIterator>
			void apply(size_t size, OutIterator res, InIterator arg)
			{
				static_assert(!std::is_const_v<std::remove_reference_t<decltype(*res)>>, "Scan: an output container cannot be const");
				T running = this->m_initial;
				
				if (size != res.size() || size != arg.size())
					SKEPU_ERROR("Non-matching container sizes");
				
				// First element
				if (this->m_mode == ScanMode::Inclusive)
					running = *arg++;
				*res++ = running;
				
				// Rest of elements
				while (--size > 0)
					*res++ = running = this->m_scanFunc(running, *arg++);
			}
			
			friend impl::ScanImpl<T> skepu::ScanWrapper<T>(ScanFunc);
			
		public:
			SKEPU_CHAIN_SKELETON_SETTERS(SeqSkeletonBase)
			
			auto &setScanMode(ScanMode mode)
			{
				this->m_mode = mode;
				return *this;
			}
			
			auto &setStartValue(T initial)
			{
				this->m_initial = initial;
				return *this;
			}
			
			template<typename OutIterator, typename In>
			OutIterator operator()(OutIterator res, OutIterator res_end, In&& arg)
			{
				static_assert(has_element_type<OutIterator, T>::value && has_element_type<In, T>::value,
					"Scan: the element type of a container differs from the type of the scan function");
				this->apply(res_end - res, res, arg.begin());
				return res;
			}
			
			template<template<class> class Container, typename In>
			Container<T> &operator()(Container<T>& res, In&& arg)
			{
				static_assert(is_data_argument<In>::value, "Scan: the second argument of the call is not a container");
				static_assert(has_element_type<In, T>::value, "Scan: the element type of a container differs from the type of the scan function");
				this->apply(res.size(), res.begin(), arg.begin());
				return res;
			}
			
			template<typename Out, typename In, SKEPU_REQUIRES(std::is_const_v<std::remove_reference_t<Out>> && is_skepu_container<Out>::value)>
			void operator()(Out &&, In &&)
			{
				static_assert(sizeof(Out) == 0, "Scan: an output container cannot be const");
			}
			
		};
		
	}
	
}
