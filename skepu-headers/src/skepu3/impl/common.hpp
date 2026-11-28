#pragma once

// The order matters: the containers need basic_types.hpp, and skeleton_traits.hpp needs the containers
#include "skepu3/impl/basic_types.hpp"

#include "tracing.h"
#include "specialization.hpp"
#include "kernel_build.hpp"

namespace skepu
{
	// The base of the indices that a GPU kernel computes for a MapReduce: that of the first element-wise argument, or 0 without one
	template<size_t NumElwise, typename... CallArgs>
	size_t index_base_of_first_elwise(CallArgs&&... args)
	{
		if constexpr (NumElwise > 0)
			return iterator_index_base(get<0>(std::forward<CallArgs>(args)...));
		else
			return 0;
	}
}

#include "skepu3/impl/distribution.hpp"
#include "skepu3/scalar.hpp"
#include "skepu3/vector.hpp"
#include "skepu3/matrix.hpp"
#include "skepu3/tensor.hpp"
#include "skepu3/sparse_matrix.hpp"
#include "random.hpp"
#include "skepu3/backend/skeleton_base.h"
#include "tracing.hpp"
#include "stride_list.hpp"

namespace skepu
{

	// The members of a skeleton that have no meaning in a sequential skeleton (the backend, the plan, the tuning) do nothing
	class SeqSkeletonBase: public backend::SkeletonCommon
	{
	public:

		void setLabel(std::string label)
		{
			this->m_label = std::move(label);
		}

		std::string getLabel()
		{
			if (this->m_label != "")
				return this->m_label;

			return skepu::debug.getObjectName(this);
		}

		void setBackend(BackendSpec) {}
		void resetBackend() {}
		std::string selectBackend([[maybe_unused]] size_t size = 0)
		{
			return "N/A";
		}

		void setExecPlan(ExecPlan *plan)
		{
			delete plan;
		}

		template<typename... Args>
		void tune([[maybe_unused]] Args&&... args) { }

	protected:

		std::string m_label = "";
	};
}

#include "skepu3/impl/skeleton_traits.hpp"
#include "skepu3/impl/call_check.hpp"
#include "skepu3/impl/proxy_bounds.hpp"
#include "skepu3/impl/variadic_return.hpp"
