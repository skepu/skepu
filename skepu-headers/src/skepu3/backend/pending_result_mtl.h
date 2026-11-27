// Scalar results of the Metal backend that the host does not wait for until the program reads them
#pragma once

#ifdef SKEPU_METAL

#include <memory>

#include "metal/metal.h"

namespace skepu
{
	namespace backend
	{
		// A Scalar for the partial results that a launch writes to the buffer: combine(partials) gives its value
		template<typename T, typename Partial, typename Combine>
		Scalar<T> pendingScalar_MTL(metal::ResultBuffers &buffers, std::shared_ptr<metal::ResultBuffer> const &buffer, metal::Fence const &fence, Combine combine)
		{
			auto compute = [buffer, fence, combine]() -> T
			{
				metal::wait(fence);
				return combine(static_cast<const Partial *>(buffer->memory.contents()));
			};

			const auto id = UniqueIdentifier::generate();
			std::function<void()> on_read;
#ifdef SKEPU_TRACING
			on_read = tracing::deferredMetalWait(id);
#endif
			auto value = std::make_shared<impl::PendingValue<T>>(std::move(compute), std::move(on_read));
			buffers.pending(*buffer, fence, [weak = std::weak_ptr<impl::PendingValue<T>>(value)]
			{
				if (auto pending = weak.lock())
					pending->peek();
			});
			return Scalar<T>(std::move(value), id);
		}
	}
}

#endif // SKEPU_METAL
