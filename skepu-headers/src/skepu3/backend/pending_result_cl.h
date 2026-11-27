// Scalar results that the host does not wait for until the program reads them
#pragma once

#ifdef SKEPU_OPENCL

#include <memory>

#include "device_mem_pointer_cl.h"

namespace skepu
{
	namespace backend
	{
		namespace pending
		{
			template<typename T>
			struct Read
			{
				T element{};
				cl_event event = nullptr;
				~Read() { if (this->event) clReleaseEvent(this->event); }
			};

			template<typename T>
			void CL_CALLBACK copied(cl_event, cl_int, void *read)
			{
				delete static_cast<std::shared_ptr<Read<T>>*>(read);
			}
		}

		// A Scalar for the first element of a buffer that queued kernels write; combine(element) gives its value
		template<typename T, typename Combine>
		Scalar<T> pendingScalar_CL(DeviceMemPointer_CL<T> const &source, [[maybe_unused]] Device_CL *device, Combine combine)
		{
			auto read = std::make_shared<pending::Read<T>>();
			read->event = source.copyDeviceToHostLater(&read->element, 1);

			// the destination of the copy must outlive it, even if the value is never read
			auto *keep = new std::shared_ptr<pending::Read<T>>(read);
			if (clSetEventCallback(read->event, CL_COMPLETE, &pending::copied<T>, keep) != CL_SUCCESS)
			{
				clWaitForEvents(1, &read->event);
				delete keep;
			}

			auto compute = [read, combine]() -> T
			{
				const cl_int err = clWaitForEvents(1, &read->event);
				SKEPU_CL_CHECK_ERROR(err, "Error waiting for a result of an OpenCL device");
				return combine(read->element);
			};

			const auto id = UniqueIdentifier::generate();
			std::function<void()> on_read;
#ifdef SKEPU_TRACING
			on_read = tracing::deferredWait(device, "result", id, std::string());
#endif
			return Scalar<T>(std::make_shared<impl::PendingValue<T>>(std::move(compute), std::move(on_read)), id);
		}
	}
}

#endif // SKEPU_OPENCL
