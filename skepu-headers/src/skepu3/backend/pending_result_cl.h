// Scalar results that the host does not wait for until the program reads them
#pragma once

#ifdef SKEPU_OPENCL

#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>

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

			// The reads that were started and not yet seen to be done. The destination of a read must outlive it, even if the program drops the result and never reads
			// it, so the registry has a reference; the host drops it when the read has completed (poll, at each result that is made).
			// No event callback: the OpenCL driver of NVIDIA (560.35) deadlocks when an event is released while it dispatches callbacks, whether the release is
			// in the callback or in another thread, and the callback that kept a read alive released its event.
			class Registry
			{
			public:
				// not destroyed: a read may be under way when the program ends, and its destination must not be freed before the process
				static Registry &get() { static Registry &registry = *new Registry; return registry; }

				template<typename T>
				void add(std::shared_ptr<Read<T>> read)
				{
					std::lock_guard<std::mutex> lock(this->m_mutex);
					this->m_entries.push_back({read, read->event});
				}

				// Drops the reads that have completed. A read that nothing else refers to is destroyed here, by the thread that calls (it releases its event)
				void poll()
				{
					std::vector<std::shared_ptr<void>> done;
					{
						std::lock_guard<std::mutex> lock(this->m_mutex);
						auto first_done = std::stable_partition(this->m_entries.begin(), this->m_entries.end(), [](Entry const &entry) { return !completed(entry.event); });
						for (auto entry = first_done; entry != this->m_entries.end(); ++entry)
							done.push_back(std::move(entry->read));
						this->m_entries.erase(first_done, this->m_entries.end());
					}
				}

			private:
				struct Entry
				{
					std::shared_ptr<void> read;
					cl_event event;
				};

				static bool completed(cl_event event)
				{
					cl_int status = CL_QUEUED;
					// (a failed command has a negative status: it will not write anything more)
					return clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof status, &status, nullptr) != CL_SUCCESS || status <= CL_COMPLETE;
				}

				std::mutex m_mutex;
				std::vector<Entry> m_entries;
			};
		}

		// A Scalar for the first element of a buffer that queued kernels write; combine(element) gives its value
		template<typename T, typename Combine>
		Scalar<T> pendingScalar_CL(DeviceMemPointer_CL<T> const &source, [[maybe_unused]] Device_CL *device, Combine combine)
		{
			pending::Registry::get().poll();
			auto read = std::make_shared<pending::Read<T>>();
			read->event = source.copyDeviceToHostLater(&read->element, 1);

			// the destination of the copy must outlive it, even if the value is never read
			pending::Registry::get().add(read);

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
