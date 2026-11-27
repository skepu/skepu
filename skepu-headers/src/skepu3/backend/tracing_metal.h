// Device times of the Metal backend's calls. Command buffers record their GPU start and end on the host clock (mach_absolute_time); the times are read when the
// trace is written, see Tracer::flush.
#pragma once

#if defined(SKEPU_TRACING) && defined(SKEPU_METAL)

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "metal/metal.h"
#include "../impl/tracing.h"

namespace skepu
{
	namespace tracing
	{
		// launches of the program, and their number at the last traced wait for a result
		struct MetalLaunches
		{
			std::atomic<size_t> launched{0}, waited{0};
			static MetalLaunches &get() { static MetalLaunches launches; return launches; }
		};

		class MetalDeviceTimer: public DeviceTimer
		{
		public:
			// anchors the device clock to the host's
			MetalDeviceTimer() { anchor(); }

			void add(const std::shared_ptr<skepu_mtl_fence> &fence)
			{
				++MetalLaunches::get().launched;
				std::lock_guard<std::mutex> lock(m_fences_mutex);
				m_fences.push_back(fence);
			}

		protected:
			bool ready() override
			{
				std::lock_guard<std::mutex> lock(m_fences_mutex);
				if (m_fences.empty())
					return false;
				for (auto &fence : m_fences)
					if (!skepu_mtl_fence_done(fence.get()))
						return false;
				return true;
			}

			// waits for unfinished work: when the trace is written, or when the host is far ahead of the device
			void read() override
			{
				std::lock_guard<std::mutex> lock(m_fences_mutex);
				unsigned long earliest = 0;
				for (auto &fence : m_fences)
				{
					double start = 0, end = 0;
					skepu_mtl_fence_times(fence.get(), &start, &end);
					const unsigned long s = hostTime(start), e = hostTime(end);
					if (s && (!earliest || s < earliest))
						earliest = s;
					m_end = std::max(m_end, e);
				}
				m_start = earliest;
				m_fences.clear();
			}

		private:
			struct Anchor { double deviceSeconds; unsigned long hostTime; };

			// A moment on both clocks
			static const Anchor &anchor()
			{
				static const Anchor a = { skepu_mtl_now(), timestamp_now() };
				return a;
			}

			// host time in microseconds of a device time in seconds; 0 if unknown
			static unsigned long hostTime(double seconds)
			{
				if (seconds <= 0)
					return 0;
				const Anchor &a = anchor();
				const double microseconds = (seconds - a.deviceSeconds) * 1e6;
				return (unsigned long)std::max(1.0, (double)a.hostTime + microseconds);
			}

			std::vector<std::shared_ptr<skepu_mtl_fence>> m_fences;
			std::mutex m_fences_mutex;
		};

		// For a result read after its call; make it after the launches of the call. The returned function traces the read as a wait only if it waits for all the work of
		// the device: no launch since the call, and none waited for in an earlier traced wait.
		inline std::function<void()> deferredMetalWait(UniqueIdentifier::ID id)
		{
			const size_t before = MetalLaunches::get().launched;
			return [id, before]
			{
				MetalLaunches &launches = MetalLaunches::get();
				if (launches.launched != before || launches.waited.exchange(before) == before)
					return;
				tracer().synchronization("Metal", 0, "result", {id}, std::string(), false, timestamp_now());
			};
		}
	}

	namespace backend
	{
	namespace metal
	{
		// Traces the initialization of the device and the queue once, before the first build
		inline void traceInitialization()
		{
			static const bool done = [] {
				SKEPU_TRACE_START_EVENT(trace_handle);
				skepu_mtl_device_name();
				SKEPU_TRACE_EXTERNAL(trace_handle, "Metal initialization", __FILE__, __LINE__, {}, {});
				return true;
			}();
			(void)done;
		}

		inline BuildTrace::BuildTrace()
		{
			traceInitialization();
			m_start = tracing::timestamp_now();
		}

		inline void BuildTrace::finish(const char *qualifier, const std::string &options, size_t sourceBytes, bool ok, const std::string &error)
		{
			const std::string device = skepu_mtl_device_name();
			if (tracing::CompileScope *scope = tracing::CompileScope::current())
				scope->add({m_start, qualifier, device, options, sourceBytes, ok, error, "Metal"});
			else
				SKEPU_TRACE_COMPILE(m_start, tracing::timestamp_now(), UniqueIdentifier::null(),
					*qualifier ? std::string(qualifier) : std::string("Metal kernel"), std::string(), device, options, sourceBytes, ok, error, "Metal");
		}
	}
	}
}

#endif
