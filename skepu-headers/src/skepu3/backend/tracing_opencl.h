// OpenCL call times come from kernel profiling events, so that tracing adds no waits. Skeletons launch kernels with
// backend::enqueueNDRangeKernel, which gives each event to the calls under way on the thread. Times are read when the trace is written
// (Tracer::flush): a call spans its first kernel start to its last end. One awaited marker per device maps the device clock to the host's.
// Markers around calls are not used: on macOS they can report the times of other commands. A transfer also records the times of its copy
// command.
//
// The queues have the profiling enabled when the program is traced (see Device_CL).
#pragma once

#ifdef SKEPU_OPENCL

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

#include "environment.h"
#include "../impl/tracing.h"

#ifdef SKEPU_TRACING

namespace skepu
{
	namespace tracing
	{
		class OpenClDeviceTimer: public DeviceTimer
		{
		public:
			// Kernels launched by the thread until recordEnd belong to the call. Take the host start time after this.
			OpenClDeviceTimer()
			{
				for (backend::Device_CL *device : backend::Environment<int>::getInstance()->m_devices_CL)
					anchor(device);
				open().push_back(this);
			}

			void recordEnd()
			{
				close();
				std::lock_guard<std::mutex> lock(m_events_mutex);
				m_ended = true;
			}

			static bool timing() { return !open().empty(); }

			// Aligns the device clock with the host's; waits for the device the first time
			static void reference(backend::Device_CL *device) { anchor(device); }

			// Times one command, such as a copy, apart from the calls under way. Takes its event.
			static std::shared_ptr<OpenClDeviceTimer> ofCommand(backend::Device_CL *device, cl_event event)
			{
				std::shared_ptr<OpenClDeviceTimer> timer(new OpenClDeviceTimer(Command{}));
				if (event)
					timer->m_kernels.emplace_back(device, event);
				return timer;
			}

			// Adds a kernel to all calls under way on this thread, outer calls included
			static void launched(cl_command_queue queue, cl_event event)
			{
				for (backend::Device_CL *device : backend::Environment<int>::getInstance()->m_devices_CL)
				{
					if (device->getQueue() != queue)
						continue;
					for (OpenClDeviceTimer *timer : open())
					{
						clRetainEvent(event);
						std::lock_guard<std::mutex> lock(timer->m_events_mutex);
						timer->m_kernels.emplace_back(device, event);
					}
					return;
				}
			}

			~OpenClDeviceTimer() override
			{
				if (!m_ended)
					close();
				std::lock_guard<std::mutex> lock(m_events_mutex);
				releaseLocked();
			}

		protected:
			bool ready() override
			{
				std::lock_guard<std::mutex> lock(m_events_mutex);
				if (!m_ended)
					return false;
				for (auto &kernel : m_kernels)
				{
					cl_int status = CL_COMPLETE;
					if (clGetEventInfo(kernel.second, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr) == CL_SUCCESS && status > CL_COMPLETE)
						return false;
				}
				return true;
			}

			// this waits for the devices if their work is not done: only when the trace is written, or when the host is far ahead of the devices
			void read() override
			{
				std::lock_guard<std::mutex> lock(m_events_mutex);
				unsigned long earliest = 0;
				for (auto &kernel : m_kernels)
				{
					const unsigned long start = hostTimeOf(kernel.first, kernel.second, CL_PROFILING_COMMAND_START);
					if (start && (!earliest || start < earliest))
						earliest = start;
					m_end = std::max(m_end, hostTimeOf(kernel.first, kernel.second, CL_PROFILING_COMMAND_END));
				}
				m_start = earliest;
				releaseLocked();
			}

		private:
			struct Anchor { cl_ulong deviceTime = 0; unsigned long hostTime = 0; bool valid = false; };

			struct Command {};
			explicit OpenClDeviceTimer(Command) : m_ended(true) {}

			// this thread's calls under way, outermost first
			static std::vector<OpenClDeviceTimer*> &open()
			{
				static thread_local std::vector<OpenClDeviceTimer*> timers;
				return timers;
			}

			void close()
			{
				auto &timers = open();
				timers.erase(std::remove(timers.begin(), timers.end(), this), timers.end());
			}

			void releaseLocked()
			{
				for (auto &kernel : m_kernels)
					clReleaseEvent(kernel.second);
				m_kernels.clear();
			}

			static cl_event marker(backend::Device_CL *device)
			{
				cl_event event = nullptr;
				if (clEnqueueMarkerWithWaitList(device->getQueue(), 0, nullptr, &event) != CL_SUCCESS)
					return nullptr;
				return event;
			}

			// The reference of a device: the time of a marker of it that has happened, and the time of the host just after. The host notices that a marker is done a
			// little after it was, by a delay that varies (tens of microseconds), and the whole device clock is then that much late on the host's. The delay of a
			// sample only adds to the difference between the clocks, so the sample with the smallest difference is the nearest: a few markers, and the best one.
			static const Anchor &anchor(backend::Device_CL *device)
			{
				// not destroyed: the trace is written when the program exits, after the statics of this function
				static std::mutex &mutex = *new std::mutex;
				static std::map<const void *, Anchor> &anchors = *new std::map<const void *, Anchor>;
				std::lock_guard<std::mutex> lock(mutex);
				Anchor &a = anchors[device->getKey()];
				if (!a.valid)
				{
					double least = 0;
					for (int sample = 0; sample < 16; ++sample)
					{
						cl_event event = marker(device);
						if (!event)
							continue;
						clWaitForEvents(1, &event);
						cl_ulong deviceTime = 0;
						if (clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &deviceTime, nullptr) == CL_SUCCESS)
						{
							const unsigned long hostTime = timestamp_now();
							const double difference = (double)hostTime - (double)deviceTime * nanosecondsPerTick() / 1000.0;
							if (!a.valid || difference < least)
							{
								least = difference;
								a.deviceTime = deviceTime;
								a.hostTime = hostTime;
								a.valid = true;
							}
						}
						clReleaseEvent(event);
					}
				}
				return a;
			}

			// The profiling times are in nanoseconds, except on macOS, where they are in ticks of the system clock (mach_absolute_time)
			static double nanosecondsPerTick()
			{
#ifdef __APPLE__
				static const double ratio = []{ mach_timebase_info_data_t info; mach_timebase_info(&info); return (double)info.numer / info.denom; }();
				return ratio;
#else
				return 1.0;
#endif
			}

			// host time (µs) of a kernel's start or end; 0 if unavailable
			static unsigned long hostTimeOf(backend::Device_CL *device, cl_event event, cl_profiling_info which)
			{
				const Anchor &a = anchor(device);
				cl_ulong time = 0;
				if (!a.valid || clWaitForEvents(1, &event) != CL_SUCCESS || clGetEventProfilingInfo(event, which, sizeof(cl_ulong), &time, nullptr) != CL_SUCCESS)
					return 0;

				const long long microseconds = (long long)(((double)time - (double)a.deviceTime) * nanosecondsPerTick() / 1000.0);
				return (unsigned long)std::max(1LL, (long long)a.hostTime + microseconds);
			}

			std::vector<std::pair<backend::Device_CL*, cl_event>> m_kernels;   // or the one command of ofCommand
			bool m_ended = false;
			std::mutex m_events_mutex;
		};

		// queues with kernels since the host last waited for them
		struct BusyQueues
		{
			std::mutex mutex;
			std::set<cl_command_queue> queues;
			std::map<cl_command_queue, size_t> kernels;   // launched so far
			// not destroyed: buffers are released after the statics
			static BusyQueues &get() { static BusyQueues &busy = *new BusyQueues; return busy; }

			void launched(cl_command_queue queue) { std::lock_guard<std::mutex> lock(this->mutex); this->queues.insert(queue); ++this->kernels[queue]; }
			size_t count(cl_command_queue queue) { std::lock_guard<std::mutex> lock(this->mutex); return this->kernels[queue]; }
			// whether it had kernels
			bool waited(cl_command_queue queue) { std::lock_guard<std::mutex> lock(this->mutex); return this->queues.erase(queue) > 0; }
		};

		inline void hostWaited(backend::Device_CL *device, WaitCause cause, UniqueIdentifier::ID id, std::string const &label)
		{
			ResultWaits &result = ResultWaits::ofThread();
			// a temporary copy outside a result wait is not shown and leaves the queue busy
			if (cause == WaitCause::Temporary && result.scopes == 0)
				return;
			if (!BusyQueues::get().waited(device->getQueue()))
				return;

			auto const &devices = backend::Environment<int>::getInstance()->m_devices_CL;
			const int index = (int)(std::find(devices.begin(), devices.end(), device) - devices.begin());
			if (result.scopes > 0)
			{
				result.times[index] = timestamp_now();
				return;
			}

			const bool finish = cause == WaitCause::Finish;
			// internal: a wait within a call, or for data that is not of a container of the program
			const bool internal = finish ? OpenClDeviceTimer::timing()
				: id == UniqueIdentifier::null() || label.empty() || label.rfind("Internal", 0) == 0 || label.rfind("[Internal", 0) == 0;
			tracer().synchronization("OpenCL", index, finish ? "finish" : cause == WaitCause::Upload ? "upload" : "download",
				finish || id == UniqueIdentifier::null() ? std::vector<UniqueIdentifier::ID>{} : std::vector<UniqueIdentifier::ID>{id}, label, internal, timestamp_now());
		}

		// For a command that the host may wait for later: a copy that does not block, or a result that is read after its call. The function that is
		// returned records the wait, if the device has had no kernels in between.
		inline std::function<void()> deferredWait(backend::Device_CL *device, std::string const &cause, UniqueIdentifier::ID id, std::string const &label)
		{
			const size_t before = BusyQueues::get().count(device->getQueue());
			return [device, cause, id, label, before]
			{
				BusyQueues &busy = BusyQueues::get();
				if (busy.count(device->getQueue()) != before || !busy.waited(device->getQueue()))
					return;
				auto const &devices = backend::Environment<int>::getInstance()->m_devices_CL;
				const int index = (int)(std::find(devices.begin(), devices.end(), device) - devices.begin());
				tracer().synchronization("OpenCL", index, cause, {id}, label, false, timestamp_now());
			};
		}

		inline void referenceClock(backend::Device_CL *device) { OpenClDeviceTimer::reference(device); }

		inline std::shared_ptr<DeviceTimer> commandTimer(backend::Device_CL *device, cl_event event) { return OpenClDeviceTimer::ofCommand(device, event); }
	}
}

#endif // SKEPU_TRACING

namespace skepu
{
	namespace backend
	{
		//! clEnqueueNDRangeKernel for the kernel of a skeleton, whose event times the call in a traced program
		inline cl_int enqueueNDRangeKernel(cl_command_queue queue, cl_kernel kernel, cl_uint dimensions, const size_t *offset, const size_t *global,
			const size_t *local, cl_uint waits, const cl_event *waitList, cl_event *event)
		{
#ifdef SKEPU_TRACING
			tracing::BusyQueues::get().launched(queue);
			if (tracing::OpenClDeviceTimer::timing())
			{
				cl_event own = nullptr;
				const cl_int err = clEnqueueNDRangeKernel(queue, kernel, dimensions, offset, global, local, waits, waitList, &own);
				if (err == CL_SUCCESS)
				{
					tracing::OpenClDeviceTimer::launched(queue, own);
					if (event)
						*event = own;
					else
						clReleaseEvent(own);
				}
				return err;
			}
#endif
			return clEnqueueNDRangeKernel(queue, kernel, dimensions, offset, global, local, waits, waitList, event);
		}
	}
}

#endif // SKEPU_OPENCL
