#ifndef TRACING_H
#define TRACING_H

#include <deque>
#include <typeinfo>
#include <filesystem>
#include <fstream>
#include <set>
#include <vector>
#include <string>
#include <sstream>
#include <iostream>
#include <stack>
#include <mutex>
#include <thread>
#include <map>
#include <atomic>
#include <memory>
#include <algorithm>
#include <deque>

#ifndef SKEPU_PRECOMPILED
#ifdef SKEPU_TRACING
#warning Tracing has no effect without precompiler processing
#undef SKEPU_TRACING
#endif
#endif

// Overrides skepu-tool's region for a function: none, or another name. For frontends that generate C++.
// Defined with and without tracing: the tool reads them as annotations.
#ifdef __clang__
#define SKEPU_NO_TRACE_REGION __attribute__((annotate("skepu::no_region")))
#define SKEPU_TRACE_REGION_NAME(name) __attribute__((annotate("skepu::region=" name)))
#else
#define SKEPU_NO_TRACE_REGION
#define SKEPU_TRACE_REGION_NAME(name)
#endif

// The layout and the function bodies of the tracer depend on SKEPU_TRACING. Translation units
// compiled with and without it can end up in one program (a precompiled source file and a plain
// one that includes <skepu>, for example). The two variants are therefore different types, in
// different inline namespaces: otherwise the linker merges the inline functions of the two
// variants, and an object of one is constructed or destroyed by the code of the other.
#ifdef SKEPU_TRACING
#define SKEPU_TRACING_VARIANT_BEGIN inline namespace enabled {
#else
#define SKEPU_TRACING_VARIANT_BEGIN inline namespace disabled {
#endif
#define SKEPU_TRACING_VARIANT_END }

#if __cplusplus >= 202002L
#include <source_location>
#define SKEPU_USE_STD_SOURCE_LOCATION
#define SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM , [[maybe_unused]] const std::source_location loc = std::source_location::current()
#define SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM_INNER , [[maybe_unused]] const std::source_location loc
#define SKEPU_EXTERNAL_SOURCE_LOCATION_FORWARD_ARG , loc
#define SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS loc.file_name(), loc.line()
#define SKEPU_EXTERNAL_SOURCE_LOCATION_FILE loc.file_name()
#define SKEPU_EXTERNAL_SOURCE_LOCATION_LINE loc.line()
#else
// Before C++20 the compiler provides the call location: __builtin_FILE and __builtin_LINE as default arguments, as for SKEPU_CALL_SITE_PARAM
#define SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM , [[maybe_unused]] const char *skepu_loc_file = __builtin_FILE(), [[maybe_unused]] int skepu_loc_line = __builtin_LINE()
#define SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM_INNER , [[maybe_unused]] const char *skepu_loc_file, [[maybe_unused]] int skepu_loc_line
#define SKEPU_EXTERNAL_SOURCE_LOCATION_FORWARD_ARG , skepu_loc_file, skepu_loc_line
#define SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS skepu_loc_file, skepu_loc_line
#define SKEPU_EXTERNAL_SOURCE_LOCATION_FILE skepu_loc_file
#define SKEPU_EXTERNAL_SOURCE_LOCATION_LINE skepu_loc_line
#endif

#ifdef SKEPU_TRACING
#include "../../external/nlohmann/json.hpp"
#include "../../external/hash-library/sha256.hpp"
#include "tracing_paths.hpp"
#endif

namespace skepu
{
	namespace backend
	{
		class SkeletonBase;
	}

	namespace tracing
	{
	SKEPU_TRACING_VARIANT_BEGIN
		using TraceID = UniqueIdentifier::ID;
		// microseconds since the first event, defined in tracing.hpp: the backends read the clock too
		inline unsigned long timestamp_now();
		static const std::string defaultTraceFilename = "skepu_trace.json";
		static const std::string defaultSnapshotDir = "./";

		// The name of a type from the compiler: "float", "skepu::Vec<float, 3>"
		template <typename T>
		inline std::string type_name()
		{
#if defined(__clang__) || defined(__GNUC__)
			const std::string signature = __PRETTY_FUNCTION__;
			const size_t begin = signature.find("T = ") + 4, end = signature.find_first_of(";]", begin);
			return signature.substr(begin, end - begin);
#else
			return typeid(T).name();
#endif
		}

#ifndef SKEPU_TRACE_FILE
#define SKEPU_TRACE_FILE_NAME defaultTraceFilename
#else
#define SKEPU_TRACE_FILE_NAME SKEPU_STRINGIFY_NESTED(SKEPU_TRACE_FILE)
#endif

#ifndef SKEPU_TRACE_SNAPSHOT_DIR
#define SKEPU_TRACE_SNAPSHOT_DIR_NAME defaultSnapshotDir
#else
#define SKEPU_TRACE_SNAPSHOT_DIR_NAME SKEPU_STRINGIFY_NESTED(SKEPU_TRACE_SNAPSHOT_DIR)
#endif

// OpenCL call times come from device profiling (backend/tracing_opencl.h); nothing waits for the devices at the call. SKEPU_TRACE_DEVICE_BEGIN_CL(handle)
// goes after the start of the event, SKEPU_TRACE_DEVICE_END_CL(handle) after the kernels are launched and before the call is traced.
#if defined(SKEPU_TRACING) && defined(SKEPU_OPENCL)
	#define SKEPU_TRACE_DEVICE_BEGIN_CL(handle) (handle).m_device = std::make_shared<skepu::tracing::OpenClDeviceTimer>(), (handle).m_time = skepu::tracing::timestamp_now(), skepu::tracing::registerDeviceTimer((handle).m_device);
	#define SKEPU_TRACE_DEVICE_END_CL(handle) if (auto skepu_timer = std::static_pointer_cast<skepu::tracing::OpenClDeviceTimer>((handle).m_device)) skepu_timer->recordEnd();
	// Copy times of a transfer, from command profiling: SKEPU_TRACE_COPY_BEGIN_CL(device) before the event's start,
	// SKEPU_TRACE_COPY_EVENT_CL(event) as the command's event argument, SKEPU_TRACE_COPY_END_CL before the transfer is traced.
	// After a host wait (blocking copy, clFinish): a synchronization, if the device had kernels since the previous wait
	#define SKEPU_TRACE_SYNC_CL(device, cause, id, label) skepu::tracing::hostWaited(device, skepu::tracing::WaitCause::cause, id, label);
	// waits until the end of the block are for the result of the current call
	#define SKEPU_TRACE_RESULT_WAIT skepu::tracing::ResultWait skepu_result_wait;
	#define SKEPU_TRACE_COPY_BEGIN_CL(device) skepu::tracing::referenceClock(device);
	#define SKEPU_TRACE_COPY_EVENT_CL(event) (&(event))
	#define SKEPU_TRACE_COPY_END_CL(handle, device, event) (handle).m_device = skepu::tracing::commandTimer(device, event); skepu::tracing::registerDeviceTimer((handle).m_device);
#else
	#define SKEPU_TRACE_DEVICE_BEGIN_CL(handle)
	#define SKEPU_TRACE_DEVICE_END_CL(handle)
	#define SKEPU_TRACE_SYNC_CL(device, cause, id, label)
	#define SKEPU_TRACE_RESULT_WAIT
	#define SKEPU_TRACE_COPY_BEGIN_CL(device)
	#define SKEPU_TRACE_COPY_EVENT_CL(event) NULL
	#define SKEPU_TRACE_COPY_END_CL(handle, device, event)
#endif

// Metal call times come from the command buffers, see backend/tracing_metal.h; no call waits for the device. SKEPU_TRACE_DEVICE_BEGIN_MTL(handle) goes after
// the start of the event, SKEPU_TRACE_DEVICE_FENCE_MTL(handle, fence) after each launch of the call and before the call is traced.
#if defined(SKEPU_TRACING) && defined(SKEPU_METAL)
	#define SKEPU_TRACE_DEVICE_BEGIN_MTL(handle) (handle).m_device = std::make_shared<skepu::tracing::MetalDeviceTimer>(), (handle).m_time = skepu::tracing::timestamp_now(), skepu::tracing::registerDeviceTimer((handle).m_device);
	#define SKEPU_TRACE_DEVICE_FENCE_MTL(handle, fence) if (auto skepu_timer = std::static_pointer_cast<skepu::tracing::MetalDeviceTimer>((handle).m_device)) skepu_timer->add(fence);
#else
	#define SKEPU_TRACE_DEVICE_BEGIN_MTL(handle)
	#define SKEPU_TRACE_DEVICE_FENCE_MTL(handle, fence)
#endif

// CUDA call times come from device events (tracing_cuda.hpp); nothing waits for the device at the call. SKEPU_TRACE_DEVICE_BEGIN_CU(handle) goes after
// the start of the event, SKEPU_TRACE_DEVICE_END_CU(handle, device) after the work on the device (once per device) and before the call is traced.
#if defined(SKEPU_TRACING) && defined(SKEPU_CUDA)
#define SKEPU_TRACE_DEVICE_BEGIN_CU(handle) (handle).m_device = std::make_shared<skepu::tracing::CudaDeviceTimer>(), (handle).m_time = skepu::tracing::timestamp_now(), skepu::tracing::registerDeviceTimer((handle).m_device);
#define SKEPU_TRACE_DEVICE_END_CU(handle, device) if (auto skepu_timer = std::static_pointer_cast<skepu::tracing::CudaDeviceTimer>((handle).m_device)) skepu_timer->recordEnd(device);
// The whole call in a function with several returns: the arguments are those of SKEPU_TRACE_CALL after the handle, preceded by the environment and the
// number of devices the call may use. The call is traced when the scope ends.
#define SKEPU_TRACE_CALL_SCOPE_CU(environment, max_devices, ...) skepu::tracing::CudaCallScope skepu_call_scope(environment, max_devices, __VA_ARGS__);
#else
#define SKEPU_TRACE_DEVICE_BEGIN_CU(handle)
#define SKEPU_TRACE_DEVICE_END_CU(handle, device)
#define SKEPU_TRACE_CALL_SCOPE_CU(...)
#endif

#ifdef SKEPU_TRACING
#define SKEPU_TRACE_START_EVENT(handle_symbol) auto handle_symbol = skepu::tracing::tracer().startEvent();
#define SKEPU_TRACE_CALL(...) skepu::tracing::tracer().call(__VA_ARGS__)
#define SKEPU_TRACE_EXTERNAL(...) skepu::tracing::tracer().external(__VA_ARGS__)
#define SKEPU_TRACE_SCOPE(label) skepu::tracing::Scope scope(label)
// what skepu-tool adds at the start of the functions of a program, see AutoRegion
#define SKEPU_TRACE_AUTO_REGION(label, file, line) skepu::tracing::AutoRegion skepu_trace_auto_region(label, file, line)
#define SKEPU_CALL_SITE_PARAM , const char *skepu_site_file = __builtin_FILE(), int skepu_site_line = __builtin_LINE()
#define SKEPU_CALL_SITE_PARAM_ONLY const char *skepu_site_file = __builtin_FILE(), int skepu_site_line = __builtin_LINE()
// Forwards a function's call site to the library function it calls
#define SKEPU_CALL_SITE_FORWARD_ARG , skepu_site_file, skepu_site_line
#define SKEPU_CALL_SITE_FORWARD_ARG_ONLY skepu_site_file, skepu_site_line
#define SKEPU_TRACE_API(label) skepu::tracing::ApiScope skepu_api_scope(label, skepu_site_file, skepu_site_line)
// For a function that cannot take its call site (a pack of arguments, or an operator): the region has no location
#define SKEPU_TRACE_API_NO_SITE(label) skepu::tracing::ApiScope skepu_api_scope(label, nullptr, 0)
// The location where the container was declared: the allocation event is placed where it was made
#define SKEPU_TRACE_PLACE(...) skepu::tracing::tracer().place(__VA_ARGS__)
#define SKEPU_TRACE_REGION_BEGIN(...) skepu::tracing::tracer().beginRegion(__VA_ARGS__)
#define SKEPU_TRACE_REGION_END() skepu::tracing::tracer().endRegion()
#define SKEPU_TRACE_REGION(...) skepu::tracing::tracer().region(__VA_ARGS__)
#define SKEPU_TRACE_ALLOCATION(...) skepu::tracing::tracer().allocation(__VA_ARGS__)
#define SKEPU_TRACE_DEALLOCATION(...) skepu::tracing::tracer().deallocation(__VA_ARGS__)
#define SKEPU_TRACE_RELABEL(...) skepu::tracing::tracer().relabel(__VA_ARGS__)
#define SKEPU_TRACE_TRANSFER(...) skepu::tracing::tracer().transfer(__VA_ARGS__)
#define SKEPU_TRACE_COMPILE(...) skepu::tracing::tracer().compile(__VA_ARGS__)
#define SKEPU_TRACE_PRNG_FORWARD(...) skepu::tracing::tracer().prng_forward(__VA_ARGS__)
#define SKEPU_TRACE_ELEMENT_ACCESS(...) skepu::tracing::tracer().element_access(__VA_ARGS__)
#define SKEPU_TRACE_COPY(...) skepu::tracing::tracer().copy(__VA_ARGS__)
#define SKEPU_TRACE_SCALAR_IO(...) skepu::tracing::tracer().scalar_io(__VA_ARGS__)
#define SKEPU_TRACE_SCALAR_VALUE(...) skepu::tracing::tracer().scalar_value(__VA_ARGS__)
// the value is the result of a function that is called when the trace is written
#define SKEPU_TRACE_SCALAR_PENDING(...) skepu::tracing::tracer().pending_scalar_value(__VA_ARGS__)
// a snapshot writes the contents of a container to a file each time: it is taken only if SKEPU_TRACING_SNAPSHOTS is defined too
#ifdef SKEPU_TRACING_SNAPSHOTS
#define SKEPU_TRACE_SNAPSHOT(...) skepu::tracing::tracer().data_snapshot(__VA_ARGS__)
#else
#define SKEPU_TRACE_SNAPSHOT(...)
#endif
#define SKEPU_TRACE_VIRTUAL_DATASET(...) skepu::tracing::tracer().virtual_dataset(__VA_ARGS__)
#define SKEPU_TRACE_FLUSH() skepu::tracing::tracer().flush()
#else
#define SKEPU_TRACE_START_EVENT(handle_symbol)
#define SKEPU_TRACE_CALL(...)
#define SKEPU_TRACE_EXTERNAL(...)
#define SKEPU_TRACE_SCOPE(label)
#define SKEPU_TRACE_AUTO_REGION(label, file, line)
#define SKEPU_CALL_SITE_PARAM
#define SKEPU_CALL_SITE_PARAM_ONLY
#define SKEPU_CALL_SITE_FORWARD_ARG
#define SKEPU_CALL_SITE_FORWARD_ARG_ONLY
#define SKEPU_TRACE_API(label)
#define SKEPU_TRACE_API_NO_SITE(label)
#define SKEPU_TRACE_PLACE(...)
#define SKEPU_TRACE_REGION_BEGIN(label)
#define SKEPU_TRACE_REGION_END()
#define SKEPU_TRACE_REGION(...)
#define SKEPU_TRACE_ALLOCATION(...)
#define SKEPU_TRACE_DEALLOCATION(...)
#define SKEPU_TRACE_RELABEL(...)
#define SKEPU_TRACE_TRANSFER(...)
#define SKEPU_TRACE_COMPILE(...)
#define SKEPU_TRACE_PRNG_FORWARD(...)
#define SKEPU_TRACE_ELEMENT_ACCESS(...)
#define SKEPU_TRACE_COPY(...)
#define SKEPU_TRACE_SCALAR_IO(...)
#define SKEPU_TRACE_SCALAR_VALUE(...)
#define SKEPU_TRACE_SCALAR_PENDING(...)
#define SKEPU_TRACE_SNAPSHOT(...)
#define SKEPU_TRACE_VIRTUAL_DATASET(...)
#define SKEPU_TRACE_FLUSH()
#endif

		// Where the instance of a skeleton and its user functions are defined in the source. The precompiler gives the struct of each
		// user function of an instance a JSON text of both (the member "definition"); a skeleton says which structs are its
		// own in SkeletonBase::traceDefinition(), and the tracer writes the definition once for each instance, in the
		// section "instances" of the header of the trace. Without tracing it is empty.
		struct Definition
		{
#ifdef SKEPU_TRACING
			nlohmann::json values; // null if the user functions of the instance have no definition

			template<typename... UserFunctions>
			void describe() { (this->add<UserFunctions>(), ...); }

		private:
			template<typename UserFunction>
			static auto text(int) -> decltype(std::string(UserFunction::definition)) { return UserFunction::definition; }
			template<typename UserFunction>
			static std::string text(long) { return ""; }

			template<typename UserFunction>
			void add()
			{
				nlohmann::json definition = nlohmann::json::parse(text<UserFunction>(0), nullptr, false);
				if (!definition.is_object() || !definition.contains("function"))
					return;
				if (this->values.is_null())
					this->values = {{"instance", definition["instance"]}, {"user_functions", nlohmann::json::array()}};
				this->values["user_functions"].push_back(definition["function"]);
			}
#else
			template<typename... UserFunctions>
			void describe() {}
#endif
		};

		// The parameters of a skeleton that change what its calls do (the overlap and strides of a MapOverlap,
		// the mode of a Scan, ...). A skeleton describes them in SkeletonBase::traceParameters(), and the
		// tracer records them with every call, as they are when the call is made. Without tracing it is empty.
		struct Parameters
		{
#ifdef SKEPU_TRACING
			nlohmann::json values = nlohmann::json::object();

			// a number, a boolean or a text
			template<typename T>
			void add(std::string const& name, T const& value) { this->values[name] = value; }

			// one value for each dimension
			template<typename T>
			void add(std::string const& name, T const *first, size_t count) { this->values[name] = std::vector<T>(first, first + count); }

			// a value of a type that is a number, if it is and it is not zero (the start value of a
			// reduction can be a struct, and zero is what it is unless it is set)
			template<typename T>
			void addNumber(std::string const& name, T const& value)
			{
				if constexpr (std::is_arithmetic<T>::value)
					if (value != T{})
						this->values[name] = value;
			}
#else
			template<typename... Args>
			void add(Args&&...) {}

			template<typename... Args>
			void addNumber(Args&&...) {}
#endif
		};

		// Times of a call whose work runs on a device without being waited for (a CUDA kernel): the device measures the work, and the times are requested when
		// the event is replayed, so the program never waits at the call. Times are microseconds, as the host's (timestamp_now); hostStart is when the call started
		// on the host, hostEnd when the host finished with it.
		//
		// A timer holds device objects (events, markers) until it has read their times. It reads them as soon as the device is done, without waiting (poll, which
		// the tracer calls for the oldest timers whenever a new call is traced), so the live device objects are those of work still running, not of every call not
		// yet written to the trace. When the trace is written, most times have been read.
		class DeviceTimer
		{
		public:
			virtual ~DeviceTimer() = default;

			// Reads the times if the device is done, without waiting. True if the times are known.
			bool poll()
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				if (!m_resolved && ready())
					settle();
				return m_resolved;
			}

			// Reads the times, waiting for the device if need be
			void resolve()
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				if (!m_resolved)
					settle();
			}

			// Whether the device could say both times
			bool timed()
			{
				resolve();
				return m_start && m_end;
			}

			unsigned long startTime(unsigned long hostStart)
			{
				resolve();
				return std::max(hostStart, m_start);
			}

			unsigned long endTime(unsigned long hostStart, unsigned long hostEnd)
			{
				resolve();
				return std::max(m_end ? m_end : hostEnd, startTime(hostStart));
			}

		protected:
			// Is all the work of the call done? (False if the end of the call has not been recorded yet.)
			virtual bool ready() = 0;
			// Reads the start and end times of the work (0 if the device cannot say) into m_start and m_end, waiting if needed, and releases the device objects
			virtual void read() = 0;

			unsigned long m_start = 0, m_end = 0;

		private:
			void settle() { read(); m_resolved = true; }

			std::mutex m_mutex;
			bool m_resolved = false;
		};

		// The unread timers, oldest first (devices work in order). Called when a device call starts: finished timers are read and released, and if the host is
		// far ahead of the devices the oldest are waited for, which bounds the live device objects.
		inline void registerDeviceTimer(std::shared_ptr<DeviceTimer> timer);
		inline size_t pendingDeviceTimers();
		// the limit can be changed: the tests of it use a small one
		inline size_t &maxPendingDeviceTimers() { static size_t limit = 1024; return limit; }

		namespace counters { struct Sample; }

		struct EventHandle
		{
			EventHandle();

#ifdef SKEPU_TRACING
			UniqueIdentifier::ID m_id;
			unsigned long m_time;
			std::shared_ptr<DeviceTimer> m_device; // null if the host measures the call
			std::shared_ptr<counters::Sample> m_counters; // what the host had done at the start of the call; null unless SKEPU_TRACE_COUNTERS is set (tracing_counters.hpp)
#endif
		};

		// The call of a skeleton that is timed from the function that runs it (CUDA: CudaCallScope), which is entered before the work that the other backends do
		// before the call starts: a random stream is forwarded. Such work moves the start of the call to its end.
		struct OpenCall
		{
			static EventHandle *&current() { static thread_local EventHandle *handle = nullptr; return handle; }
			static void startsAfter([[maybe_unused]] unsigned long time)
			{
#ifdef SKEPU_TRACING
				if (EventHandle *handle = current())
					if (handle->m_time < time)
						handle->m_time = time;
#endif
			}
		};

		struct Scope
		{
			Scope(std::string const& label SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM);
			~Scope();
		};

#ifdef SKEPU_TRACING
		// The region of a call to a program function: skepu-tool puts SKEPU_TRACE_AUTO_REGION at the start of every function that can make events (it uses
		// skeletons or containers, or calls such a function), so the trace follows the program's structure without hand-marked regions. A region that is not
		// needed is left out of the trace: see Tracer::beginAutoRegion.
		struct AutoRegion
		{
			AutoRegion(const char *label, const char *file, int line);
			~AutoRegion();
			AutoRegion(const AutoRegion &) = delete;
			AutoRegion &operator=(const AutoRegion &) = delete;
		};

		// The region of a call of a function of the SkePU libraries (skepu-lib: dnn, blas, randomize), at the place of the call in the
		// program: the library function takes its caller's file and line as default arguments (SKEPU_CALL_SITE_PARAM), and its
		// first statement is SKEPU_TRACE_API("name"). A call of the library from another library function with the same name (an
		// overload) is not a region of its own.
		// A frontend that is not C++ (SkePY) says where the call is in its own source with a CallSite object around the call: the
		// first ApiScope that begins while it is there takes that place (not the library's callers inside the call).
		struct ApiScope
		{
			ApiScope(std::string const& label, const char *file, int line);
			~ApiScope();
			ApiScope(const ApiScope &) = delete;
			ApiScope &operator=(const ApiScope &) = delete;
		private:
			bool m_active;
		};

		struct CallSite
		{
			CallSite(const char *file, int line);
			~CallSite();
			CallSite(const CallSite &) = delete;
			CallSite &operator=(const CallSite &) = delete;
		};
#endif

		// What a recorded event is, for a tracer that the MPI backend has configured (see Tracer::configureMPI). Region: what the program
		// itself marks (regions, snapshots, virtual datasets, the elements it reads)
		enum class CaptureKind { Node, Region, Raw };

		// A field of an event, for Tracer::record: the key and a copy of the value, written when the event is replayed. Made by assigning to a key
		// (Schema::Keys, as Key::LABEL = label) or to a conditional key (Key::ERROR.when(!ok) = error: the field is left out if the condition is false).
		template<typename V>
		struct [[nodiscard]] Field { const std::string &key; V value; bool present; };

		struct ConditionalKey
		{
			const std::string &name;
			bool condition;
			template<typename V>
			Field<std::decay_t<V>> operator=(V &&value) const { return {this->name, std::forward<V>(value), this->condition}; }
		};

		// A field of which the value is found when the event is replayed (the end of a call that a device has not finished when the call returns)
		template<typename F>
		struct [[nodiscard]] LazyField { const std::string &key; F compute; };
		template<typename F>
		LazyField<std::decay_t<F>> lazy(const std::string &key, F &&function) { return {key, std::forward<F>(function)}; }

		// Temporary: a copy of data internal to the skeleton
		enum class WaitCause { Upload, Download, Finish, Temporary };

		// result waits not yet traced: host resume time by device
		struct ResultWaits
		{
			int scopes = 0;
			std::map<int, unsigned long> times;
			static ResultWaits &ofThread() { static thread_local ResultWaits waits; return waits; }
		};

		struct ResultWait
		{
			ResultWait() { ++ResultWaits::ofThread().scopes; }
			~ResultWait() { --ResultWaits::ofThread().scopes; }
			ResultWait(ResultWait const &) = delete;
		};

		// copy start and end fields of a transfer [start, end] on the host; none if the device did not time it
		struct CopyTimes { std::shared_ptr<DeviceTimer> device; unsigned long start, end; };

		// Something that is done when the event is replayed, in the order of the fields, that is not a field (then([this]{ ... }))
		template<typename F>
		struct [[nodiscard]] Action { F run; };
		template<typename F>
		Action<std::decay_t<F>> then(F &&function) { return {std::forward<F>(function)}; }

		// The name of a field of an event: a string that makes a Field when it is assigned a value
		struct KeyName : std::string
		{
			using std::string::string;
			template<typename V>
			Field<std::decay_t<V>> operator=(V &&value) const { return {*this, std::forward<V>(value), true}; }
			ConditionalKey when(bool condition) const { return {*this, condition}; }
		};

		// While a thread has one of these, the events that it records are not dropped by a tracer that is configured to
		// drop the events of the node-level library (the MPI backend records the events of a call itself)
		struct AllowScope
		{
			AllowScope();
			~AllowScope();
		};

		// The skeleton instance whose OpenCL kernels are being built, for the build events (SkeletonBase::prepareOpenCL has one while building): without
		// one a build is the library's own.
		// A build runs from the start of its program to the start of the next one, or to the end of the scope: the kernel object is made after the build
		// (on some platforms the program is not compiled before that), and its time is the build's time. The events are made when the scope ends
		// (finish() makes them earlier, for a build that ends the program).
		struct CompileScope
		{
			CompileScope(TraceID instance, std::string const& label)
#ifdef SKEPU_TRACING
				: m_instance{instance}, m_label{label}, m_outer{current()} { current() = this; }
			~CompileScope() { finish(); current() = m_outer; }
			static CompileScope *&current() { static thread_local CompileScope *scope = nullptr; return scope; }

			struct Build
			{
				unsigned long start;
				std::string qualifier, device, options;
				size_t source_bytes;
				bool ok;
				std::string error;
				std::string backend = "OpenCL";
			};
			void add(Build &&build) { this->m_builds.push_back(std::move(build)); }
			void finish();

			TraceID m_instance;
			std::string m_label;
			CompileScope *m_outer;
			std::vector<Build> m_builds;
#else
				{ (void)instance; (void)label; }
#endif
		};

#ifdef SKEPU_TRACING
		// The skeleton instance of the latest call on the thread: a kernel that a launch builds is its
		struct LaunchingInstance
		{
			TraceID id = UniqueIdentifier::null();   // null: no call yet
			std::string label;
			static LaunchingInstance &ofThread() { static thread_local LaunchingInstance instance; return instance; }
			// while it lives, builds are events of the instance
			std::unique_ptr<CompileScope> compileScope() const
			{
				return this->id != UniqueIdentifier::null() ? std::make_unique<CompileScope>(this->id, this->label) : nullptr;
			}
		};
#endif

		// What a buffer of device memory is a copy of: a part of a container, from its element `offset`. A temporary of a skeleton has no container
		struct BufferOwner
		{
#ifdef SKEPU_TRACING
			TraceID container = UniqueIdentifier::null();
			size_t offset = 0;
#endif
		};

// owner of a buffer that holds a container from element `offset`
#ifdef SKEPU_TRACING
#define SKEPU_BUFFER_OWNER(offset) skepu::tracing::BufferOwner{this->getObjectID(), static_cast<size_t>(offset)}
#else
#define SKEPU_BUFFER_OWNER(offset) skepu::tracing::BufferOwner{}
#endif

#ifdef SKEPU_TRACING
		// Invalid: it does not hold the data. Valid: it holds the current data of its part. Modified: it is newer than the host copy
		enum class BufferState { Invalid, Valid, Modified };

		// The trace of one buffer of device memory: "device_allocation", the changes of its state ("device_state"), "device_deallocation".
		// The label is the one that the container has at the event
		class DeviceBuffer
		{
		public:
			// A new buffer, which is invalid
			void allocated(std::string const &backend, int device, BufferOwner owner, size_t elements, size_t element_size, std::string const &element_type, std::string const &label);
			// reallocation after release: CUDA frees buffers when a device runs out of memory
			void restored(std::string const &label);
			void becomes(BufferState state, std::string const &label);   // nothing if it is in the state, or released
			void released(std::string const &label);                     // nothing if it is not allocated

			size_t id = 0; // numbers the buffers of a run, apart from the ids of the objects
			BufferOwner owner;
			std::string backend, element_type;
			int device = 0;
			size_t elements = 0, element_size = 0;

		private:
			bool m_allocated = false;
			BufferState m_state = BufferState::Invalid;
		};

		// buffers without an owning object, by address
		class RawDeviceBuffers
		{
		public:
			void add(void const *address, DeviceBuffer const &buffer, std::string const &label)
			{
				std::lock_guard<std::mutex> lock(this->m_mutex);
				this->m_buffers[address] = {buffer, label};
			}

			// The buffer at an address, until it is released; null if it is not traced
			DeviceBuffer *find(void const *address)
			{
				std::lock_guard<std::mutex> lock(this->m_mutex);
				auto found = this->m_buffers.find(address);
				return found == this->m_buffers.end() ? nullptr : &found->second.first;
			}

			void release(void const *address)
			{
				std::lock_guard<std::mutex> lock(this->m_mutex);
				auto found = this->m_buffers.find(address);
				if (found == this->m_buffers.end())
					return;
				found->second.first.released(found->second.second);
				this->m_buffers.erase(found);
			}

		private:
			std::mutex m_mutex;
			std::map<void const *, std::pair<DeviceBuffer, std::string>> m_buffers;
		};

		inline RawDeviceBuffers &rawDeviceBuffers()
		{
			static RawDeviceBuffers buffers;
			return buffers;
		}
#endif

		struct Tracer
		{

		public:
			Tracer(std::string filename);
			~Tracer();

			EventHandle startEvent();
			// the runs of the threads that are over, as events (SKEPU_TRACE_THREADS), and the header that says what they are
			void emitThreadRuns();

			// The host memory of a container: element count, element size in bytes, type name (zero and empty for an event of no container)
			void allocation(TraceID id, std::string const& label, int line, size_t elements = 0, size_t element_size = 0, std::string const& type = {});
			void deallocation(TraceID id, std::string const& label, int line, size_t elements = 0, size_t element_size = 0, std::string const& type = {});
			// A container gets its name after it was allocated (see skepu::trace_label): its events so far get it too. With `instance`, a skeleton
			// instance is named: only its events before its first call (the builds of its kernels) get it
			void relabel(TraceID id, std::string const& label, bool instance = false);
			// The place in the program where a container was declared (see skepu::trace_label): the allocation event, which has the place of the
			// header that made it, gets this place. Like relabel, it reaches only the newest events
			void place(TraceID id, std::string const& file, int line);
			// The build of a kernel for a device of `backend`. `instance` and `label` are the skeleton instance of the kernel, or null and a name of its own for a
			// kernel of the library; `qualifier` says which of its kernels, empty if it has one. A failed build is recorded too.
			void compile(
				unsigned long start,
				unsigned long end,
				TraceID instance,
				std::string const& label,
				std::string const& qualifier,
				std::string const& device,
				std::string const& options,
				size_t source_bytes,
				bool ok,
				std::string const& error,
				std::string const& backend = "OpenCL");
			void transfer(
				EventHandle &h,
				TraceID id,
				std::string const& label,
				int line,
				size_t elements,
				std::string direction,
				std::string backend
#ifdef SKEPU_TRACING
				, DeviceBuffer const *buffer = nullptr
#endif
				);
#ifdef SKEPU_TRACING
			// A device that has buffers in the trace: its entry in the header
			void device(std::string const &backend, int index, std::string const &name, unsigned long long memory);
			void device_memory(DeviceBuffer const &buffer, std::string const &label, bool allocated);
			void device_state(DeviceBuffer const &buffer, std::string const &label, BufferState state);
#endif
			// A random stream advanced from `start` to now for `instance` (null: no skeleton): substreams made and numbers skipped, including those of
			// elements that are not computed
			void prng_forward(
				unsigned long start,
				TraceID stream,
				std::string const& label,
				TraceID instance,
				size_t substreams,
				size_t steps);
#ifdef SKEPU_TRACING
			// The host resumed at `time` after the device finished all its work. `ids`: the awaited data
			void synchronization(std::string const &backend, int device_index, std::string const &cause, std::vector<TraceID> const &ids,
				std::string const &label, bool internal, unsigned long time);
#endif
			void element_access(
				TraceID id,
				TraceID source_id,
				size_t index,
				std::string const& label,
				std::string const& file,
				int line);
			// The elements of one container were copied to another (copy constructor and assignment of a container): a
			// data dependence that is not a skeleton call. (A move moves the id with the data and has no event.)
			void copy(
				EventHandle &h,
				TraceID source_id,
				TraceID destination_id,
				std::string const& label,
				size_t elements);
			void scalar_io(
				std::vector<TraceID> const& ids,
				std::string const& label,
				std::string const& file,
				int line);
			// The value of a scalar (the result of a reduction, a norm, a container element that the program read), when it is made: a number
			// for a type of arithmetic (nothing for the others). A scalar that is made from another one has the same id, and then the later value wins.
			template<typename T>
			void scalar_value(TraceID id, T value);
			template<typename F>
			void pending_scalar_value(TraceID id, F value);

			void call(
				EventHandle &h,
				std::string pattern,
				backend::SkeletonBase *skel_instance,
				std::vector<size_t> &&elements,
				std::vector<TraceID> &&elwise_outputs,
				std::vector<TraceID> &&elwise_inputs,
				std::vector<TraceID> &&proxy_inputs = {},
				std::vector<TraceID> &&scalar_inputs = {},
				TraceID prng = UniqueIdentifier::null(),
				Parameters const *extra = nullptr);

			void call(
				std::string pattern,
				backend::SkeletonBase *skel_instance,
				std::vector<size_t> &&elements,
				std::vector<TraceID> &&elwise_outputs,
				std::vector<TraceID> &&elwise_inputs,
				std::vector<TraceID> &&proxy_inputs,
				std::vector<TraceID> &&scalar_inputs,
				TraceID prng,
				std::function<void(void)> &work_func);

			void external(
				EventHandle &h,
				std::string const& label,
				std::string const& file,
				int line,
				std::vector<TraceID> &&outputs,
				std::vector<TraceID> &&inputs);

			template<typename DataContainer>
			void data_snapshot(
			    DataContainer &data
				SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM
			);

			template<typename DataContainer>
			void data_snapshot(DataContainer &data, std::string const& file, int line);

			template<template<typename> typename C1, template<typename> typename C2, typename T1, typename T2>
			void virtual_dataset(
				std::string const& label,
				C1<T1> &data1,
				C2<T2> &data2
				SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM);

			template<template<typename> typename C1, template<typename> typename C2, typename T1, typename T2>
			void virtual_dataset(
				std::string const& label,
				C1<T1> &data1,
				C2<T2> &data2,
				std::string const& file,
				int line);

#ifdef SKEPU_TRACING
			// The MPI backend (skepu3/mpi/trace.hpp). Every process has a tracer. The events of the node-level library (the
			// skeletons and containers of a process work on parts of the containers) are dropped: the backend records the
			// events of the program itself with raw(). On a process that is not the first (lean), everything but raw
			// events is dropped, as the first process records the events of the program that all processes agree on.
			void configureMPI(bool lean) { this->m_suppress_node = true; this->m_lean = lean; }
			void setFileName(std::string const& name) { this->waitForWriter(); this->m_file_name = name; }
			std::string const &fileName() const { return this->m_file_name; }
			// An event as it is (it also has the region that it was recorded in, unless lean)
			void raw(nlohmann::json entry);
			// What the file starts with (the trace is then an object { header, data })
			nlohmann::json &header() { this->waitForWriter(); return this->m_header; }
#endif

			// Writes the events recorded so far to the trace file (the trace is also written when the
			// tracer is destroyed, at the end of the program; call this to have it earlier, for
			// example from a program that does not end normally or is an extension module of another)
			void flush();

			void beginRegion(std::string const& label SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM);
			// with an explicit place, for programs that are not C++: SkePY says where in its source
			void beginRegion(std::string const& label, std::string const& file, int line);
			void endRegion();
			// A region marked by skepu-tool (see AutoRegion) is in the trace only if it has at least two events. The events of one with fewer are unchanged, except
			// that they belong to the enclosing region
			void beginAutoRegion(std::string const& label, std::string const& file, int line);
			void region(
				std::string const& label,
				std::function<void(void)> &&work_func
				SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM);

		private:
			void push_capture(std::function<void()> &&capture, CaptureKind kind = CaptureKind::Node);

#ifdef SKEPU_TRACING
			// Every event is recorded with one of these. The event is made when replayed, in trace order: its type (one of Schema::Values::Types) and its region, then
			// the fields. record_with is for an event that needs the tracer's state when replayed (the region stack, the header): the body gets the event after its type
			// and region, and the event is written when the body returns.
			template<typename... Fs>
			void record(CaptureKind kind, const std::string &type, Fs... fields);
			template<typename... Fs>
			void record(const std::string &type, Fs... fields) { this->record(CaptureKind::Node, type, std::move(fields)...); }
			template<typename Body>
			void record_with(CaptureKind kind, const std::string &type, Body body);
#endif

#ifdef SKEPU_TRACING
			std::mutex m_mutex; // guards m_captures
			// Events are written to the file as they are replayed. The newest (the window) stay JSON objects, since relabel can still rename them; an event leaving the
			// window is written as a line of text and its object is dropped. The file is complete after each write: the window's events and the end of the file (the
			// header) are written after the committed ones, and written again by the next one.
			static constexpr size_t kEditableEvents = 1024;      // the size of the window
			static constexpr size_t kAutoFlushCaptures = 16384;  // captured events that start the writer thread; bounds the memory of the captures
			std::deque<nlohmann::json> m_window;
			std::string m_committed_text;           // the events that left the window and are not in the file yet: a line each, with a comma at the end
			std::set<std::string> m_event_files;    // the files that the events name (collectSourceFiles)
			std::set<std::string> m_path_spellings; // every path as given, from events and the header (finalizePaths)
			std::filesystem::path m_start_dir;      // relative paths are from here
			void notePath(std::string const& path);
			void notePaths(nlohmann::json const& locations);   // files of an instance and its user functions
			void finalizePaths();                   // at the end: one name per file, without the shared directories (tracing_paths.hpp)
			bool m_file_started = false;
			std::streamoff m_commit_pos = 0;        // where the committed events end in the file
			std::uintmax_t m_file_end = 0;          // the size of the file as it was written last
			std::mutex m_flush_mutex;               // one replay at a time; guards m_writer
			std::thread m_writer;                   // replays and writes while the program runs
			void flushInBackground();
			void joinWriter();                      // with m_flush_mutex held
			void waitForWriter() { std::lock_guard<std::mutex> lock(this->m_flush_mutex); this->joinWriter(); }
			// set while a thread replays: the events that it records must not start another replay
			static bool &replaying() { static thread_local bool value = false; return value; }
			void emit(nlohmann::json entry);        // an event, in the order of the trace
			void writeFile();
			nlohmann::json m_header = nlohmann::json::object();
			void collectSourceFiles(); // the files that the events name, with the hashes of their contents, to the header
			// What a call tells the header when replayed: the hash of its source file (made by the precompiler: the program as compiled), once per file, and where its
			// instance and its user functions are defined, once per instance
			void noteSourceFile(std::string const& file, std::string const& hash);
			void noteInstance(TraceID id, std::string const& label);
			std::map<TraceID, nlohmann::json> m_definitions; // of the instances that have made a call (guarded by m_mutex)
			bool m_suppress_node = false, m_lean = false;
			// The events are recorded as closures that run in the order they were recorded when the
			// trace is written (see the destructor). Regions nest per thread: a closure sees the region
			// stack of the thread that recorded it.
			struct Capture { std::thread::id thread; std::function<void()> work; };
			std::vector<Capture> m_captures;
			std::vector<Capture> takeCaptures();
			void replay(std::vector<Capture> const& captures);   // also writes the file; the caller has exclusive use of the replayed state
			// The regions open on a thread, innermost last. A region marked by skepu-tool is not written until it has a second event (committed); an uncommitted
			// one holds the event it has had, if any. The uncommitted regions are the innermost. An event belongs to the innermost committed region.
			struct RegionEntry
			{
				std::string label;
				bool committed;
				nlohmann::json begin;      // the event of the region, when it is not committed
				nlohmann::json buffered;   // the first event in the region, null if none (or if it is committed)
				int events = 0;
			};
			std::map<std::thread::id, std::vector<RegionEntry>> m_region_stacks;
			std::thread::id m_replaying_thread;
			std::vector<RegionEntry> &m_regions() { return this->m_region_stacks[this->m_replaying_thread]; }
			void replayBeginRegion(std::string label, std::string file, int line, unsigned long time, bool automatic);
			void replayEndRegion();
			void submit(nlohmann::json entry);   // an event in the region it is in
			// Calls visit with the events that can still be changed, the newest first, until it returns true (for the changes of relabel and place; at replay)
			template<typename Visit>
			void forRecentEvents(Visit visit);
			void commitRegions();                // writes the regions that are not, from the outermost, and the events that they hold
			void settleRegions();                // at the end of the program: the regions that are still open and hold an event

#endif
			std::string m_file_name;
		};

		inline Tracer &tracer();

	SKEPU_TRACING_VARIANT_END
	}
}

#endif
