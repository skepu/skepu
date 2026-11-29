// CUDA, OpenCL and Metal call times come from the devices (CUDA events, profiling of OpenCL kernels, Metal command buffers): the host does not wait for the device at a call. A kernel
// that takes long is queued several times: the host is back before the kernels are done, and the trace has the device time of each call (a host time
// would be that of the launch), one after the other, as they run in the stream.
#include "../../external/catch2/catch.hpp"
#include "../../external/nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <skepu>

float heavy(float x)
{
	float y = x;
	for (int i = 0; i < 4000; ++i)
		y = y * 0.999f + sin(y) * 0.001f;
	return y;
}

float light(float x) { return x + 1.0f; }

float smooth(skepu::Region1D<float> m)
{
	float y = m(0);
	for (int i = 0; i < 500; ++i)
		y = y * 0.999f + (m(-1) + m(1)) * 0.0005f;
	return y;
}

float add(float a, float b) { return a + b; }

auto heavy_map = skepu::Map<1>(heavy);
auto light_map = skepu::Map<1>(light);
static const bool build_before = skepu::setBuildAtFirstLaunch(true);
auto deferred_map = skepu::Map<1>(light);
static const bool build_restored = skepu::setBuildAtFirstLaunch(build_before);
auto blur = skepu::MapOverlap(smooth);
auto sum = skepu::Reduce(add);
auto sum2d = skepu::Reduce(add, add);

#if defined(TIMING_OPENCL)
static const char *kBackend = "opencl";
#elif defined(TIMING_METAL)
static const char *kBackend = "metal";
#else
static const char *kBackend = "cuda";
#endif

TEST_CASE("the trace has the time of the device for calls that are not waited for")
{
	using clock = std::chrono::steady_clock;
	const size_t n = 1 << 22, calls = 6;
	skepu::Vector<float> in(n, "in", 0.5f), out(n, "out");
	heavy_map.setBackend(skepu::BackendSpec{kBackend});
	heavy_map.setLabel("heavy_map");
	heavy_map(out, in); // the first use of the device: its context, the code of the kernel
	out.flush();

	const auto host_start = clock::now();
	for (size_t i = 0; i < calls; ++i)
		heavy_map(out, in);
	const double host_us = std::chrono::duration<double, std::micro>(clock::now() - host_start).count();
	out.flush(); // the program waits for the device here
	const double total_us = std::chrono::duration<double, std::micro>(clock::now() - host_start).count();

	skepu::tracing::tracer().flush();
	const char *file = std::getenv("SKEPU_TRACE_FILE");
	REQUIRE(file);
	std::ifstream in_file(file);
	nlohmann::json trace = nlohmann::json::parse(in_file);

	std::vector<std::pair<unsigned long, unsigned long>> intervals;
	for (auto const &e : trace["data"])
		if (e.value("type", "") == "skeleton_call" && e.value("label", "") == "heavy_map")
			intervals.emplace_back(e["start"].get<unsigned long>(), e["end"].get<unsigned long>());
	REQUIRE(intervals.size() == calls + 1);
	intervals.erase(intervals.begin()); // the first call, which started the device

	// the host did not wait for the kernels: it is back long before they are done
	CHECK(host_us < total_us / 2);
	double traced_us = 0;
	for (auto const &i : intervals)
	{
		CHECK(i.first <= i.second);
		traced_us += (double)(i.second - i.first);
	}
	// ... and the trace has their time: most of the time that the program waited, not the time of a launch
	CHECK(traced_us > 0.7 * total_us);
	// the kernels run one after the other in the stream (the times are on the clock of the host: a little room for the clocks)
	for (size_t i = 1; i < intervals.size(); ++i)
		CHECK(intervals[i].first + 100 >= intervals[i - 1].second);
}

// A MapOverlap uploads its wrap elements and a Reduce reads its result, both blocking, between the kernels of calls that nothing else waits for
TEST_CASE("calls between blocking transfers each have the time of their kernels")
{
	const size_t n = 1 << 22, rounds = 6;
	skepu::Vector<float> a(n, "a", 0.5f), b(n, "b"), c(n, "c");
	heavy_map.setBackend(skepu::BackendSpec{kBackend});
	blur.setBackend(skepu::BackendSpec{kBackend});
	sum.setBackend(skepu::BackendSpec{kBackend});
	heavy_map.setLabel("between_map");
	blur.setLabel("between_blur");
	blur.setOverlap(1);
	skepu::tracing::tracer().flush();

	for (size_t i = 0; i < rounds; ++i)
	{
		heavy_map(b, a);
		blur(c, b);
		sum(c);
	}

	skepu::tracing::tracer().flush();
	const char *file = std::getenv("SKEPU_TRACE_FILE");
	REQUIRE(file);
	std::ifstream in_file(file);
	nlohmann::json trace = nlohmann::json::parse(in_file);

	for (const char *label : {"between_map", "between_blur"})
	{
		std::vector<unsigned long> durations;
		for (auto const &e : trace["data"])
			if (e.value("type", "") == "skeleton_call" && e.value("label", "") == label)
				durations.push_back(e["end"].get<unsigned long>() - e["start"].get<unsigned long>());
		REQUIRE(durations.size() == rounds);
		durations.erase(durations.begin()); // the first call, which built and uploaded
		const unsigned long longest = *std::max_element(durations.begin(), durations.end());
		INFO(label << ": longest " << longest << " us, shortest " << *std::min_element(durations.begin(), durations.end()) << " us");
		CHECK(longest > 0);
		// the same kernel on the same data: no call is a small part of another
		for (unsigned long d : durations)
			CHECK(d * 4 > longest);
	}
}

#ifdef TIMING_OPENCL
// A download waits for the kernel before it: its copy is a short part of the host's call, at the end
TEST_CASE("a transfer has the time of its copy within the host's call")
{
	const size_t n = 1 << 22;
	skepu::Vector<float> a(n, "waited_in", 0.5f), b(n, "waited_out");
	heavy_map.setBackend(skepu::BackendSpec{kBackend});
	heavy_map.setLabel("waited_map");
	heavy_map(b, a);
	b.flush();
	heavy_map(b, a);
	b.flush();
	skepu::tracing::tracer().flush();

	const char *file = std::getenv("SKEPU_TRACE_FILE");
	REQUIRE(file);
	std::ifstream in_file(file);
	nlohmann::json trace = nlohmann::json::parse(in_file);

	nlohmann::json download, call;
	for (auto const &e : trace["data"])
	{
		if (e.value("type", "") == "transfer" && e.value("label", "") == "waited_out" && e.value("direction", "") == "device-to-host")
			download = e;
		if (e.value("type", "") == "skeleton_call" && e.value("label", "") == "waited_map")
			call = e;
	}
	REQUIRE(download.contains("copy_start"));
	REQUIRE(call.contains("end"));
	const long start = download["start"], end = download["end"], copy_start = download["copy_start"], copy_end = download["copy_end"],
		kernel_start = call["start"], kernel_end = call["end"];
	INFO("transfer " << start << " " << end << ", copy " << copy_start << " " << copy_end << ", kernel " << kernel_start << " " << kernel_end);
	CHECK(start <= copy_start);
	CHECK(copy_start <= copy_end);
	CHECK(copy_end <= end + 100);   // the times are on the clock of the host: a little room for the clocks
	CHECK(copy_start + 100 >= kernel_end);
	CHECK(copy_start - start > (kernel_end - kernel_start) / 2);   // most of the kernel was waited for
}

// On one device a MapOverlap makes no temporary for the edges, and a cyclic edge does not bring the input to the host
TEST_CASE("a MapOverlap transfers nothing of its own on one device")
{
	const size_t n = 1 << 16;
	skepu::Vector<float> ramp(n, "ramp"), device_out(n, "edges_out"), host_out(n);
	for (size_t i = 0; i < n; ++i)
		ramp(i) = (float)(i % 1000);
	blur.setLabel("edges_blur");
	blur.setOverlap(1);
	for (const skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic})
	{
		blur.setEdgeMode(edge);
		blur.setBackend(skepu::BackendSpec{"cpu"});
		blur(host_out, ramp);
		blur.setBackend(skepu::BackendSpec{kBackend});
		blur(device_out, ramp);
		device_out.flush();
		CHECK(device_out(0) == Approx(host_out(0)));
		CHECK(device_out(n - 1) == Approx(host_out(n - 1)));
	}
	skepu::tracing::tracer().flush();

	std::ifstream in_file(std::getenv("SKEPU_TRACE_FILE"));
	const nlohmann::json data = nlohmann::json::parse(in_file)["data"];
	size_t calls = 0, wraps = 0, downloads = 0;
	bool since = false;   // the events of this test: from the allocation of its input
	for (auto const &e : data)
	{
		if (e.value("type", "") == "allocation" && e.value("label", "") == "ramp")
			since = true;
		if (!since)
			continue;
		calls += e.value("type", "") == "skeleton_call" && e.value("label", "") == "edges_blur";
		wraps += e.value("label", "") == "Internal (overlap-wrap)";
		downloads += e.value("type", "") == "transfer" && e.value("direction", "") == "device-to-host" && e.value("label", "") == "ramp";
	}
	CHECK(calls == 4);
	CHECK(wraps == 0);
	CHECK(downloads == 0);
}

// A reduction of rows and then columns on a device, with enough rows, takes the results of the rows there again
TEST_CASE("the upload of the row results of a 2D reduction is traced")
{
	const size_t rows = 200, cols = 1000;
	skepu::Matrix<float> m(rows, cols, "reduced", 1.0f);
	sum2d.setBackend(skepu::BackendSpec{kBackend});
	sum2d.setLabel("sum_2d");
	skepu::tracing::tracer().flush();
	CHECK(sum2d(m) == Approx(rows * cols));
	skepu::tracing::tracer().flush();

	const char *file = std::getenv("SKEPU_TRACE_FILE");
	REQUIRE(file);
	std::ifstream in_file(file);
	nlohmann::json trace = nlohmann::json::parse(in_file);

	nlohmann::json upload, state;
	for (auto const &e : trace["data"])
		if (e.value("label", "") == "Internal (reduce-temp)" && e.value("type", "") == "transfer" && e.value("direction", "") == "host-to-device")
			upload = e;
	REQUIRE(upload.contains("buffer"));
	CHECK(upload["elements"] == rows);
	CHECK(upload.contains("copy_start"));
	for (auto const &e : trace["data"])
		if (e.value("type", "") == "device_state" && e.value("buffer", 0) == upload["buffer"].get<int>())
			state = e;
	CHECK(state.value("state", "") == "valid");
}
#endif

#if defined(TIMING_OPENCL) || defined(TIMING_METAL)
static nlohmann::json events_since(size_t first)
{
	skepu::tracing::tracer().flush();
	std::ifstream in_file(std::getenv("SKEPU_TRACE_FILE"));
	const nlohmann::json data = nlohmann::json::parse(in_file)["data"];
	return nlohmann::json(data.begin() + first, data.end());
}
#endif

#ifdef TIMING_METAL
TEST_CASE("the wait for a result is traced where it is a wait for all the kernels")
{
	skepu::Vector<float> in(1 << 16, "waited_in", 0.5f), out(1 << 16, "waited_out");
	light_map.setBackend(skepu::BackendSpec{kBackend});
	light_map.setLabel("waited_map");
	sum.setBackend(skepu::BackendSpec{kBackend});
	const size_t first = events_since(0).size();

	const float read_at_once = sum(in);   // a wait
	auto read_later = sum(in);
	light_map(out, in);
	CHECK((float)read_later == read_at_once);   // kernels since the call: no event
	auto one = sum(in), other = sum(in);
	CHECK((float)other == read_at_once);   // a wait
	CHECK((float)one == read_at_once);     // kernels since the call
	auto never_read = sum(in);

	const nlohmann::json events = events_since(first);
	std::vector<nlohmann::json> calls, waits;
	bool recorded = false;
	for (auto const &e : events)
		if (e["type"] == "skeleton_call")
			calls.push_back(e);
		else if (e["type"] == "synchronization")
			waits.push_back(e);
		else if (e["type"] == "scalar_value" && e["object_id"] == never_read.m_ids[0])
			recorded = e["value"] == read_at_once;
	CHECK(recorded);   // the value of a result that the program does not read is in the trace
	REQUIRE(calls.size() == 6);
	REQUIRE(waits.size() == 2);
	for (auto const &wait : waits)
	{
		CHECK(wait["cause"] == "result");
		CHECK(wait["backend"] == "Metal");
		CHECK(wait["device_index"] == 0);
	}
	CHECK(waits[0]["object_ids"] == calls[0]["outputs"]);
	CHECK(waits[1]["object_ids"] == calls[4]["outputs"]);
	CHECK(waits[1]["time"] >= calls[4]["start"]);
}
#endif

#ifdef TIMING_OPENCL
TEST_CASE("a synchronization is traced where the host waited for kernels, and only there")
{
	const size_t n = 1 << 16, rows = 200, cols = 100;
	skepu::Vector<float> in(n, "synced_in", 0.5f), out(n, "synced_out");
	skepu::Matrix<float> m(rows, cols, "synced_matrix", 1.0f);
	light_map.setBackend(skepu::BackendSpec{kBackend});
	light_map.setLabel("synced_map");
	sum.setBackend(skepu::BackendSpec{kBackend});
	sum2d.setBackend(skepu::BackendSpec{kBackend});
	skepu::backend::synchronize(); // the kernels of the tests before
	const size_t first = events_since(0).size();

	light_map(out, in);
	out.flush();          // a download that waits
	in.flush();           // no kernels since: nothing to wait for
	skepu::backend::synchronize();
	light_map(out, in);
	skepu::backend::synchronize(); // a wait without data
	light_map(out, in);
	const float read_at_once = sum(out);   // the wait for the result
	sum2d(m);                              // waits within the call, and one for the result
	auto read_later = sum(out);
	light_map(out, in);
	CHECK((float)read_later == read_at_once);   // kernels since the call: no event
	auto never_read = sum(out);
	skepu::backend::synchronize();

	const nlohmann::json events = events_since(first);
	std::vector<nlohmann::json> waits;
	std::vector<size_t> after_calls;
	for (size_t i = 0; i < events.size(); ++i)
		if (events[i]["type"] == "synchronization" && !events[i].value("internal", false))
		{
			waits.push_back(events[i]);
			if (events[i]["cause"] == "result")
			{
				size_t call = i;
				while (call > 0 && events[call]["type"] != "skeleton_call")
					--call;
				REQUIRE(events[call]["type"] == "skeleton_call");
				CHECK(events[i]["object_ids"] == events[call]["outputs"]);
				CHECK(events[i]["time"] >= events[call]["start"]);
				after_calls.push_back(i);
			}
		}
	REQUIRE(waits.size() == 5);
	CHECK(waits[4]["cause"] == "finish");
	// the value of a result that the program does not read is in the trace
	bool recorded = false;
	for (auto const &e : events)
		if (e["type"] == "scalar_value" && e["object_id"] == never_read.m_ids[0])
			recorded = e["value"] == read_at_once;
	CHECK(recorded);
	CHECK(waits[0]["cause"] == "download");
	CHECK(waits[0]["object_ids"] == nlohmann::json::array({out.getObjectID()}));
	CHECK(waits[1]["cause"] == "finish");
	CHECK(!waits[1].contains("object_ids"));
	CHECK(waits[2]["cause"] == "result");
	CHECK(waits[3]["cause"] == "result");
	CHECK(waits[3]["device_index"] == 0);

	bool within = false;
	for (auto const &e : events)
		if (e["type"] == "synchronization" && e.value("internal", false))
			within = true;
	CHECK(within);
}

TEST_CASE("an instance can build its kernels at its first call")
{
	skepu::Vector<float> in(1 << 10, "deferred_in", 0.5f), out(1 << 10, "deferred_out");
	deferred_map.setBackend(skepu::BackendSpec{kBackend});
	const size_t first = events_since(0).size();

	deferred_map(out, in);
	deferred_map(out, in);

	const nlohmann::json events = events_since(first);
	int instance = -1;
	for (auto const &e : events)
		if (e["type"] == "skeleton_call")
			instance = e["object_id"];
	size_t builds = 0;
	for (auto const &e : events_since(0))
		builds += e["type"] == "kernel_compile" && e.value("object_id", 0) == instance;
	size_t at_call = 0;
	for (auto const &e : events)
		at_call += e["type"] == "kernel_compile" && e.value("object_id", 0) == instance;
	CHECK(builds >= 1);          // one for each device
	CHECK(at_call == builds);    // none before the call
}

TEST_CASE("an upload that does not block has no synchronization at the copy")
{
	skepu::Vector<float> in(1 << 16, "unblocked_in", 0.5f), out(1 << 16, "unblocked_out");
	in.setNonblockingUpload(true);
	light_map.setBackend(skepu::BackendSpec{kBackend});
	skepu::backend::synchronize();
	const size_t first = events_since(0).size();

	light_map(out, in);
	light_map(out, in);

	bool copied = false;
	for (auto const &e : events_since(first))
	{
		copied = copied || (e["type"] == "transfer" && e["label"] == "unblocked_in");
		CHECK(!(e["type"] == "synchronization" && e["cause"] == "upload"));
	}
	CHECK(copied);
}
#endif

// Many calls before the trace is written: what the devices keep for the times has a limit, and the times are still right
TEST_CASE("the timers that are not resolved are limited")
{
	const size_t n = 1 << 16, calls = 300, limit = 8;
	skepu::tracing::maxPendingDeviceTimers() = limit;
	skepu::Vector<float> in(n, "in", 0.5f), out(n, "out");
	light_map.setBackend(skepu::BackendSpec{kBackend});
	light_map.setLabel("light_map");
	skepu::tracing::tracer().flush();

	size_t most = 0;
	for (size_t i = 0; i < calls; ++i)
	{
		light_map(out, in);
		most = std::max(most, skepu::tracing::pendingDeviceTimers());
	}
	out.flush();
	CHECK(most <= limit);

	skepu::tracing::tracer().flush();
	CHECK(skepu::tracing::pendingDeviceTimers() == 0);
	const char *file = std::getenv("SKEPU_TRACE_FILE");
	REQUIRE(file);
	std::ifstream in_file(file);
	nlohmann::json trace = nlohmann::json::parse(in_file);
	size_t found = 0;
	unsigned long previous_end = 0;
	for (auto const &e : trace["data"])
		if (e.value("type", "") == "skeleton_call" && e.value("label", "") == "light_map")
		{
			++found;
			const unsigned long start = e["start"].get<unsigned long>(), end = e["end"].get<unsigned long>();
			CHECK(start <= end);
			CHECK(start + 100 >= previous_end);
			previous_end = end;
		}
	CHECK(found == calls);
}
