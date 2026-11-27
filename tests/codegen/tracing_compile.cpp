// The builds of the OpenCL and Metal kernels are events in the trace (see tracing_compile in CMakeLists.txt): "kernel_compile", with the id and the label of the
// skeleton instance that the kernel is of (the id is the one of its calls, and the label is the name that the instance gets after it is made), the
// device, the time, and whether the build worked. The kernels of the library (the transpose of a matrix) have no instance.
#include "../../external/catch2/catch.hpp"
#include "../../external/nlohmann/json.hpp"

#include <fstream>
#include <skepu>
#include <skepu-lib/util.hpp>

namespace
{
	using json = nlohmann::json;

	json load_trace()
	{
		SKEPU_TRACE_FLUSH();
		std::ifstream file(std::getenv("SKEPU_TRACE_FILE"));
		REQUIRE(file.good());
		json trace = json::parse(file);
		return trace.is_object() ? trace["data"] : trace;
	}

	json first_of(json const& trace, std::string const& type, std::string const& label)
	{
		for (auto const& e : trace)
			if (e["type"] == type && e["label"] == label)
				return e;
		FAIL("no " << type << " " << label);
		return json();
	}

	int twice(int x) { return 2 * x; }
	int smooth(skepu::Region1D<int> r) { return r(-1) + r(0) + r(1); }

#ifdef TRACED_METAL
	const char *kBackend = "Metal";
#else
	const char *kBackend = "OpenCL";
#endif
}

TEST_CASE("The build of a kernel is an event of its skeleton instance")
{
	skepu::Vector<int> numbers(8);
	for (int i = 0; i < 8; ++i) numbers[i] = i;
	auto scale_by_two = skepu::Map<1>(twice);
	auto add_up = skepu::Reduce(skepu::util::add<int>);

	skepu::Vector<int> doubled(8);
	scale_by_two(doubled, numbers);
	const int total = add_up(doubled);
	REQUIRE(total == 56);

	const json trace = load_trace();
	for (std::string label : {"scale_by_two", "add_up"})
	{
		const json compile = first_of(trace, "kernel_compile", label);
		const json call = first_of(trace, "skeleton_call", label);
		INFO(label);
		REQUIRE(compile["object_id"] == call["object_id"]);
		REQUIRE(compile["backend"] == kBackend);
		REQUIRE(compile["ok"] == true);
		REQUIRE(compile["device"].get<std::string>().size() > 0);
		REQUIRE(compile["source_bytes"].get<size_t>() > 0);
		REQUIRE(compile["start"].get<unsigned long>() <= compile["end"].get<unsigned long>());
		// the kernel is built before the instance is called
		REQUIRE(compile["end"].get<unsigned long>() <= call["start"].get<unsigned long>());
		REQUIRE_FALSE(compile.contains("error"));
	}
}

// The initialization of Metal is an event before the first build. A MapOverlap kernel is built for each overlap, with the constants in the options of the
// build.
TEST_CASE("Metal: the initialization, and a build for each overlap")
{
	// the precompiler parses without the macros of the build, so the skeleton is not under an #ifdef
	if (std::string(kBackend) != "Metal")
		return;
	skepu::Vector<int> in(40, 1), out(36);
	auto smoothing = skepu::MapOverlap(smooth);
	smoothing.setBackend(skepu::BackendSpec{"metal"});
	smoothing.setEdgeMode(skepu::Edge::None);
	smoothing.setOverlap(1);
	skepu::Vector<int> out38(38);
	smoothing(out38, in);
	smoothing(out38, in);
	smoothing.setOverlap(2);
	smoothing(out, in);
	smoothing(out, in);

	const json trace = load_trace();
	std::vector<std::string> options;
	unsigned long first_build = ~0ul;
	for (auto const& e : trace)
		if (e["type"] == "kernel_compile" && e["label"] == "smoothing")
		{
			options.push_back(e["options"]);
			first_build = std::min(first_build, e["start"].get<unsigned long>());
		}
	REQUIRE(options.size() == 2); // the second call of each overlap uses the first build
	CHECK(options[0] != options[1]);
	CHECK(options[0].find("overlap=1") != std::string::npos);
	CHECK(options[1].find("overlap=2") != std::string::npos);

	const json init = first_of(trace, "external", "Metal initialization");
	CHECK(init["end"].get<unsigned long>() <= first_build);
}

TEST_CASE("A specialized kernel is a build of the instance that launches it")
{
	skepu::Vector<int> numbers(24, 1), doubled(24), more(40, 1), more_doubled(40);
	auto specialized_twice = skepu::Map<1>(twice);
	auto sharing_twice = skepu::Map<1>(twice);   // the same kernel as the instance above
	specialized_twice.setBackend(skepu::BackendSpec{kBackend});
	sharing_twice.setBackend(skepu::BackendSpec{kBackend});
	{
		skepu::KernelSpecialization specialization;
		specialized_twice(doubled, numbers);
		specialized_twice(doubled, numbers);
		sharing_twice(more_doubled, more);
	}

	const json trace = load_trace();
	for (std::string label : {"specialized_twice", "sharing_twice"})
	{
		INFO(label);
		const json call = first_of(trace, "skeleton_call", label);
		std::vector<json> builds;
		for (auto const& e : trace)
			if (e["type"] == "kernel_compile" && e["label"] == label && e.value("qualifier", "").rfind("specialized ", 0) == 0)
				builds.push_back(e);
		REQUIRE(!builds.empty()); // one for each device
		for (auto const& build : builds)
		{
			CHECK(build["object_id"] == call["object_id"]);
			CHECK(build["backend"] == kBackend);
			CHECK(build["ok"] == true);
			CHECK(build["options"].get<std::string>().size() > 0);
		}
	}
}
