#include "../../external/catch2/catch.hpp"

#include <skepu>

int uf(int a, int b)
{
	return a * b;
}

auto skel = skepu::Map<2>(uf);

TEST_CASE("BackendSpec options")
{
	const size_t size{100};
	skepu::BackendSpec spec{skepu::Backend::Type::OpenMP};

	skepu::Vector<int> v1(size), v2(size, 3), v3(size);
	for (size_t i = 0; i < size; ++i)
		v1(i) = int(i);

	auto run = [&]
	{
		for (size_t i = 0; i < size; ++i)
			v3(i) = -1;
		skel(v3, v1, v2);
		v3.flush();
		for (size_t i = 0; i < size; ++i)
			CHECK(v3(i) == 3 * int(i));
	};

	SECTION("global spec")
	{
		skepu::setGlobalBackendSpec(spec);
		run();

		skepu::restoreDefaultGlobalBackendSpec();
		run();
	}

	SECTION("instance spec")
	{
		for (auto mode : {skepu::Backend::Scheduling::Static, skepu::Backend::Scheduling::Dynamic,
			skepu::Backend::Scheduling::Guided, skepu::Backend::Scheduling::Auto})
		{
			spec.setSchedulingMode(mode);
			CHECK(spec.schedulingMode() == mode);
			skel.setBackend(spec);
			run();
		}

		spec.setSchedulingMode(skepu::Backend::Scheduling::Static);
		spec.setCPUChunkSize(8);
		CHECK(spec.CPUChunkSize() == 8);
		skel.setBackend(spec);
		run();
	}
}
