// Selects the backend of a test program that has several: SKEPU_TEST_BACKEND is its name, set by the test registration (CMake/SkePUTests.cmake).
// The skeletons must then run on it, unless SKEPU_TEST_MIXED is set.
#include <skepu>

#include <cstdlib>
#include <string>

namespace
{
	struct SelectBackend
	{
		SelectBackend()
		{
			const char *name = std::getenv("SKEPU_TEST_BACKEND");
			if (!name || !*name)
				return;

			skepu::BackendSpec spec{std::string(name)};
			if (spec.type() == skepu::Backend::Type::OpenMP || spec.type() == skepu::Backend::Type::Hybrid)
				spec.setCPUThreads(8);
			skepu::setGlobalBackendSpec(spec);

			if (!std::getenv("SKEPU_TEST_MIXED"))
				skepu::testExpectedBackend() = spec.type();
		}
	} selectBackend;
}
