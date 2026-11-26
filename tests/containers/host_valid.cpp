// isHostValid(): a check of whether a device holds newer data than the host copy; it copies nothing.
#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>

namespace host_valid_part
{
int inc(int a) { return a + 1; }

auto increment = skepu::Map<1>(inc);

static bool device_backend()
{
	const auto type = skepu::internalGlobalBackendSpecAccessor().type();
	return type == skepu::Backend::Type::OpenCL || type == skepu::Backend::Type::CUDA;
}

TEST_CASE("host_valid: a skeleton that wrote a container on a device leaves the host copy stale until it is fetched")
{
	skepu::Vector<int> v(100, 1), r(100, 0);
	skepu::Matrix<int> m(10, 10, 1), mr(10, 10, 0);

	REQUIRE(v.isHostValid());
	REQUIRE(m.isHostValid());

	increment(r, v);
	increment(mr, m);

	// the input was only read
	REQUIRE(v.isHostValid());
	REQUIRE(m.isHostValid());
	if (device_backend())
	{
		REQUIRE(!r.isHostValid());
		REQUIRE(!mr.isHostValid());
	}

	r.updateHost();
	mr.updateHost();
	REQUIRE(r.isHostValid());
	REQUIRE(mr.isHostValid());
	REQUIRE(r(0) == 2);
	REQUIRE(mr(9, 9) == 2);
}

TEST_CASE("host_valid: at() of a tensor fetches what a skeleton wrote, and a write through it is seen by the next call")
{
	skepu::Tensor3<int> a3(3, 4, 5), r3(3, 4, 5);
	skepu::Tensor4<int> a4(2, 3, 4, 5), r4(2, 3, 4, 5);
	increment(r3, a3);
	increment(r4, a4);

	CHECK((int)r3.at(2, 3, 4) == 1);
	CHECK((int)r4.at(1, 2, 3, 4) == 1);
	// the form with one index stays
	CHECK((int)r3.at(59) == 1);
	CHECK((int)r4.at(119) == 1);

	r3.at(1, 2, 3) = 10;
	r4.at(1, 2, 3, 4) = 20;
	increment(a3, r3);
	increment(a4, r4);
	auto const &c3 = a3;
	auto const &c4 = a4;
	CHECK(c3.at(1, 2, 3) == 11);
	CHECK(c4.at(1, 2, 3, 4) == 21);
	CHECK(c3.at(0, 0, 0) == 2);
}
}
