#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// A MatRow of a MapReduce is selected by the element of the reduction: a matrix with fewer rows than the reduction has elements is refused where the call is made
// (impl/proxy_bounds.hpp), not read outside its memory.

float weighted(float a, skepu::MatRow<float> r) { return a * r[0]; }
float add(float a, float b) { return a + b; }

float at(skepu::Index2D i, skepu::MatRow<float> r) { return r[i.col]; }

auto weighted_sum = skepu::MapReduce<1>(weighted, add);
auto indexed_sum = skepu::MapReduce<0>(at, add);

TEST_CASE("MapReduce refuses a MatRow with fewer rows than the reduction has elements")
{
	skepu::Vector<float> in(6);
	skepu::Matrix<float> few(4, 3), enough(6, 3), more(9, 3);
	for (size_t i = 0; i < in.size(); ++i) in(i) = 1;
	REQUIRE_THROWS_WITH(weighted_sum(in, few), Catch::Contains("a MatRow argument has 4 rows"));
	CHECK_NOTHROW(weighted_sum(in, enough));
	CHECK_NOTHROW(weighted_sum(in, more));
}

TEST_CASE("MapReduce without element-wise containers selects a MatRow by the row of a two-dimensional index")
{
	skepu::Matrix<float> few(5, 4, 1), enough(6, 4, 1);
	indexed_sum.setDefaultSize(6, 4);
	REQUIRE_THROWS_WITH(indexed_sum(few), Catch::Contains("a MatRow argument has 5 rows"));
	CHECK((float)indexed_sum(enough) == 24.f);
}
