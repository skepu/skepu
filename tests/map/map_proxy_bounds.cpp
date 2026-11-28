#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// A slice, a MatRow or a MatCol of a Map is selected by the index of the output element: a container with too few slices, rows or columns is refused where the call is
// made (impl/proxy_bounds.hpp), not read outside its memory.

float row_pick(skepu::Index2D o, skepu::Slice1D<float> row) { return row(o.col); }
float with_row(float x, skepu::MatRow<float> r) { return x + r[0]; }
float with_col(float x, skepu::MatCol<float> c) { return x + c[0]; }

auto row_pick_map = skepu::Map<0>(row_pick);
auto with_row_map = skepu::Map<1>(with_row);
auto with_col_map = skepu::Map<1>(with_col);

TEST_CASE("Map refuses a slice argument that has fewer slices than the output has rows")
{
	skepu::Matrix<float> out(4, 5), few(3, 5), enough(4, 5), more(6, 5);
	REQUIRE_THROWS_WITH(row_pick_map(out, few), Catch::Contains("a slice argument has 3 slices along its leading axes"));
	CHECK_NOTHROW(row_pick_map(out, enough));
	CHECK_NOTHROW(row_pick_map(out, more));
}

TEST_CASE("Map refuses a MatRow with fewer rows than the output has elements, and a MatCol with fewer columns")
{
	skepu::Vector<float> in(6), out(6);
	skepu::Matrix<float> few_rows(4, 8), enough_rows(6, 2), few_cols(8, 4), enough_cols(2, 6);
	REQUIRE_THROWS_WITH(with_row_map(out, in, few_rows), Catch::Contains("a MatRow argument has 4 rows"));
	CHECK_NOTHROW(with_row_map(out, in, enough_rows));
	REQUIRE_THROWS_WITH(with_col_map(out, in, few_cols), Catch::Contains("a MatCol argument has 4 columns"));
	CHECK_NOTHROW(with_col_map(out, in, enough_cols));
}
