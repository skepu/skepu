#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// A MatRow of a MapPairs or a MapPairsReduce is the row of the pair, a MatCol its column. A matrix may have more rows or columns than the pairs; one with fewer is
// refused where the call is made.

int pick(int v, int h, skepu::MatRow<int> r, skepu::MatCol<int> c) { return v * r(1) + h * c(2); }
int add(int a, int b) { return a + b; }

auto pairs = skepu::MapPairs<1, 1>(pick);
auto reduced = skepu::MapPairsReduce<1, 1>(pick, add);

TEST_CASE("MapPairs and MapPairsReduce give each pair its MatRow and MatCol")
{
	const size_t rows = 37, cols = 53;
	skepu::Vector<int> v(rows), h(cols), by_row(rows), by_col(cols);
	skepu::Matrix<int> rs(rows + 3, 4), cs(5, cols + 2), out(rows, cols);
	for (size_t i = 0; i < rows; ++i) v(i) = (int)(i % 7);
	for (size_t j = 0; j < cols; ++j) h(j) = (int)(j % 5);
	for (size_t i = 0; i < rs.total_rows(); ++i)
		for (size_t j = 0; j < rs.total_cols(); ++j) rs(i, j) = (int)((i + j) % 11);
	for (size_t i = 0; i < cs.total_rows(); ++i)
		for (size_t j = 0; j < cs.total_cols(); ++j) cs(i, j) = (int)((i + 3 * j) % 13);
	auto expected = [&](size_t i, size_t j) { return (int)(i % 7) * (int)((i + 1) % 11) + (int)(j % 5) * (int)((2 + 3 * j) % 13); };

	pairs(out, v, h, rs, cs);
	out.updateHost();
	size_t wrong = 0;
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			wrong += out(i, j) != expected(i, j);
	CHECK(wrong == 0);

	reduced.setReduceMode(skepu::ReduceMode::RowWise);
	reduced(by_row, v, h, rs, cs);
	by_row.updateHost();
	wrong = 0;
	for (size_t i = 0; i < rows; ++i)
	{
		int sum = 0;
		for (size_t j = 0; j < cols; ++j) sum += expected(i, j);
		wrong += by_row(i) != sum;
	}
	CHECK(wrong == 0);

	reduced.setReduceMode(skepu::ReduceMode::ColWise);
	reduced(by_col, v, h, rs, cs);
	by_col.updateHost();
	wrong = 0;
	for (size_t j = 0; j < cols; ++j)
	{
		int sum = 0;
		for (size_t i = 0; i < rows; ++i) sum += expected(i, j);
		wrong += by_col(j) != sum;
	}
	CHECK(wrong == 0);
}

TEST_CASE("MapPairs and MapPairsReduce refuse a MatRow with too few rows and a MatCol with too few columns")
{
	skepu::Vector<int> v(6, 1), h(8, 1), by_row(6);
	skepu::Matrix<int> out(6, 8), few_rows(5, 4, 1), rows(6, 4, 1), few_cols(5, 7, 1), cols(5, 8, 1);
	reduced.setReduceMode(skepu::ReduceMode::RowWise);
	REQUIRE_THROWS_WITH(pairs(out, v, h, few_rows, cols), Catch::Contains("a MatRow argument has 5 rows"));
	REQUIRE_THROWS_WITH(pairs(out, v, h, rows, few_cols), Catch::Contains("a MatCol argument has 7 columns"));
	REQUIRE_THROWS_WITH(reduced(by_row, v, h, few_rows, cols), Catch::Contains("a MatRow argument has 5 rows"));
	REQUIRE_THROWS_WITH(reduced(by_row, v, h, rows, few_cols), Catch::Contains("a MatCol argument has 7 columns"));
	CHECK_NOTHROW(pairs(out, v, h, rows, cols));
	CHECK_NOTHROW(reduced(by_row, v, h, rows, cols));
}
