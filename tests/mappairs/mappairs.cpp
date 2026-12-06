#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/io.hpp>
#include <skepu-lib/util.hpp>
#include <iostream>
#include <test_helper_automatic_setup.hpp>

// ======== pairs ========
namespace pairs
{
int uf1(int a, int b)
{
	return a * b;
}

auto pairs = skepu::MapPairs(uf1);

TEST_CASE("pairs: MapPairs fundamentals 1", "[skip-hybrid]")
{
	const size_t Vsize{64};
	const size_t Hsize{10};

	skepu::Vector<int> v1(Vsize, 3), h1(Hsize, 7);

	skepu::external([&]()
	{
		for(size_t i = 0; i < Vsize; ++i) v1(i) = i+1;
		for(size_t i = 0; i < Hsize; ++i) h1(i) = (i+1)*10;
	}, skepu::write(v1, h1));

	skepu::Matrix<int> res(Vsize, Hsize);

	pairs(res, v1, h1);
	skepu::external(skepu::read(res), [&]
	{
		for (size_t i = 0; i < Vsize; ++i)
			for (size_t j = 0; j < Hsize; ++j)
				CHECK(res(i, j) == int((i+1) * (j+1) * 10));
	});

}

int uf2(skepu::Index2D i, int ve1, int ve2, int ve3, int he1, int he2, skepu::Vec<int> test, int u1, int u2)
{
	return i.row + i.col + u1;
}

auto pairs2 = skepu::MapPairs<3, 2>(uf2);

TEST_CASE("pairs: MapPairs fundamentals 2")
{
	const size_t Vsize{64};
	const size_t Hsize{10};

	skepu::Vector<int> v1(Vsize), v2(Vsize), v3(Vsize);
	skepu::Vector<int> h1(Hsize), h2(Hsize);
	skepu::Vector<int> testarg(10);
	skepu::Matrix<int> res(Vsize, Hsize);

	pairs2(res, v1, v2, v3, h1, h2, testarg, 10, 2);

	res.flush();
	for (size_t i = 0; i < Vsize; ++i)
		for (size_t j = 0; j < Hsize; ++j)
			CHECK(res(i, j) == int(i + j) + 10);
}

int uf3(skepu::Index2D i, int u)
{
	return i.row + i.col + u;
}

auto pairs3 = skepu::MapPairs<0, 0>(uf3);

TEST_CASE("pairs: MapPairs fundamentals 3")
{
	const size_t Vsize{64};
	const size_t Hsize{10};

	skepu::Matrix<int> res(Vsize, Hsize);

	pairs3(res, 2);

	res.flush();
	for (size_t i = 0; i < Vsize; ++i)
		for (size_t j = 0; j < Hsize; ++j)
			CHECK(res(i, j) == int(i + j) + 2);
}
}

// ======== tuple ========
namespace tuple
{
skepu::multiple<int, float> uf(int a, int b)
{
	return skepu::ret(a * b, (float)a / b);
}

auto pairs = skepu::MapPairs(uf);

TEST_CASE("tuple: Test 1", "[skip-hybrid]")
{
	const size_t Vsize{100};
	const size_t Hsize{100};

	skepu::Vector<int> v1(Vsize, 3), h1(Hsize, 7);

	for (size_t i = 0; i < Vsize; ++i) v1(i) = i+1;
	for (size_t i = 0; i < Hsize; ++i) h1(i) = (i+1)*10;

	skepu::Matrix<int> resA(Vsize, Hsize);
	skepu::Matrix<float> resB(Vsize, Hsize);

	pairs(resA, resB, v1, h1);

	resA.flush();
	resB.flush();
	for (size_t i = 0; i < Vsize; ++i)
		for (size_t j = 0; j < Hsize; ++j)
		{
			const int a = int(i + 1), b = int((j + 1) * 10);
			CHECK(resA(i, j) == a * b);
			CHECK(resB(i, j) == Approx((float)a / b));
		}
}

skepu::multiple<int, int, float>
uf2(skepu::Index2D i, int ve1, int ve2, int ve3, int he1, int he2, skepu::Vec<int> test, int u1, int u2)
{
	return skepu::ret(i.row, i.col, ve1 + ve2 + ve3 + he1 + he2 + test.data[0] + u1 + u2);
}

auto pairs2 = skepu::MapPairs<3, 2>(uf2);

TEST_CASE("tuple: Test 2", "[skip-hybrid]")
{
	const size_t Vsize{100};
	const size_t Hsize{100};

	skepu::Vector<int> v1(Vsize, 1), v2(Vsize, 2), v3(Vsize, 3);
	skepu::Vector<int> h1(Hsize, 4), h2(Hsize, 5);
	skepu::Vector<int> testarg(10, 6);
	skepu::Matrix<int> resA(Vsize, Hsize);
	skepu::Matrix<int> resB(Vsize, Hsize);
	skepu::Matrix<float> resC(Vsize, Hsize);

	pairs2(resA, resB, resC, v1, v2, v3, h1, h2, testarg, 10, 2);

	resA.flush();
	resB.flush();
	resC.flush();
	for (size_t i = 0; i < Vsize; ++i)
		for (size_t j = 0; j < Hsize; ++j)
		{
			CHECK(resA(i, j) == int(i));
			CHECK(resB(i, j) == int(j));
			CHECK(resC(i, j) == float(1 + 2 + 3 + 4 + 5 + 6 + 10 + 2));
		}
}

skepu::multiple<int> uf3(skepu::Index2D i, int u)
{
	return skepu::ret(i.row + i.col + u);
}

auto pairs3 = skepu::MapPairs<0, 0>(uf3);

TEST_CASE("tuple: Test 3")
{
	const size_t Vsize{100};
	const size_t Hsize{100};
	
	skepu::Matrix<int> res(Vsize, Hsize);

	pairs3(res, 2);

	res.flush();
	for (size_t i = 0; i < Vsize; ++i)
		for (size_t j = 0; j < Hsize; ++j)
			CHECK(res(i, j) == int(i + j) + 2);
}
}

// ======== in_place ========
namespace in_place
{
// MapPairs in place mode adds the result to the old value of the output element
// (sequential, CPU, OpenMP, OpenCL and CUDA backends).
float product_f(float x, float y)
{
	return x * y;
}

auto outer_product = skepu::MapPairs<1, 1>(product_f);

TEST_CASE("in_place: MapPairs in place", "[skip-hybrid]")
{
	const size_t m{4}, n{3};
	skepu::Vector<float> x(m), y(n);
	skepu::Matrix<float> a(m, n);
	for (size_t i = 0; i < m; ++i) x[i] = i + 1;
	for (size_t j = 0; j < n; ++j) y[j] = 10 * (j + 1);
	for (size_t i = 0; i < m * n; ++i) a[i] = 100;

	outer_product.setInPlace(true);
	outer_product(a, x, y);
	a.updateHost();
	for (size_t i = 0; i < m; ++i)
		for (size_t j = 0; j < n; ++j)
			REQUIRE(a(i, j) == 100 + (i + 1) * 10 * (j + 1));

	outer_product.setInPlace(false);
	outer_product(a, x, y);
	a.updateHost();
	for (size_t i = 0; i < m; ++i)
		for (size_t j = 0; j < n; ++j)
			REQUIRE(a(i, j) == (i + 1) * 10 * (j + 1));
}
}

// ======== proxy ========
namespace proxy
{
// A MatRow of a MapPairs or a MapPairsReduce is the row of the pair, a MatCol its column. A matrix may have more rows or columns than the pairs; one with fewer is
// refused where the call is made.

int pick(int v, int h, skepu::MatRow<int> r, skepu::MatCol<int> c) { return v * r(1) + h * c(2); }
int add(int a, int b) { return a + b; }

auto pairs = skepu::MapPairs<1, 1>(pick);
auto reduced = skepu::MapPairsReduce<1, 1>(pick, add);

TEST_CASE("proxy: MapPairs and MapPairsReduce give each pair its MatRow and MatCol")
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

TEST_CASE("proxy: MapPairs and MapPairsReduce refuse a MatRow with too few rows and a MatCol with too few columns")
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
}

// ======== reduce ========
namespace reduce
{

// ======== mappairsreduce ========

namespace mappairsreduce_part
{
int uf1(skepu::Index2D testidx, int a, int b)
{
	return a * b;   
}

int sumd(int lhs, int rhs)
{
	return lhs + rhs;
}

int uf2(skepu::Index2D i, skepu::Vec<int> test, int u)
{
	return i.row + i.col + u;
}

auto pairs = skepu::MapPairsReduce(uf1, sumd);
auto pairs4 = skepu::MapPairsReduce<0, 0>(uf2, sumd);

TEST_CASE("reduce: mappairsreduce: MapPairsReduce fundamentals")
{
	const size_t Vsize{76};
	const size_t Hsize{65};
	
	skepu::Vector<int> v1(Vsize, 3), h1(Hsize, 7);
	skepu::Vector<int> resV(Vsize), resH(Hsize);

	skepu::external([&]
	{
		for (size_t i = 0; i < Vsize; ++i) v1(i) = i+1;
		for (size_t i = 0; i < Hsize; ++i) h1(i) = (i+1)*10;
	}, skepu::write(v1, h1));

	pairs.setReduceMode(skepu::ReduceMode::RowWise);
	pairs(resV, v1, h1);
	skepu::external(skepu::read(resV), [&]
	{
		for (size_t i = 0; i < Vsize; ++i)
		{
			int res = 0;
			for (size_t j = 0; j < Hsize; ++j)
				res += (i+1) * (j+1) * 10;
			CHECK(resV(i) == res);
		}
	});

	pairs.setReduceMode(skepu::ReduceMode::ColWise);
	pairs(resH, v1, h1);
	skepu::external(skepu::read(resH), [&]
	{
		for (size_t j = 0; j < Hsize; ++j)
		{
			INFO("pairs, j=" + std::to_string(j));
			int res = 0;
			for (size_t i = 0; i < Vsize; ++i)
				res += (i+1) * (j+1) * 10;
			CHECK(resH(j) == res);
		}
	});
	
	{
		pairs4.setDefaultSize(Vsize, Hsize);

		pairs4.setReduceMode(skepu::ReduceMode::RowWise);
		pairs4(resV, v1, 0);
		skepu::external(skepu::read(resV), [&]
		{
			for (size_t i = 0; i < Vsize; ++i)
			{
				int res = 0;
				for (size_t j = 0; j < Hsize; ++j)
					res += i + j;
				CHECK(resV(i) == res);
			}
		});
		
		pairs4.setReduceMode(skepu::ReduceMode::ColWise);
		pairs4(resH, v1, 0);
		skepu::external(skepu::read(resH), [&]
		{
			for (size_t j = 0; j < Hsize; ++j)
			{
				INFO("pairs4, j=" + std::to_string(j));
				int res = 0;
				for (size_t i = 0; i < Vsize; ++i)
					res += i + j;
				CHECK(resH(j) == res);
			}
		});
	}
}
}

// ======== mpr_multi_return ========

namespace mpr_multi_return_part
{
skepu::multiple<int, int> uf_multi(int a, int b)
{
	return skepu::ret(a * b, a + b);
}

skepu::multiple<int, int> uf4_multi(skepu::Index2D i, skepu::Vec<int> test, int u)
{
	return skepu::ret(i.row + i.col + u, test(0));
}

auto pairs = skepu::MapPairsReduce(uf_multi, skepu::util::add<int>);
auto pairs4 = skepu::MapPairsReduce<0, 0>(uf4_multi, skepu::util::add<int>);

TEST_CASE("reduce: mpr_multi_return: MapPairsReduce with variadic return")
{
	const size_t Vsize{100};
	const size_t Hsize{100};

	skepu::Vector<int> v1(Vsize, 3), h1(Hsize, 7);
	skepu::Vector<int> resV1(Vsize), resV2(Vsize), resH1(Hsize), resH2(Hsize);

	for (size_t i = 0; i < Vsize; ++i) v1(i) = i+1;
	for (size_t i = 0; i < Hsize; ++i) h1(i) = (i+1)*10;

	// Column-wise: one result for each element of h1, from all the elements of v1
	pairs.setReduceMode(skepu::ReduceMode::ColWise);
	pairs(resH1, resH2, v1, h1);

	skepu::external(
		skepu::read(resH1, resH2),
		[&]{
			for (size_t j = 0; j < Hsize; ++j)
			{
				int sumProduct{0}, sumSum{0};
				for (size_t i = 0; i < Vsize; ++i)
				{
					sumProduct += v1(i) * h1(j);
					sumSum += v1(i) + h1(j);
				}
				CHECK(resH1(j) == sumProduct);
				CHECK(resH2(j) == sumSum);
			}
		});

	// Row-wise: one result for each element of v1, from all the elements of h1
	pairs.setReduceMode(skepu::ReduceMode::RowWise);
	pairs(resV1, resV2, v1, h1);

	skepu::external(
		skepu::read(resV1, resV2),
		[&]{
			for (size_t i = 0; i < Vsize; ++i)
			{
				int sumProduct{0}, sumSum{0};
				for (size_t j = 0; j < Hsize; ++j)
				{
					sumProduct += v1(i) * h1(j);
					sumSum += v1(i) + h1(j);
				}
				CHECK(resV1(i) == sumProduct);
				CHECK(resV2(i) == sumSum);
			}
		});

	// Test implicit dimensions: the index of the pair and a random access argument
	{
		pairs4.setDefaultSize(Vsize, Hsize);
		pairs4.setReduceMode(skepu::ReduceMode::ColWise);
		pairs4(resH1, resH2, v1, 0);

		skepu::external(
			skepu::read(resH1, resH2),
			[&]{
				for (size_t j = 0; j < Hsize; ++j)
				{
					int sumIndex{0};
					for (size_t i = 0; i < Vsize; ++i)
						sumIndex += i + j + 0;
					CHECK(resH1(j) == sumIndex);
					CHECK(resH2(j) == (int)Vsize * v1(0));
				}
			});

		pairs4.setReduceMode(skepu::ReduceMode::RowWise);
		pairs4(resV1, resV2, v1, 0);

		skepu::external(
			skepu::read(resV1, resV2),
			[&]{
				for (size_t i = 0; i < Vsize; ++i)
				{
					int sumIndex{0};
					for (size_t j = 0; j < Hsize; ++j)
						sumIndex += i + j + 0;
					CHECK(resV1(i) == sumIndex);
					CHECK(resV2(i) == (int)Hsize * v1(0));
				}
			});
	}
}
}

// ======== mpr_start_value ========

namespace mpr_start_value_part
{
int product(int a, int b) { return a * b; }
int larger(int a, int b) { return a > b ? a : b; }
float addf(float a, float b) { return a + b; }
skepu::multiple<int, float> two_products(int a, int b) { return skepu::ret(a * b, (float)(a + b)); }

auto sums = skepu::MapPairsReduce(product, skepu::util::add<int>);
auto highest = skepu::MapPairsReduce(product, larger);
auto float_sums = skepu::MapPairsReduce(product, addf);   // the reduction has a type of its own
auto both = skepu::MapPairsReduce(two_products, addf);

// more rows than a hybrid call gives to one side
const size_t Vsize{500}, Hsize{70};

TEST_CASE("reduce: mpr_start_value: each result takes the start value, in both modes")
{
	skepu::Vector<int> v(Vsize, 2), h(Hsize, 3), rows(Vsize), cols(Hsize);

	sums.setStartValue(1000);
	sums.setReduceMode(skepu::ReduceMode::RowWise);
	sums(rows, v, h);
	sums.setReduceMode(skepu::ReduceMode::ColWise);
	sums(cols, v, h);
	rows.flush();
	cols.flush();

	for (size_t i = 0; i < Vsize; ++i) CHECK(rows(i) == 1000 + 6 * (int)Hsize);
	for (size_t j = 0; j < Hsize; ++j) CHECK(cols(j) == 1000 + 6 * (int)Vsize);
}

TEST_CASE("reduce: mpr_start_value: the start value is zero if it is not set")
{
	skepu::Vector<int> v(Vsize, -1), h(Hsize, 1), rows(Vsize, 5);
	highest(rows, v, h);
	rows.flush();
	for (size_t i = 0; i < Vsize; ++i) CHECK(rows(i) == 0);
}

TEST_CASE("reduce: mpr_start_value: a reduction with a type other than that of the result")
{
	skepu::Vector<int> v(Vsize, 2), h(Hsize, 3), rows(Vsize);
	float_sums.setStartValue(10.f);
	float_sums(rows, v, h);
	rows.flush();
	for (size_t i = 0; i < Vsize; ++i) CHECK(rows(i) == 10 + 6 * (int)Hsize);
}

TEST_CASE("reduce: mpr_start_value: several results have a start value each")
{
	skepu::Vector<int> v(Vsize, 2), h(Hsize, 3), products(Vsize);
	skepu::Vector<float> totals(Vsize);

	both.setStartValue(skepu::multiple<int, float>(1000, 0.5f));
	both(products, totals, v, h);
	products.flush();
	totals.flush();
	for (size_t i = 0; i < Vsize; ++i)
	{
		CHECK(products(i) == 1000 + 6 * (int)Hsize);
		CHECK(totals(i) == 0.5f + 5 * Hsize);
	}

	both.setStartValue({2000, 7});
	both.setReduceMode(skepu::ReduceMode::ColWise);
	skepu::Vector<int> column_products(Hsize);
	skepu::Vector<float> column_totals(Hsize);
	both(column_products, column_totals, v, h);
	column_products.flush();
	column_totals.flush();
	for (size_t j = 0; j < Hsize; ++j)
	{
		CHECK(column_products(j) == 2000 + 6 * (int)Vsize);
		CHECK(column_totals(j) == 7 + 5 * Vsize);
	}
}
}
}

// ======== reduce_start_value ========
namespace reduce_start_value
{
// The start value is the first operand of the reduction of every row or column of a MapPairsReduce, on every backend (it defaults to 0).

float pair(float v, float h) { return 0.375f * v - 0.25f * h + 2.f; }     // 1.75 for v = 0 and h = 1
float smallest(float a, float b) { return a < b ? a : b; }

auto pairs_min = skepu::MapPairsReduce<1, 1>(pair, smallest);

TEST_CASE("reduce_start_value: MapPairsReduce starts each row and each column from the start value")
{
	skepu::Vector<float> v(8, 0.f), h(2, 1.f), rows(8), cols(2);

	for (auto mode : { skepu::ReduceMode::RowWise, skepu::ReduceMode::ColWise })
	{
		skepu::Vector<float> &out = mode == skepu::ReduceMode::RowWise ? rows : cols;
		pairs_min.setReduceMode(mode);

		pairs_min.setStartValue(0.5f);       // the start value wins: min(0.5, 1.75)
		pairs_min(out, v, h);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 0.5f);

		pairs_min.setStartValue(0.f);        // the default: min(0, 1.75)
		pairs_min(out, v, h);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 0.f);

		pairs_min.setStartValue(10.f);       // the elements win: min(10, 1.75)
		pairs_min(out, v, h);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 1.75f);
	}
}
}
