#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>
#include <skepu-lib/util.hpp>
#include <iostream>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <test_helper_automatic_setup.hpp>

// ======== reduce ========
namespace reduce
{

// ======== orreduce ========

namespace orreduce_part
{
bool or_reduce (bool a, bool b)
{
	return (a || b);
}

auto reduce = skepu::Reduce(or_reduce);

TEST_CASE("reduce: orreduce: Reduce with 'or' user function")
{
  const size_t size{100};

  skepu::Vector<bool> bool_cond(size, false);
  bool_cond[0] = true;
  reduce.setStartValue(false);
  CHECK((bool)reduce(bool_cond));

  bool_cond[0] = false;
  CHECK_FALSE((bool)reduce(bool_cond));
}
}

// ======== reduce ========

namespace reduce_part
{
auto sum = skepu::Reduce(skepu::util::add<float>);
auto max_sum = skepu::Reduce(skepu::util::add<float>, skepu::util::max<float>);

TEST_CASE("reduce: reduce: Reduce fundamentals")
{
	const size_t size{100}, n{size / 2};

	// small integers: the sums are exact in float
	skepu::Matrix<float> m(n, n);
	skepu::Vector<float> v(size), rv(n);
	for (size_t i = 0; i < size; ++i)
		v(i) = float(i % 5);
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
			m(i, j) = float((i * 3 + j) % 7);

	float vsum = 0, msum = 0, maxrow = 0, maxcol = 0;
	std::vector<float> rows(n, 0.f), cols(n, 0.f);
	for (size_t i = 0; i < size; ++i)
		vsum += v(i);
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
		{
			msum += m(i, j);
			rows[i] += m(i, j);
			cols[j] += m(i, j);
		}
	for (size_t i = 0; i < n; ++i)
	{
		maxrow = std::max(maxrow, rows[i]);
		maxcol = std::max(maxcol, cols[i]);
	}

	CHECK((float)sum(v) == vsum);
	CHECK((float)sum(m) == msum);

	sum.setReduceMode(skepu::ReduceMode::RowWise);
	sum(rv, m);
	rv.flush();
	for (size_t i = 0; i < n; ++i)
		CHECK(rv(i) == rows[i]);

	sum.setReduceMode(skepu::ReduceMode::ColWise);
	sum(rv, m);
	rv.flush();
	for (size_t i = 0; i < n; ++i)
		CHECK(rv(i) == cols[i]);

	max_sum.setReduceMode(skepu::ReduceMode::RowWise);
	CHECK((float)max_sum(m) == maxrow);

	max_sum.setReduceMode(skepu::ReduceMode::ColWise);
	CHECK((float)max_sum(m) == maxcol);

	CHECK((float)max_sum(v) == vsum);
}
}

// ======== startval ========

namespace startval_part
{
auto test_sum = skepu::Reduce([](int lhs, int rhs) -> int { return lhs + rhs; });
auto test_max = skepu::Reduce([](int lhs, int rhs) -> int { return lhs < rhs ? rhs : lhs; });
auto test_min = skepu::Reduce([](int lhs, int rhs) -> int { return lhs < rhs ? lhs : rhs; });

// CHECK does not convert Scalar<bool> to bool.
TEST_CASE("reduce: startval: Initial value in reductions")
{
	size_t constexpr N{1000};

	skepu::Matrix<int> m(N,N);
	skepu::Vector<int> v1(N), v2(N);
	
	for (size_t i = 0; i < N; ++i)
	{
		v1(i) = i;
		v2(i) = -i - 1;
	}
	
	CHECK(static_cast<bool>(test_sum(v1) == 499500));
	CHECK(static_cast<bool>(test_max(v1) == int(N-1)));
	CHECK(static_cast<bool>(test_min(v1) == 0));
	
	
	CHECK(static_cast<bool>(test_sum(v2) == -500500));
	CHECK(static_cast<bool>(test_max(v2) == 0));
	CHECK(static_cast<bool>(test_min(v2) == -1000));
	
	test_sum.setStartValue(100);
	test_max.setStartValue(std::numeric_limits<int>::min());
	test_min.setStartValue(std::numeric_limits<int>::min());
	
	CHECK(static_cast<bool>(test_sum(v2) == -500500 + 100));
	CHECK(static_cast<bool>(test_max(v2) == -1));
	CHECK(static_cast<bool>(test_min(v2) == std::numeric_limits<int>::min()));
	
}

auto test_sum_mul = skepu::Reduce([](int lhs, int rhs) -> int { return lhs + rhs; }, [](int lhs, int rhs) -> int { return lhs * rhs; });

// A matrix of ones with 3 rows and 4 columns: the sum of a row is 4 and the sum of a column is 3
TEST_CASE("reduce: startval: Initial values in a reduction with two user functions")
{
	skepu::Matrix<int> m(3, 4, 1);

	auto reduce = [&](skepu::ReduceMode mode, int row_start, int col_start)
	{
		test_sum_mul.setReduceMode(mode);
		test_sum_mul.setStartValue(row_start, col_start);
		const int result = test_sum_mul(m);
		return result;
	};

	CHECK(reduce(skepu::ReduceMode::RowWise, 0, 1) == 64);       // 4 * 4 * 4
	CHECK(reduce(skepu::ReduceMode::RowWise, 10, 1) == 2744);    // 14 * 14 * 14
	CHECK(reduce(skepu::ReduceMode::RowWise, 0, 2) == 128);
	CHECK(reduce(skepu::ReduceMode::RowWise, 10, 2) == 5488);
	CHECK(reduce(skepu::ReduceMode::ColWise, 0, 1) == 81);       // 3 * 3 * 3 * 3
	CHECK(reduce(skepu::ReduceMode::ColWise, 10, 1) == 28561);   // 13 * 13 * 13 * 13
}

auto test_sum_sum = skepu::Reduce([](int lhs, int rhs) -> int { return lhs + rhs; }, [](int lhs, int rhs) -> int { return lhs + rhs; });

// More rows than SKEPU_REDUCE_GPU_THRESHOLD: the results of the rows are reduced on a GPU
TEST_CASE("reduce: startval: Initial values in a reduction of many rows")
{
	skepu::Matrix<int> m(100, 3, 1);

	test_sum_sum.setReduceMode(skepu::ReduceMode::RowWise);
	test_sum_sum.setStartValue(0, 0);
	int result = test_sum_sum(m);
	CHECK(result == 300);
	test_sum_sum.setStartValue(1, 0);
	result = test_sum_sum(m);
	CHECK(result == 400);
	test_sum_sum.setStartValue(0, 7);
	result = test_sum_sum(m);
	CHECK(result == 307);
	test_sum_sum.setStartValue(2, 5);
	result = test_sum_sum(m);
	CHECK(result == 505);
}
}

// ======== reduce_matrix ========

// The reductions of a matrix to a vector, row-wise and column-wise, with the results checked; and the containers of the wrong sizes
namespace reduce_matrix_part
{
auto sum_int = skepu::Reduce([](int lhs, int rhs) -> int { return lhs + rhs; });

// m(r, c) = 10 r + c: the sum of row r is 40 r + 6, and that of column c is 3 c + 30
skepu::Matrix<int> make_matrix()
{
  skepu::Matrix<int> m(3, 4);
  for (size_t r = 0; r < 3; ++r)
    for (size_t c = 0; c < 4; ++c)
      m(r, c) = int(10 * r + c);
  return m;
}

TEST_CASE("reduce: reduce_matrix: rows, columns and the whole matrix")
{
  skepu::Matrix<int> m = make_matrix();
  skepu::Vector<int> rows(3), columns(4);

  sum_int.setReduceMode(skepu::ReduceMode::RowWise);
  sum_int(rows, m);
  rows.updateHost();
  CHECK(rows(0) == 6);
  CHECK(rows(1) == 46);
  CHECK(rows(2) == 86);

  sum_int.setReduceMode(skepu::ReduceMode::ColWise);
  sum_int(columns, m);
  columns.updateHost();
  for (size_t c = 0; c < 4; ++c)
    CHECK(columns(c) == int(3 * c + 30));

  const int whole = sum_int(m);
  CHECK(whole == 138);   // 6 + 46 + 86
}

TEST_CASE("reduce: reduce_matrix: a result vector of the wrong size is an error, and is not written")
{
  skepu::Matrix<int> m = make_matrix();

  skepu::Vector<int> few(2, -1), many(5, -1);   // the matrix has 3 rows and 4 columns
  sum_int.setReduceMode(skepu::ReduceMode::RowWise);
  CHECK_THROWS(sum_int(few, m));
  CHECK_THROWS(sum_int(many, m));
  CHECK(few(0) == -1);
  CHECK(few(1) == -1);
  CHECK(many(0) == -1);

  skepu::Vector<int> three(3, -1);   // the number of the rows is not that of the columns
  sum_int.setReduceMode(skepu::ReduceMode::ColWise);
  CHECK_THROWS(sum_int(three, m));
  CHECK(three(0) == -1);
  CHECK(three(2) == -1);
}
}
}

// ======== start_value ========
namespace start_value
{
// The start value is the first operand of the reduction of every row or column of a Reduce of a matrix to a vector, on every backend (it defaults to 0).

float biggest(float a, float b) { return a > b ? a : b; }
float smallest(float a, float b) { return a < b ? a : b; }

auto maximum = skepu::Reduce(biggest);
auto minimum = skepu::Reduce(smallest);

TEST_CASE("start_value: Reduce of a matrix to a vector starts each row and each column from the start value")
{
	skepu::Matrix<float> m(4, 6, -0.3125f);
	skepu::Vector<float> rows(4), cols(6);

	for (auto mode : { skepu::ReduceMode::RowWise, skepu::ReduceMode::ColWise })
	{
		skepu::Vector<float> &out = mode == skepu::ReduceMode::RowWise ? rows : cols;
		maximum.setReduceMode(mode);
		minimum.setReduceMode(mode);

		maximum.setStartValue(7.f);          // the start value wins: max(7, -0.3125)
		maximum(out, m);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 7.f);

		maximum.setStartValue(0.f);          // the default: max(0, -0.3125)
		maximum(out, m);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 0.f);

		minimum.setStartValue(10.f);         // the elements win: min(10, -0.3125)
		minimum(out, m);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == -0.3125f);
	}
}
}

// ======== scan ========
namespace scan
{
float plus_f(float a, float b)
{
	return a + b;
}

int plus_i(int a, int b)
{
	return a + b;
}

auto prefix_sum = skepu::Scan(plus_f);
auto prefix_sum_i = skepu::Scan(plus_i);

TEST_CASE("scan: Scan fundamentals")
{
	const size_t size{100};
	const float start = 10.f;

	skepu::Vector<float> v(size), r(size);
	for (size_t i = 0; i < size; ++i)
		v(i) = float(i % 7 + 1);

	// small integers: the sums are exact in float; the start value is the first element of an exclusive scan only
	auto check = [&](bool inclusive)
	{
		r.flush();
		float sum = inclusive ? 0.f : start;
		for (size_t i = 0; i < size; ++i)
		{
			if (inclusive)
				sum += v(i);
			CHECK(r(i) == sum);
			if (!inclusive)
				sum += v(i);
		}
		for (size_t i = 0; i < size; ++i)
			r(i) = -1.f;
	};
	for (size_t i = 0; i < size; ++i)
		r(i) = -1.f;

	prefix_sum.setStartValue(start);
	prefix_sum.setScanMode(skepu::ScanMode::Inclusive);

	prefix_sum(r, v);
	check(true);
	prefix_sum(r.begin(), r.end(), v.begin());
	check(true);
	prefix_sum(r.begin(), r.end(), v);
	check(true);

	prefix_sum.setScanMode(skepu::ScanMode::Exclusive);

	prefix_sum(r, v);
	check(false);
	prefix_sum(r.begin(), r.end(), v.begin());
	check(false);
	prefix_sum(r, v.begin());
	check(false);
}

// the sizes of one element, of a few, around the block sizes of the kernels, and of several blocks
TEST_CASE("scan: Scan of integers at the sizes of the kernels' blocks, and of a matrix")
{
	for (size_t n : {1, 2, 3, 255, 256, 257, 1000, 65536, 65537})
	{
		skepu::Vector<int> x(n), y(n);
		for (size_t i = 0; i < n; ++i)
			x(i) = (int)(i % 11) - 4;

		prefix_sum_i.setScanMode(skepu::ScanMode::Inclusive);
		prefix_sum_i(y, x);
		y.updateHost();
		int sum = 0;
		bool inclusive = true;
		for (size_t i = 0; i < n; ++i)
		{
			sum += x(i);
			inclusive &= y(i) == sum;
		}
		CHECK(inclusive);

		prefix_sum_i.setScanMode(skepu::ScanMode::Exclusive);
		prefix_sum_i.setStartValue(100);
		prefix_sum_i(y, x);
		y.updateHost();
		sum = 100;
		bool exclusive = true;
		for (size_t i = 0; i < n; ++i)
		{
			exclusive &= y(i) == sum;
			sum += x(i);
		}
		CHECK(exclusive);
		prefix_sum_i.setStartValue(0);
	}

	// a matrix is scanned in element order, and the result may be the argument
	prefix_sum_i.setScanMode(skepu::ScanMode::Inclusive);
	skepu::Matrix<int> m(37, 41), r(37, 41);
	for (size_t i = 0; i < 37; ++i)
		for (size_t j = 0; j < 41; ++j)
			m(i, j) = (int)((i * 3 + j) % 5);
	prefix_sum_i(r, m);
	r.updateHost();
	int sum = 0;
	bool ok = true;
	for (size_t i = 0; i < 37; ++i)
		for (size_t j = 0; j < 41; ++j)
		{
			sum += m(i, j);
			ok &= r(i, j) == sum;
		}
	CHECK(ok);

	skepu::Vector<int> v(1000, 1);
	prefix_sum_i(v, v);
	v.updateHost();
	CHECK((v(0) == 1 && v(999) == 1000));
}
}
