#define SKEPU_ENABLE_EXCEPTIONS
#include "../../external/catch2/catch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// Uniform arguments, proxies, several element-wise arguments and results, indices, matrices and MapReduce on Metal, compared with the CPU backend

// -------- user functions
float axpb(float x, float a, float b) { return a * x + b; }
int scale_shift(int x, int s, unsigned m) { return (int)((unsigned)(x * s) % m); }
float gather(skepu::Index1D index, const skepu::Vec<float> v) { return v(index.i) + v((index.i + 1) % v.size); }
float row_sum(const skepu::MatRow<float> row) { float s = 0; for (size_t j = 0; j < row.cols; ++j) s += row(j); return s; }
float col_sum(const skepu::MatCol<float> column) { float s = 0; for (size_t i = 0; i < column.rows; ++i) s += column(i); return s; }
float neighbours(skepu::Index2D index, const skepu::Mat<float> m) { return m(index.row, index.col) + m((index.row + 1) % m.rows, (index.col + 1) % m.cols); }
float four(float a, float b, float c, float d) { return a + 2 * b + 3 * c + 4 * d; }
float generate(skepu::Index1D index) { return index.i * 0.5f; }
skepu::multiple<float, int> two_results(float x) { return skepu::ret(x * 2.0f, (int)x + 1); }
skepu::multiple<int, float, int> three_results(int a, int b) { return skepu::ret(a + b, (float)(a - b) / 2, a * b); }
float scaled(float x, float a) { return a * x; }
float cell(skepu::Index2D index) { return index.row * 100.0f + index.col; }
float cell_sum(skepu::Index2D index, float x, const skepu::MatRow<float> row) { return x + row(index.col) + index.row; }
float with_column(skepu::Index2D index, const skepu::MatCol<float> column) { return column(index.row) * (index.col + 1); }
float plus(float a, float b) { return a + b; }
float times(float a, float b) { return a * b; }
float biggest(float a, float b) { return a > b ? a : b; }
float square(float x) { return x * x; }
float weighted(skepu::Index1D index, float x) { return (index.i + 1) * x; }
float scaled_square(float x, float a) { return a * x * x; }
float lookup_sum(float x, const skepu::Vec<float> table) { return table(((size_t)x) % table.size); }
float helper(float x) { return x * 3.0f; }
float with_helper(float x, float a) { return helper(x) + a; }
double doubled_wide(double x) { return 2 * x; }

// -------- instances: one for the device, one for the CPU backend
auto m_axpb = skepu::Map<1>(axpb);
auto m_axpb_cpu = skepu::Map<1>(axpb);
auto m_scale_shift = skepu::Map<1>(scale_shift);
auto m_scale_shift_cpu = skepu::Map<1>(scale_shift);
auto m_gather = skepu::Map<0>(gather);
auto m_gather_cpu = skepu::Map<0>(gather);
auto m_row_sum = skepu::Map<0>(row_sum);
auto m_row_sum_cpu = skepu::Map<0>(row_sum);
auto m_col_sum = skepu::Map<0>(col_sum);
auto m_col_sum_cpu = skepu::Map<0>(col_sum);
auto m_neighbours = skepu::Map<0>(neighbours);
auto m_neighbours_cpu = skepu::Map<0>(neighbours);
auto m_four = skepu::Map<4>(four);
auto m_four_cpu = skepu::Map<4>(four);
auto m_generate = skepu::Map<0>(generate);
auto m_generate_cpu = skepu::Map<0>(generate);
auto m_two = skepu::Map<1>(two_results);
auto m_two_cpu = skepu::Map<1>(two_results);
auto m_three = skepu::Map<2>(three_results);
auto m_three_cpu = skepu::Map<2>(three_results);
auto m_scaled = skepu::Map<1>(scaled);
auto m_scaled_cpu = skepu::Map<1>(scaled);
auto m_cell = skepu::Map<0>(cell);
auto m_cell_cpu = skepu::Map<0>(cell);
auto m_cell_sum = skepu::Map<1>(cell_sum);
auto m_cell_sum_cpu = skepu::Map<1>(cell_sum);
auto m_with_column = skepu::Map<0>(with_column);
auto m_with_column_cpu = skepu::Map<0>(with_column);
auto m_lookup = skepu::Map<1>(lookup_sum);
auto m_lookup_cpu = skepu::Map<1>(lookup_sum);
auto m_helper = skepu::Map<1>(with_helper);
auto m_helper_cpu = skepu::Map<1>(with_helper);
auto r_plus = skepu::Reduce(plus);
auto r_plus_cpu = skepu::Reduce(plus);
auto mr_dot = skepu::MapReduce<2>(times, plus);
auto mr_dot_cpu = skepu::MapReduce<2>(times, plus);
auto mr_square = skepu::MapReduce<1>(square, plus);
auto mr_square_cpu = skepu::MapReduce<1>(square, plus);
auto mr_weighted = skepu::MapReduce<1>(weighted, plus);
auto mr_weighted_cpu = skepu::MapReduce<1>(weighted, plus);
auto mr_scaled = skepu::MapReduce<1>(scaled_square, plus);
auto mr_scaled_cpu = skepu::MapReduce<1>(scaled_square, plus);
auto mr_max = skepu::MapReduce<1>(square, biggest);
auto mr_max_cpu = skepu::MapReduce<1>(square, biggest);
auto m_double = skepu::Map<1>(doubled_wide);

namespace
{
	template<typename S, typename = void> struct has_selected_spec: std::false_type {};
	template<typename S> struct has_selected_spec<S, std::void_t<decltype(std::declval<S &>().m_selected_spec)>>: std::true_type {};

	// the backend of the last call; the skeleton that the precompiler parses has no such member
	template<typename S>
	skepu::Backend::Type used(S &skeleton)
	{
		if constexpr (has_selected_spec<S>::value)
			return skeleton.m_selected_spec->type();
		else
			return skepu::Backend::Type::Metal;
	}

	const skepu::BackendSpec metal{"metal"};
	const skepu::BackendSpec cpu{"cpu"};

	template<typename S, typename T> void on_device(S &device, T &host) { device.setBackend(metal); host.setBackend(cpu); }

	bool near(float a, float b) { return std::fabs(a - b) <= 2e-5f * std::fabs(b) + 1e-6f; }
	bool near_sum(double a, double b) { return std::fabs(a - b) <= 2e-4 * std::fabs(b) + 1e-6; }

	template<typename T, typename U> bool same(skepu::Vector<T> &a, skepu::Vector<U> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.size() == b.size();
		for (size_t i = 0; ok && i < a.size(); ++i)
			ok = near((float)a(i), (float)b(i));
		return ok;
	}

	template<typename T, typename U> bool same(skepu::Matrix<T> &a, skepu::Matrix<U> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = near((float)a(i, j), (float)b(i, j));
		return ok;
	}

	void fill(skepu::Vector<float> &v, float scale = 1.0f) { for (size_t i = 0; i < v.size(); ++i) v(i) = scale * (float)((i * 37) % 101) / 10.0f; }
	void fill(skepu::Matrix<float> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (float)((i * 7 + j * 3) % 29) / 4.0f; }
}

TEST_CASE("Metal: uniform arguments")
{
	const size_t n = 5000;
	skepu::Vector<float> x(n), y(n), y_cpu(n);
	fill(x);
	on_device(m_axpb, m_axpb_cpu);
	m_axpb(y, x, 2.5f, -1.0f);
	m_axpb_cpu(y_cpu, x, 2.5f, -1.0f);
	CHECK(used(m_axpb) == skepu::Backend::Type::Metal);
	CHECK(same(y, y_cpu));

	// uniforms of other types than the parameters, and in place
	skepu::Vector<int> a(n), b(n), b_cpu(n);
	for (size_t i = 0; i < n; ++i) a(i) = (int)(i % 13);
	on_device(m_scale_shift, m_scale_shift_cpu);
	m_scale_shift(b, a, 7, 11u);
	m_scale_shift_cpu(b_cpu, a, 7, 11u);
	CHECK(used(m_scale_shift) == skepu::Backend::Type::Metal);
	CHECK(same(b, b_cpu));

	int factor = 3;                      // an int for the float parameter
	m_axpb(x, x, factor, 0.5);           // a double for the float parameter, the result in the argument
	m_axpb_cpu(y_cpu, y_cpu, 1.0f, 0.0f);
	x.updateHost();
	CHECK(near(x(1), 3 * (float)((1 * 37) % 101) / 10.0f + 0.5f));
}

TEST_CASE("Metal: containers of random access (Vec, Mat, MatRow, MatCol)")
{
	const size_t n = 3001;
	skepu::Vector<float> v(n), out(n), out_cpu(n);
	fill(v);
	on_device(m_gather, m_gather_cpu);
	m_gather(out, v);
	m_gather_cpu(out_cpu, v);
	CHECK(used(m_gather) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));

	const size_t rows = 37, cols = 53;
	skepu::Matrix<float> m(rows, cols);
	fill(m);
	skepu::Vector<float> sums(rows), sums_cpu(rows), column_sums(cols), column_sums_cpu(cols);
	on_device(m_row_sum, m_row_sum_cpu);
	on_device(m_col_sum, m_col_sum_cpu);
	m_row_sum(sums, m);
	m_row_sum_cpu(sums_cpu, m);
	m_col_sum(column_sums, m);
	m_col_sum_cpu(column_sums_cpu, m);
	CHECK(used(m_row_sum) == skepu::Backend::Type::Metal);
	CHECK(used(m_col_sum) == skepu::Backend::Type::Metal);
	CHECK(same(sums, sums_cpu));
	CHECK(same(column_sums, column_sums_cpu));

	skepu::Matrix<float> result(rows, cols), result_cpu(rows, cols);
	on_device(m_neighbours, m_neighbours_cpu);
	m_neighbours(result, m);
	m_neighbours_cpu(result_cpu, m);
	CHECK(used(m_neighbours) == skepu::Backend::Type::Metal);
	CHECK(same(result, result_cpu));

	// a lookup table that is the container of random access of an element-wise map
	skepu::Vector<float> table(17), looked(n), looked_cpu(n);
	fill(table);
	on_device(m_lookup, m_lookup_cpu);
	m_lookup(looked, v, table);
	m_lookup_cpu(looked_cpu, v, table);
	CHECK(used(m_lookup) == skepu::Backend::Type::Metal);
	CHECK(same(looked, looked_cpu));
}

TEST_CASE("Metal: any number of arguments, the index, more than one result")
{
	const size_t n = 4096 + 5;
	skepu::Vector<float> a(n), b(n), c(n), d(n), out(n), out_cpu(n);
	fill(a); fill(b, 2.0f); fill(c, 0.5f); fill(d, 3.0f);
	on_device(m_four, m_four_cpu);
	m_four(out, a, b, c, d);
	m_four_cpu(out_cpu, a, b, c, d);
	CHECK(used(m_four) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));

	// the index alone, on a whole vector and on a part of it: the indices are those of the elements
	on_device(m_generate, m_generate_cpu);
	m_generate(out);
	m_generate_cpu(out_cpu);
	CHECK(used(m_generate) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));
	skepu::Vector<float> part(n, -1.0f), part_cpu(n, -1.0f);
	m_generate(part.begin() + 100, part.begin() + 200);
	m_generate_cpu(part_cpu.begin() + 100, part_cpu.begin() + 200);
	CHECK(same(part, part_cpu));
	part.updateHost();
	CHECK((part(99) == -1.0f && part(100) == 50.0f && part(199) == 99.5f && part(200) == -1.0f));

	// two and three results, of different types
	skepu::Vector<float> r1(n), r1_cpu(n);
	skepu::Vector<int> r2(n), r2_cpu(n);
	on_device(m_two, m_two_cpu);
	m_two(r1, r2, a);
	m_two_cpu(r1_cpu, r2_cpu, a);
	CHECK(used(m_two) == skepu::Backend::Type::Metal);
	CHECK(same(r1, r1_cpu));
	CHECK(same(r2, r2_cpu));

	skepu::Vector<int> ia(n), ib(n), s1(n), s1_cpu(n), s3(n), s3_cpu(n);
	skepu::Vector<float> s2(n), s2_cpu(n);
	for (size_t i = 0; i < n; ++i) { ia(i) = (int)(i % 17); ib(i) = (int)(i % 5) + 1; }
	on_device(m_three, m_three_cpu);
	m_three(s1, s2, s3, ia, ib);
	m_three_cpu(s1_cpu, s2_cpu, s3_cpu, ia, ib);
	CHECK(used(m_three) == skepu::Backend::Type::Metal);
	CHECK(same(s1, s1_cpu));
	CHECK(same(s2, s2_cpu));
	CHECK(same(s3, s3_cpu));

	// a function that calls another
	on_device(m_helper, m_helper_cpu);
	m_helper(out, a, 1.5f);
	m_helper_cpu(out_cpu, a, 1.5f);
	CHECK(used(m_helper) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));
}

TEST_CASE("Metal: matrices")
{
	const size_t rows = 41, cols = 67;
	skepu::Matrix<float> m(rows, cols), r(rows, cols), r_cpu(rows, cols);
	fill(m);
	on_device(m_scaled, m_scaled_cpu);
	m_scaled(r, m, 0.75f);
	m_scaled_cpu(r_cpu, m, 0.75f);
	CHECK(used(m_scaled) == skepu::Backend::Type::Metal);
	CHECK(same(r, r_cpu));

	// the index of a matrix: the row and the column
	on_device(m_cell, m_cell_cpu);
	m_cell(r);
	m_cell_cpu(r_cpu);
	CHECK(used(m_cell) == skepu::Backend::Type::Metal);
	CHECK(same(r, r_cpu));
	r.updateHost();
	CHECK((r(3, 5) == 305.0f && r(rows - 1, cols - 1) == (rows - 1) * 100.0f + cols - 1));

	// a matrix output with the MatRow of the element, and with a column
	on_device(m_cell_sum, m_cell_sum_cpu);
	m_cell_sum(r, m, m);
	m_cell_sum_cpu(r_cpu, m, m);
	CHECK(used(m_cell_sum) == skepu::Backend::Type::Metal);
	CHECK(same(r, r_cpu));
	on_device(m_with_column, m_with_column_cpu);
	m_with_column(r, m);
	m_with_column_cpu(r_cpu, m);
	CHECK(used(m_with_column) == skepu::Backend::Type::Metal);
	CHECK(same(r, r_cpu));

	// a reduction of a matrix is a reduction of its elements
	on_device(r_plus, r_plus_cpu);
	const float total = r_plus(m);
	m.updateHost();
	double expected = 0;
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			expected += m(i, j);
	CHECK(used(r_plus) == skepu::Backend::Type::Metal);
	CHECK(near_sum(total, expected));

	// a matrix written by the device, the host, then the device
	m_scaled(r, m, 2.0f);
	r.updateHostAndInvalidateDevice();
	r(0, 0) = 100.0f;
	m_scaled(m, r, 0.5f);
	m.updateHost();
	CHECK((m(0, 0) == 50.0f && near(m(1, 1), r(1, 1) * 0.5f)));
}

TEST_CASE("Metal: MapReduce")
{
	const size_t n = 100003;
	skepu::Vector<float> x(n), y(n);
	fill(x); fill(y, 0.1f);
	x.updateHost(); y.updateHost();

	// references summed in double: the CPU backend adds floats in sequence
	double dot = 0, weighted_sum = 0, squares = 0, scaled_squares = 0;
	for (size_t i = 0; i < n; ++i)
	{
		dot += (double)x(i) * y(i);
		weighted_sum += (double)(i + 1) * x(i);
		squares += (double)x(i) * x(i);
		scaled_squares += 0.125 * x(i) * x(i);
	}

	on_device(mr_dot, mr_dot_cpu);
	CHECK(near_sum(mr_dot(x, y), dot));
	CHECK(used(mr_dot) == skepu::Backend::Type::Metal);

	// with the index, with a uniform argument, with a start value that is an operand
	on_device(mr_weighted, mr_weighted_cpu);
	CHECK(near_sum(mr_weighted(x), weighted_sum));
	CHECK(used(mr_weighted) == skepu::Backend::Type::Metal);

	on_device(mr_scaled, mr_scaled_cpu);
	CHECK(near_sum(mr_scaled(x, 0.125f), scaled_squares));
	CHECK(used(mr_scaled) == skepu::Backend::Type::Metal);

	on_device(mr_square, mr_square_cpu);
	mr_square.setStartValue(1000.0f);
	CHECK(near_sum(mr_square(x), squares + 1000.0));
	CHECK(used(mr_square) == skepu::Backend::Type::Metal);
	mr_square.setStartValue(0.0f);

	// small sizes and a maximum
	on_device(mr_max, mr_max_cpu);
	for (size_t size : {1, 2, 255, 256, 257, 1000})
	{
		skepu::Vector<float> v(size);
		fill(v);
		CHECK(near(mr_max(v), mr_max_cpu(v)));
	}
	CHECK(used(mr_max) == skepu::Backend::Type::Metal);

	// a matrix: its elements
	skepu::Matrix<float> m(61, 43);
	fill(m);
	double matrix_squares = 0;
	for (size_t i = 0; i < 61; ++i)
		for (size_t j = 0; j < 43; ++j)
			matrix_squares += (double)m(i, j) * m(i, j);
	CHECK(near_sum(mr_square(m), matrix_squares));
	CHECK(used(mr_square) == skepu::Backend::Type::Metal);
}

TEST_CASE("Metal: calls with a device-written container that the host or another skeleton reads next")
{
	const size_t n = 10000;
	skepu::Vector<float> x(n), y(n), z(n), z_cpu(n);
	fill(x);
	m_axpb.setBackend(metal);
	m_axpb_cpu.setBackend(cpu);
	m_axpb(y, x, 2.0f, 1.0f);                     // the device writes y
	const float s1 = mr_square(y);                // a device MapReduce reads it
	m_axpb_cpu(z_cpu, y, 3.0f, 0.0f);             // the host reads it and writes z_cpu
	m_axpb(z, z_cpu, 1.0f, 2.0f);                 // the device reads what the host wrote
	z.updateHost();
	CHECK(near(z(7), (2.0f * x(7) + 1.0f) * 3.0f + 2.0f));
	CHECK(s1 > 0);
}

TEST_CASE("Metal: double precision runs on another backend")
{
	unsetenv("SKEPU_STRICT_BACKEND");
	skepu::Vector<double> dx(100, 2.0), dy(100);
	m_double.setBackend(metal);
	m_double(dy, dx);
	dy.updateHost();
	CHECK(dy(3) == 4.0);
	CHECK(used(m_double) != skepu::Backend::Type::Metal);
}
