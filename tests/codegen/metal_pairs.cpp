#define SKEPU_ENABLE_EXCEPTIONS
#include "../../external/catch2/catch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// MapPairs, MapPairsReduce and matrix reductions on Metal, compared with the CPU backend, integers exactly

struct Particle { float x; int id; Particle &operator+=(const Particle &other) { x += other.x; id += other.id; return *this; } };

// -------- user functions
float outer(float a, float b) { return a * b; }
float with_index(skepu::Index2D index, float a, float b) { return a * b + index.row * 1000 + index.col; }
float with_proxies(float a, float b, const skepu::MatRow<float> row, const skepu::MatCol<float> column) { return a * row(1) + b * column(2); }
int pair_random(skepu::Random<1> &random, int a, int b) { return (int)(random.get() % 10) + a * b; }
skepu::multiple<float, int> two_results(float a, float b) { return skepu::ret(a - b, (int)(a + b)); }
float with_uniform(float a, float b, float scale, int shift) { return scale * (a + b) + shift; }
Particle make_pair_particle(float a, float b) { Particle p; p.x = a + b; p.id = (int)(a * b); return p; }
int pair_lookup(int a, int b, const skepu::Vec<int> table) { return table((a + b) % table.size); }

float outer_four(float a, float b, float c, float d) { return a * c + b * d; }
int iadd(int a, int b) { return a + b; }
int imax(int a, int b) { return a > b ? a : b; }
float plus(float a, float b) { return a + b; }
Particle merge(Particle a, Particle b) { Particle r; r.x = a.x + b.x; r.id = a.id > b.id ? a.id : b.id; return r; }

// -------- instances: one for the device, one for the CPU backend
auto p_outer = skepu::MapPairs<1, 1>(outer);
auto p_outer_cpu = skepu::MapPairs<1, 1>(outer);
auto p_index = skepu::MapPairs<1, 1>(with_index);
auto p_index_cpu = skepu::MapPairs<1, 1>(with_index);
auto p_proxies = skepu::MapPairs<1, 1>(with_proxies);
auto p_proxies_cpu = skepu::MapPairs<1, 1>(with_proxies);
auto p_random = skepu::MapPairs<1, 1>(pair_random);
auto p_random_cpu = skepu::MapPairs<1, 1>(pair_random);
auto p_two = skepu::MapPairs<1, 1>(two_results);
auto p_two_cpu = skepu::MapPairs<1, 1>(two_results);
auto p_uniform = skepu::MapPairs<1, 1>(with_uniform);
auto p_uniform_cpu = skepu::MapPairs<1, 1>(with_uniform);
auto p_particle = skepu::MapPairs<1, 1>(make_pair_particle);
auto p_particle_cpu = skepu::MapPairs<1, 1>(make_pair_particle);
auto p_many = skepu::MapPairs<2, 2>(outer_four);
auto p_many_cpu = skepu::MapPairs<2, 2>(outer_four);

auto pr_sum = skepu::MapPairsReduce<1, 1>(pair_lookup, iadd);
auto pr_sum_cpu = skepu::MapPairsReduce<1, 1>(pair_lookup, iadd);
auto pr_random = skepu::MapPairsReduce<1, 1>(pair_random, iadd);
auto pr_random_cpu = skepu::MapPairsReduce<1, 1>(pair_random, iadd);
auto pr_max = skepu::MapPairsReduce<1, 1>(pair_random, imax);
auto pr_max_cpu = skepu::MapPairsReduce<1, 1>(pair_random, imax);

auto r_plus = skepu::Reduce(iadd);
auto r_plus_cpu = skepu::Reduce(iadd);
auto r_merge = skepu::Reduce(merge);
auto r_merge_cpu = skepu::Reduce(merge);
auto r_2d = skepu::Reduce(iadd, imax);
auto r_2d_cpu = skepu::Reduce(iadd, imax);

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

	template<typename T> bool same(skepu::Vector<T> &a, skepu::Vector<T> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.size() == b.size();
		for (size_t i = 0; ok && i < a.size(); ++i)
			ok = a(i) == b(i);
		return ok;
	}

	template<typename T> bool same(skepu::Matrix<T> &a, skepu::Matrix<T> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = a(i, j) == b(i, j);
		return ok;
	}

	template<typename T> bool near_matrices(skepu::Matrix<T> &a, skepu::Matrix<T> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = near(a(i, j), b(i, j));
		return ok;
	}

	void fill(skepu::Vector<float> &v, float scale = 1.0f) { for (size_t i = 0; i < v.size(); ++i) v(i) = scale * (float)((i * 37) % 101) / 10.0f; }
	void fill(skepu::Vector<int> &v) { for (size_t i = 0; i < v.size(); ++i) v(i) = (int)((i * 7 + 3) % 23) - 5; }
	void fill(skepu::Matrix<float> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (float)((i * 7 + j * 3) % 29) / 4.0f; }
	void fill(skepu::Matrix<int> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (int)((i * 5 + j * 11) % 17) - 6; }
}

TEST_CASE("Metal: MapPairs")
{
	const size_t rows = 37, cols = 53;
	skepu::Vector<float> v(rows), h(cols);
	fill(v); fill(h, 2.0f);
	skepu::Matrix<float> r(rows, cols), r_cpu(rows, cols);
	on_device(p_outer, p_outer_cpu);
	p_outer(r, v, h);
	p_outer_cpu(r_cpu, v, h);
	CHECK(used(p_outer) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(r, r_cpu));

	// vectors longer than the result: the pairs are those of the result
	skepu::Vector<float> longer(rows + 5), longer_h(cols + 9);
	fill(longer); fill(longer_h, 2.0f);
	p_outer(r, longer, longer_h);
	p_outer_cpu(r_cpu, longer, longer_h);
	CHECK(near_matrices(r, r_cpu));

	// the index, uniform arguments, in place
	on_device(p_index, p_index_cpu);
	p_index(r, v, h);
	p_index_cpu(r_cpu, v, h);
	CHECK(used(p_index) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(r, r_cpu));

	on_device(p_uniform, p_uniform_cpu);
	p_uniform(r, v, h, 0.5f, 3);
	p_uniform_cpu(r_cpu, v, h, 0.5f, 3);
	CHECK(used(p_uniform) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(r, r_cpu));
	p_uniform.setInPlace(true);
	p_uniform_cpu.setInPlace(true);
	p_uniform(r, v, h, 0.5f, 3);
	p_uniform_cpu(r_cpu, v, h, 0.5f, 3);
	CHECK(used(p_uniform) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(r, r_cpu));
	p_uniform.setInPlace(false);
	p_uniform_cpu.setInPlace(false);

	// the row and the column of the result's element in two matrices
	skepu::Matrix<float> rowsource(rows + 3, 4), colsource(5, cols + 2);
	fill(rowsource); fill(colsource);
	on_device(p_proxies, p_proxies_cpu);
	p_proxies(r, v, h, rowsource, colsource);
	p_proxies_cpu(r_cpu, v, h, rowsource, colsource);
	CHECK(used(p_proxies) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(r, r_cpu));

	// two vertical and two horizontal vectors
	skepu::Vector<float> v2(rows), h2(cols);
	fill(v2, 3.0f); fill(h2, 0.5f);
	on_device(p_many, p_many_cpu);
	p_many(r, v, v2, h, h2);
	p_many_cpu(r_cpu, v, v2, h, h2);
	CHECK(used(p_many) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(r, r_cpu));

	// two results of different types, and a user type as the result
	skepu::Matrix<float> a(rows, cols), a_cpu(rows, cols);
	skepu::Matrix<int> b(rows, cols), b_cpu(rows, cols);
	on_device(p_two, p_two_cpu);
	p_two(a, b, v, h);
	p_two_cpu(a_cpu, b_cpu, v, h);
	CHECK(used(p_two) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(a, a_cpu));
	CHECK(same(b, b_cpu));

	skepu::Matrix<Particle> pm(rows, cols), pm_cpu(rows, cols);
	on_device(p_particle, p_particle_cpu);
	p_particle(pm, v, h);
	p_particle_cpu(pm_cpu, v, h);
	CHECK(used(p_particle) == skepu::Backend::Type::Metal);
	pm.updateHost(); pm_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols; ++j) ok &= near(pm(i, j).x, pm_cpu(i, j).x) && pm(i, j).id == pm_cpu(i, j).id;
	CHECK(ok);

	// random numbers: the stream goes through the pairs row by row
	skepu::Vector<int> iv(rows), ih(cols);
	fill(iv); fill(ih);
	skepu::Matrix<int> ri(rows, cols), ri_cpu(rows, cols);
	skepu::PRNG prng_device(99), prng_host(99);
	on_device(p_random, p_random_cpu);
	p_random.setPRNG(prng_device);
	p_random_cpu.setPRNG(prng_host);
	p_random(ri, iv, ih);
	p_random_cpu(ri_cpu, iv, ih);
	CHECK(used(p_random) == skepu::Backend::Type::Metal);
	CHECK(same(ri, ri_cpu));
	p_random(ri, iv, ih);
	p_random_cpu(ri_cpu, iv, ih);
	CHECK(same(ri, ri_cpu));
}

TEST_CASE("Metal: MapPairsReduce")
{
	for (std::pair<size_t, size_t> size : {std::pair<size_t, size_t>{1, 1}, {5, 7}, {31, 33}, {64, 300}, {300, 64}, {1000, 20}})
	{
		const size_t rows = size.first, cols = size.second;
		skepu::Vector<int> v(rows), h(cols), table(13);
		fill(v); fill(h);
		for (size_t i = 0; i < 13; ++i) table(i) = (int)(i * i % 11) - 3;

		skepu::Vector<int> by_rows(rows), by_rows_cpu(rows), by_columns(cols), by_columns_cpu(cols);
		on_device(pr_sum, pr_sum_cpu);
		pr_sum(by_rows, v, h, table);
		pr_sum_cpu(by_rows_cpu, v, h, table);
		CHECK(used(pr_sum) == skepu::Backend::Type::Metal);
		const bool rows_ok = same(by_rows, by_rows_cpu);
		if (!rows_ok) std::printf("  results by rows, %zu x %zu\n", rows, cols);
		CHECK(rows_ok);

		pr_sum.setReduceMode(skepu::ReduceMode::ColWise);
		pr_sum_cpu.setReduceMode(skepu::ReduceMode::ColWise);
		pr_sum(by_columns, v, h, table);
		pr_sum_cpu(by_columns_cpu, v, h, table);
		const bool columns_ok = same(by_columns, by_columns_cpu);
		if (!columns_ok) std::printf("  results by columns, %zu x %zu\n", rows, cols);
		CHECK(columns_ok);

		// with a start value as an operand
		pr_sum.setStartValue(1000);
		pr_sum_cpu.setStartValue(1000);
		pr_sum(by_columns, v, h, table);
		pr_sum_cpu(by_columns_cpu, v, h, table);
		CHECK(same(by_columns, by_columns_cpu));
		pr_sum.setReduceMode(skepu::ReduceMode::RowWise);
		pr_sum_cpu.setReduceMode(skepu::ReduceMode::RowWise);
		pr_sum(by_rows, v, h, table);
		pr_sum_cpu(by_rows_cpu, v, h, table);
		CHECK(same(by_rows, by_rows_cpu));
		pr_sum.setStartValue(0);
		pr_sum_cpu.setStartValue(0);
	}

	// random numbers: the same stream as the CPU backend in both modes
	const size_t rows = 70, cols = 45;
	skepu::Vector<int> v(rows), h(cols);
	fill(v); fill(h);
	skepu::Vector<int> r(rows), r_cpu(rows), c(cols), c_cpu(cols);
	skepu::PRNG prng_device(5), prng_host(5);
	on_device(pr_random, pr_random_cpu);
	pr_random.setPRNG(prng_device);
	pr_random_cpu.setPRNG(prng_host);
	pr_random(r, v, h);
	pr_random_cpu(r_cpu, v, h);
	CHECK(used(pr_random) == skepu::Backend::Type::Metal);
	CHECK(same(r, r_cpu));
	pr_random.setReduceMode(skepu::ReduceMode::ColWise);
	pr_random_cpu.setReduceMode(skepu::ReduceMode::ColWise);
	pr_random(c, v, h);
	pr_random_cpu(c_cpu, v, h);
	CHECK(same(c, c_cpu));

	// a maximum, with a start value
	on_device(pr_max, pr_max_cpu);
	pr_max.setStartValue(-100000);
	pr_max_cpu.setStartValue(-100000);
	pr_max.setPRNG(prng_device);
	pr_max_cpu.setPRNG(prng_host);
	pr_max(r, v, h);
	pr_max_cpu(r_cpu, v, h);
	CHECK(used(pr_max) == skepu::Backend::Type::Metal);
	CHECK(same(r, r_cpu));
}

TEST_CASE("Metal: the rows and the columns of a matrix reduced")
{
	for (std::pair<size_t, size_t> size : {std::pair<size_t, size_t>{1, 1}, {7, 5}, {33, 31}, {64, 300}, {300, 64}, {1000, 3}, {3, 1000}})
	{
		const size_t rows = size.first, cols = size.second;
		skepu::Matrix<int> m(rows, cols);
		fill(m);
		skepu::Vector<int> by_rows(rows), by_rows_cpu(rows), by_columns(cols), by_columns_cpu(cols);

		on_device(r_plus, r_plus_cpu);
		r_plus.setReduceMode(skepu::ReduceMode::RowWise);
		r_plus_cpu.setReduceMode(skepu::ReduceMode::RowWise);
		r_plus(by_rows, m);
		r_plus_cpu(by_rows_cpu, m);
		CHECK(used(r_plus) == skepu::Backend::Type::Metal);
		const bool rows_ok = same(by_rows, by_rows_cpu);
		if (!rows_ok) std::printf("  reduction of rows, %zu x %zu\n", rows, cols);
		CHECK(rows_ok);

		r_plus.setReduceMode(skepu::ReduceMode::ColWise);
		r_plus_cpu.setReduceMode(skepu::ReduceMode::ColWise);
		r_plus(by_columns, m);
		r_plus_cpu(by_columns_cpu, m);
		const bool columns_ok = same(by_columns, by_columns_cpu);
		if (!columns_ok) std::printf("  reduction of columns, %zu x %zu\n", rows, cols);
		CHECK(columns_ok);

		// two functions to a scalar: the rows or columns with the first, their results with the second, then the start value
		on_device(r_2d, r_2d_cpu);
		r_2d.setReduceMode(skepu::ReduceMode::RowWise);
		r_2d_cpu.setReduceMode(skepu::ReduceMode::RowWise);
		CHECK((int)r_2d(m) == (int)r_2d_cpu(m));
		CHECK(used(r_2d) == skepu::Backend::Type::Metal);
		r_2d.setReduceMode(skepu::ReduceMode::ColWise);
		r_2d_cpu.setReduceMode(skepu::ReduceMode::ColWise);
		CHECK((int)r_2d(m) == (int)r_2d_cpu(m));
		r_2d.setStartValue(0, 100000);
		r_2d_cpu.setStartValue(0, 100000);
		CHECK((int)r_2d(m) == (int)r_2d_cpu(m));
		r_2d.setStartValue(7, -100000);
		r_2d_cpu.setStartValue(7, -100000);
		CHECK((int)r_2d(m) == (int)r_2d_cpu(m));
		r_2d.setStartValue(0, 0);
		r_2d_cpu.setStartValue(0, 0);
	}

	// user types
	skepu::Matrix<Particle> pm(20, 30);
	for (size_t i = 0; i < 20; ++i) for (size_t j = 0; j < 30; ++j) { pm(i, j).x = 0.5f * (float)(i + j); pm(i, j).id = (int)(i * j); }
	skepu::Vector<Particle> sums(20), sums_cpu(20);
	on_device(r_merge, r_merge_cpu);
	r_merge.setReduceMode(skepu::ReduceMode::RowWise);
	r_merge_cpu.setReduceMode(skepu::ReduceMode::RowWise);
	r_merge(sums, pm);
	r_merge_cpu(sums_cpu, pm);
	CHECK(used(r_merge) == skepu::Backend::Type::Metal);
	sums.updateHost(); sums_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < 20; ++i) ok &= near(sums(i).x, sums_cpu(i).x) && sums(i).id == sums_cpu(i).id;
	CHECK(ok);
}
