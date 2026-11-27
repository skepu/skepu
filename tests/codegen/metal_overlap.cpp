#define SKEPU_ENABLE_EXCEPTIONS
#include "../../external/catch2/catch.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdlib>
#include <vector>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// MapOverlap and MapPool of two dimensions on Metal: edge modes, mirror mode, overlaps, strides, update modes, small inputs and what a user function can have,
// compared with the CPU backend, integers exactly

struct Cell { int a; float b; };

// -------- user functions
int weighted(skepu::Region2D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			sum += (i + 4) * (j + 7) * r(i, j);
	return sum;
}
int five_point(skepu::Region2D<int> r) { return (r(-1, 0) + r(1, 0) + r(0, -1) + r(0, 1) + 3 * r(0, 0)) % 1000; }
float scaled_sum(skepu::Region2D<float> r, float scale, int shift) { return scale * (r(-1, -1) + r(0, 0) + r(1, 1)) + shift; }
int with_index_and_table(skepu::Index2D index, skepu::Region2D<int> r, const skepu::Mat<int> table) { return r(0, 0) + r(0, 1) + table(index.row % table.rows, index.col % table.cols) + (int)(index.row * 3 + index.col); }
skepu::multiple<int, float> two_results(skepu::Region2D<int> r) { return skepu::ret(r(-1, 0) - r(1, 0), 0.5f * r(0, -1)); }
int with_random(skepu::Random<1> &random, skepu::Region2D<int> r) { return (int)(random.get() % 100) + r(0, 0); }
Cell cells(skepu::Region2D<Cell> r) { Cell c; c.a = r(-1, 0).a + r(1, 0).a; c.b = 2.0f * r(0, 0).b; return c; }

int pool_sum(skepu::Pool2D<int> p)
{
	int sum = 0;
	for (int i = 0; i < p.si; ++i)
		for (int j = 0; j < p.sj; ++j)
			sum += (i + 2) * (j + 5) * p(i, j);
	return sum;
}
int pool_with_index(skepu::Index2D index, skepu::Pool2D<int> p, int scale) { return scale * p(0, 0) + p(p.si - 1, p.sj - 1) + (int)(index.row + 2 * index.col); }
skepu::multiple<int, int> pool_two_results(skepu::Pool2D<int> p) { return skepu::ret(p(0, 0), p(p.si - 1, p.sj - 1)); }

// -------- instances: one for the device, one for the CPU backend
auto o_weighted = skepu::MapOverlap(weighted);
auto o_weighted_cpu = skepu::MapOverlap(weighted);
auto o_five = skepu::MapOverlap(five_point);
auto o_five_cpu = skepu::MapOverlap(five_point);
auto o_scaled = skepu::MapOverlap(scaled_sum);
auto o_scaled_cpu = skepu::MapOverlap(scaled_sum);
auto o_index = skepu::MapOverlap(with_index_and_table);
auto o_index_cpu = skepu::MapOverlap(with_index_and_table);
auto o_two = skepu::MapOverlap(two_results);
auto o_two_cpu = skepu::MapOverlap(two_results);
auto o_random = skepu::MapOverlap(with_random);
auto o_random_cpu = skepu::MapOverlap(with_random);
auto o_cells = skepu::MapOverlap(cells);
auto o_cells_cpu = skepu::MapOverlap(cells);
auto p_sum = skepu::MapPool(pool_sum);
auto p_sum_cpu = skepu::MapPool(pool_sum);
auto p_index = skepu::MapPool(pool_with_index);
auto p_index_cpu = skepu::MapPool(pool_with_index);
auto p_two = skepu::MapPool(pool_two_results);
auto p_two_cpu = skepu::MapPool(pool_two_results);


// -------- user functions of one, three and four dimensions
int line_sum(skepu::Region1D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		sum += (i + 5) * r(i);
	return sum;
}
int line_with_index(skepu::Index1D index, skepu::Region1D<int> r, int scale) { return scale * r(0) + r(-1) + (int)index.i; }
int line_with_random(skepu::Random<2> &random, skepu::Region1D<int> r) { return (int)(random.get() % 50) + r(0) + (int)(random.get() % 7); }
skepu::multiple<int, float> line_two(skepu::Region1D<int> r) { return skepu::ret(r(-1) - r(1), 0.25f * r(0)); }
int cube_sum(skepu::Region3D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			for (int k = -r.ok; k <= r.ok; ++k)
				sum += (i + 3) * (j + 5) * (k + 7) * r(i, j, k);
	return sum;
}
int cube_with_index(skepu::Index3D index, skepu::Random<1> &random, skepu::Region3D<int> r, int scale) { return scale * r(0, 0, 0) + r(0, 1, -1) + (int)(random.get() % 10) + (int)(index.i + 2 * index.j + 3 * index.k); }
int hyper_sum(skepu::Region4D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			for (int k = -r.ok; k <= r.ok; ++k)
				for (int l = -r.ol; l <= r.ol; ++l)
					sum += (i + 2) * (j + 3) * (k + 5) * (l + 7) * r(i, j, k, l);
	return sum;
}
int cube_pool(skepu::Pool3D<int> p)
{
	int sum = 0;
	for (int i = 0; i < p.si; ++i) for (int j = 0; j < p.sj; ++j) for (int k = 0; k < p.sk; ++k)
		sum += (i + 1) * (j + 3) * (k + 5) * p(i, j, k);
	return sum;
}
int hyper_pool(skepu::Pool4D<int> p)
{
	int sum = 0;
	for (int i = 0; i < p.si; ++i) for (int j = 0; j < p.sj; ++j) for (int k = 0; k < p.sk; ++k) for (int l = 0; l < p.sl; ++l)
		sum += (i + 1) * (j + 3) * (k + 5) * (l + 2) * p(i, j, k, l);
	return sum;
}

auto o_line = skepu::MapOverlap(line_sum);
auto o_line_cpu = skepu::MapOverlap(line_sum);
auto o_line_index = skepu::MapOverlap(line_with_index);
auto o_line_index_cpu = skepu::MapOverlap(line_with_index);
auto o_line_random = skepu::MapOverlap(line_with_random);
auto o_line_random_cpu = skepu::MapOverlap(line_with_random);
auto o_line_two = skepu::MapOverlap(line_two);
auto o_line_two_cpu = skepu::MapOverlap(line_two);
auto o_cube = skepu::MapOverlap(cube_sum);
auto o_cube_cpu = skepu::MapOverlap(cube_sum);
auto o_cube_index = skepu::MapOverlap(cube_with_index);
auto o_cube_index_cpu = skepu::MapOverlap(cube_with_index);
auto o_hyper = skepu::MapOverlap(hyper_sum);
auto o_hyper_cpu = skepu::MapOverlap(hyper_sum);
auto p_cube = skepu::MapPool(cube_pool);
auto p_cube_cpu = skepu::MapPool(cube_pool);
auto p_hyper = skepu::MapPool(hyper_pool);
auto p_hyper_cpu = skepu::MapPool(hyper_pool);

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

	// The same settings for the instance of the device and the one of the CPU backend
	template<typename S, typename T, typename F> void both(S &device, T &host, F settings) { settings(device); settings(host); }

	bool near(float a, float b) { return std::fabs(a - b) <= 2e-5f * std::fabs(b) + 1e-6f; }

	template<typename T> bool same(skepu::Matrix<T> &a, skepu::Matrix<T> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = a(i, j) == b(i, j);
		return ok;
	}

	bool near_matrices(skepu::Matrix<float> &a, skepu::Matrix<float> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = near(a(i, j), b(i, j));
		return ok;
	}

	void fill(skepu::Matrix<int> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (int)((i * 13 + j * 7 + i * j) % 31) - 9; }
	void fill(skepu::Matrix<float> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (float)((i * 13 + j * 7 + i * j) % 31) * 0.25f; }


	// containers of any kind, compared through their elements
	template<typename C> bool same_elements(C &a, C &b)
	{
		a.updateHost(); b.updateHost();
		if (a.size() != b.size()) return false;
		for (size_t i = 0; i < a.size(); ++i)
			if (!(a.data()[i] == b.data()[i])) return false;
		return true;
	}
	template<typename C> void fill_any(C &c, int salt = 0) { for (size_t i = 0; i < c.size(); ++i) c.data()[i] = (int)((i * 7 + i / 5 * 3 + salt) % 29) - 8; }

	const char *name(skepu::Edge edge)
	{
		switch (edge) { case skepu::Edge::None: return "None"; case skepu::Edge::Cyclic: return "Cyclic"; case skepu::Edge::Duplicate: return "Duplicate"; default: return "Pad"; }
	}
}

TEST_CASE("Metal: MapOverlap 2D, the edge modes, overlaps and sizes")
{
	on_device(o_weighted, o_weighted_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad, skepu::Edge::None})
		for (std::pair<int, int> overlap : {std::pair<int, int>{1, 1}, {1, 2}, {2, 1}, {3, 3}})
			for (std::pair<size_t, size_t> size : {std::pair<size_t, size_t>{9, 11}, {16, 5}, {40, 37}})
			{
				const size_t rows = size.first, cols = size.second;
				const size_t in_rows = edge == skepu::Edge::None ? rows + 2 * overlap.first : rows, in_cols = edge == skepu::Edge::None ? cols + 2 * overlap.second : cols;
				skepu::Matrix<int> in(in_rows, in_cols), out(rows, cols), out_cpu(rows, cols);
				fill(in);
				both(o_weighted, o_weighted_cpu, [&](auto &s)
				{
					s.setOverlap(overlap.first, overlap.second);
					s.setEdgeMode(edge);
					s.setPad(7);
				});
				o_weighted(out, in);
				o_weighted_cpu(out_cpu, in);
				const bool ok = used(o_weighted) == skepu::Backend::Type::Metal && same(out, out_cpu);
				if (!ok) std::printf("  edge %s, overlap %d x %d, size %zu x %zu\n", name(edge), overlap.first, overlap.second, rows, cols);
				CHECK(ok);
			}

	// Edge::None with an input of the size of the result computes only the interior
	both(o_weighted, o_weighted_cpu, [&](auto &s)
	{
		s.setOverlap(2, 1);
		s.setEdgeMode(skepu::Edge::None);
	});
	skepu::Matrix<int> in(20, 17), out(20, 17, -1), out_cpu(20, 17, -1);
	fill(in);
	o_weighted(out, in);
	o_weighted_cpu(out_cpu, in);
	CHECK(used(o_weighted) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));
	out.updateHost();
	CHECK((out(0, 0) == -1 && out(1, 8) == -1 && out(2, 8) != -1 && out(19, 16) == -1));

	// an input smaller than the result
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad})
	{
		both(o_weighted, o_weighted_cpu, [&](auto &s)
		{
			s.setOverlap(1, 1);
			s.setEdgeMode(edge);
		});
		skepu::Matrix<int> small(3, 5), big(9, 11), big_cpu(9, 11);
		fill(small);
		o_weighted(big, small);
		o_weighted_cpu(big_cpu, small);
		const bool ok = used(o_weighted) == skepu::Backend::Type::Metal && same(big, big_cpu);
		if (!ok) std::printf("  expanding, edge %s\n", name(edge));
		CHECK(ok);
	}
}

TEST_CASE("Metal: MapOverlap 2D, strides and update modes")
{
	on_device(o_weighted, o_weighted_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Pad, skepu::Edge::Cyclic})
	{
		both(o_weighted, o_weighted_cpu, [&](auto &s)
		{
			s.setOverlap(1, 2);
			s.setEdgeMode(edge);
			s.setPad(-3);
			s.setStride(2, 3);
		});
		skepu::Matrix<int> in(18, 21), out(18, 21), out_cpu(18, 21);
		fill(in);
		o_weighted(out, in);
		o_weighted_cpu(out_cpu, in);
		const bool ok = used(o_weighted) == skepu::Backend::Type::Metal && same(out, out_cpu);
		if (!ok) std::printf("  strides, edge %s\n", name(edge));
		CHECK(ok);
	}
	both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setStride(1, 1); });

	// Red, Black and RedBlack in place: a pass computes one colour from the other
	on_device(o_five, o_five_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Pad, skepu::Edge::Cyclic})
		for (skepu::UpdateMode mode : {skepu::UpdateMode::Red, skepu::UpdateMode::Black, skepu::UpdateMode::RedBlack})
		{
			both(o_five, o_five_cpu, [&](auto &s)
			{
				s.setOverlap(1, 1);
				s.setEdgeMode(edge);
				s.setPad(5);
				s.setUpdateMode(mode);
			});
			// a cyclic edge needs even sizes: with odd ones a neighbour across the edge has the colour of the element
			const size_t grid_rows = edge == skepu::Edge::Cyclic ? 24 : 23, grid_cols = edge == skepu::Edge::Cyclic ? 20 : 19;
			skepu::Matrix<int> grid(grid_rows, grid_cols), grid_cpu(grid_rows, grid_cols);
			fill(grid);
			for (size_t i = 0; i < grid_rows; ++i) for (size_t j = 0; j < grid_cols; ++j) grid_cpu(i, j) = grid(i, j);
			o_five(grid, grid);
			o_five_cpu(grid_cpu, grid_cpu);
			const bool ok = used(o_five) == skepu::Backend::Type::Metal && same(grid, grid_cpu);
			if (!ok) std::printf("  update mode %d, edge %s\n", (int)mode, name(edge));
			CHECK(ok);
		}
	both(o_five, o_five_cpu, [&](auto &s) { s.setUpdateMode(skepu::UpdateMode::Normal); });
}

TEST_CASE("Metal: MapOverlap 2D, what a user function can have")
{
	const size_t rows = 21, cols = 26;

	// uniform arguments, floats
	on_device(o_scaled, o_scaled_cpu);
	both(o_scaled, o_scaled_cpu, [&](auto &s)
	{
		s.setOverlap(1, 1);
		s.setEdgeMode(skepu::Edge::Duplicate);
	});
	skepu::Matrix<float> fin(rows, cols), fout(rows, cols), fout_cpu(rows, cols);
	fill(fin);
	o_scaled(fout, fin, 0.5f, 3);
	o_scaled_cpu(fout_cpu, fin, 0.5f, 3);
	CHECK(used(o_scaled) == skepu::Backend::Type::Metal);
	CHECK(near_matrices(fout, fout_cpu));

	// the index, and a container of random access
	on_device(o_index, o_index_cpu);
	both(o_index, o_index_cpu, [&](auto &s)
	{
		s.setOverlap(0, 1);
		s.setEdgeMode(skepu::Edge::Pad);
	});
	skepu::Matrix<int> in(rows, cols), out(rows, cols), out_cpu(rows, cols), table(5, 7);
	fill(in); fill(table);
	o_index(out, in, table);
	o_index_cpu(out_cpu, in, table);
	CHECK(used(o_index) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));

	// two results of different types
	on_device(o_two, o_two_cpu);
	both(o_two, o_two_cpu, [&](auto &s)
	{
		s.setOverlap(1, 1);
		s.setEdgeMode(skepu::Edge::Cyclic);
	});
	skepu::Matrix<int> a(rows, cols), a_cpu(rows, cols);
	skepu::Matrix<float> b(rows, cols), b_cpu(rows, cols);
	o_two(a, b, in);
	o_two_cpu(a_cpu, b_cpu, in);
	CHECK(used(o_two) == skepu::Backend::Type::Metal);
	CHECK(same(a, a_cpu));
	CHECK(near_matrices(b, b_cpu));

	// a user type as the element
	on_device(o_cells, o_cells_cpu);
	both(o_cells, o_cells_cpu, [&](auto &s)
	{
		s.setOverlap(1, 0);
		s.setEdgeMode(skepu::Edge::Duplicate);
	});
	skepu::Matrix<Cell> cin(rows, cols), cout(rows, cols), cout_cpu(rows, cols);
	for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols; ++j) { cin(i, j).a = (int)(i * 3 + j); cin(i, j).b = 0.5f * (float)(i + j); }
	o_cells(cout, cin);
	o_cells_cpu(cout_cpu, cin);
	CHECK(used(o_cells) == skepu::Backend::Type::Metal);
	cout.updateHost(); cout_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols; ++j) ok &= cout(i, j).a == cout_cpu(i, j).a && near(cout(i, j).b, cout_cpu(i, j).b);
	CHECK(ok);

	// random numbers: the same stream as the CPU backend, also in mirror mode, where only the interior takes numbers
	on_device(o_random, o_random_cpu);
	skepu::PRNG prng_device(11), prng_host(11);
	o_random.setPRNG(prng_device);
	o_random_cpu.setPRNG(prng_host);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
	{
		both(o_random, o_random_cpu, [&](auto &s)
		{
			s.setOverlap(2, 1);
			s.setEdgeMode(edge);
		});
		skepu::Matrix<int> r_out(rows, cols, -1), r_out_cpu(rows, cols, -1);
		o_random(r_out, in);
		o_random_cpu(r_out_cpu, in);
		const bool random_ok = used(o_random) == skepu::Backend::Type::Metal && same(r_out, r_out_cpu);
		if (!random_ok) std::printf("  random numbers, edge %s\n", name(edge));
		CHECK(random_ok);
		o_random(r_out, in);
		o_random_cpu(r_out_cpu, in);
		CHECK(same(r_out, r_out_cpu));
	}
}

TEST_CASE("Metal: MapPool 2D")
{
	on_device(p_sum, p_sum_cpu);
	for (std::pair<int, int> pool : {std::pair<int, int>{2, 2}, {3, 2}, {1, 4}, {5, 3}})
		for (std::pair<int, int> stride : {std::pair<int, int>{1, 1}, {2, 2}, {3, 1}, {2, 4}})
		{
			const size_t out_rows = 6, out_cols = 7;
			const size_t in_rows = pool.first + stride.first * (out_rows - 1), in_cols = pool.second + stride.second * (out_cols - 1);
			both(p_sum, p_sum_cpu, [&](auto &s)
			{
				s.setPoolSize(pool.first, pool.second);
				s.setStride(stride.first, stride.second);
			});
			skepu::Matrix<int> in(in_rows, in_cols), out(out_rows, out_cols), out_cpu(out_rows, out_cols);
			fill(in);
			p_sum(out, in);
			p_sum_cpu(out_cpu, in);
			const bool ok = used(p_sum) == skepu::Backend::Type::Metal && same(out, out_cpu);
			if (!ok) std::printf("  pool %d x %d, stride %d x %d\n", pool.first, pool.second, stride.first, stride.second);
			CHECK(ok);
		}

	// the index, a uniform argument, two results
	on_device(p_index, p_index_cpu);
	both(p_index, p_index_cpu, [&](auto &s)
	{
		s.setPoolSize(3, 2);
		s.setStride(2, 2);
	});
	both(p_two, p_two_cpu, [&](auto &s)
	{
		s.setPoolSize(3, 2);
		s.setStride(2, 2);
	});
	skepu::Matrix<int> in(17, 20), out(8, 10), out_cpu(8, 10);
	fill(in);
	p_index(out, in, 5);
	p_index_cpu(out_cpu, in, 5);
	CHECK(used(p_index) == skepu::Backend::Type::Metal);
	CHECK(same(out, out_cpu));

	on_device(p_two, p_two_cpu);
	skepu::Matrix<int> a(8, 10), b(8, 10), a_cpu(8, 10), b_cpu(8, 10);
	p_two(a, b, in);
	p_two_cpu(a_cpu, b_cpu, in);
	CHECK(used(p_two) == skepu::Backend::Type::Metal);
	CHECK(same(a, a_cpu));
	CHECK(same(b, b_cpu));
}


TEST_CASE("Metal: MapOverlap 1D, a vector and the rows and columns of a matrix")
{
	on_device(o_line, o_line_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad, skepu::Edge::None})
		for (size_t overlap : {1, 2, 5})
		{
			both(o_line, o_line_cpu, [&](auto &s) { s.setOverlap(overlap); s.setEdgeMode(edge); s.setPad(11); });
			const size_t extra = edge == skepu::Edge::None ? 2 * overlap : 0;

			// a vector
			for (size_t n : {size_t(12), size_t(97), size_t(1000)})
			{
				skepu::Vector<int> in(n + extra), out(n), out_cpu(n);
				fill_any(in);
				o_line(out, in);
				o_line_cpu(out_cpu, in);
				const bool ok = used(o_line) == skepu::Backend::Type::Metal && same_elements(out, out_cpu);
				if (!ok) std::printf("  vector, edge %s, overlap %zu, size %zu\n", name(edge), overlap, n);
				CHECK(ok);
			}

			// the rows, and the columns
			for (skepu::Overlap policy : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
			{
				both(o_line, o_line_cpu, [&](auto &s) { s.setOverlapMode(policy); });
				const size_t rows = 13, cols = 29;
				const bool row = policy == skepu::Overlap::RowWise;
				skepu::Matrix<int> in(row ? rows : rows + extra, row ? cols + extra : cols), out(rows, cols), out_cpu(rows, cols);
				fill_any(in);
				o_line(out, in);
				o_line_cpu(out_cpu, in);
				const bool ok = used(o_line) == skepu::Backend::Type::Metal && same_elements(out, out_cpu);
				if (!ok) std::printf("  %s, edge %s, overlap %zu\n", row ? "rowwise" : "colwise", name(edge), overlap);
				CHECK(ok);
			}
			both(o_line, o_line_cpu, [&](auto &s) { s.setOverlapMode(skepu::Overlap::RowWise); });
		}

	// mirror mode: the edge mode None with an input of the size of the result
	for (skepu::Overlap policy : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
	{
		both(o_line, o_line_cpu, [&](auto &s) { s.setOverlap(2); s.setEdgeMode(skepu::Edge::None); s.setOverlapMode(policy); });
		skepu::Matrix<int> in(15, 19), out(15, 19, -1), out_cpu(15, 19, -1);
		fill_any(in);
		o_line(out, in);
		o_line_cpu(out_cpu, in);
		CHECK(used(o_line) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}
	{
		both(o_line, o_line_cpu, [&](auto &s) { s.setOverlap(3); s.setEdgeMode(skepu::Edge::None); s.setOverlapMode(skepu::Overlap::RowWise); });
		skepu::Vector<int> in(50), out(50, -1), out_cpu(50, -1);
		fill_any(in);
		o_line(out, in);
		o_line_cpu(out_cpu, in);
		CHECK(used(o_line) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}

	// update modes in place; the parity is that of the position in a vector, of the column in a row and of the row in a column
	for (skepu::UpdateMode mode : {skepu::UpdateMode::Red, skepu::UpdateMode::Black, skepu::UpdateMode::RedBlack})
	{
		both(o_line, o_line_cpu, [&](auto &s) { s.setOverlap(1); s.setEdgeMode(skepu::Edge::Duplicate); s.setUpdateMode(mode); s.setOverlapMode(skepu::Overlap::RowWise); });
		skepu::Vector<int> v(41), v_cpu(41);
		fill_any(v);
		fill_any(v_cpu);
		skepu::Vector<int> w(41, 0), w_cpu(41, 0);
		o_line(w, v);
		o_line_cpu(w_cpu, v_cpu);
		CHECK(used(o_line) == skepu::Backend::Type::Metal);
		CHECK(same_elements(w, w_cpu));
	}
	both(o_line, o_line_cpu, [&](auto &s) { s.setUpdateMode(skepu::UpdateMode::Normal); });
}

TEST_CASE("Metal: MapOverlap 1D, what a user function can have")
{
	on_device(o_line_index, o_line_index_cpu);
	on_device(o_line_random, o_line_random_cpu);
	on_device(o_line_two, o_line_two_cpu);
	skepu::PRNG prng_device(5), prng_host(5);
	o_line_random.setPRNG(prng_device);
	o_line_random_cpu.setPRNG(prng_host);
	for (skepu::Overlap policy : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
		for (skepu::Edge edge : {skepu::Edge::Cyclic, skepu::Edge::None})
		{
			const bool row = policy == skepu::Overlap::RowWise;
			const size_t extra = edge == skepu::Edge::None ? 2 : 0;
			const size_t rows = 11, cols = 14;
			auto setup = [&](auto &s) { s.setOverlap(1); s.setEdgeMode(edge); s.setOverlapMode(policy); };
			both(o_line_index, o_line_index_cpu, setup);
			both(o_line_random, o_line_random_cpu, setup);
			both(o_line_two, o_line_two_cpu, setup);
			skepu::Matrix<int> in(row ? rows : rows + extra, row ? cols + extra : cols);
			fill_any(in);

			skepu::Matrix<int> a(rows, cols), a_cpu(rows, cols);
			o_line_index(a, in, 3);
			o_line_index_cpu(a_cpu, in, 3);
			CHECK(used(o_line_index) == skepu::Backend::Type::Metal);
			CHECK(same_elements(a, a_cpu));

			skepu::Matrix<int> b(rows, cols), b_cpu(rows, cols);
			o_line_random(b, in);
			o_line_random_cpu(b_cpu, in);
			CHECK(used(o_line_random) == skepu::Backend::Type::Metal);
			CHECK(same_elements(b, b_cpu));

			skepu::Matrix<int> c1(rows, cols), c1_cpu(rows, cols);
			skepu::Matrix<float> c2(rows, cols), c2_cpu(rows, cols);
			o_line_two(c1, c2, in);
			o_line_two_cpu(c1_cpu, c2_cpu, in);
			CHECK(used(o_line_two) == skepu::Backend::Type::Metal);
			CHECK(same_elements(c1, c1_cpu));
			CHECK(same_elements(c2, c2_cpu));
		}

	// a vector with the index and random numbers
	both(o_line_index, o_line_index_cpu, [&](auto &s) { s.setOverlap(2); s.setEdgeMode(skepu::Edge::Pad); s.setOverlapMode(skepu::Overlap::RowWise); });
	both(o_line_random, o_line_random_cpu, [&](auto &s) { s.setOverlap(2); s.setEdgeMode(skepu::Edge::Pad); s.setOverlapMode(skepu::Overlap::RowWise); });
	skepu::Vector<int> in(70), a(70), a_cpu(70), b(70), b_cpu(70);
	fill_any(in);
	o_line_index(a, in, 5);
	o_line_index_cpu(a_cpu, in, 5);
	o_line_random(b, in);
	o_line_random_cpu(b_cpu, in);
	CHECK(same_elements(a, a_cpu));
	CHECK(same_elements(b, b_cpu));
}

TEST_CASE("Metal: MapOverlap and MapPool 3D and 4D")
{
	on_device(o_cube, o_cube_cpu);
	on_device(o_cube_index, o_cube_index_cpu);
	skepu::PRNG prng_device(9), prng_host(9);
	o_cube_index.setPRNG(prng_device);
	o_cube_index_cpu.setPRNG(prng_host);
	on_device(o_hyper, o_hyper_cpu);
	on_device(p_cube, p_cube_cpu);
	on_device(p_hyper, p_hyper_cpu);

	// 3D: the edge modes, the overlaps, mirror mode, strides, an input that is smaller than the result
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad, skepu::Edge::None})
		for (std::array<int, 3> overlap : {std::array<int, 3>{1, 1, 1}, {1, 2, 1}, {2, 1, 3}})
			for (int stride : {1, 2})
			{
				if (stride != 1 && edge == skepu::Edge::None)
					continue; // the strided positions would be outside the input
				both(o_cube, o_cube_cpu, [&](auto &s) { s.setOverlap(overlap[0], overlap[1], overlap[2]); s.setEdgeMode(edge); s.setPad(4); s.setStride(stride, stride, stride); });
				const size_t a = 7, b = 9, c = 6;
				const size_t extra[3] = {edge == skepu::Edge::None ? (size_t)(2 * overlap[0]) : 0, edge == skepu::Edge::None ? (size_t)(2 * overlap[1]) : 0, edge == skepu::Edge::None ? (size_t)(2 * overlap[2]) : 0};
				skepu::Tensor3<int> in(a + extra[0], b + extra[1], c + extra[2]), out(a, b, c), out_cpu(a, b, c);
				fill_any(in);
				o_cube(out, in);
				o_cube_cpu(out_cpu, in);
				const bool ok = used(o_cube) == skepu::Backend::Type::Metal && same_elements(out, out_cpu);
				if (!ok) std::printf("  3D, edge %s, overlap %d %d %d, stride %d\n", name(edge), overlap[0], overlap[1], overlap[2], stride);
				CHECK(ok);
			}
	both(o_cube, o_cube_cpu, [&](auto &s) { s.setOverlap(1, 2, 1); s.setEdgeMode(skepu::Edge::None); s.setStride(1, 1, 1); });
	{
		skepu::Tensor3<int> in(8, 9, 7), out(8, 9, 7, "", -1), out_cpu(8, 9, 7, "", -1);
		fill_any(in);
		o_cube(out, in);
		o_cube_cpu(out_cpu, in);
		CHECK(used(o_cube) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad})
	{
		both(o_cube, o_cube_cpu, [&](auto &s) { s.setOverlap(1, 1, 1); s.setEdgeMode(edge); s.setPad(2); });
		skepu::Tensor3<int> small(2, 3, 4), big(6, 7, 8), big_cpu(6, 7, 8);
		fill_any(small);
		o_cube(big, small);
		o_cube_cpu(big_cpu, small);
		const bool ok = used(o_cube) == skepu::Backend::Type::Metal && same_elements(big, big_cpu);
		if (!ok) std::printf("  3D expanding, edge %s\n", name(edge));
		CHECK(ok);
	}

	// 3D with the index, random numbers and a uniform; update modes
	both(o_cube_index, o_cube_index_cpu, [&](auto &s) { s.setOverlap(1, 1, 2); s.setEdgeMode(skepu::Edge::Duplicate); });
	{
		skepu::Tensor3<int> in(6, 8, 7), out(6, 8, 7), out_cpu(6, 8, 7);
		fill_any(in);
		o_cube_index(out, in, 3);
		o_cube_index_cpu(out_cpu, in, 3);
		CHECK(used(o_cube_index) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}
	for (skepu::UpdateMode mode : {skepu::UpdateMode::Red, skepu::UpdateMode::Black, skepu::UpdateMode::RedBlack})
	{
		both(o_cube, o_cube_cpu, [&](auto &s) { s.setOverlap(1, 1, 1); s.setEdgeMode(skepu::Edge::Pad); s.setPad(1); s.setUpdateMode(mode); });
		skepu::Tensor3<int> in(6, 8, 7), out(6, 8, 7, "", 0), out_cpu(6, 8, 7, "", 0);
		fill_any(in);
		o_cube(out, in);
		o_cube_cpu(out_cpu, in);
		CHECK(used(o_cube) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}
	both(o_cube, o_cube_cpu, [&](auto &s) { s.setUpdateMode(skepu::UpdateMode::Normal); });

	// 4D
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad, skepu::Edge::None})
		for (std::array<int, 4> overlap : {std::array<int, 4>{1, 1, 1, 1}, {1, 2, 1, 0}})
		{
			both(o_hyper, o_hyper_cpu, [&](auto &s) { s.setOverlap(overlap[0], overlap[1], overlap[2], overlap[3]); s.setEdgeMode(edge); s.setPad(3); });
			const bool none = edge == skepu::Edge::None;
			skepu::Tensor4<int> in(5 + (none ? 2 * overlap[0] : 0), 6 + (none ? 2 * overlap[1] : 0), 4 + (none ? 2 * overlap[2] : 0), 7 + (none ? 2 * overlap[3] : 0));
			skepu::Tensor4<int> out(5, 6, 4, 7), out_cpu(5, 6, 4, 7);
			fill_any(in);
			o_hyper(out, in);
			o_hyper_cpu(out_cpu, in);
			const bool ok = used(o_hyper) == skepu::Backend::Type::Metal && same_elements(out, out_cpu);
			if (!ok) std::printf("  4D, edge %s, overlap %d %d %d %d\n", name(edge), overlap[0], overlap[1], overlap[2], overlap[3]);
			CHECK(ok);
		}
	{
		both(o_hyper, o_hyper_cpu, [&](auto &s) { s.setOverlap(1, 1, 1, 1); s.setEdgeMode(skepu::Edge::None); });
		skepu::Tensor4<int> in(5, 6, 5, 6), out(5, 6, 5, 6, "", -1), out_cpu(5, 6, 5, 6, "", -1);
		fill_any(in);
		o_hyper(out, in);
		o_hyper_cpu(out_cpu, in);
		CHECK(used(o_hyper) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}

	// the pools
	for (std::array<int, 3> window : {std::array<int, 3>{2, 2, 2}, {3, 2, 1}})
	{
		both(p_cube, p_cube_cpu, [&](auto &s) { s.setPoolSize(window[0], window[1], window[2]); s.setStride(window[0], window[1], window[2]); });
		skepu::Tensor3<int> in(6, 8, 6), out(6 / window[0], 8 / window[1], 6 / window[2]), out_cpu(6 / window[0], 8 / window[1], 6 / window[2]);
		fill_any(in);
		p_cube(out, in);
		p_cube_cpu(out_cpu, in);
		const bool ok = used(p_cube) == skepu::Backend::Type::Metal && same_elements(out, out_cpu);
		if (!ok) std::printf("  3D pool %d %d %d\n", window[0], window[1], window[2]);
		CHECK(ok);
	}
	{
		both(p_hyper, p_hyper_cpu, [&](auto &s) { s.setPoolSize(2, 2, 1, 2); s.setStride(2, 2, 1, 2); });
		skepu::Tensor4<int> in(4, 6, 3, 4), out(2, 3, 3, 2), out_cpu(2, 3, 3, 2);
		fill_any(in);
		p_hyper(out, in);
		p_hyper_cpu(out_cpu, in);
		CHECK(used(p_hyper) == skepu::Backend::Type::Metal);
		CHECK(same_elements(out, out_cpu));
	}
}


// the tiled kernel, forced also where it would not be chosen
TEST_CASE("Metal: MapOverlap 2D, the tiled kernel")
{
	setenv("SKEPU_METAL_TILE", "1", 1);
	on_device(o_weighted, o_weighted_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad, skepu::Edge::None})
		for (std::pair<int, int> overlap : {std::pair<int, int>{1, 1}, {2, 3}, {4, 1}, {7, 7}, {12, 10}})
			for (std::pair<size_t, size_t> size : {std::pair<size_t, size_t>{31, 37}, {64, 32}, {5, 70}, {100, 9}})
			{
				const size_t rows = size.first, cols = size.second;
				const size_t extra_rows = edge == skepu::Edge::None ? 2 * overlap.first : 0, extra_cols = edge == skepu::Edge::None ? 2 * overlap.second : 0;
				skepu::Matrix<int> in(rows + extra_rows, cols + extra_cols), out(rows, cols), out_cpu(rows, cols);
				fill(in);
				both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setOverlap(overlap.first, overlap.second); s.setEdgeMode(edge); s.setPad(7); });
				o_weighted(out, in);
				o_weighted_cpu(out_cpu, in);
				const bool ok = used(o_weighted) == skepu::Backend::Type::Metal && same(out, out_cpu);
				if (!ok) std::printf("  tiled: edge %s, overlap %d x %d, size %zu x %zu\n", name(edge), overlap.first, overlap.second, rows, cols);
				CHECK(ok);
			}

	// the mirror mode, and an input that is smaller than the result
	both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setOverlap(3, 2); s.setEdgeMode(skepu::Edge::None); });
	{
		skepu::Matrix<int> in(45, 41), out(45, 41, -1), out_cpu(45, 41, -1);
		fill(in);
		o_weighted(out, in);
		o_weighted_cpu(out_cpu, in);
		CHECK(same(out, out_cpu));
	}
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad})
	{
		both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setOverlap(2, 2); s.setEdgeMode(edge); });
		skepu::Matrix<int> small(4, 6), big(40, 50), big_cpu(40, 50);
		fill(small);
		o_weighted(big, small);
		o_weighted_cpu(big_cpu, small);
		CHECK(same(big, big_cpu));
	}

	// the update modes, the index with a container, two results, floats with a uniform, random numbers, a user type
	on_device(o_five, o_five_cpu);
	both(o_five, o_five_cpu, [&](auto &s) { s.setOverlap(2, 2); s.setEdgeMode(skepu::Edge::Pad); s.setPad(1); s.setUpdateMode(skepu::UpdateMode::RedBlack); });
	{
		skepu::Matrix<int> grid(37, 41), grid_cpu(37, 41);
		fill(grid);
		for (size_t i = 0; i < 37; ++i) for (size_t j = 0; j < 41; ++j) grid_cpu(i, j) = grid(i, j);
		o_five(grid, grid);
		o_five_cpu(grid_cpu, grid_cpu);
		CHECK(same(grid, grid_cpu));
	}
	both(o_five, o_five_cpu, [&](auto &s) { s.setUpdateMode(skepu::UpdateMode::Normal); });

	on_device(o_index, o_index_cpu);
	both(o_index, o_index_cpu, [&](auto &s) { s.setOverlap(1, 2); s.setEdgeMode(skepu::Edge::Cyclic); });
	{
		skepu::Matrix<int> in(33, 35), table(4, 5), out(33, 35), out_cpu(33, 35);
		fill(in); fill(table);
		o_index(out, in, table);
		o_index_cpu(out_cpu, in, table);
		CHECK(same(out, out_cpu));
	}
	on_device(o_two, o_two_cpu);
	both(o_two, o_two_cpu, [&](auto &s) { s.setOverlap(1, 1); s.setEdgeMode(skepu::Edge::Duplicate); });
	{
		skepu::Matrix<int> in(40, 33), a(40, 33), a_cpu(40, 33);
		skepu::Matrix<float> b(40, 33), b_cpu(40, 33);
		fill(in);
		o_two(a, b, in);
		o_two_cpu(a_cpu, b_cpu, in);
		CHECK(same(a, a_cpu));
		CHECK(near_matrices(b, b_cpu));
	}
	on_device(o_scaled, o_scaled_cpu);
	both(o_scaled, o_scaled_cpu, [&](auto &s) { s.setOverlap(1, 1); s.setEdgeMode(skepu::Edge::Pad); s.setPad(2.5f); });
	{
		skepu::Matrix<float> in(34, 36), out(34, 36), out_cpu(34, 36);
		fill(in);
		o_scaled(out, in, 0.5f, 3);
		o_scaled_cpu(out_cpu, in, 0.5f, 3);
		CHECK(near_matrices(out, out_cpu));
	}
	on_device(o_cells, o_cells_cpu);
	both(o_cells, o_cells_cpu, [&](auto &s) { s.setOverlap(1, 1); s.setEdgeMode(skepu::Edge::Duplicate); });
	{
		skepu::Matrix<Cell> in(30, 33), out(30, 33), out_cpu(30, 33);
		for (size_t i = 0; i < 30; ++i) for (size_t j = 0; j < 33; ++j) in(i, j) = Cell{(int)(i * 3 + j), 0.5f * (float)(i + j)};
		o_cells(out, in);
		o_cells_cpu(out_cpu, in);
		out.updateHost(); out_cpu.updateHost();
		bool ok = true;
		for (size_t i = 0; i < 30; ++i) for (size_t j = 0; j < 33; ++j) ok = ok && out(i, j).a == out_cpu(i, j).a && near(out(i, j).b, out_cpu(i, j).b);
		CHECK(ok);
	}
	skepu::PRNG prng_device(23), prng_host(23);
	o_random.setPRNG(prng_device);
	o_random_cpu.setPRNG(prng_host);
	on_device(o_random, o_random_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
	{
		both(o_random, o_random_cpu, [&](auto &s) { s.setOverlap(2, 3); s.setEdgeMode(edge); });
		skepu::Matrix<int> in(40, 38), out(40, 38, -1), out_cpu(40, 38, -1);
		fill(in);
		o_random(out, in);
		o_random_cpu(out_cpu, in);
		CHECK(same(out, out_cpu));
	}
	unsetenv("SKEPU_METAL_TILE");
}
