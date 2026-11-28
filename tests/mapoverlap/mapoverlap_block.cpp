#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// The block of a MapOverlap on a GPU backend must be within the work-group limit and its shared-memory tile within the local memory of the device, however
// large the innermost extent and the overlap are (B0020 to B0023).

int corners_2d(skepu::Region2D<int> r) { return r(0, 0) + 3 * r(-r.oi, -r.oj) + 5 * r(r.oi, r.oj); }
int corners_3d(skepu::Region3D<int> r) { return r(0, 0, 0) + 3 * r(-r.oi, -r.oj, -r.ok) + 5 * r(r.oi, r.oj, r.ok); }
int corners_4d(skepu::Region4D<int> r) { return r(0, 0, 0, 0) + 3 * r(-r.oi, -r.oj, -r.ok, -r.ol) + 5 * r(r.oi, r.oj, r.ok, r.ol); }

auto overlap_2d = skepu::MapOverlap(corners_2d);
auto overlap_3d = skepu::MapOverlap(corners_3d);
auto overlap_4d = skepu::MapOverlap(corners_4d);

static int value(size_t i, size_t j = 0, size_t k = 0, size_t l = 0) { return (int)((i * 131 + j * 37 + k * 11 + l * 3) % 29) + 1; }

TEST_CASE("MapOverlap of two dimensions with an overlap that fills the local memory")
{
	const size_t n = 100, o = 40;
	skepu::Matrix<int> in(n, n), out(n, n);
	for (size_t i = 0; i < n; ++i) for (size_t j = 0; j < n; ++j) in(i, j) = value(i, j);
	overlap_2d.setOverlap(o, o);
	overlap_2d.setEdgeMode(skepu::Edge::Pad);
	overlap_2d.setPad(0);
	overlap_2d(out, in);
	out.flush();
	auto at = [&](long i, long j) { return i < 0 || j < 0 || i >= (long)n || j >= (long)n ? 0 : in(i, j); };
	for (long i = 0; i < (long)n; ++i) for (long j = 0; j < (long)n; ++j)
		REQUIRE(out(i, j) == at(i, j) + 3 * at(i - o, j - o) + 5 * at(i + o, j + o));
}

TEST_CASE("MapOverlap of three dimensions with an overlap that fills the local memory")
{
	const size_t n = 40, o = 8;
	skepu::Tensor3<int> in(n, n, n), out(n, n, n);
	for (size_t i = 0; i < n; ++i) for (size_t j = 0; j < n; ++j) for (size_t k = 0; k < n; ++k) in(i, j, k) = value(i, j, k);
	overlap_3d.setOverlap(o, o, o);
	overlap_3d.setEdgeMode(skepu::Edge::Pad);
	overlap_3d.setPad(0);
	overlap_3d(out, in);
	out.flush();
	auto at = [&](long i, long j, long k) { return i < 0 || j < 0 || k < 0 || i >= (long)n || j >= (long)n || k >= (long)n ? 0 : in(i, j, k); };
	for (long i = 0; i < (long)n; ++i) for (long j = 0; j < (long)n; ++j) for (long k = 0; k < (long)n; ++k)
		REQUIRE(out(i, j, k) == at(i, j, k) + 3 * at(i - o, j - o, k - o) + 5 * at(i + o, j + o, k + o));
}

static void check_4d(size_t ni, size_t nj, size_t nk, size_t nl, long o)
{
	skepu::Tensor4<int> in(ni, nj, nk, nl), out(ni, nj, nk, nl);
	for (size_t i = 0; i < ni; ++i) for (size_t j = 0; j < nj; ++j) for (size_t k = 0; k < nk; ++k) for (size_t l = 0; l < nl; ++l) in(i, j, k, l) = value(i, j, k, l);
	overlap_4d.setOverlap(o, o, o, o);
	overlap_4d.setEdgeMode(skepu::Edge::Pad);
	overlap_4d.setPad(0);
	overlap_4d(out, in);
	out.flush();
	auto at = [&](long i, long j, long k, long l) { return i < 0 || j < 0 || k < 0 || l < 0 || i >= (long)ni || j >= (long)nj || k >= (long)nk || l >= (long)nl ? 0 : in(i, j, k, l); };
	for (long i = 0; i < (long)ni; ++i) for (long j = 0; j < (long)nj; ++j) for (long k = 0; k < (long)nk; ++k) for (long l = 0; l < (long)nl; ++l)
		REQUIRE(out(i, j, k, l) == at(i, j, k, l) + 3 * at(i - o, j - o, k - o, l - o) + 5 * at(i + o, j + o, k + o, l + o));
}

TEST_CASE("MapOverlap of four dimensions with an innermost extent above the work-group size")
{
	check_4d(2, 2, 2, 300, 1);
	check_4d(2, 2, 2, 1031, 1);
}

TEST_CASE("MapOverlap of four dimensions with an overlap that fills the local memory")
{
	check_4d(8, 8, 8, 200, 3);
}

// A function may read the whole innermost dimension through the region, whatever the overlap along it (the convolution of the DNN library reads all the channels of
// its input): the tile holds all of that dimension when it is not split between blocks.
float all_channels(skepu::Index4D index, skepu::Region4D<float> r)
{
	float sum = 0;
	for (int m = 0; m < 3; ++m)
		sum += (m + 1) * r(0, 0, 0, m - (int)index.l);
	return sum + r(1, 0, 0, -(int)index.l) + r(0, -1, 1, -(int)index.l);
}

auto channels_4d = skepu::MapOverlap(all_channels);

TEST_CASE("MapOverlap of four dimensions that reads all of the innermost dimension through the region")
{
	const size_t ni = 2, nj = 5, nk = 5, in_l = 3, out_l = 2;
	skepu::Tensor4<float> in(ni, nj, nk, in_l), out(ni, nj, nk, out_l);
	for (size_t i = 0; i < ni; ++i) for (size_t j = 0; j < nj; ++j) for (size_t k = 0; k < nk; ++k) for (size_t l = 0; l < in_l; ++l) in(i, j, k, l) = value(i, j, k, l);
	channels_4d.setOverlap(1, 1, 1, 0);
	channels_4d.setEdgeMode(skepu::Edge::Pad);
	channels_4d.setPad(0.f);
	channels_4d(out, in);
	out.flush();
	auto at = [&](long i, long j, long k, long l) { return i < 0 || j < 0 || k < 0 || i >= (long)ni || j >= (long)nj || k >= (long)nk ? 0.f : in(i, j, k, l); };
	for (long i = 0; i < (long)ni; ++i) for (long j = 0; j < (long)nj; ++j) for (long k = 0; k < (long)nk; ++k) for (long l = 0; l < (long)out_l; ++l)
	{
		float expected = at(i + 1, j, k, 0) + at(i, j - 1, k + 1, 0);
		for (long m = 0; m < 3; ++m) expected += (m + 1) * at(i, j, k, m);
		REQUIRE(out(i, j, k, l) == Approx(expected).margin(1e-3));
	}
}

// The overlap of a one-dimensional MapOverlap is not limited by the block, and only by the local memory for the tile (B0024, B0025).

int ends_1d(skepu::Region1D<int> r) { return r(0) + 3 * r(-r.oi) + 5 * r(r.oi); }
auto overlap_1d = skepu::MapOverlap(ends_1d);

static void check_1d(size_t n, long o, skepu::Edge edge)
{
	const bool none = edge == skepu::Edge::None;
	skepu::Vector<int> in(n), out(none ? n - 2 * o : n);
	for (size_t i = 0; i < n; ++i) in(i) = value(i);
	overlap_1d.setOverlap(o);
	overlap_1d.setEdgeMode(edge);
	overlap_1d.setPad(0);
	overlap_1d(out, in);
	out.flush();
	auto at = [&](long i) {
		if (i >= 0 && i < (long)n) return in(i);
		if (edge == skepu::Edge::Pad) return 0;
		if (edge == skepu::Edge::Cyclic) return in(((i % (long)n) + (long)n) % (long)n);
		return in(i < 0 ? 0 : n - 1);
	};
	for (long i = 0; i < (long)out.size(); ++i)
	{
		const long c = none ? i + o : i;
		REQUIRE(out(i) == at(c) + 3 * at(c - o) + 5 * at(c + o));
	}
}

TEST_CASE("MapOverlap of one dimension with an overlap above the number of threads of a block")
{
	for (auto edge : {skepu::Edge::None, skepu::Edge::Pad, skepu::Edge::Cyclic, skepu::Edge::Duplicate})
	{
		check_1d(2000, 129, edge);
		check_1d(2000, 300, edge);
	}
}

TEST_CASE("MapOverlap of one dimension with an overlap that fills the local memory")
{
	check_1d(9000, 4000, skepu::Edge::None);
	check_1d(9000, 4000, skepu::Edge::Cyclic);
}
