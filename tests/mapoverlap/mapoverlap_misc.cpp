#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/io.hpp>
#include <array>
#include <initializer_list>
#include <vector>
#include <test_helper_automatic_setup.hpp>

// ======== default_values ========
namespace default_values
{
int uf_1d(skepu::Region1D<int> r)
{
    int val = 0;
    for (int i = -r.oi; i <= r.oi; ++i)
        val += r(i);
    return val;
}

int uf_2d(skepu::Region2D<int> r)
{
    int val = 0;
    for (int i = -r.oi; i <= r.oi; ++i)
        for (int j = -r.oj; j <= r.oj; ++j)
            val += r(i, j);
    return val;
}

int uf_3d(skepu::Region3D<int> r)
{
    int val = 0;
    for (int i = -r.oi; i <= r.oi; ++i)
        for (int j = -r.oj; j <= r.oj; ++j)
            for (int k = -r.ok; k <= r.ok; ++k)
                val += r(i, j, k);
    return val;
}

int uf_4d(skepu::Region4D<int> r)
{
    int val = 0;
    for (int i = -r.oi; i <= r.oi; ++i)
        for (int j = -r.oj; j <= r.oj; ++j)
            for (int k = -r.ok; k <= r.ok; ++k)
                for (int l = -r.ol; l <= r.ol; ++l)
                    val += r(i, j, k, l);
    return val;
}

auto skel1D = skepu::MapOverlap(uf_1d);
auto skel2D = skepu::MapOverlap(uf_2d);
auto skel3D = skepu::MapOverlap(uf_3d);
auto skel4D = skepu::MapOverlap(uf_4d);

TEST_CASE("default_values: MapOverlap 1D")
{
    CHECK(skel1D.getEdgeMode() == skepu::Edge::Duplicate);
    CHECK(skel1D.getOverlapMode() == skepu::Overlap::RowWise);
    CHECK(skel1D.getPad() == int{});
    CHECK(skel1D.getUpdateMode() == skepu::UpdateMode::Normal);
    CHECK(skel1D.getOverlap() == 1);
}

TEST_CASE("default_values: MapOverlap 2D")
{
    CHECK(skel2D.getEdgeMode() == skepu::Edge::Duplicate);
    CHECK(skel2D.getUpdateMode() == skepu::UpdateMode::Normal);
    CHECK(skel2D.getPad() == int{});
    std::tuple<int, int> overlap = skel2D.getOverlap();
    CHECK(std::get<0>(overlap) == 1);
    CHECK(std::get<1>(overlap) == 1);
}

TEST_CASE("default_values: MapOverlap 3D")
{
    CHECK(skel3D.getEdgeMode() == skepu::Edge::Duplicate);
    CHECK(skel3D.getUpdateMode() == skepu::UpdateMode::Normal);
    CHECK(skel3D.getPad() == int{});
    std::tuple<int, int, int> overlap = skel3D.getOverlap();
    CHECK(std::get<0>(overlap) == 1);
    CHECK(std::get<1>(overlap) == 1);
    CHECK(std::get<2>(overlap) == 1);
}

TEST_CASE("default_values: MapOverlap 4D")
{
    CHECK(skel4D.getEdgeMode() == skepu::Edge::Duplicate);
    CHECK(skel4D.getUpdateMode() == skepu::UpdateMode::Normal);
    CHECK(skel4D.getPad() == int{});
    std::tuple<int, int, int, int> overlap = skel4D.getOverlap();
    CHECK(std::get<0>(overlap) == 1);
    CHECK(std::get<1>(overlap) == 1);
    CHECK(std::get<2>(overlap) == 1);
    CHECK(std::get<3>(overlap) == 1);
}
}

// ======== wide ========
namespace wide
{
// A row (row-wise) or a column (column-wise) that is longer than a thread block is in several blocks on a GPU backend:
// the elements at the borders of the blocks need the elements of the neighbouring block. All edge modes, with an
// output that is as big as the input (and shorter by the overlap on each side with the edge mode None).
int window_sum(skepu::Region1D<int> r)
{
	int res = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		res += (i + 4) * r(i);
	return res;
}

auto window = skepu::MapOverlap(window_sum);

static int input_value(size_t i, size_t j) { return (int)((i * 7 + j * 13) % 29) - 9; }

// The value of the element at 'pos' of a line of 'n' elements, with the edge mode (pad: 'pad')
static int element(const std::vector<int> &line, long pos, skepu::Edge edge, int pad)
{
	const long n = (long)line.size();
	if (pos >= 0 && pos < n)
		return line[pos];
	switch (edge)
	{
	case skepu::Edge::Duplicate: return line[pos < 0 ? 0 : n - 1];
	case skepu::Edge::Cyclic: return line[((pos % n) + n) % n];
	default: return pad;
	}
}

static std::vector<int> expected_line(const std::vector<int> &line, long overlap, skepu::Edge edge, int pad)
{
	const long n = (long)line.size();
	std::vector<int> out;
	const long first = (edge == skepu::Edge::None) ? overlap : 0, last = (edge == skepu::Edge::None) ? n - overlap : n;
	for (long c = first; c < last; ++c)
	{
		int sum = 0;
		for (long o = -overlap; o <= overlap; ++o)
			sum += (int)(o + 4) * element(line, c + o, edge, pad);
		out.push_back(sum);
	}
	return out;
}

TEST_CASE("wide: MapOverlap 1D on matrices with rows and columns longer than a thread block", "[skip-hybrid]")
{
	const long overlap = 2;
	const int pad = 5;
	window.setOverlap(overlap);
	window.setPad(pad);

	for (auto size : std::initializer_list<std::pair<size_t, size_t>>{{6, 600}, {600, 6}, {4, 1000}, {7, 513}, {300, 300}})
	{
		const size_t rows = size.first, cols = size.second;
		skepu::Matrix<int> in(rows, cols);
		for (size_t i = 0; i < rows; ++i)
			for (size_t j = 0; j < cols; ++j)
				in(i, j) = input_value(i, j);
		in.invalidateDeviceData();

		for (skepu::Overlap mode : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
			for (skepu::Edge edge : {skepu::Edge::None, skepu::Edge::Cyclic, skepu::Edge::Duplicate, skepu::Edge::Pad})
			{
				const bool row_wise = mode == skepu::Overlap::RowWise;
				const bool none = edge == skepu::Edge::None;
				if (none && (row_wise ? cols : rows) <= (size_t)(2 * overlap))
					continue;
				const size_t out_rows = (none && !row_wise) ? rows - 2 * overlap : rows;
				const size_t out_cols = (none && row_wise) ? cols - 2 * overlap : cols;
				skepu::Matrix<int> out(out_rows, out_cols, -12345);

				window.setOverlapMode(mode);
				window.setEdgeMode(edge);
				window(out, in);
				out.updateHost();

				INFO("size = " << rows << "x" << cols << ", " << (row_wise ? "row-wise" : "column-wise") << ", edge = " << skepu::to_string(edge));
				size_t wrong = 0;
				if (row_wise)
					for (size_t i = 0; i < rows; ++i)
					{
						std::vector<int> line(cols);
						for (size_t j = 0; j < cols; ++j)
							line[j] = input_value(i, j);
						const std::vector<int> expected = expected_line(line, overlap, edge, pad);
						for (size_t j = 0; j < out_cols; ++j)
							wrong += out(i, j) != expected[j];
					}
				else
					for (size_t j = 0; j < cols; ++j)
					{
						std::vector<int> line(rows);
						for (size_t i = 0; i < rows; ++i)
							line[i] = input_value(i, j);
						const std::vector<int> expected = expected_line(line, overlap, edge, pad);
						for (size_t i = 0; i < out_rows; ++i)
							wrong += out(i, j) != expected[i];
					}
				CHECK(wrong == 0);
			}
	}
}

// A column is cut into thread blocks of equal length: a height with only large divisors (a prime above the size of a block) gives as many blocks
// as it has rows, in each column. If that is more blocks than the backend launches the call must fail: it used to compute only some of the columns.
TEST_CASE("wide: MapOverlap 1D column-wise with a height that needs more thread blocks than the backend has", "[skip-hybrid]")
{
	const long overlap = 1;
	const size_t rows = 257, cols = 600;
	skepu::Matrix<int> in(rows, cols);
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			in(i, j) = input_value(i, j);
	in.invalidateDeviceData();
	skepu::Matrix<int> out(rows, cols, -12345);

	window.setOverlap(overlap);
	window.setOverlapMode(skepu::Overlap::ColWise);
	window.setEdgeMode(skepu::Edge::Duplicate);
	bool failed = false;
	try
	{
		window(out, in);
		out.updateHost();
	}
	catch (...)
	{
		failed = true;
	}

	if (!failed)
	{
		size_t wrong = 0;
		for (size_t j = 0; j < cols; ++j)
		{
			std::vector<int> line(rows);
			for (size_t i = 0; i < rows; ++i)
				line[i] = input_value(i, j);
			const std::vector<int> expected = expected_line(line, overlap, skepu::Edge::Duplicate, 0);
			for (size_t i = 0; i < rows; ++i)
				wrong += out(i, j) != expected[i];
		}
		CHECK(wrong == 0);
	}
}
}

// ======== block ========
namespace block
{
// The block of a MapOverlap on a GPU backend must be within the work-group limit and its shared-memory tile within the local memory of the device, however
// large the innermost extent and the overlap are (B0020 to B0023).

int corners_2d(skepu::Region2D<int> r) { return r(0, 0) + 3 * r(-r.oi, -r.oj) + 5 * r(r.oi, r.oj); }
int corners_3d(skepu::Region3D<int> r) { return r(0, 0, 0) + 3 * r(-r.oi, -r.oj, -r.ok) + 5 * r(r.oi, r.oj, r.ok); }
int corners_4d(skepu::Region4D<int> r) { return r(0, 0, 0, 0) + 3 * r(-r.oi, -r.oj, -r.ok, -r.ol) + 5 * r(r.oi, r.oj, r.ok, r.ol); }

auto overlap_2d = skepu::MapOverlap(corners_2d);
auto overlap_3d = skepu::MapOverlap(corners_3d);
auto overlap_4d = skepu::MapOverlap(corners_4d);

static int value(size_t i, size_t j = 0, size_t k = 0, size_t l = 0) { return (int)((i * 131 + j * 37 + k * 11 + l * 3) % 29) + 1; }

TEST_CASE("block: MapOverlap of two dimensions with an overlap that fills the local memory", "[skip-hybrid]")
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

TEST_CASE("block: MapOverlap of three dimensions with an overlap that fills the local memory", "[skip-hybrid]")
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

TEST_CASE("block: MapOverlap of four dimensions with an innermost extent above the work-group size", "[skip-hybrid]")
{
	check_4d(2, 2, 2, 300, 1);
	check_4d(2, 2, 2, 1031, 1);
}

TEST_CASE("block: MapOverlap of four dimensions with an overlap that fills the local memory", "[skip-hybrid]")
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

TEST_CASE("block: MapOverlap of four dimensions that reads all of the innermost dimension through the region", "[skip-hybrid]")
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

TEST_CASE("block: MapOverlap of one dimension with an overlap above the number of threads of a block", "[skip-hybrid]")
{
	for (auto edge : {skepu::Edge::None, skepu::Edge::Pad, skepu::Edge::Cyclic, skepu::Edge::Duplicate})
	{
		check_1d(2000, 129, edge);
		check_1d(2000, 300, edge);
	}
}

TEST_CASE("block: MapOverlap of one dimension with an overlap that fills the local memory", "[skip-hybrid]")
{
	check_1d(9000, 4000, skepu::Edge::None);
	check_1d(9000, 4000, skepu::Edge::Cyclic);
}
}

// ======== strides ========
namespace strides
{
// The region of the element (i, j) is centred on (i * stride) in the input; the outputs are also split into blocks of few threads; what lies outside the input comes from the edge mode. The strides below are
// the default, one larger in one dimension, and different in the dimensions. The edge mode None is left out: the strided centres lie outside the input.

int weighted_2d(skepu::Region2D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			sum += (i + 4) * (j + 7) * r(i, j);
	return sum;
}

int weighted_3d(skepu::Region3D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			for (int k = -r.ok; k <= r.ok; ++k)
				sum += (i + 3) * (j + 5) * (k + 7) * r(i, j, k);
	return sum;
}

auto overlap_2d = skepu::MapOverlap(weighted_2d);
int weighted_4d(skepu::Region4D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			for (int k = -r.ok; k <= r.ok; ++k)
				for (int l = -r.ol; l <= r.ol; ++l)
					sum += (i + 2) * (j + 3) * (k + 5) * (l + 7) * r(i, j, k, l);
	return sum;
}

auto overlap_3d = skepu::MapOverlap(weighted_3d);
auto overlap_4d = skepu::MapOverlap(weighted_4d);

// the element of a row-major input of the given sizes at a position that may be outside it
int fetch(const std::vector<int> &in, const std::array<long, 4> &size, const std::array<long, 4> &position, skepu::Edge edge, int pad)
{
	long index = 0;
	for (int d = 0; d < 4; ++d)
	{
		long at = position[d];
		if (at < 0 || at >= size[d])
		{
			if (edge == skepu::Edge::Pad)
				return pad;
			at = edge == skepu::Edge::Duplicate ? (at < 0 ? 0 : size[d] - 1) : ((at % size[d]) + size[d]) % size[d];
		}
		index = index * size[d] + at;
	}
	return in[index];
}

// a thread limit that splits the output into several blocks on a device (0: the default)
template<typename Skeleton>
void limit_threads(Skeleton &skeleton, size_t threads)
{
	skepu::BackendSpec spec = skepu::internalGlobalBackendSpecAccessor();
	if (threads)
		spec.setGPUThreads(threads);
	skeleton.setBackend(spec);
}

const skepu::Edge edges[] = {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad};

TEST_CASE("strides: MapOverlap 2D with strides", "[skip-hybrid]")
{
	const size_t rows = 18, cols = 21;
	skepu::Matrix<int> in(rows, cols), out(rows, cols);
	std::vector<int> host(rows * cols);
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			in(i, j) = host[i * cols + j] = (int)((i * 13 + j * 7 + i * j) % 31) - 9;

	for (size_t threads : {0, 16})
	for (skepu::Edge edge : edges)
		for (std::pair<int, int> stride : std::initializer_list<std::pair<int, int>>{{1, 1}, {2, 1}, {1, 3}, {2, 3}})
		{
			limit_threads(overlap_2d, threads);
			overlap_2d.setOverlap(1, 2);
			overlap_2d.setEdgeMode(edge);
			overlap_2d.setPad(-3);
			overlap_2d.setStride(stride.first, stride.second);
			overlap_2d(out, in);
			out.updateHost();
			bool ok = true;
			for (long i = 0; i < (long)rows; ++i)
				for (long j = 0; j < (long)cols; ++j)
				{
					int expected = 0;
					for (int di = -1; di <= 1; ++di)
						for (int dj = -2; dj <= 2; ++dj)
							expected += (di + 4) * (dj + 7) * fetch(host, {rows, cols, 1, 1}, {i * stride.first + di, j * stride.second + dj, 0, 0}, edge, -3);
					ok &= out(i, j) == expected;
				}
			CHECK(ok);
		}
	overlap_2d.setStride(1, 1);
}

TEST_CASE("strides: MapOverlap 3D with strides", "[skip-hybrid]")
{
	const size_t a = 7, b = 9, c = 6;
	skepu::Tensor3<int> in(a, b, c), out(a, b, c);
	std::vector<int> host(a * b * c);
	for (size_t i = 0; i < a * b * c; ++i)
		in.data()[i] = host[i] = (int)((i * 7 + i / 5 * 3) % 29) - 8;

	for (size_t threads : {0, 8})
	for (skepu::Edge edge : edges)
		for (std::array<int, 3> stride : std::initializer_list<std::array<int, 3>>{{1, 1, 1}, {2, 2, 2}, {1, 2, 3}})
		{
			limit_threads(overlap_3d, threads);
			overlap_3d.setOverlap(1, 2, 1);
			overlap_3d.setEdgeMode(edge);
			overlap_3d.setPad(4);
			overlap_3d.setStride(stride[0], stride[1], stride[2]);
			overlap_3d(out, in);
			out.updateHost();
			bool ok = true;
			for (long i = 0; i < (long)a; ++i)
				for (long j = 0; j < (long)b; ++j)
					for (long k = 0; k < (long)c; ++k)
					{
						int expected = 0;
						for (int di = -1; di <= 1; ++di)
							for (int dj = -2; dj <= 2; ++dj)
								for (int dk = -1; dk <= 1; ++dk)
									expected += (di + 3) * (dj + 5) * (dk + 7) * fetch(host, {(long)a, (long)b, (long)c, 1}, {i * stride[0] + di, j * stride[1] + dj, k * stride[2] + dk, 0}, edge, 4);
						ok &= out(i, j, k) == expected;
					}
			CHECK(ok);
		}
	overlap_3d.setStride(1, 1, 1);
}

TEST_CASE("strides: MapOverlap 4D with strides", "[skip-hybrid]")
{
	const size_t a = 5, b = 6, c = 4, d = 7;
	skepu::Tensor4<int> in(a, b, c, d), out(a, b, c, d);
	std::vector<int> host(a * b * c * d);
	for (size_t i = 0; i < host.size(); ++i)
		in.data()[i] = host[i] = (int)((i * 7 + i / 5 * 3) % 29) - 8;

	for (size_t threads : {0, 16})
	for (skepu::Edge edge : edges)
		for (std::array<int, 4> stride : std::initializer_list<std::array<int, 4>>{{1, 1, 1, 1}, {2, 1, 2, 1}, {1, 2, 1, 3}})
		{
			limit_threads(overlap_4d, threads);
			overlap_4d.setOverlap(1, 1, 1, 2);
			overlap_4d.setEdgeMode(edge);
			overlap_4d.setPad(5);
			overlap_4d.setStride(stride[0], stride[1], stride[2], stride[3]);
			overlap_4d(out, in);
			out.updateHost();
			bool ok = true;
			for (long i = 0; i < (long)a; ++i)
				for (long j = 0; j < (long)b; ++j)
					for (long k = 0; k < (long)c; ++k)
						for (long l = 0; l < (long)d; ++l)
						{
							int expected = 0;
							for (int di = -1; di <= 1; ++di)
								for (int dj = -1; dj <= 1; ++dj)
									for (int dk = -1; dk <= 1; ++dk)
										for (int dl = -2; dl <= 2; ++dl)
											expected += (di + 2) * (dj + 3) * (dk + 5) * (dl + 7)
												* fetch(host, {(long)a, (long)b, (long)c, (long)d}, {i * stride[0] + di, j * stride[1] + dj, k * stride[2] + dk, l * stride[3] + dl}, edge, 5);
							ok &= out(i, j, k, l) == expected;
						}
			INFO("threads " << threads << ", edge " << (int)edge << ", strides " << stride[0] << stride[1] << stride[2] << stride[3]);
			CHECK(ok);
		}
	overlap_4d.setStride(1, 1, 1, 1);
}
}
