// Each part is in its own namespace; its test cases are prefixed with its name.

#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/randomize.hpp>
#include <algorithm>
#include <vector>
#include <skepu-lib/io.hpp>
#include <test_helper_automatic_setup.hpp>
#include <array>
#include <set>
#include <utility>
#include <functional>
#include <memory>
#include <string>


// ======== mirror helpers ========

namespace mirror_check
{
template<size_t N> using Extent = std::array<long, N>;

template<size_t N>
long volume(const Extent<N> &size)
{
	long v = 1;
	for (long s : size)
		v *= s;
	return v;
}

template<size_t N>
Extent<N> unflatten(long flat, const Extent<N> &size)
{
	Extent<N> index;
	for (size_t d = N; d-- > 0;)
	{
		index[d] = flat % size[d];
		flat /= size[d];
	}
	return index;
}

// the element has its whole overlap of the given radius in the input
template<size_t N>
bool inside(const Extent<N> &index, const Extent<N> &size, long radius)
{
	for (size_t d = 0; d < N; ++d)
		if (index[d] < radius || index[d] >= size[d] - radius)
			return false;
	return true;
}

template<typename Tensor, size_t N, size_t... Is>
std::unique_ptr<Tensor> construct(const Extent<N> &size, int value, std::index_sequence<Is...>)
{
	return std::unique_ptr<Tensor>(new Tensor(size[Is]..., "", value));
}

template<typename Tensor, size_t N>
std::unique_ptr<Tensor> construct(const Extent<N> &size, int value)
{
	return construct<Tensor>(size, value, std::make_index_sequence<N>{});
}

template<size_t N>
std::string describe(const Extent<N> &size)
{
	std::string text;
	for (size_t d = 0; d < N; ++d)
		text += (d ? "x" : "") + std::to_string(size[d]);
	return text;
}

// Mirror mode (edge mode None, input of the size of the output): only the interior is computed; the other elements keep their values.
// run(out, out_a, out_b, out_i, in) calls the three skeletons; expected(index) gives the interior values of out, out_i, out_a and out_b.
// The elements of out have the overlap cross_radius, those of the others 1.
template<typename Tensor, size_t N, typename Input, typename Run, typename Expected>
void check_mirror(const Extent<N> &size, Input input, Run run, Expected expected, long cross_radius)
{
	const long total = volume(size);
	auto in = construct<Tensor>(size, 0), out = construct<Tensor>(size, 0), out_a = construct<Tensor>(size, 0),
		out_b = construct<Tensor>(size, 0), out_i = construct<Tensor>(size, 0);
	for (long flat = 0; flat < total; ++flat)
	{
		in->getAddress()[flat] = input(unflatten(flat, size));
		out->getAddress()[flat] = 1000 + (int)flat;
		out_a->getAddress()[flat] = -5;
		out_b->getAddress()[flat] = 77;
		out_i->getAddress()[flat] = 3;
	}
	for (Tensor *t : {in.get(), out.get(), out_a.get(), out_b.get(), out_i.get()})
		t->invalidateDeviceData();

	run(*out, *out_a, *out_b, *out_i, *in);
	for (Tensor *t : {out.get(), out_a.get(), out_b.get(), out_i.get()})
		t->updateHost();

	INFO("size = " << describe(size));
	size_t wrong = 0;
	for (long flat = 0; flat < total; ++flat)
	{
		const Extent<N> index = unflatten(flat, size);
		const bool inner = inside(index, size, 1);
		const std::array<int, 4> e = expected(index);
		wrong += out->getAddress()[flat] != (inside(index, size, cross_radius) ? e[0] : 1000 + (int)flat);
		wrong += out_i->getAddress()[flat] != (inner ? e[1] : 3);
		wrong += out_a->getAddress()[flat] != (inner ? e[2] : -5);
		wrong += out_b->getAddress()[flat] != (inner ? e[3] : 77);
	}
	CHECK(wrong == 0);
}

// The inner elements get the numbers one after the other, and the stream is advanced over all the elements of the output
template<typename Tensor, size_t N, typename Skeleton>
void check_mirror_random(const Extent<N> &size, Skeleton &skeleton)
{
	auto in = construct<Tensor>(size, 1), out = construct<Tensor>(size, -1);
	skepu::PRNG prng(77), reference(77);
	skeleton.setPRNG(prng);
	skeleton(*out, *in);
	out->updateHost();

	size_t wrong = 0;
	long interior = 0;
	const long total = volume(size);
	for (long flat = 0; flat < total; ++flat)
	{
		if (!inside(unflatten(flat, size), size, 1))
			wrong += out->getAddress()[flat] != -1;
		else
		{
			++interior;
			wrong += out->getAddress()[flat] != (int)(reference.get() % 1000) + 1;
		}
	}
	CHECK(wrong == 0);
	reference.forward(total - interior);
	CHECK(prng.get() == reference.get());
}

// No element has its whole overlap in the input: nothing is computed, the output keeps its values, and the random numbers are used
template<typename Tensor, size_t N, typename Skeleton>
void check_mirror_too_small(const Extent<N> &size, Skeleton &skeleton)
{
	auto in = construct<Tensor>(size, 1), out = construct<Tensor>(size, 7);
	skepu::PRNG prng(5), reference(5);
	skeleton.setPRNG(prng);
	skeleton(*out, *in);
	out->updateHost();

	const long total = volume(size);
	size_t wrong = 0;
	for (long flat = 0; flat < total; ++flat)
		wrong += out->getAddress()[flat] != 7;
	CHECK(wrong == 0);
	reference.forward(total);
	CHECK(prng.get() == reference.get());
}
}

// ======== mapoverlap_2d_mirror ========

namespace mapoverlap_2d_mirror_part
{
// Mirror mode (edge mode None, input of the size of the output): only the interior is computed; the other elements keep their values.
int cross(skepu::Region2D<int> r) { return r(-1, 0) + 2 * r(1, 0) - r(0, -1) + r(0, 1) + 3 * r(0, 0) + r(-2, 1) - r(2, -2); }
int cross_indexed(skepu::Index2D i, skepu::Region2D<int> r) { return r(-1, -1) + r(1, 1) + (int)(i.row) * 100 + (int)(i.col); }
skepu::multiple<int, int> cross_two(skepu::Region2D<int> r) { return skepu::ret(r(-1, 0) + r(1, 0), r(0, -1) - r(0, 1)); }

auto cross_skeleton = skepu::MapOverlap(cross);
auto cross_indexed_skeleton = skepu::MapOverlap(cross_indexed);
auto cross_two_skeleton = skepu::MapOverlap(cross_two);

static int input_value(long i, long j) { return (int)((i * 7 + j * 3) % 13) - 4; }

TEST_CASE("mapoverlap_2d_mirror: MapOverlap 2D, mirror mode (edge mode None, input of the size of the output)")
{
	using namespace mirror_check;
	cross_skeleton.setOverlap(2, 2);
	cross_indexed_skeleton.setOverlap(1, 1);
	cross_two_skeleton.setOverlap(1, 1);
	cross_skeleton.setEdgeMode(skepu::Edge::None);
	cross_indexed_skeleton.setEdgeMode(skepu::Edge::None);
	cross_two_skeleton.setEdgeMode(skepu::Edge::None);

	auto input = [](const Extent<2> &p) { return input_value(p[0], p[1]); };
	auto expected = [&](const Extent<2> &p)
	{
		const long i = p[0], j = p[1];
		return std::array<int, 4>{
			input_value(i - 1, j) + 2 * input_value(i + 1, j) - input_value(i, j - 1) + input_value(i, j + 1) + 3 * input_value(i, j) + input_value(i - 2, j + 1) - input_value(i + 2, j - 2),
			input_value(i - 1, j - 1) + input_value(i + 1, j + 1) + (int)i * 100 + (int)j,
			input_value(i - 1, j) + input_value(i + 1, j),
			input_value(i, j - 1) - input_value(i, j + 1)};
	};
	auto run = [&](skepu::Matrix<int> &out, skepu::Matrix<int> &out_a, skepu::Matrix<int> &out_b, skepu::Matrix<int> &out_i, skepu::Matrix<int> &in)
	{
		cross_skeleton(out, in);
		cross_indexed_skeleton(out_i, in);
		cross_two_skeleton(out_a, out_b, in);
	};
	for (Extent<2> size : std::vector<Extent<2>>{{9, 7}, {40, 40}, {100, 70}, {17, 300}, {300, 300}})
		check_mirror<skepu::Matrix<int>>(size, input, run, expected, 2);
}

}


// ======== mapoverlap_in_place ========

namespace mapoverlap_in_place_part
{
float update_mapoverlap(skepu::Region1D<float> r)
{
	return (r(-1) + r(1)) / 2;
}

auto update = skepu::MapOverlap(update_mapoverlap);

float update_mapoverlap_2d(skepu::Region2D<float> r)
{
	return (r(-1, 0) + r(1, 0) + r(0, -1) + r(0, 1)) / 4;
}

auto update_2d = skepu::MapOverlap(update_mapoverlap_2d);

TEST_CASE("mapoverlap_in_place: MapOverlap in place")
{
	const size_t size{100};
	
	// MapOverlap in place
	// Valid only for Red-Black update pattern with edge mode other than Cyclic
	// and as long as the result container is not also passed as a random-access input

	skepu::Vector<float> domain(size, 0);
	skepu::randomize::uniform(domain, 0.f, 2.f);
	domain.flush();   // the elements are read on the host below
	
	// The result on the host: the red elements (the odd ones) first, then the black ones (the even ones), each from the latest values
	std::vector<float> expected(size);
	for (size_t i = 0; i < size; ++i)
		expected[i] = domain(i);
	auto at = [&](long i) { return expected[std::min<long>(std::max<long>(i, 0), size - 1)]; };   // edge mode Duplicate
	for (size_t i = 1; i < size; i += 2)
		expected[i] = (at(i - 1) + at(i + 1)) / 2;
	for (size_t i = 0; i < size; i += 2)
		expected[i] = (at(i - 1) + at(i + 1)) / 2;
	
	update.setOverlap(1);
	update.setEdgeMode(skepu::Edge::Duplicate);
	update.setUpdateMode(skepu::UpdateMode::RedBlack);
	
	update(domain, domain);
	
	skepu::external(skepu::read(domain), [&]
	{
		for (size_t i = 0; i < size; ++i)
			CHECK(domain(i) == Approx(expected[i]));
	});
}

TEST_CASE("mapoverlap_in_place: iterated red-black sweeps, vector and matrix")
{
	update.setOverlap(1);
	update.setEdgeMode(skepu::Edge::Duplicate);
	update.setUpdateMode(skepu::UpdateMode::RedBlack);
	update_2d.setOverlap(1, 1);
	update_2d.setEdgeMode(skepu::Edge::Duplicate);
	update_2d.setUpdateMode(skepu::UpdateMode::RedBlack);
	
	// the black pass of a sweep uses the elements that the red pass has computed
	for (size_t n : {7, 20, 33})
	{
		std::vector<float> expected(n);
		skepu::Vector<float> v(n);
		for (size_t i = 0; i < n; ++i)
			v(i) = expected[i] = (float)((i * 7) % 11);
		
		auto at = [&](long i) { return expected[std::min<long>(std::max<long>(i, 0), n - 1)]; };
		for (int step = 0; step < 5; ++step)
		{
			for (size_t parity : {1, 0})
				for (size_t i = parity; i < n; i += 2)
					expected[i] = (at(i - 1) + at(i + 1)) / 2;
			update(v, v);
		}
		
		v.flush();
		for (size_t i = 0; i < n; ++i)
		{
			INFO("vector " << n << ", i " << i);
			CHECK(v(i) == Approx(expected[i]));
		}
	}
	
	for (auto dims : std::vector<std::pair<size_t, size_t>>{{4, 6}, {9, 8}, {16, 5}, {33, 7}})
	{
		const long rows = dims.first, cols = dims.second;
		std::vector<float> expected(rows * cols);
		skepu::Matrix<float> m(rows, cols);
		for (long i = 0; i < rows; ++i)
			for (long j = 0; j < cols; ++j)
				m(i, j) = expected[i * cols + j] = (float)((i * 5 + j * 3) % 13);
		
		auto at = [&](long i, long j) { return expected[std::min<long>(std::max<long>(i, 0), rows - 1) * cols + std::min<long>(std::max<long>(j, 0), cols - 1)]; };
		for (int step = 0; step < 5; ++step)
		{
			for (long parity : {1, 0})
				for (long i = 0; i < rows; ++i)
					for (long j = 0; j < cols; ++j)
						if ((i + j) % 2 == parity)
							expected[i * cols + j] = (at(i - 1, j) + at(i + 1, j) + at(i, j - 1) + at(i, j + 1)) / 4;
			update_2d(m, m);
		}
		
		m.flush();
		for (long i = 0; i < rows; ++i)
			for (long j = 0; j < cols; ++j)
			{
				INFO("matrix " << rows << "x" << cols << ", at " << i << "," << j);
				CHECK(m(i, j) == Approx(expected[i * cols + j]));
			}
	}
}
}


// ======== mapoverlap_updatemode ========

namespace mapoverlap_updatemode_part
{
int updatemode_1d_uf(skepu::Region1D<int> r)
{
	return 1;
}

int updatemode_2d_uf(skepu::Region2D<int> r)
{
	return 1;
}


auto updatemode_1d = skepu::MapOverlap(updatemode_1d_uf);
auto updatemode_2d = skepu::MapOverlap(updatemode_2d_uf);


TEST_CASE("mapoverlap_updatemode: MapOverlap update mode 1D")
{
	const size_t size{17};
  
  skepu::Vector<int> v(size), resR(size, 0), resB(size, 0), resRB(size, 0);
  
	updatemode_1d.setEdgeMode(skepu::Edge::Pad);
  
  updatemode_1d.setUpdateMode(skepu::UpdateMode::Red);
  updatemode_1d(resR, v);
	
  skepu::external(skepu::read(resR), [&]
	{
    for (size_t i = 0; i < size; ++i)
      CHECK(resR(i) == ((i % 2 == 0) ? 0 : 1));
  });
	skepu::io::cout << resR << "\n";
	
	updatemode_1d.setUpdateMode(skepu::UpdateMode::Black);
  updatemode_1d(resB, v);
	
  skepu::external(skepu::read(resB), [&]
	{
    for (size_t i = 0; i < size; ++i)
      CHECK(resB(i) == ((i % 2 == 0) ? 1 : 0));
  });
	skepu::io::cout << resB << "\n";
	
	
  updatemode_1d.setUpdateMode(skepu::UpdateMode::RedBlack);
  updatemode_1d(resRB, v);
	
  skepu::external(skepu::read(resRB), [&]
	{
    for (size_t i = 0; i < size; ++i)
      CHECK(resRB(i) == 1);
  });
	skepu::io::cout << resRB << "\n";
	
}


TEST_CASE("mapoverlap_updatemode: MapOverlap update mode 2D")
{
	const size_t size_i{20}, size_j{31};
  
  skepu::Matrix<int> m(size_i, size_j), resR(size_i, size_j, 0), resB(size_i, size_j, 0), resRB(size_i, size_j, 0);
  
	updatemode_2d.setEdgeMode(skepu::Edge::Pad);
  
  updatemode_2d.setUpdateMode(skepu::UpdateMode::Red);
  updatemode_2d(resR, m);
	
  skepu::external(skepu::read(resR), [&]
	{
    for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
      	CHECK(resR(i, j) == (((i + j) % 2 == 0) ? 0 : 1));
  });
	skepu::io::cout << resR << "\n";
	
	updatemode_2d.setUpdateMode(skepu::UpdateMode::Black);
  updatemode_2d(resB, m);
	
  skepu::external(skepu::read(resB), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
      	CHECK(resB(i, j) == (((i + j) % 2 == 0) ? 1 : 0));
  });
	skepu::io::cout << resB << "\n";
	
	
  updatemode_2d.setUpdateMode(skepu::UpdateMode::RedBlack);
  updatemode_2d(resRB, m);
	
  skepu::external(skepu::read(resRB), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
      	CHECK(resRB(i, j) == 1);
  });
	skepu::io::cout << resRB << "\n";
	
}


// ------------------------------------------------
//   The update modes in all the variants of MapOverlap
// ------------------------------------------------

// The elements of the output that a mode computes: all of them, or the red (odd) or black (even) ones, by the parity of the sum of the indices
static const int sentinel = -77;

static bool computed(skepu::UpdateMode mode, size_t index_sum)
{
	switch (mode)
	{
		case skepu::UpdateMode::Red:   return index_sum % 2 == 1;
		case skepu::UpdateMode::Black: return index_sum % 2 == 0;
		default:                       return true;
	}
}

static const skepu::UpdateMode all_modes[] = {skepu::UpdateMode::Normal, skepu::UpdateMode::Red, skepu::UpdateMode::Black, skepu::UpdateMode::RedBlack};

// The value of an element depends on its index and on its input, so that also the indices and the regions are checked
int um_index_1d(skepu::Index1D i, skepu::Region1D<int> r) { return (int)i.i * 10 + r(0) + r(-1) - r(1); }
int um_index_2d(skepu::Index2D i, skepu::Region2D<int> r) { return (int)(i.row * 100 + i.col) * 10 + r(0, 0) + r(-1, 0) - r(0, 1); }
int um_index_3d(skepu::Index3D i, skepu::Region3D<int> r) { return (int)(i.i * 100 + i.j * 10 + i.k) * 10 + r(0, 0, 0) + r(-1, 0, 0) - r(0, 0, 1); }
int um_index_4d(skepu::Index4D i, skepu::Region4D<int> r) { return (int)(i.i * 1000 + i.j * 100 + i.k * 10 + i.l) * 10 + r(0, 0, 0, 0) + r(-1, 0, 0, 0) - r(0, 0, 0, 1); }

auto um_skeleton_1d = skepu::MapOverlap(um_index_1d);
auto um_skeleton_2d = skepu::MapOverlap(um_index_2d);
auto um_skeleton_3d = skepu::MapOverlap(um_index_3d);
auto um_skeleton_4d = skepu::MapOverlap(um_index_4d);

static int um_input(long i, long j = 0, long k = 0, long l = 0) { return (int)((i * 3 + j * 5 + k * 7 + l * 11) % 17) - 6; }

// The edge mode Duplicate with overlap 1: the input outside is the nearest element
static long um_clamp(long i, long size) { return std::min(std::max(i, 0L), size - 1); }

// The edge modes Duplicate and None, and the mirror mode (None with an output of the size of the input), with every update mode.
// run(mode, edge, out, in) calls the skeleton; expected(index, at) is the value of a computed element, with at(index) reading the input as the edge mode does.
template<typename Tensor, size_t N, typename Input, typename Run, typename Expected>
static void check_update_modes(const mirror_check::Extent<N> &size, skepu::Edge edge, bool mirror, Input input, Run run, Expected expected)
{
	using namespace mirror_check;
	const long shift = (edge == skepu::Edge::None && !mirror) ? 1 : 0;
	Extent<N> out_size;
	for (size_t d = 0; d < N; ++d)
		out_size[d] = size[d] - 2 * shift;

	auto in = construct<Tensor>(size, 0);
	for (long flat = 0; flat < volume(size); ++flat)
		in->getAddress()[flat] = input(unflatten(flat, size));
	in->invalidateDeviceData();

	const std::function<int(const Extent<N> &)> at = [&](const Extent<N> &q)
	{
		long flat = 0;
		for (size_t d = 0; d < N; ++d)
			flat = flat * size[d] + um_clamp(q[d] + shift, size[d]);
		return in->getAddress()[flat];
	};

	for (skepu::UpdateMode mode : all_modes)
	{
		auto out = construct<Tensor>(out_size, sentinel);
		run(mode, edge, *out, *in);
		out->flush();
		in->updateHost();

		for (long flat = 0; flat < volume(out_size); ++flat)
		{
			const Extent<N> index = unflatten(flat, out_size);
			size_t index_sum = 0;
			for (long x : index)
				index_sum += x;
			const bool interior = !mirror || inside(index, size, 1);
			const int want = (interior && computed(mode, index_sum)) ? expected(index, at) : sentinel;
			INFO("size " << describe(size) << ", edge " << (int)edge << ", mirror " << mirror << ", mode " << skepu::to_string(mode) << ", index " << describe(index));
			CHECK(out->getAddress()[flat] == want);
		}
	}
}


TEST_CASE("mapoverlap_updatemode: MapOverlap update modes, 1D vector, edge modes Duplicate, None and mirror mode")
{
	for (size_t size : {2, 3, 17, 100, 1031})
		for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None, skepu::Edge::Pad})
			for (bool mirror : {false, true})
			{
				if (mirror && edge != skepu::Edge::None)
					continue;
				if (edge == skepu::Edge::None && !mirror && size < 3)
					continue;
				
				// The edge mode None without mirror mode: the input has the overlap more on each side
				const long in_size = (edge == skepu::Edge::None && !mirror) ? size : size;
				const long out_size = (edge == skepu::Edge::None && !mirror) ? (long)size - 2 : (long)size;
				
				skepu::Vector<int> in(in_size);
				for (long i = 0; i < in_size; ++i)
					in(i) = um_input(i);
				
				for (skepu::UpdateMode mode : all_modes)
				{
					skepu::Vector<int> out(out_size, sentinel);
					um_skeleton_1d.setOverlap(1);
					um_skeleton_1d.setEdgeMode(edge);
					um_skeleton_1d.setPad(5);
					um_skeleton_1d.setUpdateMode(mode);
					um_skeleton_1d(out, in);
					out.flush();
					
					for (long i = 0; i < out_size; ++i)
					{
						const bool interior = !mirror || (i >= 1 && i + 1 < out_size);
						int expected = sentinel;
						if (interior && computed(mode, i))
						{
							const long c = (edge == skepu::Edge::None && !mirror) ? i + 1 : i;
							auto at = [&](long x) { return (x < 0 || x >= in_size) ? (edge == skepu::Edge::Pad ? 5 : in(um_clamp(x, in_size))) : in(x); };
							expected = (int)i * 10 + at(c) + at(c - 1) - at(c + 1);
						}
						INFO("size " << size << ", edge " << (int)edge << ", mirror " << mirror << ", mode " << skepu::to_string(mode) << ", i " << i);
						CHECK(out(i) == expected);
					}
				}
			}
	um_skeleton_1d.setUpdateMode(skepu::UpdateMode::Normal);
}


TEST_CASE("mapoverlap_updatemode: MapOverlap update modes, 1D row-wise and column-wise")
{
	for (auto dims : std::vector<std::pair<size_t, size_t>>{{3, 3}, {7, 10}, {10, 7}, {33, 40}, {40, 33}})
		for (skepu::Overlap overlap_mode : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
			for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
			{
				const long rows = dims.first, cols = dims.second;
				skepu::Matrix<int> in(rows, cols);
				for (long i = 0; i < rows; ++i)
					for (long j = 0; j < cols; ++j)
						in(i, j) = um_input(i, j);
				
				// Row-wise, the index of the user function is the column, and column-wise it is the row
				const long out_rows = (edge == skepu::Edge::None && overlap_mode == skepu::Overlap::ColWise) ? rows - 2 : rows;
				const long out_cols = (edge == skepu::Edge::None && overlap_mode == skepu::Overlap::RowWise) ? cols - 2 : cols;
				
				for (skepu::UpdateMode mode : all_modes)
				{
					skepu::Matrix<int> out(out_rows, out_cols, sentinel);
					um_skeleton_1d.setOverlap(1);
					um_skeleton_1d.setOverlapMode(overlap_mode);
					um_skeleton_1d.setEdgeMode(edge);
					um_skeleton_1d.setUpdateMode(mode);
					um_skeleton_1d(out, in);
					out.flush();
					
					for (long i = 0; i < out_rows; ++i)
						for (long j = 0; j < out_cols; ++j)
						{
							const bool row_wise = overlap_mode == skepu::Overlap::RowWise;
							const long idx = row_wise ? j : i;
							const long shift = (edge == skepu::Edge::None) ? 1 : 0;
							auto at = [&](long x) { return row_wise ? in(i, um_clamp(x + shift, cols)) : in(um_clamp(x + shift, rows), j); };
							const int expected = computed(mode, idx) ? (int)idx * 10 + at(idx) + at(idx - 1) - at(idx + 1) : sentinel;
							INFO("dims " << rows << "x" << cols << ", row-wise " << row_wise << ", edge " << (int)edge << ", mode " << skepu::to_string(mode) << ", i " << i << ", j " << j);
							CHECK(out(i, j) == expected);
						}
				}
			}
	um_skeleton_1d.setOverlapMode(skepu::Overlap::RowWise);
	um_skeleton_1d.setUpdateMode(skepu::UpdateMode::Normal);
}


TEST_CASE("mapoverlap_updatemode: MapOverlap update modes, 2D, edge modes Duplicate and None, and mirror mode")
{
	using namespace mirror_check;
	auto input = [](const Extent<2> &p) { return um_input(p[0], p[1]); };
	auto expected = [](const Extent<2> &p, const std::function<int(const Extent<2> &)> &at)
	{
		const long i = p[0], j = p[1];
		return (int)(i * 100 + j) * 10 + at({i, j}) + at({i - 1, j}) - at({i, j + 1});
	};
	auto run = [](skepu::UpdateMode mode, skepu::Edge edge, skepu::Matrix<int> &out, skepu::Matrix<int> &in)
	{
		um_skeleton_2d.setOverlap(1, 1);
		um_skeleton_2d.setEdgeMode(edge);
		um_skeleton_2d.setUpdateMode(mode);
		um_skeleton_2d(out, in);
	};
	for (Extent<2> size : std::vector<Extent<2>>{{3, 3}, {5, 8}, {20, 31}, {41, 40}})
		for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
			for (bool mirror : {false, true})
				if (!mirror || edge == skepu::Edge::None)
					check_update_modes<skepu::Matrix<int>>(size, edge, mirror, input, run, expected);
	um_skeleton_2d.setUpdateMode(skepu::UpdateMode::Normal);
}


TEST_CASE("mapoverlap_updatemode: MapOverlap update modes, 3D")
{
	using namespace mirror_check;
	auto input = [](const Extent<3> &p) { return um_input(p[0], p[1], p[2]); };
	auto expected = [](const Extent<3> &p, const std::function<int(const Extent<3> &)> &at)
	{
		const long i = p[0], j = p[1], k = p[2];
		return (int)(i * 100 + j * 10 + k) * 10 + at({i, j, k}) + at({i - 1, j, k}) - at({i, j, k + 1});
	};
	auto run = [](skepu::UpdateMode mode, skepu::Edge edge, skepu::Tensor3<int> &out, skepu::Tensor3<int> &in)
	{
		um_skeleton_3d.setOverlap(1, 1, 1);
		um_skeleton_3d.setEdgeMode(edge);
		um_skeleton_3d.setUpdateMode(mode);
		um_skeleton_3d(out, in);
	};
	for (Extent<3> size : std::vector<Extent<3>>{{3, 3, 3}, {5, 6, 7}, {9, 8, 10}, {4, 21, 5}})
		for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
			for (bool mirror : {false, true})
				if (!mirror || edge == skepu::Edge::None)
					check_update_modes<skepu::Tensor3<int>>(size, edge, mirror, input, run, expected);
	um_skeleton_3d.setUpdateMode(skepu::UpdateMode::Normal);
}


TEST_CASE("mapoverlap_updatemode: MapOverlap update modes, 4D")
{
	using namespace mirror_check;
	auto input = [](const Extent<4> &p) { return um_input(p[0], p[1], p[2], p[3]); };
	auto expected = [](const Extent<4> &p, const std::function<int(const Extent<4> &)> &at)
	{
		const long i = p[0], j = p[1], k = p[2], l = p[3];
		return (int)(i * 1000 + j * 100 + k * 10 + l) * 10 + at({i, j, k, l}) + at({i - 1, j, k, l}) - at({i, j, k, l + 1});
	};
	auto run = [](skepu::UpdateMode mode, skepu::Edge edge, skepu::Tensor4<int> &out, skepu::Tensor4<int> &in)
	{
		um_skeleton_4d.setOverlap(1, 1, 1, 1);
		um_skeleton_4d.setEdgeMode(edge);
		um_skeleton_4d.setUpdateMode(mode);
		um_skeleton_4d(out, in);
	};
	for (Extent<4> size : std::vector<Extent<4>>{{3, 3, 3, 3}, {5, 5, 6, 7}, {4, 4, 5, 30}})
		for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
			for (bool mirror : {false, true})
				if (!mirror || edge == skepu::Edge::None)
					check_update_modes<skepu::Tensor4<int>>(size, edge, mirror, input, run, expected);
	um_skeleton_4d.setUpdateMode(skepu::UpdateMode::Normal);
}


// ------------------------------------------------
//   Random numbers cannot be combined with the update modes
// ------------------------------------------------

int um_random_1d(skepu::Random<1> rnd, skepu::Region1D<int> r) { return (int)(rnd.get() % 1000) + r(0); }
int um_random_2d(skepu::Random<1> rnd, skepu::Region2D<int> r) { return (int)(rnd.get() % 1000) + r(0, 0); }
int um_random_3d(skepu::Random<1> rnd, skepu::Region3D<int> r) { return (int)(rnd.get() % 1000) + r(0, 0, 0); }
int um_random_4d(skepu::Random<1> rnd, skepu::Region4D<int> r) { return (int)(rnd.get() % 1000) + r(0, 0, 0, 0); }

auto um_random_skeleton_1d = skepu::MapOverlap(um_random_1d);
auto um_random_skeleton_2d = skepu::MapOverlap(um_random_2d);
auto um_random_skeleton_3d = skepu::MapOverlap(um_random_3d);
auto um_random_skeleton_4d = skepu::MapOverlap(um_random_4d);

TEST_CASE("mapoverlap_updatemode: MapOverlap update modes with random numbers fail with an error")
{
	skepu::Vector<int> v(20, 1), v_out(20, 0);
	skepu::Matrix<int> m(8, 9, 1), m_out(8, 9, 0);
	skepu::Tensor3<int> t3(5, 6, 7), t3_out(5, 6, 7);
	skepu::Tensor4<int> t4(4, 5, 6, 3), t4_out(4, 5, 6, 3);
	skepu::PRNG prng(5);
	um_random_skeleton_1d.setPRNG(prng);
	um_random_skeleton_2d.setPRNG(prng);
	um_random_skeleton_3d.setPRNG(prng);
	um_random_skeleton_4d.setPRNG(prng);
	
	for (skepu::UpdateMode mode : {skepu::UpdateMode::Red, skepu::UpdateMode::Black, skepu::UpdateMode::RedBlack})
	{
		um_random_skeleton_1d.setUpdateMode(mode);
		um_random_skeleton_2d.setUpdateMode(mode);
		um_random_skeleton_3d.setUpdateMode(mode);
		um_random_skeleton_4d.setUpdateMode(mode);
		CHECK_THROWS_WITH(um_random_skeleton_1d(v_out, v), Catch::Contains("update modes"));
		CHECK_THROWS_WITH(um_random_skeleton_2d(m_out, m), Catch::Contains("update modes"));
		CHECK_THROWS_WITH(um_random_skeleton_3d(t3_out, t3), Catch::Contains("update modes"));
		CHECK_THROWS_WITH(um_random_skeleton_4d(t4_out, t4), Catch::Contains("update modes"));
	}
	
	// The mode Normal works
	um_random_skeleton_1d.setUpdateMode(skepu::UpdateMode::Normal);
	um_random_skeleton_2d.setUpdateMode(skepu::UpdateMode::Normal);
	um_random_skeleton_3d.setUpdateMode(skepu::UpdateMode::Normal);
	um_random_skeleton_4d.setUpdateMode(skepu::UpdateMode::Normal);
	CHECK_NOTHROW(um_random_skeleton_1d(v_out, v));
	CHECK_NOTHROW(um_random_skeleton_2d(m_out, m));
	CHECK_NOTHROW(um_random_skeleton_3d(t3_out, t3));
	CHECK_NOTHROW(um_random_skeleton_4d(t4_out, t4));
}
}


// ======== mapoverlap_1d_mirror ========

namespace mapoverlap_1d_mirror_part
{
// Mirror mode (edge mode None, input of the size of the output): only the interior is computed; the other elements keep their values.
// Vectors, and matrices row-wise and column-wise.
int cross(skepu::Region1D<int> r) { return r(-2) + 3 * r(-1) + 5 * r(0) - 7 * r(1) + 11 * r(2); }
int cross_indexed(skepu::Index1D i, skepu::Region1D<int> r) { return r(-1) + r(1) + (int)(i.i) * 100; }
skepu::multiple<int, int> cross_two(skepu::Region1D<int> r) { return skepu::ret(r(-1) + r(1), r(0) - r(1)); }
int random_element(skepu::Random<1> rnd, skepu::Region1D<int> r) { return (int)(rnd.get() % 1000) + r(0); }

auto cross_skeleton = skepu::MapOverlap(cross);
auto cross_indexed_skeleton = skepu::MapOverlap(cross_indexed);
auto cross_two_skeleton = skepu::MapOverlap(cross_two);
auto random_skeleton = skepu::MapOverlap(random_element);

static int input_value(long i, long j = 0) { return (int)((i * 7 + j * 3) % 13) - 4; }

TEST_CASE("mapoverlap_1d_mirror: MapOverlap 1D, mirror mode on vectors")
{
	for (size_t size : {9, 40, 300, 1000, 5000})
	{
		skepu::Vector<int> in(size), out(size), out_a(size), out_b(size), out_i(size);
		for (size_t i = 0; i < size; ++i)
		{
			in(i) = input_value(i);
			out(i) = 1000 + (int)i;
			out_a(i) = -5;
			out_b(i) = 77;
			out_i(i) = 3;
		}
		for (skepu::Vector<int> *v : {&in, &out, &out_a, &out_b, &out_i})
			v->invalidateDeviceData();

		cross_skeleton.setOverlap(2);
		cross_skeleton.setEdgeMode(skepu::Edge::None);
		cross_skeleton(out, in);
		cross_indexed_skeleton.setOverlap(1);
		cross_indexed_skeleton.setEdgeMode(skepu::Edge::None);
		cross_indexed_skeleton(out_i, in);
		cross_two_skeleton.setOverlap(1);
		cross_two_skeleton.setEdgeMode(skepu::Edge::None);
		cross_two_skeleton(out_a, out_b, in);
		for (skepu::Vector<int> *v : {&out, &out_a, &out_b, &out_i})
			v->updateHost();

		INFO("size = " << size);
		size_t wrong = 0;
		auto at = [&](long i) { return input_value(i); };
		for (long i = 0; i < (long)size; ++i)
		{
			const bool inner2 = i >= 2 && i < (long)size - 2;
			const bool inner1 = i >= 1 && i < (long)size - 1;
			wrong += out(i) != (inner2 ? at(i - 2) + 3 * at(i - 1) + 5 * at(i) - 7 * at(i + 1) + 11 * at(i + 2) : 1000 + (int)i);
			wrong += out_i(i) != (inner1 ? at(i - 1) + at(i + 1) + (int)i * 100 : 3);
			wrong += out_a(i) != (inner1 ? at(i - 1) + at(i + 1) : -5);
			wrong += out_b(i) != (inner1 ? at(i) - at(i + 1) : 77);
		}
		CHECK(wrong == 0);
	}
}

TEST_CASE("mapoverlap_1d_mirror: MapOverlap 1D, mirror mode on matrices, row-wise and column-wise")
{
	for (auto size : std::initializer_list<std::pair<size_t, size_t>>{{9, 7}, {40, 40}, {100, 70}, {17, 300}, {300, 17}})
		for (auto overlapMode : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
		{
			const size_t rows = size.first, cols = size.second;
			const bool rowwise = overlapMode == skepu::Overlap::RowWise;
			skepu::Matrix<int> in(rows, cols), out(rows, cols), out_a(rows, cols), out_b(rows, cols), out_i(rows, cols);
			for (size_t i = 0; i < rows; ++i)
				for (size_t j = 0; j < cols; ++j)
				{
					in(i, j) = input_value(i, j);
					out(i, j) = 1000 + (int)(i * cols + j);
					out_a(i, j) = -5;
					out_b(i, j) = 77;
					out_i(i, j) = 3;
				}
			for (skepu::Matrix<int> *m : {&in, &out, &out_a, &out_b, &out_i})
				m->invalidateDeviceData();

			auto configure = [&](auto &skeleton)
			{
				skeleton.setEdgeMode(skepu::Edge::None);
				skeleton.setOverlapMode(overlapMode);
			};
			configure(cross_skeleton);
			configure(cross_indexed_skeleton);
			configure(cross_two_skeleton);
			cross_skeleton.setOverlap(2);
			cross_skeleton(out, in);
			cross_indexed_skeleton.setOverlap(1);
			cross_indexed_skeleton(out_i, in);
			cross_two_skeleton.setOverlap(1);
			cross_two_skeleton(out_a, out_b, in);
			for (skepu::Matrix<int> *m : {&out, &out_a, &out_b, &out_i})
				m->updateHost();

			INFO("size = " << rows << "x" << cols << (rowwise ? ", row-wise" : ", column-wise"));
			size_t wrong = 0;
			auto at = [&](long i, long j) { return input_value(i, j); };
			// along the direction of the overlap; Index1D is the position in it
			auto neighbour = [&](long i, long j, long d) { return rowwise ? at(i, j + d) : at(i + d, j); };
			for (long i = 0; i < (long)rows; ++i)
				for (long j = 0; j < (long)cols; ++j)
				{
					const long position = rowwise ? j : i, length = rowwise ? (long)cols : (long)rows;
					const bool inner2 = position >= 2 && position < length - 2;
					const bool inner1 = position >= 1 && position < length - 1;
					wrong += out(i, j) != (inner2 ? neighbour(i, j, -2) + 3 * neighbour(i, j, -1) + 5 * neighbour(i, j, 0) - 7 * neighbour(i, j, 1) + 11 * neighbour(i, j, 2) : 1000 + (int)(i * cols + j));
					wrong += out_i(i, j) != (inner1 ? neighbour(i, j, -1) + neighbour(i, j, 1) + (int)position * 100 : 3);
					wrong += out_a(i, j) != (inner1 ? neighbour(i, j, -1) + neighbour(i, j, 1) : -5);
					wrong += out_b(i, j) != (inner1 ? neighbour(i, j, 0) - neighbour(i, j, 1) : 77);
				}
			CHECK(wrong == 0);
		}
}

TEST_CASE("mapoverlap_1d_mirror: MapOverlap 1D, mirror mode and the random numbers")
{
	// The inner elements get the numbers one after the other, and the stream is advanced over all the elements of the output
	const size_t size{103};
	const long overlap{2};
	skepu::Vector<int> in(size, 1), out(size, -1);

	random_skeleton.setOverlap(overlap);
	random_skeleton.setEdgeMode(skepu::Edge::None);
	skepu::PRNG prng(77), reference(77);
	random_skeleton.setPRNG(prng);
	random_skeleton(out, in);
	out.updateHost();

	size_t wrong = 0;
	for (long i = 0; i < (long)size; ++i)
		if (i < overlap || i >= (long)size - overlap)
			wrong += out(i) != -1;
		else
			wrong += out(i) != (int)(reference.get() % 1000) + 1;
	CHECK(wrong == 0);
	reference.forward(2 * overlap);
	CHECK(prng.get() == reference.get());
}

TEST_CASE("mapoverlap_1d_mirror: MapOverlap 1D, mirror mode and a dimension that is not larger than twice the overlap")
{
	// No element has its whole overlap in the input: nothing is computed, the output keeps its values, and the random numbers are used
	random_skeleton.setOverlap(2);
	random_skeleton.setEdgeMode(skepu::Edge::None);

	for (size_t size : {1, 3, 4})
	{
		skepu::Vector<int> in(size, 1), out(size, 7);
		skepu::PRNG prng(5), reference(5);
		random_skeleton.setPRNG(prng);
		random_skeleton(out, in);
		out.updateHost();
		for (size_t i = 0; i < size; ++i)
			CHECK(out(i) == 7);
		reference.forward(size);
		CHECK(prng.get() == reference.get());
	}

	for (auto overlapMode : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
	{
		const bool rowwise = overlapMode == skepu::Overlap::RowWise;
		const size_t rows = rowwise ? 6 : 4, cols = rowwise ? 4 : 6;   // the dimension of the overlap is 4
		skepu::Matrix<int> in(rows, cols, 1), out(rows, cols, 7);
		random_skeleton.setOverlapMode(overlapMode);
		skepu::PRNG prng(5), reference(5);
		random_skeleton.setPRNG(prng);
		random_skeleton(out, in);
		out.updateHost();
		size_t wrong = 0;
		for (size_t i = 0; i < rows; ++i)
			for (size_t j = 0; j < cols; ++j)
				wrong += out(i, j) != 7;
		CHECK(wrong == 0);
		reference.forward(rows * cols);
		CHECK(prng.get() == reference.get());
	}
}
}


// ======== mapoverlap_2d_edge_modes ========

namespace mapoverlap_2d_edge_modes_part
{
// With an edge mode the input has the size of the output and every output element,
// the border included, is computed (on all backends).
int neighbor_sum(skepu::Region2D<int> r)
{
	int res = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			res += r(i, j);
	return res;
}

auto sum3x3 = skepu::MapOverlap(neighbor_sum);

TEST_CASE("mapoverlap_2d_edge_modes: MapOverlap 2D, edge modes with input and output of the same size")
{
	const size_t n{6};

	sum3x3.setOverlap(1, 1);
	sum3x3.setEdgeMode(skepu::Edge::Pad);
	sum3x3.setPad(0);

	skepu::Matrix<int> in(n, n), out(n, n, -1);
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
			in(i, j) = 1 + (int)(i * n + j);

	sum3x3(out, in);
	out.updateHost();

	for (int i = 0; i < (int)n; ++i)
		for (int j = 0; j < (int)n; ++j)
		{
			int expected = 0;
			for (int di = -1; di <= 1; ++di)
				for (int dj = -1; dj <= 1; ++dj)
					if (i + di >= 0 && i + di < (int)n && j + dj >= 0 && j + dj < (int)n)
						expected += in(i + di, j + dj);
			REQUIRE(out(i, j) == expected);
		}
}
}


// ======== mapoverlap_3d_mirror ========

namespace mapoverlap_3d_mirror_part
{
// Mirror mode (edge mode None, input of the size of the output): only the interior is computed; the other elements keep their values.
int cross(skepu::Region3D<int> r) { return r(-1, 0, 0) + 2 * r(1, 0, 0) + r(0, -1, 0) + 2 * r(0, 1, 0) + r(0, 0, -1) + 2 * r(0, 0, 1) + 3 * r(0, 0, 0); }
int cross_indexed(skepu::Index3D i, skepu::Region3D<int> r) { return r(-1, -1, -1) + r(1, 1, 1) + (int)(i.i + i.j + i.k) * 100; }
skepu::multiple<int, int> cross_two(skepu::Region3D<int> r) { return skepu::ret(r(-1, 0, 0) + r(1, 0, 0), r(0, 0, -1) - r(0, 0, 1)); }
int random_element(skepu::Random<1> rnd, skepu::Region3D<int> r) { return (int)(rnd.get() % 1000) + r(0, 0, 0); }

auto cross_skeleton = skepu::MapOverlap(cross);
auto cross_indexed_skeleton = skepu::MapOverlap(cross_indexed);
auto cross_two_skeleton = skepu::MapOverlap(cross_two);
auto random_skeleton = skepu::MapOverlap(random_element);

static int input_value(long i, long j, long k) { return (int)((i * 3 + j * 5 + k * 7) % 13) - 4; }

TEST_CASE("mapoverlap_3d_mirror: MapOverlap 3D, mirror mode (edge mode None, input of the size of the output)")
{
	using namespace mirror_check;
	cross_skeleton.setOverlap(1, 1, 1);
	cross_skeleton.setEdgeMode(skepu::Edge::None);
	cross_indexed_skeleton.setOverlap(1, 1, 1);
	cross_indexed_skeleton.setEdgeMode(skepu::Edge::None);
	cross_two_skeleton.setOverlap(1, 1, 1);
	cross_two_skeleton.setEdgeMode(skepu::Edge::None);

	auto input = [](const Extent<3> &p) { return input_value(p[0], p[1], p[2]); };
	auto expected = [&](const Extent<3> &p)
	{
		const long i = p[0], j = p[1], k = p[2];
		return std::array<int, 4>{
			input_value(i-1, j, k) + 2 * input_value(i+1, j, k) + input_value(i, j-1, k) + 2 * input_value(i, j+1, k) + input_value(i, j, k-1) + 2 * input_value(i, j, k+1) + 3 * input_value(i, j, k),
			input_value(i-1, j-1, k-1) + input_value(i+1, j+1, k+1) + (int)(i + j + k) * 100,
			input_value(i-1, j, k) + input_value(i+1, j, k),
			input_value(i, j, k-1) - input_value(i, j, k+1)};
	};
	auto run = [&](skepu::Tensor3<int> &out, skepu::Tensor3<int> &out_a, skepu::Tensor3<int> &out_b, skepu::Tensor3<int> &out_i, skepu::Tensor3<int> &in)
	{
		cross_skeleton(out, in);
		cross_indexed_skeleton(out_i, in);
		cross_two_skeleton(out_a, out_b, in);
	};
	for (Extent<3> size : std::vector<Extent<3>>{{5, 6, 7}, {4, 40, 5}})
		check_mirror<skepu::Tensor3<int>>(size, input, run, expected, 1);
}

TEST_CASE("mapoverlap_3d_mirror: MapOverlap 3D, mirror mode and the random numbers")
{
	random_skeleton.setOverlap(1, 1, 1);
	random_skeleton.setEdgeMode(skepu::Edge::None);
	mirror_check::check_mirror_random<skepu::Tensor3<int>>(mirror_check::Extent<3>{9, 8, 10}, random_skeleton);
}

TEST_CASE("mapoverlap_3d_mirror: MapOverlap 3D, mirror mode and a dimension that is not larger than twice the overlap")
{
	random_skeleton.setOverlap(1, 1, 1);
	random_skeleton.setEdgeMode(skepu::Edge::None);
	mirror_check::check_mirror_too_small<skepu::Tensor3<int>>(mirror_check::Extent<3>{2, 6, 6}, random_skeleton);
}

}


// ======== mapoverlap_4d_mirror ========

namespace mapoverlap_4d_mirror_part
{
// Mirror mode (edge mode None, input of the size of the output): only the interior is computed; the other elements keep their values.
int cross(skepu::Region4D<int> r) { return r(-1, 0, 0, 0) + 2 * r(1, 0, 0, 0) + r(0, -1, 0, 0) + 2 * r(0, 1, 0, 0) + r(0, 0, -1, 0) + 2 * r(0, 0, 1, 0) + r(0, 0, 0, -1) + 2 * r(0, 0, 0, 1) + 3 * r(0, 0, 0, 0); }
int cross_indexed(skepu::Index4D i, skepu::Region4D<int> r) { return r(-1, -1, -1, -1) + r(1, 1, 1, 1) + (int)(i.i + i.j + i.k + i.l) * 100; }
skepu::multiple<int, int> cross_two(skepu::Region4D<int> r) { return skepu::ret(r(-1, 0, 0, 0) + r(1, 0, 0, 0), r(0, 0, 0, -1) - r(0, 0, 0, 1)); }
int random_element(skepu::Random<1> rnd, skepu::Region4D<int> r) { return (int)(rnd.get() % 1000) + r(0, 0, 0, 0); }

auto cross_skeleton = skepu::MapOverlap(cross);
auto cross_indexed_skeleton = skepu::MapOverlap(cross_indexed);
auto cross_two_skeleton = skepu::MapOverlap(cross_two);
auto random_skeleton = skepu::MapOverlap(random_element);

static int input_value(long i, long j, long k, long l) { return (int)((i * 3 + j * 5 + k * 7 + l * 9) % 13) - 4; }

TEST_CASE("mapoverlap_4d_mirror: MapOverlap 4D, mirror mode (edge mode None, input of the size of the output)")
{
	using namespace mirror_check;
	cross_skeleton.setOverlap(1, 1, 1, 1);
	cross_skeleton.setEdgeMode(skepu::Edge::None);
	cross_indexed_skeleton.setOverlap(1, 1, 1, 1);
	cross_indexed_skeleton.setEdgeMode(skepu::Edge::None);
	cross_two_skeleton.setOverlap(1, 1, 1, 1);
	cross_two_skeleton.setEdgeMode(skepu::Edge::None);

	auto input = [](const Extent<4> &p) { return input_value(p[0], p[1], p[2], p[3]); };
	auto expected = [&](const Extent<4> &p)
	{
		const long i = p[0], j = p[1], k = p[2], l = p[3];
		return std::array<int, 4>{
			input_value(i-1, j, k, l) + 2 * input_value(i+1, j, k, l) + input_value(i, j-1, k, l) + 2 * input_value(i, j+1, k, l)
				+ input_value(i, j, k-1, l) + 2 * input_value(i, j, k+1, l) + input_value(i, j, k, l-1) + 2 * input_value(i, j, k, l+1) + 3 * input_value(i, j, k, l),
			input_value(i-1, j-1, k-1, l-1) + input_value(i+1, j+1, k+1, l+1) + (int)(i + j + k + l) * 100,
			input_value(i-1, j, k, l) + input_value(i+1, j, k, l),
			input_value(i, j, k, l-1) - input_value(i, j, k, l+1)};
	};
	auto run = [&](skepu::Tensor4<int> &out, skepu::Tensor4<int> &out_a, skepu::Tensor4<int> &out_b, skepu::Tensor4<int> &out_i, skepu::Tensor4<int> &in)
	{
		cross_skeleton(out, in);
		cross_indexed_skeleton(out_i, in);
		cross_two_skeleton(out_a, out_b, in);
	};
	for (Extent<4> size : std::vector<Extent<4>>{{5, 5, 6, 7}, {4, 4, 5, 30}})
		check_mirror<skepu::Tensor4<int>>(size, input, run, expected, 1);
}

TEST_CASE("mapoverlap_4d_mirror: MapOverlap 4D, mirror mode and the random numbers")
{
	random_skeleton.setOverlap(1, 1, 1, 1);
	random_skeleton.setEdgeMode(skepu::Edge::None);
	mirror_check::check_mirror_random<skepu::Tensor4<int>>(mirror_check::Extent<4>{8, 9, 6, 5}, random_skeleton);
}

TEST_CASE("mapoverlap_4d_mirror: MapOverlap 4D, mirror mode and a dimension that is not larger than twice the overlap")
{
	random_skeleton.setOverlap(1, 1, 1, 1);
	random_skeleton.setEdgeMode(skepu::Edge::None);
	mirror_check::check_mirror_too_small<skepu::Tensor4<int>>(mirror_check::Extent<4>{2, 6, 6, 6}, random_skeleton);
}

}


// ======== mapoverlap_in_place_error ========

namespace mapoverlap_in_place_error_part
{
// In the normal update mode the elements are computed in a backend-dependent (and parallel) order, so an output that is also an input (an element-wise
// input, or a container that the user function reads with random access) has no defined result: the call is an error, raised before anything is computed.
// The update modes Red, Black and RedBlack are for in-place use.
int blur_1d(skepu::Region1D<int> r) { return r(-1) + r(0) + r(1); }
int blur_2d(skepu::Region2D<int> r) { return r(-1, 0) + r(0, 0) + r(1, 0); }
int blur_3d(skepu::Region3D<int> r) { return r(-1, 0, 0) + r(0, 0, 0) + r(1, 0, 0); }
int blur_4d(skepu::Region4D<int> r) { return r(-1, 0, 0, 0) + r(0, 0, 0, 0) + r(1, 0, 0, 0); }
int table_1d(skepu::Region1D<int> r, skepu::Vec<int> table) { return r(0) + table[0]; }
int table_2d(skepu::Region2D<int> r, skepu::Mat<int> table) { return r(0, 0) + table(0, 0); }

auto blur_skeleton_1d = skepu::MapOverlap(blur_1d);
auto blur_skeleton_2d = skepu::MapOverlap(blur_2d);
auto blur_skeleton_3d = skepu::MapOverlap(blur_3d);
auto blur_skeleton_4d = skepu::MapOverlap(blur_4d);
auto table_skeleton_1d = skepu::MapOverlap(table_1d);
auto table_skeleton_2d = skepu::MapOverlap(table_2d);

TEST_CASE("mapoverlap_in_place_error: an output that is an input is an error in the normal update mode")
{
	const char *message = "also an input";
	skepu::Vector<int> v(20, 1), v_out(20, 0);
	skepu::Matrix<int> m(8, 9, 1), m_out(8, 9, 0);
	skepu::Tensor3<int> t3(5, 6, 7), t3_out(5, 6, 7);
	skepu::Tensor4<int> t4(4, 5, 6, 3), t4_out(4, 5, 6, 3);
	blur_skeleton_1d.setOverlap(1);
	blur_skeleton_2d.setOverlap(1, 1);
	blur_skeleton_3d.setOverlap(1, 1, 1);
	blur_skeleton_4d.setOverlap(1, 1, 1, 1);
	table_skeleton_1d.setOverlap(1);
	table_skeleton_2d.setOverlap(1, 1);

	// The output is the input
	CHECK_THROWS_WITH(blur_skeleton_1d(v, v), Catch::Contains(message));
	CHECK_THROWS_WITH(blur_skeleton_2d(m, m), Catch::Contains(message));
	CHECK_THROWS_WITH(blur_skeleton_3d(t3, t3), Catch::Contains(message));
	CHECK_THROWS_WITH(blur_skeleton_4d(t4, t4), Catch::Contains(message));

	// The output is a container that is read with random access
	CHECK_THROWS_WITH(table_skeleton_1d(v_out, v, v_out), Catch::Contains(message));
	CHECK_THROWS_WITH(table_skeleton_2d(m_out, m, m_out), Catch::Contains(message));

	// Another output container is no error; the error comes before any computation (the input keeps its values)
	CHECK_NOTHROW(blur_skeleton_1d(v_out, v));
	CHECK_NOTHROW(blur_skeleton_2d(m_out, m));
	CHECK_NOTHROW(blur_skeleton_3d(t3_out, t3));
	CHECK_NOTHROW(blur_skeleton_4d(t4_out, t4));
	CHECK_NOTHROW(table_skeleton_1d(v_out, v, v));
	CHECK_NOTHROW(table_skeleton_2d(m_out, m, m));
	for (size_t i = 0; i < v.size(); ++i)
		CHECK(v[i] == 1);

	// The update modes for it
	for (auto mode : {skepu::UpdateMode::Red, skepu::UpdateMode::Black, skepu::UpdateMode::RedBlack})
	{
		blur_skeleton_1d.setUpdateMode(mode);
		blur_skeleton_2d.setUpdateMode(mode);
		CHECK_NOTHROW(blur_skeleton_1d(v, v));
		CHECK_NOTHROW(blur_skeleton_2d(m, m));
	}
	blur_skeleton_1d.setUpdateMode(skepu::UpdateMode::Normal);
	blur_skeleton_2d.setUpdateMode(skepu::UpdateMode::Normal);
}
}


// ======== mapoverlap_small_input ========

namespace mapoverlap_small_input_part
{
// Edge modes with inputs that are small against the overlap or the output: a line shorter than twice the overlap in one dimension, reads more
// than one input size beyond an edge in two to four.
unsigned hash_1d(skepu::Region1D<unsigned> r)
{
	unsigned v = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		v = 31u * v + r(i);
	return v;
}

unsigned hash_2d(skepu::Region2D<unsigned> r)
{
	unsigned v = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			v = 31u * v + r(i, j);
	return v;
}

unsigned hash_3d(skepu::Region3D<unsigned> r)
{
	unsigned v = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			for (int k = -r.ok; k <= r.ok; ++k)
				v = 31u * v + r(i, j, k);
	return v;
}

unsigned hash_4d(skepu::Region4D<unsigned> r)
{
	unsigned v = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			for (int k = -r.ok; k <= r.ok; ++k)
				for (int l = -r.ol; l <= r.ol; ++l)
					v = 31u * v + r(i, j, k, l);
	return v;
}

unsigned random_1d(skepu::Random<1> rnd, skepu::Region1D<unsigned> r) { return (unsigned)(rnd.get() % 1000) + 0u * r(0); }
unsigned random_element(skepu::Random<1> rnd) { return (unsigned)(rnd.get() % 1000); }

auto skeleton_1d = skepu::MapOverlap(hash_1d);
auto skeleton_2d = skepu::MapOverlap(hash_2d);
auto skeleton_3d = skepu::MapOverlap(hash_3d);
auto skeleton_4d = skepu::MapOverlap(hash_4d);
auto random_skeleton = skepu::MapOverlap(random_1d);
auto random_map = skepu::Map<0>(random_element);

const unsigned pad_value = 7;
const skepu::Edge edges[] = {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad};

using Extent = std::array<long, 4>;

// The expected element of the output at `at`: `in` has the extents `size`, the output is centered on it, and `out_size` and `radius` are
// those of the call. Unused dimensions have the extent 1 and the radius 0.
static unsigned expected(const std::vector<unsigned> &in, Extent size, Extent out_size, Extent radius, skepu::Edge edge, Extent at)
{
	unsigned v = 0;
	Extent d;
	for (d[0] = -radius[0]; d[0] <= radius[0]; ++d[0])
		for (d[1] = -radius[1]; d[1] <= radius[1]; ++d[1])
			for (d[2] = -radius[2]; d[2] <= radius[2]; ++d[2])
				for (d[3] = -radius[3]; d[3] <= radius[3]; ++d[3])
				{
					long index = 0;
					bool padded = false;
					for (int k = 0; k < 4; ++k)
					{
						long g = at[k] + (size[k] - out_size[k]) / 2 + d[k];
						if (g < 0 || g >= size[k])
						{
							if (edge == skepu::Edge::Pad)
								padded = true;
							else if (edge == skepu::Edge::Cyclic)
								g = ((g % size[k]) + size[k]) % size[k];
							else
								g = g < 0 ? 0 : size[k] - 1;
						}
						index = index * size[k] + g;
					}
					v = 31u * v + (padded ? pad_value : in[index]);
				}
	return v;
}

static std::vector<unsigned> input_values(long count)
{
	std::vector<unsigned> values(count);
	for (long i = 0; i < count; ++i)
		values[i] = 3 * i + 1;
	return values;
}

// One length per class against the overlap: below it, at it, above it, at twice it, above twice it
static std::vector<long> lengths(long radius)
{
	const std::set<long> classes{std::max(1L, radius - 1), radius, radius + 1, 2 * radius, 2 * radius + 1};
	return {classes.begin(), classes.end()};
}

template<typename Container>
static void fill(Container &c, const std::vector<unsigned> &values)
{
	for (size_t i = 0; i < values.size(); ++i)
		c.getAddress()[i] = values[i];
	c.invalidateDeviceData();
}

TEST_CASE("mapoverlap_small_input: MapOverlap 1D on vectors that are short against the overlap")
{
	for (long radius : {1, 3, 6})
		for (long n : lengths(radius))
			for (skepu::Edge edge : edges)
			{
				const std::vector<unsigned> values = input_values(n);
				skepu::Vector<unsigned> in(n), out(n, 0u);
				fill(in, values);
				skeleton_1d.setOverlap(radius);
				skeleton_1d.setEdgeMode(edge);
				skeleton_1d.setPad(pad_value);
				skeleton_1d(out, in);
				out.updateHost();
				size_t wrong = 0;
				for (long i = 0; i < n; ++i)
					wrong += out(i) != expected(values, {n, 1, 1, 1}, {n, 1, 1, 1}, {radius, 0, 0, 0}, edge, {i, 0, 0, 0});
				INFO("length " << n << ", overlap " << radius << ", " << skepu::to_string(edge));
				CHECK(wrong == 0);
			}
}

TEST_CASE("mapoverlap_small_input: MapOverlap 1D on matrices with lines that are short against the overlap")
{
	// fewer lines than threads, and more
	for (long lines : {2, 19})
		for (long radius : {1, 3})
			for (long n : lengths(radius))
				for (skepu::Edge edge : edges)
					for (skepu::Overlap direction : {skepu::Overlap::RowWise, skepu::Overlap::ColWise})
					{
						const bool by_row = direction == skepu::Overlap::RowWise;
						const long rows = by_row ? lines : n, cols = by_row ? n : lines;
						const std::vector<unsigned> values = input_values(rows * cols);
						skepu::Matrix<unsigned> in(rows, cols), out(rows, cols, 0u);
						fill(in, values);
						skeleton_1d.setOverlap(radius);
						skeleton_1d.setEdgeMode(edge);
						skeleton_1d.setPad(pad_value);
						skeleton_1d.setOverlapMode(direction);
						skeleton_1d(out, in);
						out.updateHost();
						size_t wrong = 0;
						for (long line = 0; line < lines; ++line)
						{
							std::vector<unsigned> elements(n);
							for (long i = 0; i < n; ++i)
								elements[i] = values[by_row ? line * cols + i : i * cols + line];
							for (long i = 0; i < n; ++i)
								wrong += out(by_row ? line : i, by_row ? i : line)
									!= expected(elements, {n, 1, 1, 1}, {n, 1, 1, 1}, {radius, 0, 0, 0}, edge, {i, 0, 0, 0});
						}
						INFO((by_row ? "row-wise, " : "column-wise, ") << rows << "x" << cols << ", overlap " << radius << ", " << skepu::to_string(edge));
						CHECK(wrong == 0);
					}
	skeleton_1d.setOverlapMode(skepu::Overlap::RowWise);
}

TEST_CASE("mapoverlap_small_input: the random numbers of MapOverlap 1D on short inputs are numbered as those of a Map")
{
	for (long radius : {1, 4})
		for (long n : lengths(radius))
		{
			skepu::PRNG prng(11), reference(11);
			random_skeleton.setPRNG(prng);
			random_map.setPRNG(reference);
			random_skeleton.setOverlap(radius);
			random_skeleton.setEdgeMode(skepu::Edge::Duplicate);
			// the second call: the stream has advanced by the same number
			for (int call = 0; call < 2; ++call)
			{
				skepu::Vector<unsigned> in(n, 0u), out(n, 0u), numbers(n, 0u);
				random_skeleton(out, in);
				random_map(numbers);
				out.updateHost();
				numbers.updateHost();
				size_t wrong = 0;
				for (long i = 0; i < n; ++i)
					wrong += out(i) != numbers(i);
				INFO("length " << n << ", overlap " << radius << ", call " << call);
				CHECK(wrong == 0);
			}
		}
}

// output and input extents, and the radius
struct Case { Extent out, in, radius; };

template<typename Tensor, size_t N, typename Run>
static void check_far_reads(const Case &c, skepu::Edge edge, Run run)
{
	mirror_check::Extent<N> out_n, in_n;
	Extent out_size{1, 1, 1, 1}, in_size{1, 1, 1, 1}, radius{0, 0, 0, 0};
	for (size_t d = 0; d < N; ++d)
	{
		out_n[d] = out_size[d] = c.out[d];
		in_n[d] = in_size[d] = c.in[d];
		radius[d] = c.radius[d];
	}
	const std::vector<unsigned> values = input_values(mirror_check::volume(in_n));
	auto in = mirror_check::construct<Tensor>(in_n, 0), out = mirror_check::construct<Tensor>(out_n, 0);
	fill(*in, values);
	run(*out, *in);
	out->updateHost();
	size_t wrong = 0;
	for (long flat = 0; flat < mirror_check::volume(out_n); ++flat)
	{
		const mirror_check::Extent<N> index = mirror_check::unflatten(flat, out_n);
		Extent at{0, 0, 0, 0};
		for (size_t d = 0; d < N; ++d)
			at[d] = index[d];
		wrong += out->getAddress()[flat] != expected(values, in_size, out_size, radius, edge, at);
	}
	INFO("output " << mirror_check::describe(out_n) << ", input " << mirror_check::describe(in_n) << ", " << skepu::to_string(edge));
	CHECK(wrong == 0);
}

TEST_CASE("mapoverlap_small_input: MapOverlap 2D with reads far beyond a small input")
{
	for (Case c : {Case{{5, 6}, {3, 2}, {3, 3}}, Case{{5, 3}, {3, 3}, {3, 1}}, Case{{7, 7}, {3, 3}, {2, 4}}, Case{{3, 5}, {3, 5}, {4, 7}},
		Case{{4, 4}, {2, 2}, {5, 5}}})
		for (skepu::Edge edge : edges)
			check_far_reads<skepu::Matrix<unsigned>, 2>(c, edge, [&](skepu::Matrix<unsigned> &out, skepu::Matrix<unsigned> &in)
			{
				skeleton_2d.setOverlap(c.radius[0], c.radius[1]);
				skeleton_2d.setEdgeMode(edge);
				skeleton_2d.setPad(pad_value);
				skeleton_2d(out, in);
			});
}

TEST_CASE("mapoverlap_small_input: MapOverlap 3D with reads far beyond a small input")
{
	for (Case c : {Case{{5, 4, 4}, {3, 2, 2}, {3, 2, 2}}, Case{{4, 5, 3}, {4, 3, 3}, {1, 3, 1}}, Case{{2, 3, 4}, {2, 3, 4}, {3, 4, 5}}})
		for (skepu::Edge edge : edges)
			check_far_reads<skepu::Tensor3<unsigned>, 3>(c, edge, [&](skepu::Tensor3<unsigned> &out, skepu::Tensor3<unsigned> &in)
			{
				skeleton_3d.setOverlap(c.radius[0], c.radius[1], c.radius[2]);
				skeleton_3d.setEdgeMode(edge);
				skeleton_3d.setPad(pad_value);
				skeleton_3d(out, in);
			});
}

TEST_CASE("mapoverlap_small_input: MapOverlap 4D with reads far beyond a small input")
{
	for (Case c : {Case{{5, 4, 4, 4}, {3, 2, 2, 2}, {3, 2, 2, 2}}, Case{{2, 3, 2, 3}, {2, 3, 2, 3}, {3, 4, 3, 4}}})
		for (skepu::Edge edge : edges)
			check_far_reads<skepu::Tensor4<unsigned>, 4>(c, edge, [&](skepu::Tensor4<unsigned> &out, skepu::Tensor4<unsigned> &in)
			{
				skeleton_4d.setOverlap(c.radius[0], c.radius[1], c.radius[2], c.radius[3]);
				skeleton_4d.setEdgeMode(edge);
				skeleton_4d.setPad(pad_value);
				skeleton_4d(out, in);
			});
}
}
