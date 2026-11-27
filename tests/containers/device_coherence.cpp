// A container that a skeleton writes in slices (one per device) and then reads as a whole, as a random-access argument, on every device.
// The whole copy on a device must not be the one from before the slices were written.
#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <vector>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// The whole container is an argument of read access (const): a proxy that is not const may be written, and is then copied back from every device
// Each element is the sum of the element before it in the container that is read as a whole, and its own value
int step_vector(skepu::Index1D index, int own, const skepu::Vec<int> all)
{
	return own + (index.i == 0 ? 0 : all(index.i - 1));
}

int step_matrix(skepu::Index2D index, int own, const skepu::Mat<int> all)
{
	return own + (index.row == 0 ? 0 : all(index.row - 1, index.col));
}

int add_ends(int own, const skepu::Vec<int> all) { return own + all(0) + all(all.size - 1); }
int shifted(int x, int by) { return x + by; }

auto ends_skeleton = skepu::Map<1>(add_ends);
auto shift_skeleton = skepu::Map<1>(shifted);
auto vector_skeleton = skepu::Map<1>(step_vector);
auto matrix_skeleton = skepu::Map<1>(step_matrix);

TEST_CASE("device coherence: a vector written in slices and read as a whole")
{
	const size_t n = 100;
	std::vector<int> expected(n);
	skepu::Vector<int> a(n), b(n);
	skepu::external([&] { for (size_t i = 0; i < n; ++i) a(i) = expected[i] = (int)(i % 7); }, skepu::write(a));

	// the same two containers in turn, so that the whole copy of each is used again after it has been written in slices
	skepu::Vector<int> *current = &a, *next = &b;
	for (int step = 0; step < 6; ++step)
	{
		std::vector<int> previous = expected;
		for (size_t i = 0; i < n; ++i)
			expected[i] = previous[i] + (i == 0 ? 0 : previous[i - 1]);
		vector_skeleton(*next, *current, *current);
		std::swap(current, next);

		current->flush();
		for (size_t i = 0; i < n; ++i)
		{
			INFO("step " << step << ", i " << i);
			REQUIRE((*current)(i) == expected[i]);
		}
	}
}

TEST_CASE("device coherence: a matrix written in slices and read as a whole")
{
	const size_t rows = 30, cols = 5;
	std::vector<int> expected(rows * cols);
	skepu::Matrix<int> a(rows, cols), b(rows, cols);
	skepu::external([&]
	{
		for (size_t i = 0; i < rows; ++i)
			for (size_t j = 0; j < cols; ++j)
				a(i, j) = expected[i * cols + j] = (int)((i + 2 * j) % 5);
	}, skepu::write(a));

	skepu::Matrix<int> *current = &a, *next = &b;
	for (int step = 0; step < 6; ++step)
	{
		std::vector<int> previous = expected;
		for (size_t i = 0; i < rows; ++i)
			for (size_t j = 0; j < cols; ++j)
				expected[i * cols + j] = previous[i * cols + j] + (i == 0 ? 0 : previous[(i - 1) * cols + j]);
		matrix_skeleton(*next, *current, *current);
		std::swap(current, next);

		current->flush();
		for (size_t i = 0; i < rows; ++i)
			for (size_t j = 0; j < cols; ++j)
			{
				INFO("step " << step << ", at " << i << "," << j);
				REQUIRE((*current)(i, j) == expected[i * cols + j]);
			}
	}
}

TEST_CASE("device coherence: a part and the whole of a vector in one call")
{
	const size_t n = 100, first = 10, last = 60;
	skepu::Vector<int> in(n), out(n, 0);
	skepu::external([&] { for (size_t i = 0; i < n; ++i) in(i) = (int)i; }, skepu::write(in));

	ends_skeleton(out.begin() + first, out.begin() + last, in.begin() + first, in);

	out.flush();
	for (size_t i = 0; i < n; ++i)
	{
		INFO("i " << i);
		REQUIRE(out(i) == (i >= first && i < last ? (int)(i + n - 1) : 0));
	}
}

TEST_CASE("device coherence: overlapping parts of a vector keep the values written last")
{
	const size_t n = 100, first = 10, last = 60;
	skepu::Vector<int> zero(n, 0), data(n, 0), copy(n, 0);

	// the part, then the whole
	shift_skeleton(data.begin() + first, data.begin() + last, zero.begin() + first, 2);
	shift_skeleton(data, zero, 3);
	data.flush();
	for (size_t i = 0; i < n; ++i)
		REQUIRE(data(i) == 3);

	// the part over a whole that a device has, which then reads the whole
	shift_skeleton(data, zero, 4);
	shift_skeleton(data.begin() + first, data.begin() + last, zero.begin() + first, 5);
	shift_skeleton(copy, data, 0);
	copy.flush();
	data.flush();
	for (size_t i = 0; i < n; ++i)
	{
		INFO("i " << i);
		const int expected = i >= first && i < last ? 5 : 4;
		REQUIRE(copy(i) == expected);
		REQUIRE(data(i) == expected);
	}
}

