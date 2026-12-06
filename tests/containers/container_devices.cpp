#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <iostream>
#include <test_helper_automatic_setup.hpp>
#include <vector>

// ======== swap ========
namespace swap
{
TEST_CASE("swap: Vector swap")
{
	skepu::Vector<float> v1(100);
	skepu::Vector<float> v2(313);
	
	v1.swap(v2);
	
	CHECK(v1.size() == 313);
	CHECK(v2.size() == 100);
	
}

TEST_CASE("swap: Matrix swap")
{
	skepu::Matrix<float> m1(10, 12);
	skepu::Matrix<float> m2(13, 15);
	
	m1.swap(m2);
	
	CHECK(m1.size() == 13*15);
	CHECK(m2.size() == 10*12);
	
	CHECK(m1.size_i() == 13);
	CHECK(m1.size_j() == 15);
	
	CHECK(m2.size_i() == 10);
	CHECK(m2.size_j() == 12);
}


TEST_CASE("swap: Tensor3 swap")
{
	skepu::Tensor3<float> t1(10, 12, 3);
	skepu::Tensor3<float> t2(13, 15, 5);
	
	t1.swap(t2);
	
	CHECK(t1.size() == 13*15*5);
	CHECK(t2.size() == 10*12*3);
	
	CHECK(t1.size_i() == 13);
	CHECK(t1.size_j() == 15);
	CHECK(t1.size_k() == 5);
	
	CHECK(t2.size_i() == 10);
	CHECK(t2.size_j() == 12);
	CHECK(t2.size_k() == 3);
}


TEST_CASE("swap: Tensor4 swap")
{
	skepu::Tensor4<float> t1(10, 12, 3, 2);
	skepu::Tensor4<float> t2(13, 15, 5, 1);
	
	t1.swap(t2);
	
	CHECK(t1.size() == 13*15*5*1);
	CHECK(t2.size() == 10*12*3*2);
	
	CHECK(t1.size_i() == 13);
	CHECK(t1.size_j() == 15);
	CHECK(t1.size_k() == 5);
	CHECK(t1.size_l() == 1);
	
	CHECK(t2.size_i() == 10);
	CHECK(t2.size_j() == 12);
	CHECK(t2.size_k() == 3);
	CHECK(t2.size_l() == 2);
}


TEST_CASE("swap: Index origin: swap and move")
{
	skepu::Matrix<float> m1(4, 3), m2(5, 3);
	m1.setIndexOrigin(7);
	m1.swap(m2);
	CHECK(m1.indexOrigin() == 0);
	CHECK(m2.indexOrigin() == 7);
	skepu::Matrix<float> moved(std::move(m2));
	CHECK(moved.indexOrigin() == 7);
	CHECK(moved.size_i() == 4);

	skepu::Vector<float> v1(4), v2(5);
	v1.setIndexOrigin(9);
	v1.swap(v2);
	CHECK(v2.indexOrigin() == 9);
	skepu::Vector<float> vmoved(std::move(v2));
	CHECK(vmoved.indexOrigin() == 9);
}


static float add_one(float x) { return x + 1.0f; }
static float sum(float a, float b) { return a + b; }

// A swap exchanges the containers as they are: the copies on the devices go with the data, and nothing is brought to the host
TEMPLATE_TEST_CASE("a swap keeps the copies of the containers", "", skepu::Vector<float>, skepu::Matrix<float>)
{
	auto inc = skepu::Map<1>(add_one);
	TestType a, b, c;
	if constexpr (std::is_same_v<TestType, skepu::Vector<float>>)
	{
		a.init(1000, 1.0f); b.init(1000, 0.0f); c.init(300, 7.0f);
	}
	else
	{
		a.init(20, 50, 1.0f); b.init(20, 50, 0.0f); c.init(10, 30, 7.0f);
	}

	inc(b, a); // b: 2, written where the backend runs
	const bool a_valid = a.isHostValid(), b_valid = b.isHostValid();
	a.swap(b);
	CHECK(a.isHostValid() == b_valid);
	CHECK(b.isHostValid() == a_valid);

	// the two take turns, as the buffers of a stencil do
	for (int i = 0; i < 4; ++i)
	{
		inc(b, a);
		std::swap(a, b);
	}

	// containers of different sizes, one with its data on the device
	inc(c, c); // c: 8
	c.swap(a);
	CHECK(c.size() == 1000);
	CHECK(a.size() == 300);
	inc(a, a); // 9
	inc(c, c); // 7

	// a move takes the copies too
	TestType d(std::move(c));
	inc(d, d); // 8

	a.flush();
	b.flush();
	d.flush();
	for (size_t i = 0; i < a.size(); ++i)
		REQUIRE(a(i) == 9.0f);
	for (size_t i = 0; i < b.size(); ++i)
		REQUIRE(b(i) == 5.0f);
	for (size_t i = 0; i < d.size(); ++i)
		REQUIRE(d(i) == 8.0f);
}

// A reduction of columns reads a transpose that the matrix keeps: it goes with the data, and is made again after a swap
TEST_CASE("swap: the sums of the columns of swapped matrices")
{
	auto columns = skepu::Reduce(sum);
	columns.setReduceMode(skepu::ReduceMode::ColWise);
	auto inc = skepu::Map<1>(add_one);
	skepu::Matrix<float> a(100, 40, 1.0f), b(100, 40, 3.0f);
	skepu::Vector<float> sa(40), sb(40);

	columns(sa, a);
	columns(sb, b);
	a.swap(b);
	columns(sa, a);
	columns(sb, b);
	sa.flush();
	sb.flush();
	CHECK(sa(0) == 300.0f);
	CHECK(sb(39) == 100.0f);

	inc(a, a); // 4
	a.swap(b);
	columns(sa, a);
	columns(sb, b);
	sa.flush();
	sb.flush();
	CHECK(sa(0) == 100.0f);
	CHECK(sb(39) == 400.0f);
}
}

// ======== host_valid ========
namespace host_valid
{
// isHostValid(): a check of whether a device holds newer data than the host copy; it copies nothing.


namespace host_valid_part
{
int inc(int a) { return a + 1; }

auto increment = skepu::Map<1>(inc);

static bool device_backend()
{
	const auto type = skepu::internalGlobalBackendSpecAccessor().type();
	return type == skepu::Backend::Type::OpenCL || type == skepu::Backend::Type::CUDA;
}

TEST_CASE("host_valid: host_valid: a skeleton that wrote a container on a device leaves the host copy stale until it is fetched")
{
	skepu::Vector<int> v(100, 1), r(100, 0);
	skepu::Matrix<int> m(10, 10, 1), mr(10, 10, 0);

	REQUIRE(v.isHostValid());
	REQUIRE(m.isHostValid());

	increment(r, v);
	increment(mr, m);

	// the input was only read
	REQUIRE(v.isHostValid());
	REQUIRE(m.isHostValid());
	if (device_backend())
	{
		REQUIRE(!r.isHostValid());
		REQUIRE(!mr.isHostValid());
	}

	r.updateHost();
	mr.updateHost();
	REQUIRE(r.isHostValid());
	REQUIRE(mr.isHostValid());
	REQUIRE(r(0) == 2);
	REQUIRE(mr(9, 9) == 2);
}

TEST_CASE("host_valid: host_valid: at() of a tensor fetches what a skeleton wrote, and a write through it is seen by the next call")
{
	skepu::Tensor3<int> a3(3, 4, 5), r3(3, 4, 5);
	skepu::Tensor4<int> a4(2, 3, 4, 5), r4(2, 3, 4, 5);
	increment(r3, a3);
	increment(r4, a4);

	CHECK((int)r3.at(2, 3, 4) == 1);
	CHECK((int)r4.at(1, 2, 3, 4) == 1);
	// the form with one index stays
	CHECK((int)r3.at(59) == 1);
	CHECK((int)r4.at(119) == 1);

	r3.at(1, 2, 3) = 10;
	r4.at(1, 2, 3, 4) = 20;
	increment(a3, r3);
	increment(a4, r4);
	auto const &c3 = a3;
	auto const &c4 = a4;
	CHECK(c3.at(1, 2, 3) == 11);
	CHECK(c4.at(1, 2, 3, 4) == 21);
	CHECK(c3.at(0, 0, 0) == 2);
}
}
}

// ======== device_coherence ========
namespace device_coherence
{
// A container that a skeleton writes in slices (one per device) and then reads as a whole, as a random-access argument, on every device.
// The whole copy on a device must not be the one from before the slices were written.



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

TEST_CASE("device_coherence: device coherence: a vector written in slices and read as a whole")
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

TEST_CASE("device_coherence: device coherence: a matrix written in slices and read as a whole")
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

TEST_CASE("device_coherence: device coherence: a part and the whole of a vector in one call")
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

TEST_CASE("device_coherence: device coherence: overlapping parts of a vector keep the values written last")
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
}
