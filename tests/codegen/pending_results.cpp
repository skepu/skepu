// Scalar results that a device delivers when the program reads them: the values are those of the data at the call
#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>
#include <vector>

int multiply(int a, int b) { return a * b; }
int add(int a, int b) { return a + b; }
int increment(int a) { return a + 1; }

auto dot = skepu::MapReduce<2>(multiply, add);
auto sum = skepu::Reduce(add);
auto incremented = skepu::Map<1>(increment);

namespace
{
	// whether reductions return before their value: Metal, and OpenCL on one device
	bool deferring()
	{
		switch (skepu::internalGlobalBackendSpecAccessor().type())
		{
#ifdef SKEPU_METAL
		case skepu::Backend::Type::Metal:
			return true;
#endif
#ifdef SKEPU_OPENCL
		case skepu::Backend::Type::OpenCL:
			return skepu::backend::Environment<int>::getInstance()->m_devices_CL.size() == 1;
#endif
		default:
			return false;
		}
	}
}

TEST_CASE("scalar results that are read later", "[skip-hybrid]")
{
	const size_t n = 1000, rounds = 100;
	skepu::Vector<int> v(n, 1);
	std::vector<skepu::Scalar<int>> squares, sums;
	for (size_t i = 0; i < rounds; ++i)
	{
		squares.push_back(dot(v, v));
		sums.push_back(sum(v));
		incremented(v, v);
	}
	CHECK(squares.front().deferred() == deferring());
	CHECK(sums.front().deferred() == deferring());

	for (size_t i = rounds; i-- > 0;)
	{
		const int element = (int)i + 1;
		CHECK((int)squares[i] == (int)n * element * element);
		CHECK((int)sums[i] == (int)n * element);
	}
}

TEST_CASE("copies of a pending result, and operations on one")
{
	const int n = 1000;
	skepu::Vector<int> v(n, 1);
	skepu::Scalar<int> first = sum(v);
	skepu::Scalar<int> copy = first;
	copy += 1;
	CHECK(!copy.deferred());
	CHECK((int)copy == n + 1);
	CHECK((int)first == n);
	CHECK((int)(sum(v) * 2) == 2 * n);
	CHECK((int)(sum(v) + sum(v)) == 2 * n);

	skepu::Scalar<int> total = 0;
	total += sum(v);
	total += sum(v);
	CHECK((int)total == 2 * n);
}

TEST_CASE("the start value of a pending result is the one at the call")
{
	skepu::Vector<int> v(100, 1);
	sum.setStartValue(7);
	dot.setStartValue(9);
	auto reduced = sum(v);
	auto mapped = dot(v, v);
	sum.setStartValue(0);
	dot.setStartValue(0);
	CHECK((int)reduced == 107);
	CHECK((int)mapped == 109);
}

TEST_CASE("results that are never read, and results that outlive their data")
{
	skepu::Scalar<int> kept = 0;
	{
		skepu::Vector<int> v(100000, 1);
		for (size_t i = 0; i < 200; ++i)
			sum(v);
		kept = sum(v);
	}
	CHECK((int)kept == 100000);
}

TEST_CASE("more unread results than a device queues at once")
{
	const int n = 64, rounds = 3000;
	skepu::Vector<int> v(n, 0);
	std::vector<skepu::Scalar<int>> sums;
	for (int r = 0; r < rounds; ++r)
	{
		sums.push_back(sum(v));
		incremented(v, v);
		// dropped unread
		dot(v, v);
	}
	int wrong = 0;
	for (int r = 0; r < rounds; ++r)
		wrong += (int)sums[r] != n * r;
	CHECK(wrong == 0);
}

TEST_CASE("the host writes the data of a pending result")
{
	const size_t n = 1 << 20;
	skepu::Vector<int> v(n, 1);
	auto reduced = sum(v);
	auto mapped = dot(v, v);
	v.flush();
	for (size_t i = 0; i < n; ++i)
		v.getAddress()[i] = 2;
	v.invalidateDeviceData();
	CHECK((int)reduced == (int)n);
	CHECK((int)mapped == (int)n);
	CHECK((int)sum(v) == 2 * (int)n);
}

TEST_CASE("uploads that do not block take the data as it is at the call")
{
	const size_t n = 100000, rounds = 100;
	skepu::Vector<int> data(n);
	skepu::Matrix<int> table(100, 100);
	data.setNonblockingUpload(true);
	table.setNonblockingUpload(true);
	std::vector<skepu::Scalar<int>> sums, table_sums, gone;
	for (size_t r = 0; r < rounds; ++r)
	{
		// each write follows a flush, which waits for the upload before it
		skepu::external_chunks("fill", [&](skepu::Chunk1D<int> c) { for (size_t i = 0; i < c.size(); ++i) c[i] = (int)r; }, skepu::write(data));
		sums.push_back(sum(data));
		table.flush();
		for (size_t i = 0; i < table.size(); ++i) table.getAddress()[i] = (int)r;
		table.invalidateDeviceData();
		table_sums.push_back(sum(table));

		// destroyed with its upload under way
		skepu::Vector<int> temporary(n, (int)r);
		temporary.setNonblockingUpload(true);
		gone.push_back(sum(temporary));
	}
	size_t wrong = 0;
	for (size_t r = 0; r < rounds; ++r)
		wrong += (int)sums[r] != (int)(n * r) || (int)table_sums[r] != (int)(table.size() * r) || (int)gone[r] != (int)(n * r);
	CHECK(wrong == 0);
}
