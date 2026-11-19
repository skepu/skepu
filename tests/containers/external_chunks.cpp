// skepu::external_chunks on one node: one call with every row. tests/mpi/external_chunks.cpp is the MPI version, where each process is
// called for its own rows.
#include "../../external/catch2/catch.hpp"

#define SKEPU_ENABLE_EXCEPTIONS
#include <skepu>

static int g_value(size_t i, size_t j, size_t k, size_t l) { return (int)(1000 * i + 100 * j + 10 * k + l); }

TEST_CASE("external_chunks gives one chunk with every row, for containers of every rank")
{
	skepu::Vector<int> v(5);
	skepu::Matrix<int> m(5, 3);
	skepu::Tensor3<int> t3(5, 3, 2);
	skepu::Tensor4<int> t4(5, 3, 2, 4);

	int calls = 0;
	skepu::external_chunks("Fill", [&](skepu::Chunk1D<int> cv, skepu::Chunk2D<int> cm, skepu::Chunk3D<int> c3, skepu::Chunk4D<int> c4)
	{
		++calls;
		CHECK(cv.origin_i() == 0); CHECK(cv.size_i() == 5); CHECK(cv.size() == 5);
		CHECK(cm.origin_i() == 0); CHECK(cm.size_i() == 5); CHECK(cm.size_j() == 3); CHECK(cm.origin_j() == 0); CHECK(cm.size() == 15);
		CHECK(c3.size_i() == 5); CHECK(c3.size_j() == 3); CHECK(c3.size_k() == 2); CHECK(c3.size() == 30);
		CHECK(c4.size_i() == 5); CHECK(c4.size_j() == 3); CHECK(c4.size_k() == 2); CHECK(c4.size_l() == 4); CHECK(c4.size() == 120);
		for (size_t i = 0; i < 5; ++i)
		{
			cv[i] = g_value(i, 0, 0, 0);
			for (size_t j = 0; j < 3; ++j)
			{
				cm(i, j) = g_value(i, j, 0, 0);
				for (size_t k = 0; k < 2; ++k)
				{
					c3(i, j, k) = g_value(i, j, k, 0);
					for (size_t l = 0; l < 4; ++l)
						c4(i, j, k, l) = g_value(i, j, k, l);
				}
			}
		}
	}, skepu::write(v, m, t3, t4));
	CHECK(calls == 1);

	for (size_t i = 0; i < 5; ++i)
	{
		CHECK(v(i) == g_value(i, 0, 0, 0));
		for (size_t j = 0; j < 3; ++j)
		{
			CHECK(m(i, j) == g_value(i, j, 0, 0));
			for (size_t k = 0; k < 2; ++k)
			{
				CHECK(t3(i, j, k) == g_value(i, j, k, 0));
				for (size_t l = 0; l < 4; ++l)
					CHECK(t4(i, j, k, l) == g_value(i, j, k, l));
			}
		}
	}
}

TEST_CASE("The data of a chunk is dense and row-major, and what the chunk writes is what the container has")
{
	skepu::Tensor4<float> t(3, 2, 2, 2);
	skepu::external_chunks("Linear", [&](skepu::Chunk4D<float> c)
	{
		for (size_t k = 0; k < c.size(); ++k)
			c.data()[k] = (float)k;
	}, skepu::write(t));
	for (size_t i = 0; i < 3; ++i)
		for (size_t j = 0; j < 2; ++j)
			for (size_t k = 0; k < 2; ++k)
				for (size_t l = 0; l < 2; ++l)
					CHECK(t(i, j, k, l) == (float)(((i * 2 + j) * 2 + k) * 2 + l));
}

TEST_CASE("A read list gives const chunks, a read and a write list in one call, and containers of different ranks")
{
	skepu::Matrix<int> source(4, 3);
	skepu::Vector<int> row_sums(4);
	for (size_t i = 0; i < 4; ++i)
		for (size_t j = 0; j < 3; ++j)
			source(i, j) = (int)(10 * i + j);

	skepu::external_chunks("Row sums", skepu::read(source), [&](skepu::Chunk2D<const int> in, skepu::Chunk1D<int> out)
	{
		static_assert(std::is_const<std::remove_pointer_t<decltype(in.data())>>::value, "a chunk of a read list has const elements");
		for (size_t i = in.origin_i(); i < in.origin_i() + in.size_i(); ++i)
		{
			int sum = 0;
			for (size_t j = 0; j < in.size_j(); ++j)
				sum += in(i, j);
			out[i] = sum;
		}
	}, skepu::write(row_sums));
	for (size_t i = 0; i < 4; ++i)
		CHECK(row_sums(i) == (int)(30 * i + 3));
}

TEST_CASE("The container that a skeleton wrote is current for the chunk, and a skeleton sees what the chunk wrote")
{
	skepu::BackendSpec spec{"cpu"};
	skepu::setGlobalBackendSpec(spec);
	skepu::Vector<float> v(6, 1.f);
	auto twice = skepu::Map<1>([](float a) { return 2.f * a; });
	twice(v, v);

	float seen = 0;
	skepu::external_chunks("Read", skepu::read(v), [&](skepu::Chunk1D<const float> c) { seen = c[3]; });
	CHECK(seen == 2.f);

	skepu::external_chunks("Write", [&](skepu::Chunk1D<float> c) { for (size_t i = 0; i < c.size_i(); ++i) c[i] = 10.f + (float)i; }, skepu::write(v));
	twice(v, v);
	for (size_t i = 0; i < 6; ++i)
		CHECK(v(i) == 2.f * (10.f + (float)i));
}

TEST_CASE("The containers of a call must have the same number of rows")
{
	skepu::Vector<int> a(5);
	skepu::Matrix<int> b(4, 2);
	REQUIRE_THROWS(skepu::external_chunks("Different", [&](skepu::Chunk1D<int>, skepu::Chunk2D<int>) {}, skepu::write(a, b)));
}

TEST_CASE("The indices of a chunk are those of the container, and its data is the container's")
{
	skepu::Vector<int> v(4);
	skepu::external_chunks("Index", [&](skepu::Chunk1D<int> c)
	{
		CHECK(&c(2) == c.data() + 2);
		CHECK(&c[3] == c.data() + 3);
	}, skepu::write(v));
}
