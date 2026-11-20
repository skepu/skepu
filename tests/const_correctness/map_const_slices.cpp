#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

float slice1(skepu::Index4D o, skepu::Slice1D<float> s) { return s(o.l); }
float slice2(skepu::Index4D o, skepu::Slice2D<float> s) { return s(o.k, o.l); }
float slice3(skepu::Index4D o, skepu::Slice3D<float> s) { return s(o.j, o.k, o.l); }
float row_scale(skepu::Index2D o, skepu::Slice1D<float> row, float k) { return row(o.col) * k; }

auto s1 = skepu::Map<0>(slice1);
auto s2 = skepu::Map<0>(slice2);
auto s3 = skepu::Map<0>(slice3);
auto row_scaled = skepu::Map<0>(row_scale);

static skepu::Tensor4<float> numbered(size_t a, size_t b, size_t c, size_t d)
{
	skepu::Tensor4<float> t(a, b, c, d);
	for (size_t i = 0; i < t.size(); ++i)
		t.getAddress()[i] = (float)i;
	return t;
}

template<typename Skeleton>
static void check_identity(Skeleton &skeleton, const skepu::Tensor4<float> &in)
{
	skepu::Tensor4<float> out(in.size_i(), in.size_j(), in.size_k(), in.size_l());
	skeleton(out, in);
	out.flush();
	for (size_t i = 0; i < out.size(); ++i)
		CHECK(out.getAddress()[i] == (float)i);
}

TEST_CASE("The slice of a const Tensor4")
{
	const auto in = numbered(3, 4, 5, 6);
	check_identity(s1, in);
	check_identity(s2, in);
	check_identity(s3, in);
}

TEST_CASE("The slice of a const Matrix")
{
	skepu::Matrix<float> m(4, 5);
	for (size_t i = 0; i < m.size(); ++i)
		m.getAddress()[i] = (float)i;
	const skepu::Matrix<float> &in = m;
	skepu::Matrix<float> out(4, 5);
	row_scaled(out, in, 2.f);
	out.flush();
	CHECK(out(3, 4) == 38);
}

} // namespace
