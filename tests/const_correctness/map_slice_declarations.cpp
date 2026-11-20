#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// A Slice is a proxy: read-only, whether the parameter is declared const or not. The slice of the argument is that of the first components of the index
// of the output element; each function returns the element of its slice that the output element stands for.
float slice1_plain(skepu::Index4D o, skepu::Slice1D<float> s) { return s(o.l); }
float slice1_const(skepu::Index4D o, const skepu::Slice1D<float> s) { return s(o.l); }
float slice2_plain(skepu::Index4D o, skepu::Slice2D<float> s) { return s(o.k, o.l); }
float slice2_const(skepu::Index4D o, const skepu::Slice2D<float> s) { return s(o.k, o.l); }
float slice3_plain(skepu::Index4D o, skepu::Slice3D<float> s) { return s(o.j, o.k, o.l); }
float slice3_const(skepu::Index4D o, const skepu::Slice3D<float> s) { return s(o.j, o.k, o.l); }

auto s1_plain = skepu::Map<0>(slice1_plain);
auto s1_const = skepu::Map<0>(slice1_const);
auto s2_plain = skepu::Map<0>(slice2_plain);
auto s2_const = skepu::Map<0>(slice2_const);
auto s3_plain = skepu::Map<0>(slice3_plain);
auto s3_const = skepu::Map<0>(slice3_const);

static skepu::Tensor4<float> numbered(size_t a, size_t b, size_t c, size_t d)
{
	skepu::Tensor4<float> t(a, b, c, d);
	for (size_t i = 0; i < t.size(); ++i)
		t.getAddress()[i] = (float)i;
	return t;
}

template<typename Skeleton>
static void check_identity(Skeleton &skeleton, skepu::Tensor4<float> &in)
{
	skepu::Tensor4<float> out(in.size_i(), in.size_j(), in.size_k(), in.size_l());
	skeleton(out, in);
	out.flush();
	for (size_t i = 0; i < out.size(); ++i)
		CHECK(out.getAddress()[i] == (float)i);
}

TEST_CASE("Slice1D, Slice2D and Slice3D, declared const or not")
{
	auto in = numbered(3, 4, 5, 6);
	check_identity(s1_plain, in);
	check_identity(s1_const, in);
	check_identity(s2_plain, in);
	check_identity(s2_const, in);
	check_identity(s3_plain, in);
	check_identity(s3_const, in);
}

} // namespace
