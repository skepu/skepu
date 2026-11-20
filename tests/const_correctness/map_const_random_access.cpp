#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

float vec_f(skepu::Index1D i, float a, const skepu::Vec<float> v) { return a + v(i.i); }
float mat_f(skepu::Index2D i, float a, const skepu::Mat<float> m) { return a + m(i.row, i.col); }
float row_f(skepu::Index1D, const skepu::MatRow<float> r) { return r(0) + r(1); }
float col_f(skepu::Index1D, const skepu::MatCol<float> c) { return c(0) + c(1); }
float ten3_f(skepu::Index3D i, float a, const skepu::Ten3<float> t) { return a + t(i.i, i.j, i.k); }
float ten4_f(skepu::Index4D i, float a, const skepu::Ten4<float> t) { return a + t(i.i, i.j, i.k, i.l); }

TEST_CASE("A const Vector as a random access argument")
{
	skepu::Vector<float> in(10, 1), out(10);
	const skepu::Vector<float> v(10, 3);
	skepu::Map<1>(vec_f)(out, in, v);
	out.flush();
	CHECK(out(9) == 4);
}

TEST_CASE("A const Matrix as a random access argument")
{
	skepu::Matrix<float> in(4, 5, 1), out(4, 5);
	const skepu::Matrix<float> m(4, 5, 3);
	skepu::Map<1>(mat_f)(out, in, m);
	out.flush();
	CHECK(out(3, 4) == 4);
}

TEST_CASE("A const Matrix as rows and as columns")
{
	skepu::Vector<float> out_rows(4), out_cols(5);
	const skepu::Matrix<float> m(4, 5, 3);
	skepu::Map<0>(row_f)(out_rows, m);
	skepu::Map<0>(col_f)(out_cols, m);
	out_rows.flush();
	out_cols.flush();
	CHECK(out_rows(3) == 6);
	CHECK(out_cols(4) == 6);
}

TEST_CASE("A const Tensor3 and a const Tensor4 as random access arguments")
{
	skepu::Tensor3<float> in3(2, 3, 4, "", 1), out3(2, 3, 4);
	const skepu::Tensor3<float> t3(2, 3, 4, "", 3);
	skepu::Map<1>(ten3_f)(out3, in3, t3);
	out3.flush();
	CHECK(out3(1, 2, 3) == 4);

	skepu::Tensor4<float> in4(2, 3, 4, 5, "", 1), out4(2, 3, 4, 5);
	const skepu::Tensor4<float> t4(2, 3, 4, 5, "", 3);
	skepu::Map<1>(ten4_f)(out4, in4, t4);
	out4.flush();
	CHECK(out4(1, 2, 3, 4) == 4);
}

} // namespace
