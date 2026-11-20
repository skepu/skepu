#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// Declared const or not, a proxy parameter reads the same: constness is not part of the contract
float vec_plain(skepu::Index1D i, float a, skepu::Vec<float> v) { return a + v(i.i); }
float vec_const(skepu::Index1D i, float a, const skepu::Vec<float> v) { return a + v(i.i); }
float mat_plain(skepu::Index2D i, float a, skepu::Mat<float> m) { return a + m(i.row, i.col); }
float mat_const(skepu::Index2D i, float a, const skepu::Mat<float> m) { return a + m(i.row, i.col); }
float row_plain(skepu::Index1D, skepu::MatRow<float> r) { return r(0) + r(1); }
float row_const(skepu::Index1D, const skepu::MatRow<float> r) { return r(0) + r(1); }
float col_plain(skepu::Index1D, skepu::MatCol<float> c) { return c(0) + c(1); }
float col_const(skepu::Index1D, const skepu::MatCol<float> c) { return c(0) + c(1); }
float ten3_plain(skepu::Index3D i, float a, skepu::Ten3<float> t) { return a + t(i.i, i.j, i.k); }
float ten3_const(skepu::Index3D i, float a, const skepu::Ten3<float> t) { return a + t(i.i, i.j, i.k); }
float ten4_plain(skepu::Index4D i, float a, skepu::Ten4<float> t) { return a + t(i.i, i.j, i.k, i.l); }
float ten4_const(skepu::Index4D i, float a, const skepu::Ten4<float> t) { return a + t(i.i, i.j, i.k, i.l); }

TEST_CASE("Vec, declared const or not")
{
	skepu::Vector<float> in(10, 1), v(10, 3), a(10), b(10);
	skepu::Map<1>(vec_plain)(a, in, v);
	skepu::Map<1>(vec_const)(b, in, v);
	a.flush();
	b.flush();
	CHECK(a(9) == 4);
	CHECK(b(9) == 4);
}

TEST_CASE("Mat, declared const or not")
{
	skepu::Matrix<float> in(4, 5, 1), m(4, 5, 3), a(4, 5), b(4, 5);
	skepu::Map<1>(mat_plain)(a, in, m);
	skepu::Map<1>(mat_const)(b, in, m);
	a.flush();
	b.flush();
	CHECK(a(3, 4) == 4);
	CHECK(b(3, 4) == 4);
}

TEST_CASE("MatRow and MatCol, declared const or not")
{
	skepu::Matrix<float> m(4, 5, 3);
	skepu::Vector<float> rows_a(4), rows_b(4), cols_a(5), cols_b(5);
	skepu::Map<0>(row_plain)(rows_a, m);
	skepu::Map<0>(row_const)(rows_b, m);
	skepu::Map<0>(col_plain)(cols_a, m);
	skepu::Map<0>(col_const)(cols_b, m);
	rows_a.flush();
	rows_b.flush();
	cols_a.flush();
	cols_b.flush();
	CHECK(rows_a(3) == 6);
	CHECK(rows_b(3) == 6);
	CHECK(cols_a(4) == 6);
	CHECK(cols_b(4) == 6);
}

TEST_CASE("Ten3 and Ten4, declared const or not")
{
	skepu::Tensor3<float> in3(2, 3, 4, "", 1), t3(2, 3, 4, "", 3), a3(2, 3, 4), b3(2, 3, 4);
	skepu::Map<1>(ten3_plain)(a3, in3, t3);
	skepu::Map<1>(ten3_const)(b3, in3, t3);
	a3.flush();
	b3.flush();
	CHECK(a3(1, 2, 3) == 4);
	CHECK(b3(1, 2, 3) == 4);

	skepu::Tensor4<float> in4(2, 3, 4, 5, "", 1), t4(2, 3, 4, 5, "", 3), a4(2, 3, 4, 5), b4(2, 3, 4, 5);
	skepu::Map<1>(ten4_plain)(a4, in4, t4);
	skepu::Map<1>(ten4_const)(b4, in4, t4);
	a4.flush();
	b4.flush();
	CHECK(a4(1, 2, 3, 4) == 4);
	CHECK(b4(1, 2, 3, 4) == 4);
}

} // namespace
