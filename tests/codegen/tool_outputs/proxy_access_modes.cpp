#include <skepu>

// Declared const or not, a proxy parameter is read: neither gets the access mode that copies the container back from the device
float vec_plain(skepu::Index1D i, float a, skepu::Vec<float> v) { return a + v(i.i); }
float vec_const(skepu::Index1D i, float a, const skepu::Vec<float> v) { return a + v(i.i); }
float mat_plain(skepu::Index2D i, float a, skepu::Mat<float> m) { return a + m(i.row, i.col); }
float mat_const(skepu::Index2D i, float a, const skepu::Mat<float> m) { return a + m(i.row, i.col); }
float row_plain(skepu::Index1D, skepu::MatRow<float> r) { return r(0); }
float row_const(skepu::Index1D, const skepu::MatRow<float> r) { return r(0); }
float ten3_plain(skepu::Index3D i, float a, skepu::Ten3<float> t) { return a + t(i.i, i.j, i.k); }
float ten3_const(skepu::Index3D i, float a, const skepu::Ten3<float> t) { return a + t(i.i, i.j, i.k); }
float ten4_plain(skepu::Index4D i, float a, skepu::Ten4<float> t) { return a + t(i.i, i.j, i.k, i.l); }
float ten4_const(skepu::Index4D i, float a, const skepu::Ten4<float> t) { return a + t(i.i, i.j, i.k, i.l); }
float slice1_plain(skepu::Index4D o, skepu::Slice1D<float> s) { return s(o.l); }
float slice1_const(skepu::Index4D o, const skepu::Slice1D<float> s) { return s(o.l); }
float slice2_plain(skepu::Index4D o, skepu::Slice2D<float> s) { return s(o.k, o.l); }
float slice2_const(skepu::Index4D o, const skepu::Slice2D<float> s) { return s(o.k, o.l); }
float slice3_plain(skepu::Index4D o, skepu::Slice3D<float> s) { return s(o.j, o.k, o.l); }
float slice3_const(skepu::Index4D o, const skepu::Slice3D<float> s) { return s(o.j, o.k, o.l); }

auto vec_a = skepu::Map<1>(vec_plain);
auto vec_b = skepu::Map<1>(vec_const);
auto mat_a = skepu::Map<1>(mat_plain);
auto mat_b = skepu::Map<1>(mat_const);
auto row_a = skepu::Map<0>(row_plain);
auto row_b = skepu::Map<0>(row_const);
auto ten3_a = skepu::Map<1>(ten3_plain);
auto ten3_b = skepu::Map<1>(ten3_const);
auto ten4_a = skepu::Map<1>(ten4_plain);
auto ten4_b = skepu::Map<1>(ten4_const);
auto slice1_a = skepu::Map<0>(slice1_plain);
auto slice1_b = skepu::Map<0>(slice1_const);
auto slice2_a = skepu::Map<0>(slice2_plain);
auto slice2_b = skepu::Map<0>(slice2_const);
auto slice3_a = skepu::Map<0>(slice3_plain);
auto slice3_b = skepu::Map<0>(slice3_const);

int main()
{
	skepu::Vector<float> v(10, 1), vo(10);
	skepu::Matrix<float> m(4, 4, 1), mo(4, 4);
	skepu::Tensor3<float> t3(2, 2, 2), t3o(2, 2, 2);
	skepu::Tensor4<float> t4(2, 2, 2, 2), t4o(2, 2, 2, 2);
	vec_a(vo, v, v);
	vec_b(vo, v, v);
	mat_a(mo, m, m);
	mat_b(mo, m, m);
	row_a(vo, m);
	row_b(vo, m);
	ten3_a(t3o, t3, t3);
	ten3_b(t3o, t3, t3);
	ten4_a(t4o, t4, t4);
	ten4_b(t4o, t4, t4);
	slice1_a(t4o, t4);
	slice1_b(t4o, t4);
	slice2_a(t4o, t4);
	slice2_b(t4o, t4);
	slice3_a(t4o, t4);
	slice3_b(t4o, t4);
}
