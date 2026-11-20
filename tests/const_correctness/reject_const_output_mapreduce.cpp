#include <skepu>

float plus_f(float a, float b) { return a + b; }
float row_dot(skepu::Index1D o, skepu::Slice1D<float> a, skepu::Slice1D<float> b) { return a(o.i) * b(o.i); }

int main()
{
	const skepu::Vector<float> products(4);
	skepu::Matrix<float> a(5, 4, 1), b(5, 4, 2);
	skepu::MapReduce(row_dot, plus_f)(products, a, b);
}
