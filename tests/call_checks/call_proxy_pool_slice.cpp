#include <skepu>

float f(skepu::Pool1D<float> p, skepu::Slice1D<float> s) { return p(0) + s(0); }

int main()
{
	skepu::Vector<float> out(2), in(4, 1);
	skepu::Matrix<float> m(4, 4, 1);
	auto pool = skepu::MapPool(f);
	pool.setPoolSizeAndStride(2);
	pool(out, in, m);
}
