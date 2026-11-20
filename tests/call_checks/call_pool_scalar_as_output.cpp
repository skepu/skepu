#include <skepu>

float f(skepu::Pool2D<float> p) { return p(0, 0); }

int main()
{
	skepu::Matrix<float> in(4, 4, 1);
	auto m = skepu::MapPool(f);
	m.setPoolSizeAndStride(2, 2);
	m(1.f, in);
}
