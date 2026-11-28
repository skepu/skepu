#include <skepu>

float f(float v, float h, skepu::Slice1D<float> s) { return v * h + s(0); }

int main()
{
	skepu::Matrix<float> out(4, 5), m(8, 8, 1);
	skepu::Vector<float> v(4, 1), h(5, 1);
	skepu::MapPairs<1, 1>(f)(out, v, h, m);
}
