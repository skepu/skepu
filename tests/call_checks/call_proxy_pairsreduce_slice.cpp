#include <skepu>

float f(float v, float h, skepu::Slice1D<float> s) { return v * h + s(0); }
float add(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> out(4), v(4, 1), h(5, 1);
	skepu::Matrix<float> m(8, 8, 1);
	skepu::MapPairsReduce<1, 1>(f, add)(out, v, h, m);
}
