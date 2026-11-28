#include <skepu>

float f(float a, skepu::MatCol<float> c) { return a + c[0]; }
float add(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> in(4, 1);
	skepu::Matrix<float> m(8, 8, 1);
	skepu::MapReduce<1>(f, add)(in, m);
}
