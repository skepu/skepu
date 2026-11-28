#include <skepu>

float f(float a, skepu::MatCol<float> c) { return a + c[0]; }

int main()
{
	skepu::Tensor3<float> out(4, 4, 4), in(4, 4, 4, 1);
	skepu::Matrix<float> m(8, 8, 1);
	skepu::Map<1>(f)(out, in, m);
}
