#include <skepu>

float mul_f(float a, float b) { return a * b; }

int main()
{
	skepu::Matrix<float> out(4, 5);
	skepu::Vector<float> v(4, 1);
	skepu::MapPairs<1, 1>(mul_f)(out, v, 2.f);
}
