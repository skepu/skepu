#include <skepu>

float pair_f(float a, float b) { return a * b; }

int main()
{
	const skepu::Matrix<float> out(4, 5);
	skepu::Vector<float> v(4, 1), h(5, 2);
	skepu::MapPairs<1, 1>(pair_f)(out, v, h);
}
