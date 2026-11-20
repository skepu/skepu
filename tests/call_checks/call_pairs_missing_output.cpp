#include <skepu>

float mul_f(float a, float b) { return a * b; }

int main()
{
	skepu::Vector<float> v(4, 1), h(5, 2);
	skepu::MapPairs<1, 1>(mul_f)(v, h);
}
