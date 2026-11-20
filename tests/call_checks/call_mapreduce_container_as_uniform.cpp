#include <skepu>

float mul_f(float a, float k) { return a * k; }
float plus_f(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> a(4, 1), k(4, 2);
	skepu::MapReduce<1>(mul_f, plus_f)(a, k);
}
