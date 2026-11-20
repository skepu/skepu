#include <skepu>

float mul_f(float a, float b) { return a * b; }
float plus_f(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> a(4, 1);
	skepu::MapReduce<2>(mul_f, plus_f)(a.begin(), a.end(), 3.f);
}
