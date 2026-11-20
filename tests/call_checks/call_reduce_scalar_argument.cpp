#include <skepu>

float plus_f(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> v(4, 1);
	skepu::Reduce(plus_f)(v, 2.f);
}
