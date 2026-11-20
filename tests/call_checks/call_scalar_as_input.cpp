#include <skepu>

float add1_f(float a) { return a + 1; }

int main()
{
	skepu::Vector<float> out(10);
	skepu::Map<1>(add1_f)(out, 3.f);
}
