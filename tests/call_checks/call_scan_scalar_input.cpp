#include <skepu>

float plus_f(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> out(4);
	skepu::Scan(plus_f)(out, 2.f);
}
