#include <skepu>

float plus_f(float a, float b) { return a + b; }

int main()
{
	const skepu::Vector<float> out(10);
	skepu::Vector<float> in(10, 1);
	skepu::Scan(plus_f)(out, in);
}
