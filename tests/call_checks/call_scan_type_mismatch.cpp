#include <skepu>

float add(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> out(10);
	skepu::Vector<int> in(10, 1);
	skepu::Scan(add)(out, in);
}
