#include <skepu>

float add(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<int> in(10, 1);
	float sum = skepu::Reduce(add)(in);
	(void)sum;
}
