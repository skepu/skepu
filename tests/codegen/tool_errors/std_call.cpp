// skepu-tool must refuse this: a user function that uses std::.
#include <algorithm>
#include <skepu>

float call_std(float x)
{
	float values[2] = {x, 2.f * x};
	std::stable_sort(values, values + 2);
	return values[0];
}

int main()
{
	skepu::Vector<float> in(4, 1.f), out(4);
	skepu::Map<1>(call_std)(out, in);
	return 0;
}
