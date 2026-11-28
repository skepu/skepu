// skepu-tool must refuse this: a type of std:: in a user function.
#include <cmath>
#include <cstdint>
#include <skepu>

float widen(float x)
{
	std::int32_t i = x;
	return i;
}

int main()
{
	skepu::Vector<float> in(4, 1.f), out(4);
	skepu::Map<1>(widen)(out, in);
	return 0;
}
