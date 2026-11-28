// skepu-tool must refuse this: a using directive of std:: in a user function.
#include <cmath>
#include <cstdint>
#include <skepu>

float widen(float x)
{
	using namespace std;
	return fabs(x);
}

int main()
{
	skepu::Vector<float> in(4, 1.f), out(4);
	skepu::Map<1>(widen)(out, in);
	return 0;
}
