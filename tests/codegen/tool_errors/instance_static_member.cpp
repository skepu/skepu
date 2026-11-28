// skepu-tool must refuse this: a skeleton instance that is a static data member of a class. The output would not compile.
#include <skepu>

float twice(float x) { return 2 * x; }

struct Layer
{
	static inline auto skel = skepu::Map<1>(twice);
};

int main()
{
	skepu::Vector<float> in(4, 1), out(4);
	Layer::skel(out, in);
	return 0;
}
