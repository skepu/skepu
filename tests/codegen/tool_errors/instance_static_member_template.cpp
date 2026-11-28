// skepu-tool must refuse this: a skeleton instance that is a static data member of a class template. It would stay the
// sequential skeleton, without an error.
#include <skepu>

template<typename T>
struct Layer
{
	static inline auto skel = skepu::Map<1>([](T x) { return 2 * x; });
};

int main()
{
	skepu::Vector<float> in(4, 1), out(4);
	Layer<float>::skel(out, in);
	return 0;
}
