// skepu-tool must refuse this: a skeleton instance in a member function of a class template, whose instantiations have different
// user functions. The declaration is rewritten once.
#include <skepu>

template<typename T>
struct Layer
{
	static void run()
	{
		static auto skel = skepu::Map<1>([](T x) { return x / 2; });
		skepu::Vector<T> in(4, T(7)), out(4);
		skel(out, in);
	}
};

int main()
{
	Layer<float>::run();
	Layer<int>::run();
	return 0;
}
