// skepu-tool must refuse this: a skeleton instance in a member function of a class template, whose user function is a static
// member of the class template.
#include <skepu>

template<typename T>
struct Layer
{
	static float scaled(float x) { return x * sizeof(T); }

	static void run()
	{
		static auto skel = skepu::Map<1>(scaled);
		skepu::Vector<float> in(4, 1), out(4);
		skel(out, in);
	}
};

int main()
{
	Layer<float>::run();
	Layer<double>::run();
	return 0;
}
