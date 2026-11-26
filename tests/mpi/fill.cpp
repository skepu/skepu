// The fills of skepu::fill on distributed containers: the same elements as on a single node, whatever the number of processes

#include <iostream>
#include <skepu>
#include <skepu-lib/fill.hpp>

template<typename C>
static void show(const char *name, C &c)
{
	c.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < c.size(); ++i)
		h = h * 31 + (unsigned long long)(long long)(c.getAddress()[i] * 1000);
	std::cout << name << ": " << h << " " << c.getAddress()[0] << " " << c.getAddress()[c.size() - 1] << "\n";
}

int main()
{
	skepu::Vector<int> v(103);
	skepu::Matrix<float> m(11, 7);
	skepu::Tensor3<int> t3(5, 3, 4);
	skepu::Tensor4<float> t4(3, 2, 4, 5);

	skepu::fill::value(v, 6);
	show("value", v);
	skepu::fill::strided(v, 5, 3);
	show("strided vector", v);
	skepu::fill::strided(m, 0.5f, 0.25f);
	show("strided matrix", m);
	skepu::fill::strided(m, 1.f, 100.f, 1.f);
	show("strides matrix", m);
	skepu::fill::strided(t3, 0, 2);
	show("strided tensor3", t3);
	skepu::fill::strided(t3, 0, 100, 10, 1);
	show("strides tensor3", t3);
	skepu::fill::strided(t4, 1.f, 0.5f);
	show("strided tensor4", t4);
	skepu::fill::strided(t4, 0.f, 1000.f, 100.f, 10.f, 1.f);
	show("strides tensor4", t4);
	skepu::fill::range(v, 0, 1000);
	show("range vector", v);
	skepu::fill::range(m, -1.f, 1.f, true);
	show("range matrix", m);
	skepu::fill::range(t3, 10, -10, true);
	show("range tensor3", t3);
	skepu::fill::range(t4, 0.f, 8.f);
	show("range tensor4", t4);
	skepu::fill::identity(m, 2.f);
	show("identity", m);
	return 0;
}
