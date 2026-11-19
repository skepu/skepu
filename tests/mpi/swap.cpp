// A program written for one node: swap of containers of different sizes. It must give the same output built for a single node and
// built for the MPI backend (skepu-tool -mpi), on any number of processes.

#include <iostream>
#include <skepu>

int fill1(skepu::Index1D i, int base) { return (int)i.i + base; }
int fill2(skepu::Index2D i, int base) { return (int)(i.row) * 100 + (int)(i.col) + base; }
int fill3(skepu::Index3D i, int base) { return (int)(i.i) * 10000 + (int)(i.j) * 100 + (int)(i.k) + base; }
int fill4(skepu::Index4D i, int base) { return (int)(i.i) * 1000 + (int)(i.j) * 100 + (int)(i.k) * 10 + (int)(i.l) + base; }
int plus(int a, int b) { return a + b; }

template<typename C>
static unsigned long long checksum(C &c)
{
	c.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < c.size(); ++i)
		h = h * 31 + (unsigned long long)(long long)c.getAddress()[i];
	return h;
}

int main()
{
	auto f1 = skepu::Map<0>(fill1);
	auto f2 = skepu::Map<0>(fill2);
	auto f3 = skepu::Map<0>(fill3);
	auto f4 = skepu::Map<0>(fill4);
	auto add = skepu::Map<2>(plus);

	skepu::Vector<int> v1(10), v2(37);
	f1(v1, 1);
	f1(v2, 1000);
	v1.swap(v2);
	std::cout << "Vector " << v1.size() << " " << v2.size() << " " << checksum(v1) << " " << checksum(v2) << "\n";

	skepu::Matrix<int> m1(5, 7), m2(9, 4);
	f2(m1, 1);
	f2(m2, 1000);
	m1.swap(m2);
	std::cout << "Matrix " << m1.size_i() << "x" << m1.size_j() << " " << m2.size_i() << "x" << m2.size_j() << " " << checksum(m1) << " " << checksum(m2) << "\n";

	skepu::Tensor3<int> t1(3, 4, 5), t2(2, 6, 3);
	f3(t1, 1);
	f3(t2, 1000);
	t1.swap(t2);
	std::cout << "Tensor3 " << t1.size_i() << "x" << t1.size_j() << "x" << t1.size_k() << " " << t2.size_i() << "x" << t2.size_j() << "x" << t2.size_k()
		<< " " << checksum(t1) << " " << checksum(t2) << "\n";

	skepu::Tensor4<int> s1(2, 3, 4, 5), s2(3, 2, 2, 4);
	f4(s1, 1);
	f4(s2, 1000);
	s1.swap(s2);
	std::cout << "Tensor4 " << s1.size_i() << "x" << s1.size_j() << "x" << s1.size_k() << "x" << s1.size_l() << " " << s2.size_i() << "x" << s2.size_j() << "x"
		<< s2.size_k() << "x" << s2.size_l() << " " << checksum(s1) << " " << checksum(s2) << "\n";

	// the swapped containers are used by skeletons
	skepu::Vector<int> sum(v1.size());
	skepu::Vector<int> other(v1.size());
	f1(other, 5);
	add(sum, v1, other);
	std::cout << "Sum " << checksum(sum) << "\n";

	// two swaps are the identity
	v1.swap(v2);
	v1.swap(v2);
	std::cout << "Twice " << v1.size() << " " << checksum(v1) << "\n";
	return 0;
}
