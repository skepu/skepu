// A program written for one node: copy construction and copy assignment of containers. It must give the same output built for a single node
// and built for the MPI backend (skepu-tool -mpi), on any number of processes.

#include <iostream>
#include <skepu>

int fill1(skepu::Index1D i, int base) { return (int)i.i * 3 + base; }
int fill2(skepu::Index2D i, int base) { return (int)(i.row) * 100 + (int)(i.col) + base; }
int fill3(skepu::Index3D i, int base) { return (int)(i.i) * 10000 + (int)(i.j) * 100 + (int)(i.k) + base; }
int fill4(skepu::Index4D i, int base) { return (int)(i.i) * 1000 + (int)(i.j) * 100 + (int)(i.k) * 10 + (int)(i.l) + base; }
int with_index(skepu::Index1D i, int a) { return a * 2 + (int)i.i; }
int increment(int a) { return a + 1; }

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
	auto indexed = skepu::Map<1>(with_index);
	auto inc = skepu::Map<1>(increment);

	skepu::Vector<int> a(37), b(5);
	f1(a, 1);
	f1(b, 100);
	b = a;
	std::cout << "Vector " << b.size() << " " << checksum(a) << " " << checksum(b) << "\n";
	inc(a, a);
	std::cout << "Source changed " << checksum(a) << " copy " << checksum(b) << "\n";

	// a copy with an index-aware skeleton: the tile of the copy must know its place
	skepu::Vector<int> c(11), r(37);
	c = a;
	indexed(r, c);
	std::cout << "Indexed " << checksum(r) << "\n";

	// a container that has only its initial value, and a copy of it
	skepu::Vector<int> constant(23, 7), copy_of_constant(4);
	copy_of_constant = constant;
	std::cout << "Constant " << copy_of_constant.size() << " " << checksum(copy_of_constant) << "\n";

	skepu::Vector<int> d = a;
	skepu::Vector<int> e(3);
	e = d = a;
	std::cout << "Chain " << checksum(d) << " " << checksum(e) << "\n";

	e = e;
	std::cout << "Self " << checksum(e) << "\n";

	const skepu::Vector<int> &constant_ref = a;
	skepu::Vector<int> g(2);
	g = constant_ref;
	std::cout << "Const source " << checksum(g) << "\n";

	skepu::Matrix<int> m1(5, 7), m2(9, 4);
	f2(m1, 1);
	f2(m2, 1000);
	m2 = m1;
	std::cout << "Matrix " << m2.size_i() << "x" << m2.size_j() << " " << checksum(m2) << "\n";

	skepu::Tensor3<int> t1(3, 4, 5), t2(2, 6, 3);
	f3(t1, 1);
	f3(t2, 1000);
	t2 = t1;
	std::cout << "Tensor3 " << t2.size_i() << "x" << t2.size_j() << "x" << t2.size_k() << " " << checksum(t2) << "\n";

	skepu::Tensor4<int> s1(2, 3, 4, 5), s2(3, 2, 2, 4);
	f4(s1, 1);
	f4(s2, 1000);
	s2 = s1;
	std::cout << "Tensor4 " << s2.size_i() << "x" << s2.size_j() << "x" << s2.size_k() << "x" << s2.size_l() << " " << checksum(s2) << "\n";
	return 0;
}
