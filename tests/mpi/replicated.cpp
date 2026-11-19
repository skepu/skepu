// A program written for one node: containers made from initializer lists (replicated on the MPI backend: every process has all of them, and
// a skeleton makes them distributed). It must give the same output built for a single node and built for the MPI backend, on any number of
// processes and with any SKEPU_MPI_REPLICATE_BELOW.

#include <iostream>
#include <skepu>

int twice(int a) { return a * 2; }
int plus(int a, int b) { return a + b; }
int add(int a, int b) { return a + b; }
int lookup(skepu::Index1D i, const skepu::Vec<int> table) { return table[(size_t)i.i % table.size] * 10 + (int)i.i; }
float weighted(skepu::Index2D i, const skepu::Mat<float> w, float scale) { return w(i.row % w.rows, i.col % w.cols) * scale + (float)i.col; }
int fill(skepu::Index1D i, int base) { return (int)i.i * 7 + base; }

template<typename C>
static unsigned long long checksum(C &c)
{
	c.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < c.size(); ++i)
		h = h * 31 + (unsigned long long)(long long)(c.getAddress()[i] * 4);
	return h;
}

int main()
{
	auto doubled = skepu::Map<1>(twice);
	auto sum_of = skepu::Map<2>(plus);
	auto table_lookup = skepu::Map<0>(lookup);
	auto weigh = skepu::Map<0>(weighted);
	auto total = skepu::Reduce(add);
	auto generate = skepu::Map<0>(fill);

	skepu::Vector<int> k({3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4});
	skepu::Matrix<float> w({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f});
	std::cout << "sizes " << k.size() << " " << w.size_i() << "x" << w.size_j() << " elements " << k(0) << " " << k(19) << " " << w(1, 2) << "\n";
	w = {9.f, 8.f, 7.f, 6.f, 5.f, 4.f, 3.f, 2.f, 1.f};
	std::cout << "assigned " << w(0, 0) << " " << w(2, 2) << "\n";

	// host reads and writes, no skeleton
	k(7) = 60;
	w(0, 0) = 10.f;
	std::cout << "after writes " << k(7) << " " << w(0, 0) << " " << checksum(k) << " " << checksum(w) << "\n";

	// as random access arguments
	skepu::Vector<int> looked(30);
	table_lookup(looked, k);
	skepu::Matrix<float> weighed(5, 7);
	weigh(weighed, w, 0.5f);
	std::cout << "random access " << checksum(looked) << " " << checksum(weighed) << "\n";

	// as the elements of a skeleton, with a container of the same size that is not replicated (a size constructor)
	skepu::Vector<int> big(20, 100), result(20);
	sum_of(result, k, big);
	std::cout << "mixed " << checksum(result) << "\n";

	// in place, then read on the host, then the reduction
	doubled(k, k);
	std::cout << "in place " << checksum(k) << " " << k(7) << "\n";
	const int sum = total(k);
	std::cout << "reduce " << sum << "\n";

	// copies and swaps
	skepu::Vector<int> copy(3);
	copy = k;
	skepu::Vector<int> other({1, 2, 3});
	other.swap(copy);
	std::cout << "copy " << other.size() << " " << copy.size() << " " << checksum(other) << " " << checksum(copy) << "\n";
	skepu::Vector<int> constructed(other);
	std::cout << "constructed " << checksum(constructed) << "\n";

	// written in an external call
	skepu::Vector<int> e({1, 1, 1, 1, 1, 1});
	skepu::external([&] { for (size_t i = 0; i < e.size(); ++i) e(i) = (int)i * 3; }, skepu::write(e));
	skepu::Vector<int> e2(6);
	doubled(e2, e);
	std::cout << "external " << checksum(e) << " " << checksum(e2) << "\n";

	// a replicated container as the output of a skeleton with no other container
	skepu::Vector<int> small({0, 0, 0, 0, 0});
	generate(small, 2);
	std::cout << "generated " << checksum(small) << "\n";
	return 0;
}
