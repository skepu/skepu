// The random numbers of a 2D MapOverlap on distributed matrices do not depend on the number of processes: from a stream of the program
// and from the global stream (a skeleton without setPRNG).
#define SKEPU_ALLOW_RANDOM_REFERENCE
#include <iostream>
#include <skepu>

int random_overlap_2d(skepu::Random<2> r, skepu::Region2D<int> reg)
{
	return reg(-1, 0) + reg(1, 0) + reg(0, -1) + reg(0, 1) + (int)(r.get() % 10) * 100 + (int)(r.get() % 7);
}

struct Pixel { unsigned char r, g, b, a; };

Pixel random_displace(skepu::Random<2> r, skepu::Region2D<Pixel> reg)
{
	int i = (int)(r.get() % (2 * reg.oi + 1)) - (int)reg.oi;
	int j = (int)(r.get() % (2 * reg.oj + 1)) - (int)reg.oj;
	return reg(i, j);
}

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
	skepu::PRNG prng(1234);
	const size_t rows = 37, cols = 29;
	skepu::Matrix<int> in(rows, cols);
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			in(i, j) = (int)((i * 7 + j * 3) % 11);
	in.flush();

	skepu::Matrix<int> out(rows, cols);
	skepu::MapOverlap(random_overlap_2d).setOverlap(1, 1).setEdgeMode(skepu::Edge::Duplicate).setPRNG(prng)(out, in);
	std::cout << "overlap: " << checksum(out) << "\n";

	skepu::Matrix<int> shrunk(rows - 2, cols - 2);
	skepu::MapOverlap(random_overlap_2d).setOverlap(1, 1).setEdgeMode(skepu::Edge::None).setPRNG(prng)(shrunk, in);
	std::cout << "overlap, none: " << checksum(shrunk) << "\n";

	skepu::Matrix<Pixel> pin(rows, cols), pout(rows, cols);
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			pin(i, j) = Pixel{(unsigned char)(i * 5), (unsigned char)(j * 9), (unsigned char)(i + j), 255};
	pin.flush();
	skepu::MapOverlap(random_displace).setOverlap(2, 2).setEdgeMode(skepu::Edge::Duplicate).setPRNG(prng)(pout, pin);
	pout.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < pout.size(); ++i)
	{
		Pixel p = pout.getAddress()[i];
		h = h * 31 + p.r * 65536ull + p.g * 256ull + p.b;
	}
	std::cout << "struct elements: " << h << "\n";

	skepu::Matrix<int> own(rows, cols);
	skepu::MapOverlap(random_overlap_2d).setOverlap(1, 1).setEdgeMode(skepu::Edge::Duplicate)(own, in);
	std::cout << "own stream: " << checksum(own) << "\n";
	std::cout << "next: " << prng.get() << " " << prng.get() << "\n";
	return 0;
}
