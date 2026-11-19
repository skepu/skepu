// skepu::external_chunks on MPI processes: each process is called for its own rows. Same output on one node and on any number of
// processes: every element is written once, from its global indices, and equals what skepu::external makes. Covers containers of every
// rank, fewer rows than processes, replicated and distributed containers, a read and a write list in one call, and skeletons before and after.
#include <iostream>
#include <skepu>

static int value(size_t i, size_t j, size_t k, size_t l) { return (int)(1000 * i + 100 * j + 10 * k + l + 1); }

int difference_uf(int a, int b) { return a == b ? 0 : 1; }
int plus_int(int a, int b) { return a + b; }
int plus_one_uf(int a) { return a + 1; }

auto count_differences = skepu::MapReduce<2>(difference_uf, plus_int);
auto plus_one = skepu::Map<1>(plus_one_uf);

template<typename Container>
static unsigned long long checksum(Container &c)
{
	c.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < c.size(); ++i)
		h = h * 31 + (unsigned long long)(long long)c.getAddress()[i];
	return h;
}

static void all_ranks(size_t n)
{
	std::cout << n << " rows\n";
	skepu::Vector<int> v(n, "v"), v_ref(n, "v ref");
	skepu::Matrix<int> m(n, 3, "m"), m_ref(n, 3, "m ref");
	skepu::Tensor3<int> t3(n, 3, 2, "t3"), t3_ref(n, 3, 2, "t3 ref");
	skepu::Tensor4<int> t4(n, 3, 2, 4, "t4"), t4_ref(n, 3, 2, 4, "t4 ref");

	skepu::external_chunks("Fill", [&](skepu::Chunk1D<int> cv, skepu::Chunk2D<int> cm, skepu::Chunk3D<int> c3, skepu::Chunk4D<int> c4)
	{
		for (size_t i = cv.origin_i(); i < cv.origin_i() + cv.size_i(); ++i)
			cv[i] = value(i, 0, 0, 0);
		for (size_t i = cm.origin_i(); i < cm.origin_i() + cm.size_i(); ++i)
			for (size_t j = 0; j < 3; ++j)
				cm(i, j) = value(i, j, 0, 0);
		for (size_t i = c3.origin_i(); i < c3.origin_i() + c3.size_i(); ++i)
			for (size_t j = 0; j < 3; ++j)
				for (size_t k = 0; k < 2; ++k)
					c3(i, j, k) = value(i, j, k, 0);
		for (size_t i = c4.origin_i(); i < c4.origin_i() + c4.size_i(); ++i)
			for (size_t j = 0; j < 3; ++j)
				for (size_t k = 0; k < 2; ++k)
					for (size_t l = 0; l < 4; ++l)
						c4(i, j, k, l) = value(i, j, k, l);
	}, skepu::write(v, m, t3, t4));

	skepu::external("The same on the first process", [&]
	{
		for (size_t i = 0; i < n; ++i)
		{
			v_ref(i) = value(i, 0, 0, 0);
			for (size_t j = 0; j < 3; ++j)
			{
				m_ref(i, j) = value(i, j, 0, 0);
				for (size_t k = 0; k < 2; ++k)
				{
					t3_ref(i, j, k) = value(i, j, k, 0);
					for (size_t l = 0; l < 4; ++l)
						t4_ref(i, j, k, l) = value(i, j, k, l);
				}
			}
		}
	}, skepu::write(v_ref, m_ref, t3_ref, t4_ref));

	std::cout << " checksums equal to those of external: " << (checksum(v) == checksum(v_ref)) << (checksum(m) == checksum(m_ref))
	          << (checksum(t3) == checksum(t3_ref)) << (checksum(t4) == checksum(t4_ref)) << "\n";
	std::cout << " checksums: " << checksum(v) << " " << checksum(m) << " " << checksum(t3) << " " << checksum(t4) << "\n";

	// a skeleton reads what the chunks wrote
	std::cout << " differences (vector, matrix, tensor4): " << count_differences(v, v_ref) << " " << count_differences(m, m_ref) << " " << count_differences(t4, t4_ref) << "\n";

	// a read and a write list in one call, with containers of different ranks: the sum of each matrix row
	skepu::Vector<int> sums(n, "row sums");
	skepu::external_chunks("Row sums", skepu::read(m), [&](skepu::Chunk2D<const int> in, skepu::Chunk1D<int> out)
	{
		for (size_t i = in.origin_i(); i < in.origin_i() + in.size_i(); ++i)
		{
			int sum = 0;
			for (size_t j = 0; j < in.size_j(); ++j)
				sum += in(i, j);
			out[i] = sum;
		}
	}, skepu::write(sums));
	std::cout << " row sums: " << checksum(sums) << "\n";

	// a skeleton writes, a chunk reads and writes, a skeleton reads: the data is current each time
	plus_one(v, v);
	skepu::external_chunks("Double", skepu::read(v), [&](skepu::Chunk1D<const int> in, skepu::Chunk1D<int> out)
	{
		for (size_t i = in.origin_i(); i < in.origin_i() + in.size_i(); ++i)
			out[i] = 2 * in[i];
	}, skepu::write(sums));
	plus_one(sums, sums);
	std::cout << " after skeletons and chunks: " << checksum(sums) << "\n";
}

int main()
{
	skepu::BackendSpec cpu{"cpu"};
	skepu::setGlobalBackendSpec(cpu);

	all_ranks(1);   // the other processes have no rows
	all_ranks(5);   // small containers are replicated until a call makes blocks
	all_ranks(7);
	all_ranks(300); // some of the containers are above the size that is replicated

	// a container that skepu::external wrote on the first process reaches its owners before the call
	skepu::Vector<int> written(100, "written by external");
	skepu::external("Fill on the first process", [&] { for (size_t i = 0; i < 100; ++i) written(i) = (int)(i * i); }, skepu::write(written));
	skepu::Vector<int> copy(100, "copy");
	skepu::external_chunks("Copy", skepu::read(written), [&](skepu::Chunk1D<const int> in, skepu::Chunk1D<int> out)
	{
		for (size_t i = in.origin_i(); i < in.origin_i() + in.size_i(); ++i)
			out[i] = in[i] + 1;
	}, skepu::write(copy));
	std::cout << "after external: " << checksum(copy) << "\n";
	return 0;
}
