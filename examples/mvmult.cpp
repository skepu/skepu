#include <iostream>
#include <cmath>
#include <algorithm>
#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

// The results of a GPU may differ from those of the host in the last digits (for example by fused multiply-add)
static bool differs(float a, float b)
{
	return std::abs(a - b) > 1e-5f * std::max(1.0f, std::max(std::abs(a), std::abs(b)));
}


template<typename T>
T mvmult_f(skepu::Index1D row, const skepu::Mat<T> m, const skepu::Vec<T> v)
{
	T res = 0;
	for (size_t i = 0; i < v.size; ++i)
		res += m(row.i, i) * v(i);
	return res;
}

// A helper function to calculate dense matrix-vector product. Used to verify that the SkePU output is correct.
template<typename T>
void directMV(skepu::Vector<T> &v, skepu::Matrix<T> &m, skepu::Vector<T> &res)
{
	int rows = m.size_i();
	int cols = m.size_j();
	
	for (int r = 0; r < rows; ++r)
	{
		T sum = T();
		for (int i = 0; i < cols; ++i)
		{
			sum += m(r,i) * v(i);
		}
		res(r) = sum;
	}
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Matrix-vector multiplication");
	
	size_t rows = args.get<size_t>("rows");
	size_t cols = args.get<size_t>("cols");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Vector<float> v(cols), r(rows), r2(rows);
	skepu::Matrix<float> m(rows, cols);
	skepu::randomize::uniform(m, 3.f, 9.f);
	skepu::randomize::uniform(v, 0.f, 9.f);
	
	skepu::io::cout << "v: " << v << "\n";
	skepu::io::cout << "m: " << m << "\n";
	
	directMV(v, m, r);
	auto mvprod = skepu::Map(mvmult_f<float>);
	mvprod(r2, m, v);
	
	skepu::external(skepu::read(r, r2), [&]
	{ 
		std::cout << "r: " << r << "\n";
		std::cout << "r2: " << r2 << "\n";
		
		for (size_t i = 0; i < rows; i++)
			if (differs(r(i), r2(i)))
				std::cout << "Output error at index " << i << ": " << r2(i) << " vs " << r(i) << "\n";
	});

	return 0;
}
