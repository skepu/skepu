#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

// Full-proxy variant
template<typename T>
T mvmult_f(skepu::Index1D row, const skepu::Mat<T> m, const skepu::Vec<T> v)
{
	T res = 0;
	for (size_t i = 0; i < v.size; ++i)
		res += m(row.i, i) * v(i);
	return res;
}

// Partial proxy-view variant
template<typename T>
T mvmult_row_f(const skepu::MatRow<T> mr, const skepu::Vec<T> v)
{
	T res = 0;
	for (size_t i = 0; i < v.size; ++i)
		res += mr(i) * v(i);
	return res;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Matrix-vector multiplication");
	size_t rows = args.get<size_t>("rows");
	size_t cols = args.get<size_t>("cols");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Vector<float> v(cols), r(rows);
	skepu::Matrix<float> m(rows, cols);
	skepu::randomize::uniform(m, 3.f, 9.f);
	skepu::randomize::uniform(v, 0.f, 9.f);
	
	skepu::io::cout << "v: " << v << "\n" << "m: " << m << "\n";
	
	auto mvprod = skepu::Map(mvmult_f<float>);
	mvprod(r, m, v);

	auto mvprod_row = skepu::Map(mvmult_row_f<float>);
	mvprod(r, m, v);

	return 0;
}
