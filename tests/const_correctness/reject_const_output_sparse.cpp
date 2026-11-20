#include <skepu>
#include <tuple>

float add1_f(float a) { return a + 1; }

int main()
{
	const std::vector<std::tuple<size_t, size_t, float>> entries{{0, 0, 1}};
	const auto out = skepu::SparseMatrix<float>::from_coo(2, 3, entries);
	auto in = skepu::SparseMatrix<float>::from_coo(2, 3, entries);
	skepu::Map<1>(add1_f)(out, in);
}
