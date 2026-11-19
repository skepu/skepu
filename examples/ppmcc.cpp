/*!
 *  PPMCC stands for "Pearson product-moment correlation coefficient"
 *  In statistics, the Pearson coefficient of correlation is a measure by the
 *  linear dependence between two variables X and Y. The mathematical
 *  expression of the Pearson coefficient of correlation is as follows:
 *   r = ( (n*sum(X.Y)-sum(X)*sum(Y))/((n*sum(X^2)-(sum(X))^2)*(n*sum(Y^2)-(sum(Y))^2)) )
 */

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/util.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

using T = float;

T ppmcc(skepu::Vector<T> &x, skepu::Vector<T> &y)
{
	// Skeleton definitions
	auto sum = skepu::Reduce(skepu::util::add<T>);
	auto dotProduct = skepu::MapReduce(skepu::util::mul<T>, skepu::util::add<T>);
	auto sumSquare = skepu::MapReduce(skepu::util::square<T>, skepu::util::add<T>);

	size_t N = x.size();
	T sumX = sum(x);
	T sumY = sum(y);

	return (N * dotProduct(x, y) - sumX * sumY)
		/ sqrt((N * sumSquare(x) - pow(sumX, 2))
			* (N * sumSquare(y) - pow(sumY, 2)));
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Pearson correlation coefficient");

	const size_t size = args.get<size_t>("input_size");
	args.backend().setAsGlobal();
	args.done();

	// Vector operands
	skepu::Vector<T> x(size), y(size);
	skepu::randomize::uniform(x, 1.f, 3.f);
	skepu::randomize::uniform(y, 2.f, 4.f);

	skepu::io::cout << "X: " << x << "\nY: " << y << "\n";

	T res = ppmcc(x, y);

	skepu::io::cout << "res: " << res << "\n";

	return 0;
}
