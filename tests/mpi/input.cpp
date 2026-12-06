// COMPARE_INPUT: input_data.txt
// Reading standard input with skepu::io::cin: the input reaches the first process only, and every process gets the same values and the same
// state of the stream, also after a failed read and at the end of the input.
#include <iostream>
#include <string>
#include <skepu>
#include <skepu-lib/io.hpp>

int add(int x, int k) { return x + k; }

// The skeleton gives the value of this process to every element of its part: the result differs unless all processes read the same
static long long through_skeleton(double value)
{
	auto map = skepu::Map<1>(add);
	skepu::Vector<int> in(24, 1), out(24);
	map(out, in, (int)value);
	long long sum = 0;
	for (size_t i = 0; i < out.size(); ++i) sum += out(i);
	return sum;
}

int main()
{
	int a, b;
	double c;
	std::string first, second;
	skepu::io::cin >> a >> b >> c >> first >> second;
	std::cout << a << " " << b << " " << c << " " << first << " " << second << "\n";
	std::cout << through_skeleton(a) << " " << through_skeleton(b) << " " << through_skeleton(c) << " " << through_skeleton(first.size()) << " " << through_skeleton(second.size()) << "\n";

	skepu::Vector<int> v(6);
	skepu::io::cin >> v;
	skepu::Matrix<int> m(1, 3);
	skepu::io::cin >> m;
	long long sum = 0;
	for (size_t i = 0; i < v.size(); ++i) sum += v(i);
	std::cout << "vector sum " << sum << ", matrix " << m(0, 0) << " " << m(0, 1) << " " << m(0, 2) << "\n";
	std::cout << through_skeleton(v(5)) << " " << through_skeleton(m(0, 2)) << "\n";

	int number = -1;
	skepu::io::cin >> number;
	std::cout << (skepu::io::cin ? "readable" : "failed") << " after a word for a number, " << number << "\n";
	std::cin.clear();

	// a call of a skeleton for each word until the input ends: processes that leave the loop at different times would wait for each other
	std::string word;
	int words = 0;
	while (skepu::io::cin >> word)
	{
		++words;
		std::cout << word << " " << through_skeleton(words) << "\n";
	}
	std::cout << "end of input after " << words << " words\n";
	return 0;
}
