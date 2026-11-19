// skepu::external returns on every process when its code has finished on the first: a file that it writes can be read by all processes
// at once. The code is slow and writes in two parts, so a process that did not wait finds the file empty or incomplete and stops the
// program with an error. Each call has its own file: the processes may still be reading the first while the first process writes the second.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <skepu>

static void check(const std::string &path, const std::string &expected)
{
	std::ifstream in(path);
	std::string text;
	std::getline(in, text);
	if (text != expected)
		SKEPU_ERROR("a process read '" << text << "' from " << path << " instead of '" << expected << "'");
}

int main()
{
	const std::string first_path = "external_wait_first.txt", second_path = "external_wait_second.txt";

	// no containers
	skepu::external("Write the file", [&]
	{
		std::remove(first_path.c_str());
		std::ofstream file(first_path);
		file << "first";
		file.flush();
		std::this_thread::sleep_for(std::chrono::milliseconds(300));
		file << " second\n";
	});
	check(first_path, "first second");

	// with a read list
	skepu::Vector<int> v(10, "v", 3);
	skepu::external("Write the file again", skepu::read(v), [&]
	{
		std::ofstream file(second_path);
		file << "sum";
		file.flush();
		std::this_thread::sleep_for(std::chrono::milliseconds(300));
		int sum = 0;
		for (size_t i = 0; i < v.size(); ++i)
			sum += v(i);
		file << " " << sum << "\n";
	});
	check(second_path, "sum 30");

	std::cout << "every process read the files when external returned\n";
	return 0;
}
