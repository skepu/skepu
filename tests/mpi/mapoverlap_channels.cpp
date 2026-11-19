// MapOverlap 4D with an input and an output of different sizes on the axes after the first, as in the convolution layers of SkePU-DNN:
// the channels (no overlap) and, with an edge mode, the overlapped axes (backward pass: the input is smaller by twice the overlap).
// Same output on one node and on any number of processes.

#include <iostream>
#include <skepu>

// "valid" convolution: the channels of the input are read as they are, the output has other channels
int convolution(skepu::Index4D index, skepu::Region4D<int> in, skepu::Ten4<int> weights)
{
	int res = 0;
	for (int i = -in.oj; i <= in.oj; ++i)
		for (int j = -in.ok; j <= in.ok; ++j)
			for (size_t k = 0; k < weights.size_k; ++k)
				res += weights(i + in.oj, j + in.ok, k, index.l) * in(0, i, j, k - index.l);
	return res;
}

// the backward pass: the input (gradient) is smaller than the output, the edge mode Pad
int backward(skepu::Index4D index, skepu::Region4D<int> gradient, skepu::Ten4<int> weights)
{
	int res = 0;
	for (int i = -gradient.oj; i <= gradient.oj; ++i)
		for (int j = -gradient.ok; j <= gradient.ok; ++j)
			for (size_t l = 0; l < weights.size_l; ++l)
				res += weights(weights.size_i - (i + gradient.oj) - 1, weights.size_j - (j + gradient.ok) - 1, index.l, l) * gradient(0, i, j, l - index.l);
	return res;
}

auto skel_convolution = skepu::MapOverlap(convolution);
auto skel_backward = skepu::MapOverlap(backward);

static unsigned long long checksum(skepu::Tensor4<int> &c)
{
	c.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < c.size(); ++i)
		h = h * 31 + (unsigned long long)(long long)c.getAddress()[i];
	return h;
}

static void run(size_t batch, size_t height, size_t width, size_t cin, size_t cout)
{
	std::cout << batch << " x " << height << " x " << width << ", " << cin << " -> " << cout << " channels\n";
	skepu::Tensor4<int> x(batch, height, width, cin), y(batch, height - 2, width - 2, cout), g(batch, height - 2, width - 2, cout), back(batch, height, width, cin);
	skepu::Tensor4<int> weights(3, 3, cin, cout);
	skepu::external([&]
	{
		for (size_t i = 0; i < x.size(); ++i) x.getAddress()[i] = (int)((i * 7 + 3) % 11) - 5;
		for (size_t i = 0; i < g.size(); ++i) g.getAddress()[i] = (int)((i * 5 + 1) % 9) - 4;
		for (size_t i = 0; i < weights.size(); ++i) weights.getAddress()[i] = (int)((i * 3 + 2) % 7) - 3;
	}, skepu::write(x, g, weights));

	skel_convolution.setOverlap(0, 1, 1, 0);
	skel_convolution.setStride(1, 1, 1, 1);
	skel_convolution.setEdgeMode(skepu::Edge::None);
	skel_convolution(y, x, weights);
	std::cout << " forward: " << checksum(y) << " " << y(0, 0, 0, 0) << " " << y(batch - 1, height - 3, width - 3, cout - 1) << "\n";

	skel_backward.setOverlap(0, 1, 1, 0);
	skel_backward.setStride(1, 1, 1, 1);
	skel_backward.setEdgeMode(skepu::Edge::Pad);
	skel_backward.setPad(0);
	skel_backward(back, g, weights);
	std::cout << " backward: " << checksum(back) << " " << back(0, 0, 0, 0) << " " << back(batch - 1, height - 1, width - 1, cin - 1) << "\n";
}

int main()
{
	skepu::BackendSpec cpu{"cpu"};
	skepu::setGlobalBackendSpec(cpu);
	run(7, 9, 8, 3, 5);
	run(2, 6, 7, 1, 8);
	run(1, 5, 5, 4, 2);
	run(12, 7, 6, 2, 3);
	return 0;
}
