// The patterns of design/dnn-mpi/patterns_slices.cpp (slice proxies, partial MapReduce) in floats: the same output on one node and on any number of processes.
// The same program as patterns_reference.cpp, written with the proposed interface: slice proxies (Slice1D, Slice2D, Slice3D) and the partial MapReduce.
// It compiles as plain C++ (the sequential path, no precompiler): clang++ -std=c++17 -I ../../skepu-headers/src -Wno-attributes patterns_slices.cpp. It must print
// patterns.expected.txt (the sums that are divided at the end in the reference are multiplied by 1/B term by term here, so the last digits can differ; 5 are printed).
// On any number of MPI processes the same, and without gathering x, y and the other batch tensors on every process (phase 3 of DESIGN.md).
//
// The rules that this file uses:
//  * A SliceKD<T> parameter is the K-dimensional slice of a container of rank N > K along its N-K leading axes (dense, contiguous: the leading axes are
//    the ones that are distributed). In a Map, the slice is selected by the first N-K components of the output index (so the output has rank >= N-K and the
//    leading extents agree). In a MapReduce the slice is selected by the reduction index, which runs over the leading extents of the slice arguments.
//  * MapReduce with an output container as the first argument of the call reduces into it (a partial reduction); with no output it returns a scalar, as before.
//    The user function is called once for each (output element, reduction index) and the results are combined by the second user function.
//  * Several returned values (skepu::multiple) are reduced separately, with the same combine function.
//  * The slice types do not exist for the axes that are not leading: a tensor that is reduced over must have the reduction axes outermost.
//  * Distribution hints (setDistribution) change where the elements live, never the result. Without a hint, the block distribution.
//
// The tensors of the library have the batch first and singleton axes (n, 1, 1, features), so a sample is a Slice3D with two singleton leading dimensions;
// whether Slice1D should squeeze them is an open question in DESIGN.md.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <skepu>

constexpr size_t B = 24;       // samples
constexpr size_t F = 6;        // features
constexpr size_t O = 4;        // classes
constexpr size_t H = 4, W = 4, C = 3;       // images
constexpr size_t K = 3, KO = 2;             // conv kernel (K x K), output channels; the "valid" output is (H-K+1) x (W-K+1)
constexpr size_t PH = H - K + 1, PW = W - K + 1;

// ---------------------------------------------------------------- user functions

// P1: the sample is a slice, not a whole tensor that is indexed by index.i
float dense_forward_uf(skepu::Index4D index, skepu::Slice3D<float> in, skepu::Vec<float> bias, skepu::Mat<float> weights)
{
	float res = bias(index.l);
	for (size_t f = 0; f < weights.rows; ++f)
		res += weights(f, index.l) * in(0, 0, f);
	return res;
}

// P2
float softmax_max_uf(skepu::Slice3D<float> input)
{
	float m = input(0, 0, 0);
	for (size_t l = 1; l < input.size_k; ++l)
		m = input(0, 0, l) > m ? input(0, 0, l) : m;
	return m;
}
float softmax_sum_uf(skepu::Slice3D<float> input, skepu::Slice3D<float> max_vals)
{
	float sum = 0;
	for (size_t l = 0; l < input.size_k; ++l)
		sum += exp(input(0, 0, l) - max_vals(0, 0, 0));
	return sum;
}
float softmax_norm_uf(float x, skepu::Slice3D<float> sums, skepu::Slice3D<float> max_vals)
{
	return exp(x - max_vals(0, 0, 0)) / sums(0, 0, 0);
}

// P3: the loss and the accuracy of a sample; their sums over the samples are scalar MapReduces, with no temporary vector
float cross_entropy_uf(skepu::Slice3D<float> y, skepu::Slice3D<float> s)
{
	float res = 0;
	for (size_t i = 0; i < y.size_k; ++i)
		res += y(0, 0, i) * log(s(0, 0, i) + 1e-9f);
	return res;
}
int accuracy_uf(skepu::Slice3D<float> y, skepu::Slice3D<float> s)
{
	float max_y = -1e30f, max_s = -1e30f;
	size_t arg_y = 0, arg_s = 0;
	for (size_t i = 0; i < y.size_k; ++i)
	{
		if (y(0, 0, i) > max_y) { max_y = y(0, 0, i); arg_y = i; }
		if (s(0, 0, i) > max_s) { max_s = s(0, 0, i); arg_s = i; }
	}
	return arg_y == arg_s ? 1 : 0;
}
// the index of a scalar MapReduce over slices is the number of the slice in the whole container; the first `skip` slices are left out
float cross_entropy_after_uf(skepu::Index1D index, skepu::Slice3D<float> y, skepu::Slice3D<float> s, size_t skip)
{
	return index.i < skip ? 0.f : cross_entropy_uf(y, s);
}
float plus_float(float a, float b) { return a + b; }
int plus_int(int a, int b) { return a + b; }

float softmax_ce_grad_uf(float p, float y) { return p - y; }

// P4: a partial reduction over the samples: one call for each weight element and sample, no loop, no division by the number of samples that the function sees
float dense_dw_uf(skepu::Index2D o, skepu::Slice3D<float> x, skepu::Slice3D<float> g, float inv_b)
{
	return inv_b * x(0, 0, o.row) * g(0, 0, o.col);
}
float dense_db_uf(skepu::Index1D o, skepu::Slice3D<float> g, float inv_b)
{
	return inv_b * g(0, 0, o.i);
}

// P5: the whole image of a sample (Slice3D) with the loop over the positions kept inside, and the same reduction over (sample, y, x) with no loop (Slice1D, three axes)
float conv_dw_uf(skepu::Index4D o, skepu::Slice3D<float> x, skepu::Slice3D<float> g, float inv_b)
{
	float sum = 0;
	for (size_t j = 0; j < g.size_i; ++j)
		for (size_t k = 0; k < g.size_j; ++k)
			sum += x(j + o.i, k + o.j, o.k) * g(j, k, o.l);
	return inv_b * sum;
}
float conv_db_uf(skepu::Index1D o, skepu::Slice1D<float> g, float inv_b)
{
	return inv_b * g(o.i);
}

// P6: one pass over the images for all the channels, two outputs
skepu::multiple<float, float> channel_stats_uf(skepu::Index1D c, skepu::Slice1D<float> pixel)
{
	float v = pixel(c.i);
	return skepu::ret(v, v * v);
}
float add_double(float a, float b) { return a + b; }

// P7
skepu::multiple<float, char> max_pool_masked_uf(skepu::Pool4D<float> pool)
{
	float maxval = pool(0, 0, 0, 0);
	char mask = 0;
	for (int j = 0; j < pool.sj; ++j)
		for (int k = 0; k < pool.sk; ++k)
			if (pool(0, j, k, 0) > maxval) { maxval = pool(0, j, k, 0); mask = j * pool.sk + k; }
	return skepu::ret(maxval, mask);
}
float pool_backward_uf(skepu::Index4D index, skepu::Slice3D<float> gradient, skepu::Slice3D<char> mask, size_t pool_j, size_t pool_k)
{
	size_t sj = index.j / pool_j, sk = index.k / pool_k;
	if (sj >= mask.size_i || sk >= mask.size_j)
		return 0;
	char m = mask(sj, sk, index.l);
	size_t mj = sj * pool_j + (size_t)(m / pool_k), mk = sk * pool_k + (size_t)(m % pool_k);
	return (index.j == mj && index.k == mk) ? gradient(sj, sk, index.l) : 0;
}
float chw_to_hwc_uf(skepu::Index4D index, skepu::Slice3D<float> src) { return src(index.l, index.j, index.k); }

// P8: the confusion matrix as a partial reduction over the samples. Each (matrix element, sample) pair is tested, so the work is outputs x samples x classes: a
// scatter-add form (the sample says which element it adds to) would do the work of the samples only. See DESIGN.md.
int confusion_uf(skepu::Index2D o, skepu::Slice3D<float> y, skepu::Slice3D<float> s)
{
	size_t arg_y = 0, arg_s = 0;
	for (size_t l = 1; l < y.size_k; ++l)
	{
		if (y(0, 0, l) > y(0, 0, arg_y)) arg_y = l;
		if (s(0, 0, l) > s(0, 0, arg_s)) arg_s = l;
	}
	return (arg_y == o.row && arg_s == o.col) ? 1 : 0;
}

// P9: all the operands are replicated (the weights and their gradients)
float update_uf(float w, float g, float lr) { return w - lr * g; }

// ---------------------------------------------------------------- skeleton instances

auto dense_forward = skepu::Map<0>(dense_forward_uf);
auto softmax_max = skepu::Map<0>(softmax_max_uf);
auto softmax_sum = skepu::Map<0>(softmax_sum_uf);
auto softmax_norm = skepu::Map<1>(softmax_norm_uf);
auto loss_sum = skepu::MapReduce(cross_entropy_uf, plus_float);     // scalar result: no output container in the call
auto correct_count = skepu::MapReduce(accuracy_uf, plus_int);
auto loss_sum_after = skepu::MapReduce(cross_entropy_after_uf, plus_float);
auto softmax_ce_grad = skepu::Map(softmax_ce_grad_uf);
auto dense_dw = skepu::MapReduce(dense_dw_uf, plus_float);          // partial: the output container comes first in the call
auto dense_db = skepu::MapReduce(dense_db_uf, plus_float);
auto dense_db_start = skepu::MapReduce(dense_db_uf, plus_float);      // with a start value: it is the first operand of the whole reduction, once
auto conv_dw = skepu::MapReduce(conv_dw_uf, plus_float);
auto conv_db = skepu::MapReduce(conv_db_uf, plus_float);
auto channel_stats = skepu::MapReduce(channel_stats_uf, add_double);
auto max_pool = skepu::MapPool(max_pool_masked_uf);
auto pool_backward = skepu::Map<0>(pool_backward_uf);
auto chw_to_hwc = skepu::Map<0>(chw_to_hwc_uf);
auto confusion = skepu::MapReduce(confusion_uf, plus_int);
auto update = skepu::Map<2>(update_uf);

// ---------------------------------------------------------------- the program

template<typename Container>
static double checksum(Container &c)
{
	c.flush();
	double h = 0;
	for (size_t i = 0; i < c.size(); ++i)
		h += (double)(i % 7 + 1) * (double)c.getAddress()[i];
	return h;
}

static void show(const char *name, double value) { std::cout << std::setw(26) << std::left << name << std::setprecision(4) << value << "\n"; } // the sums are in another order on another number of processes

// deterministic values in [-1, 1)
static float value(size_t a, size_t b) { return (float)((long long)((a * 37 + b * 11 + (a * b) % 5) % 41) - 20) / 20.f; }

int main(int argc, char *argv[])
{
	if (argc > 1)
	{
		skepu::BackendSpec spec{argv[1]};
		skepu::setGlobalBackendSpec(spec);
	}

	// the data: tensors with the sample axis first are block distributed (the default); what is reduced into is replicated
	skepu::Tensor4<float> x(B, 1, 1, F, "x"), y(B, 1, 1, O, "y");
	skepu::Matrix<float> weights(F, O, "weights");
	skepu::Vector<float> bias(O, "bias");
	skepu::Tensor4<float> images(B, H, W, C, "images"), grad_conv(B, PH, PW, KO, "grad_conv");
	skepu::Tensor4<float> grad_pool(B, H / 2, W / 2, C, "grad_pool"), chw(B, C, H, W, "chw");
	weights.setDistribution(skepu::Distribution::replicated());
	bias.setDistribution(skepu::Distribution::replicated());
	skepu::external([&]
	{
		for (size_t b = 0; b < B; ++b)
		{
			for (size_t f = 0; f < F; ++f) x(b, 0, 0, f) = value(b, f);
			for (size_t o = 0; o < O; ++o) y(b, 0, 0, o) = (o == (b * 7 + b / 3) % O) ? 1.f : 0.f;
			for (size_t j = 0; j < H; ++j) for (size_t k = 0; k < W; ++k) for (size_t c = 0; c < C; ++c)
			{
				images(b, j, k, c) = value(b + j, k * C + c);
				chw(b, c, j, k) = value(b + c, j * W + k);
			}
			for (size_t j = 0; j < PH; ++j) for (size_t k = 0; k < PW; ++k) for (size_t l = 0; l < KO; ++l)
				grad_conv(b, j, k, l) = value(b + l, j * PW + k);
			for (size_t j = 0; j < H / 2; ++j) for (size_t k = 0; k < W / 2; ++k) for (size_t c = 0; c < C; ++c)
				grad_pool(b, j, k, c) = value(b * 2 + c, j * 2 + k);
		}
		for (size_t f = 0; f < F; ++f) for (size_t o = 0; o < O; ++o) weights(f, o) = 0.3f * value(f, o);
		for (size_t o = 0; o < O; ++o) bias(o) = 0.1f * value(o, 1);
	}, skepu::write(x, y, weights, bias, images, grad_conv, grad_pool, chw));

	// P1 to P3: the forward pass
	skepu::Tensor4<float> scores(B, 1, 1, O, "scores"), probs(B, 1, 1, O, "probs");
	skepu::Tensor4<float> max_vals(B, 1, 1, 1, "max"), sums(B, 1, 1, 1, "sums");
	dense_forward(scores, x, bias, weights);
	softmax_max(max_vals, scores);
	softmax_sum(sums, scores, max_vals);
	softmax_norm(probs, scores, sums, max_vals);
	show("P1 scores", checksum(scores));
	show("P2 probabilities", checksum(probs));
	show("P3 loss", -loss_sum(y, probs) / B);
	show("P3 accuracy", correct_count(y, probs) / (double)B);
	show("P3 loss after 3", -loss_sum_after(y, probs, (size_t)3) / B);
	show("P3 loss after B", -loss_sum_after(y, probs, B) / B);

	// P4: gradients of the dense layer. The outputs are replicated: each process adds up the samples that it has, and the partial sums are combined.
	skepu::Tensor4<float> delta(B, 1, 1, O, "delta");
	skepu::Matrix<float> dW(F, O, "dW");
	skepu::Vector<float> db(O, "db");
	dW.setDistribution(skepu::Distribution::replicated());
	db.setDistribution(skepu::Distribution::replicated());
	softmax_ce_grad(delta, probs, y);
	dense_dw(dW, x, delta, 1.0f / B);
	dense_db(db, delta, 1.0f / B);
	show("P4 dW", checksum(dW));
	show("P4 db", checksum(db));
	skepu::Vector<float> db_start(O, "db start");
	dense_db_start.setStartValue(10.f);
	dense_db_start(db_start, delta, 1.0f / B);
	show("P4 db with start", checksum(db_start));

	// P5: gradients of a convolution
	skepu::Tensor4<float> cdw(K, K, C, KO, "conv dW");
	skepu::Vector<float> cdb(KO, "conv db");
	cdw.setDistribution(skepu::Distribution::replicated());
	cdb.setDistribution(skepu::Distribution::replicated());
	conv_dw(cdw, images, grad_conv, 1.0f / B);
	conv_db(cdb, grad_conv, 1.0f / B);
	show("P5 conv dW", checksum(cdw));
	show("P5 conv db", checksum(cdb));

	// P6: statistics of the channels, one pass
	skepu::Vector<float> channel_sums(C, "channel sums"), channel_squares(C, "channel squares");
	channel_stats(channel_sums, channel_squares, images);
	channel_sums.flush();
	channel_squares.flush();
	for (size_t c = 0; c < C; ++c)
	{
		show(("P6 channel " + std::to_string(c) + " sum").c_str(), channel_sums(c));
		show(("P6 channel " + std::to_string(c) + " squares").c_str(), channel_squares(c));
	}

	// P7
	skepu::Tensor4<float> pooled(B, H / 2, W / 2, C, "pooled"), unpooled(B, H, W, C, "unpooled"), hwc(B, H, W, C, "hwc");
	skepu::Tensor4<char> mask(B, H / 2, W / 2, C, "mask");
	max_pool.setPoolSize(1, 2, 2, 1);
	max_pool.setStride(1, 2, 2, 1);
	max_pool(pooled, mask, images);
	pool_backward(unpooled, grad_pool, mask, (size_t)2, (size_t)2);
	chw_to_hwc(hwc, chw);
	show("P7 pooled", checksum(pooled));
	show("P7 unpooled", checksum(unpooled));
	show("P7 hwc", checksum(hwc));

	// P8
	skepu::Matrix<int> cm(O, O, "confusion");
	cm.setDistribution(skepu::Distribution::replicated());
	confusion(cm, y, probs);
	show("P8 confusion", checksum(cm));

	// P9, P10: training steps
	for (int step = 0; step < 5; ++step)
	{
		dense_forward(scores, x, bias, weights);
		softmax_max(max_vals, scores);
		softmax_sum(sums, scores, max_vals);
		softmax_norm(probs, scores, sums, max_vals);
		softmax_ce_grad(delta, probs, y);
		dense_dw(dW, x, delta, 1.0f / B);
		dense_db(db, delta, 1.0f / B);
		update(weights, weights, dW, 0.5f);
		update(bias, bias, db, 0.5f);
		std::cout << "P10 step " << step << " loss " << std::setprecision(4) << -loss_sum(y, probs) / B
			<< " accuracy " << correct_count(y, probs) / (double)B << "\n";
	}
	show("P10 weights", checksum(weights));
	show("P10 bias", checksum(bias));
	return 0;
}
