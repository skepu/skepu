// Tests of the SkePU-DNN library (skepu-lib/dnn), sequential implementation.
//
//  * finite-difference gradient checks of every layer type (Dense, Conv2D, Conv1D, MaxPooling2D/1D,
//    Flatten, activations) through the full backward pass,
//  * the Adam optimizer step against a host reference,
//  * predict() and evaluate() on datasets that are not a multiple of the batch size, on tensors and on a Dataset,
//  * a small synthetic end-to-end training run (Conv1D) that must reach a minimum accuracy.
//
// None of these need data files. For regression tests on MNIST and CIFAR-10 logs, see dnn_regression/.
#include "../../external/catch2/catch.hpp"

#define SKEPU_ENABLE_EXCEPTIONS
#include <iostream>
#include <random>
#include <cmath>
#include <functional>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <skepu>
#include <skepu-lib/io.hpp>
#include <skepu-lib/ml.hpp>

using namespace skepu::dnn;

static std::mt19937 rng(1234);

// The tests run on the default backend of the build. When built with the precompiler, the
// backend can be selected with the environment variable SKEPU_TEST_BACKEND (CPU, OpenMP, OpenCL, ...).
static void use_sequential_cpu()
{
	const char *backend = std::getenv("SKEPU_TEST_BACKEND");
	static skepu::BackendSpec spec = backend ? skepu::BackendSpec{backend} : skepu::BackendSpec{};
	skepu::setGlobalBackendSpec(spec);
	rng.seed(1234);
}
static const float g_eps = 3e-3f; // finite-difference step; large steps are noisy near ReLU kinks

// std::uniform_real_distribution and std::normal_distribution are not specified exactly and give different
// numbers with different standard libraries, std::mt19937 is. Building the distributions on its raw output
// makes the data (and the logs of the regression test) the same with every compiler.
static float uniform01(std::mt19937 &rng) { return (float)(rng() >> 8) * (1.0f / 16777216.0f); } // [0, 1)
static float uniform(std::mt19937 &rng, float lo, float hi) { return lo + (hi - lo) * uniform01(rng); }
static float normal(std::mt19937 &rng, float sigma) // Box-Muller
{
	const float u1 = 1.0f - uniform01(rng), u2 = uniform01(rng);
	return sigma * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

static void fill_random(skepu::Tensor4<float> &t, float lo, float hi)
{
	for (size_t i = 0; i < t.size_i(); ++i)
		for (size_t j = 0; j < t.size_j(); ++j)
			for (size_t k = 0; k < t.size_k(); ++k)
				for (size_t l = 0; l < t.size_l(); ++l)
					t(i, j, k, l) = uniform(rng, lo, hi);
}

// One-hot (or binary) labels
static void fill_labels(skepu::Tensor4<float> &y)
{
	for (size_t i = 0; i < y.size_i(); ++i)
	{
		size_t c = rng() % y.size_l();
		for (size_t l = 0; l < y.size_l(); ++l)
			y(i, 0, 0, l) = (y.size_l() == 1) ? (float)(rng() % 2) : (l == c ? 1.f : 0.f);
	}
}

template <typename Model>
static float loss_of(Model &model, skepu::dnn::impl::LossFunction<float> &lf, skepu::Tensor4<float> &x, skepu::Tensor4<float> &y)
{
	auto &pred = model.forward(x, false);
	return (float)lf.compute_loss(y, pred, x.size_i());
}

// Accessors for a layer's parameters and gradients, whichever its type
struct ParamRef
{
	std::function<float&(size_t)> w, b;   // flat parameter access
	std::function<float&(size_t)> dw, db; // flat gradient access
	std::function<void()> touch;           // call after writing through w/b/dw/db (skepu::external write): marks the device copies as outdated
	size_t nw, nb;
};

static bool get_params(skepu::dnn::impl::Layer<float> &layer, ParamRef &r)
{
	using namespace skepu::dnn::impl;
	if (auto *c = dynamic_cast<skepu::dnn::impl::Conv2D<float>*>(&layer))
	{
		auto &W = c->get_weights(); auto &dW = c->get_gradients();
		auto &B = c->get_biases();  auto &dB = c->get_biases_gradients();
		skepu::external(skepu::read(W, dW, B, dB), [] {});
		r.nw = W.size(); r.nb = B.size();
		r.w  = [&W](size_t i) -> float& { return W[i]; };
		r.dw = [&dW](size_t i) -> float& { return dW[i]; };
		r.b  = [&B](size_t i) -> float& { return B[i]; };
		r.db = [&dB](size_t i) -> float& { return dB[i]; };
		r.touch = [&W, &dW, &B, &dB] { skepu::external([] {}, skepu::write(W, dW, B, dB)); };
		return true;
	}
	if (auto *d = dynamic_cast<skepu::dnn::impl::Dense<float>*>(&layer))
	{
		auto &W = d->get_d_weights(); auto &dW = d->get_d_gradients();
		auto &B = d->get_biases();    auto &dB = d->get_biases_gradients();
		skepu::external(skepu::read(W, dW, B, dB), [] {});
		r.nw = W.size(); r.nb = B.size();
		r.w  = [&W](size_t i) -> float& { return W[i]; };
		r.dw = [&dW](size_t i) -> float& { return dW[i]; };
		r.b  = [&B](size_t i) -> float& { return B[i]; };
		r.db = [&dB](size_t i) -> float& { return dB[i]; };
		r.touch = [&W, &dW, &B, &dB] { skepu::external([] {}, skepu::write(W, dW, B, dB)); };
		return true;
	}
	return false;
}

template <typename Model>
static bool gradcheck(const std::string &name, Model &model, Loss loss, skepu::Tensor4<float> &x, skepu::Tensor4<float> &y, float bias_shift = 0)
{
	std::cout << "=== " << name << " ===\n";
	model.init();
	model.init_parameters();
	// Optionally shift all biases: keeps ReLU units away from their kink at 0, where
	// finite differences are unreliable
	if (bias_shift != 0)
		for (size_t idx = 0; idx < model.layerCount(); ++idx)
		{
			ParamRef r;
			if (get_params(model.getLayer(idx), r))
				{
					for (size_t i = 0; i < r.nb; ++i) r.b(i) += bias_shift;
					r.touch();
				}
		}
	skepu::dnn::impl::LossFunction<float> lf(loss);

	// Analytic gradients (backward pass without parameter updates)
	auto &pred = model.forward(x, false);
	auto grad = lf.compute_gradient(pred, y);
	skepu::Tensor4<float> *g = &grad;
	size_t n = model.layerCount();
	for (size_t idx = n; idx-- > 0;)
	{
		auto &layer = model.getLayer(idx);
		skepu::Tensor4<float> *in = (idx > 0) ? &model.getLayer(idx - 1).m_vals : &x;
		g = layer.backward(in, g, &y);
	}

	bool ok = true;
	const float eps = g_eps;
	for (size_t idx = 0; idx < n; ++idx)
	{
		ParamRef r;
		if (!get_params(model.getLayer(idx), r)) continue;

		// Snapshot analytic gradients (forward passes below don't change them, but be safe)
		std::vector<float> adw(r.nw), adb(r.nb);
		for (size_t i = 0; i < r.nw; ++i) adw[i] = r.dw(i);
		for (size_t i = 0; i < r.nb; ++i) adb[i] = r.db(i);

		double max_err = 0; size_t checked = 0;
		auto check = [&](float &p, float analytic, const char *kind, size_t i)
		{
			float old = p;
			p = old + eps; r.touch(); float lp = loss_of(model, lf, x, y);
			p = old - eps; r.touch(); float lm = loss_of(model, lf, x, y);
			p = old; r.touch();
			float numeric = (lp - lm) / (2 * eps);
			double err = std::fabs(numeric - analytic) / std::max(1e-2, (double)(std::fabs(numeric) + std::fabs(analytic)));
			max_err = std::max(max_err, err);
			++checked;
			if (err > 0.05)
				std::cout << "  layer " << idx << " " << kind << "[" << i << "]: analytic " << analytic << " numeric " << numeric << "\n";
		};
		size_t stepw = std::max<size_t>(1, r.nw / 40);
		for (size_t i = 0; i < r.nw; i += stepw) check(r.w(i), adw[i], "W", i);
		for (size_t i = 0; i < r.nb; ++i)        check(r.b(i), adb[i], "b", i);
		bool layer_ok = max_err < 0.05;
		ok = ok && layer_ok;
		std::cout << "layer " << idx << ": " << checked << " params checked, max rel err " << max_err << (layer_ok ? "  OK" : "  FAIL") << "\n";
	}
	return ok;
}

// Adam optimizer step against a straightforward host implementation of the Adam update rule
template <typename Model>
static bool adam_check(const std::string &name, Model &model, size_t layer_idx)
{
	std::cout << "=== " << name << " ===\n";
	model.init();
	model.init_parameters();
	auto &layer = model.getLayer(layer_idx);
	ParamRef r;
	get_params(layer, r);

	const float lr = 0.01f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
	skepu::dnn::impl::Optimizer<float> opt(Opt::Adam, b1, b2, eps);

	std::vector<double> w(r.nw), b(r.nb), mw(r.nw, 0), vw(r.nw, 0), mb(r.nb, 0), vb(r.nb, 0);
	for (size_t i = 0; i < r.nw; ++i) w[i] = r.w(i);
	for (size_t i = 0; i < r.nb; ++i) b[i] = r.b(i);

	auto host_adam = [&](double &p, double g, double &m, double &v, int t)
	{
		m = b1 * m + (1 - b1) * g;
		v = b2 * v + (1 - b2) * g * g;
		p -= lr * (m / (1 - std::pow((double)b1, t))) / (std::sqrt(v / (1 - std::pow((double)b2, t))) + eps);
	};

	double max_diff = 0;
	for (int t = 1; t <= 5; ++t)
	{
		std::vector<float> gw(r.nw), gb(r.nb);
		for (size_t i = 0; i < r.nw; ++i) { gw[i] = uniform(rng, -1, 1); r.dw(i) = gw[i]; }
		for (size_t i = 0; i < r.nb; ++i) { gb[i] = uniform(rng, -1, 1); r.db(i) = gb[i]; }
		r.touch();
		opt.step(layer, lr);
		get_params(layer, r); // refresh host copies after the skeleton calls
		for (size_t i = 0; i < r.nw; ++i) host_adam(w[i], gw[i], mw[i], vw[i], t);
		for (size_t i = 0; i < r.nb; ++i) host_adam(b[i], gb[i], mb[i], vb[i], t);
		for (size_t i = 0; i < r.nw; ++i) max_diff = std::max(max_diff, std::fabs(w[i] - r.w(i)));
		for (size_t i = 0; i < r.nb; ++i) max_diff = std::max(max_diff, std::fabs(b[i] - r.b(i)));
	}
	bool ok = max_diff < 1e-5;
	std::cout << "max |host - skeleton| over 5 Adam steps: " << max_diff << (ok ? "  OK" : "  FAIL") << "\n";
	return ok;
}

// predict() on a dataset whose size is not a multiple of the batch size must equal the batch-wise forward pass
static bool predict_check()
{
	std::cout << "=== predict() with a remainder batch ===\n";
	const size_t B = 4, N = 11; // 2 full batches + remainder 3
	auto model = SequentialModel(Dimensions{B, 1, 1, 6})
		<< Dense(5).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	model.init();
	model.init_parameters();

	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	skepu::Tensor4<float> pred = model.predict(x);

	double max_diff = 0;
	bool shape_ok = pred.size_i() == N && pred.size_l() == 3;
	for (size_t start : {(size_t)0, (size_t)4, N - B}) // full batches and the overlapping last batch
	{
		skepu::Tensor4<float> bx(B, 1, 1, 6);
		for (size_t i = 0; i < B; ++i)
			for (size_t l = 0; l < 6; ++l)
				bx(i, 0, 0, l) = x(start + i, 0, 0, l);
		auto &out = model.forward(bx, false);
		skepu::external(skepu::read(out), [] {});
		for (size_t i = 0; i < B; ++i)
			for (size_t l = 0; l < 3; ++l)
				max_diff = std::max(max_diff, (double)std::fabs(out(i, 0, 0, l) - pred(start + i, 0, 0, l)));
	}
	bool ok = shape_ok && max_diff < 1e-6;
	std::cout << "shape " << pred.size_i() << " x " << pred.size_l() << ", max |predict - forward| = " << max_diff << (ok ? "  OK" : "  FAIL") << "\n";
	return ok;
}


// Per-sample synthetic signals: four waveform classes with random period, phase and amplitude plus noise
static void generate_signals(skepu::Tensor4<float> &x, skepu::Tensor4<float> &y, float noise)
{
	const size_t length = x.size_k(), classes = y.size_l();
	const float two_pi = 6.28318530718f;
	for (size_t i = 0; i < x.size_i(); ++i)
	{
		const size_t cls = i % classes;
		const float period = uniform(rng, 8.f, 20.f), phase = uniform(rng, 0.f, 1.f), amp = uniform(rng, 0.7f, 1.3f);
		for (size_t t = 0; t < length; ++t)
		{
			float u = (float)t / period + phase;
			u -= std::floor(u);
			float v = 0;
			switch (cls)
			{
			case 0: v = std::sin(two_pi * u); break;
			case 1: v = (u < 0.5f) ? 1.f : -1.f; break;
			case 2: v = 2.f * u - 1.f; break;
			case 3: v = 1.f - 4.f * std::fabs(u - 0.5f); break;
			}
			x(i, 0, t, 0) = amp * v + normal(rng, noise);
		}
		for (size_t c = 0; c < classes; ++c)
			y(i, 0, 0, c) = (c == cls) ? 1.f : 0.f;
	}
}


TEST_CASE("DNN gradients: MLP, tanh + softmax, categorical cross-entropy")
{
	use_sequential_cpu();
	const size_t B = 4;
	auto model = SequentialModel(Dimensions{B, 1, 1, 8})
		<< Dense(6).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	skepu::Tensor4<float> x(B, 1, 1, 8), y(B, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	REQUIRE(gradcheck("MLP tanh+softmax / CCE", model, Loss::CategoricalCrossEntropy, x, y));
}

TEST_CASE("DNN gradients: MLP, sigmoid, binary cross-entropy")
{
	use_sequential_cpu();
	const size_t B = 4;
	auto model = SequentialModel(Dimensions{B, 1, 1, 8})
		<< Dense(5).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::Sigmoid)
		<< Dense(1).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::Sigmoid);
	skepu::Tensor4<float> x(B, 1, 1, 8), y(B, 1, 1, 1);
	fill_random(x, -1, 1); fill_labels(y);
	REQUIRE(gradcheck("MLP sigmoid / BCE", model, Loss::BinaryCrossEntropy, x, y));
}

TEST_CASE("DNN gradients: CNN with max pooling")
{
	use_sequential_cpu();
	const size_t B = 4;
	auto model = SequentialModel(Dimensions{B, 8, 8, 1})
		<< Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
		<< MaxPooling2D().kernel(2, 2)
		<< Flatten()
		<< Dense(1).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::Sigmoid);
	skepu::Tensor4<float> x(B, 8, 8, 1), y(B, 1, 1, 1);
	fill_random(x, 0, 1); fill_labels(y);
	REQUIRE(gradcheck("CNN tanh+maxpool+sigmoid / BCE", model, Loss::BinaryCrossEntropy, x, y));
}

TEST_CASE("DNN gradients: two conv layers, multiple channels, ReLU")
{
	use_sequential_cpu();
	const size_t B = 4;
	auto model = SequentialModel(Dimensions{B, 8, 8, 2})
		<< Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)
		<< Conv2D(2).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)
		<< Flatten()
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	skepu::Tensor4<float> x(B, 8, 8, 2), y(B, 1, 1, 3);
	fill_random(x, 0, 1); fill_labels(y);
	// Biases are shifted by +0.5 to keep ReLU units away from their kink at 0
	REQUIRE(gradcheck("CNN 2xconv ReLU+softmax / CCE", model, Loss::CategoricalCrossEntropy, x, y, 0.5f));
}

TEST_CASE("DNN gradients: SoftMax over the channels of every position")
{
	use_sequential_cpu();
	const size_t B = 4;
	auto model = SequentialModel(Dimensions{B, 6, 6, 2})
		<< Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax)
		<< Flatten()
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	skepu::Tensor4<float> x(B, 6, 6, 2), y(B, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	REQUIRE(gradcheck("CNN conv softmax + dense softmax / CCE", model, Loss::CategoricalCrossEntropy, x, y));
}

TEST_CASE("DNN gradients: Conv1D and MaxPooling1D")
{
	use_sequential_cpu();
	const size_t B = 4;
	{
		auto model = SequentialModel(Dimensions{B, 1, 12, 2})
			<< Conv1D(3).kernel(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
			<< MaxPooling1D().kernel(2)
			<< Conv1D(2).kernel(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
			<< Flatten()
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
		skepu::Tensor4<float> x(B, 1, 12, 2), y(B, 1, 1, 3);
		fill_random(x, -1, 1); fill_labels(y);
		REQUIRE(gradcheck("CNN1D 2xConv1D tanh+maxpool1d+softmax / CCE", model, Loss::CategoricalCrossEntropy, x, y));
	}
	{
		auto model = SequentialModel(Dimensions{B, 1, 16, 1})
			<< Conv1D(3).kernel(5).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)
			<< Flatten()
			<< Dense(1).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::Sigmoid);
		skepu::Tensor4<float> x(B, 1, 16, 1), y(B, 1, 1, 1);
		fill_random(x, 0, 1); fill_labels(y);
		REQUIRE(gradcheck("CNN1D Conv1D k5 ReLU / BCE", model, Loss::BinaryCrossEntropy, x, y, 0.5f));
	}
}

TEST_CASE("DNN Adam optimizer matches a host reference")
{
	use_sequential_cpu();
	const size_t B = 4;
	auto dense_model = SequentialModel(Dimensions{B, 1, 1, 6}) << Dense(5).weights(Init::Xavier_uniform).biases(Init::Uniform);
	REQUIRE(adam_check("Adam step, Dense", dense_model, 0));
	auto conv_model = SequentialModel(Dimensions{B, 6, 6, 2}) << Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform);
	REQUIRE(adam_check("Adam step, Conv2D", conv_model, 0));
}

TEST_CASE("DNN predict() on a dataset that is not a multiple of the batch size")
{
	use_sequential_cpu();
	REQUIRE(predict_check());
}

TEST_CASE("DNN evaluate() counts every sample exactly once")
{
	use_sequential_cpu();
	const size_t B = 4, N = 11; // 2 full batches + remainder 3
	auto model = SequentialModel(Dimensions{B, 1, 1, 6})
		<< Dense(5).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	model.init();
	model.init_parameters();
	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);

	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	skepu::Matrix<int> confusion(3, 3, "confusion", 0);
	auto score = model.evaluate(x, y, &confusion);

	int total = 0, correct = 0;
	for (size_t i = 0; i < 3; ++i)
		for (size_t j = 0; j < 3; ++j)
		{
			total += confusion(i, j);
			if (i == j) correct += confusion(i, j);
		}
	REQUIRE(total == (int)N);
	REQUIRE((float)std::get<1>(score) == Approx((float)correct / N).margin(1e-6));
	REQUIRE((float)std::get<0>(score) > 0.f);
}

TEST_CASE("DNN reports misuse with clear errors")
{
	use_sequential_cpu();
	auto model = SequentialModel(Dimensions{4, 1, 1, 6}) << Dense(3).activation(Act::SoftMax);
	skepu::Tensor4<float> x(8, 1, 1, 6, "x", 0.5f), y(8, 1, 1, 3, "y", 0.f);
	skepu::Tensor4<float> small_x(2, 1, 1, 6, "small x", 0.f), small_y(2, 1, 1, 3, "small y", 0.f);

	model.init();
	model.init(); // idempotent

	// evaluate()/fit() before configure()
	REQUIRE_THROWS(model.evaluate(x, y));
	REQUIRE_THROWS(model.fit(x, y, 1, 0.1f, 0.0f, "unused", false));

	// fewer samples than one batch
	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	REQUIRE_THROWS(model.evaluate(small_x, small_y));
	REQUIRE_THROWS(model.predict(small_x));
}

TEST_CASE("DNN trains a Conv1D model on synthetic signals")
{
	use_sequential_cpu();
	const size_t length = 64, classes = 4, B = 32;
	skepu::Tensor4<float> train_x(960, 1, length, 1), train_y(960, 1, 1, classes);
	skepu::Tensor4<float> test_x(256, 1, length, 1), test_y(256, 1, 1, classes);
	generate_signals(train_x, train_y, 0.3f);
	generate_signals(test_x, test_y, 0.3f);

	auto model = SequentialModel(Dimensions{B, 1, length, 1})
		<< Conv1D(8).kernel(5).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< MaxPooling1D().kernel(2)
		<< Conv1D(16).kernel(5).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< MaxPooling1D().kernel(2)
		<< Flatten()
		<< Dense(classes).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	model.init();
	model.configure(Loss::CategoricalCrossEntropy, Opt::Adam);
	model.fit(train_x, train_y, 8, 0.003f, 0.1f, "signals", false);

	auto score = model.evaluate(test_x, test_y);
	const float loss = std::get<0>(score), accuracy = std::get<1>(score);
	std::cout << "synthetic signals: test loss " << loss << ", test accuracy " << accuracy << "\n";
	// Chance level is 0.25; the network reaches about 0.8 or more here
	REQUIRE(accuracy > 0.6f);
	REQUIRE(loss < std::log(4.f));
}


TEST_CASE("DNN trains a model that starts with a Flatten layer (it has no layer before it to give a gradient to)")
{
	use_sequential_cpu();
	const size_t B = 16, classes = 3;
	skepu::Tensor4<float> train_x(64, 4, 4, 1), train_y(64, 1, 1, classes);
	skepu::external([&]
	{
		for (size_t i = 0; i < 64; ++i)
		{
			for (size_t y = 0; y < 4; ++y)
				for (size_t x = 0; x < 4; ++x)
					train_x(i, y, x, 0) = ((i % classes) == (x % classes)) ? 1.f : 0.f;
			for (size_t c = 0; c < classes; ++c)
				train_y(i, 0, 0, c) = (c == i % classes) ? 1.f : 0.f;
		}
	}, skepu::write(train_x, train_y));

	auto model = SequentialModel(Dimensions{B, 4, 4, 1})
		<< Flatten()
		<< Dense(classes).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	model.init();
	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	REQUIRE_NOTHROW(model.fit(train_x, train_y, 2, 0.1f, 0.f, "flatten first", false));
}

static std::string read_file(const std::string &path)
{
	std::ifstream in(path);
	std::stringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

TEST_CASE("DNN model files: save and load round trip")
{
	use_sequential_cpu();
	const size_t B = 4, N = 8;
	auto model = SequentialModel(Dimensions{B, 8, 8, 2})
		<< Conv2D(3).kernel(3, 3).weights(Init::He_uniform).biases(Init::Uniform).activation(Act::ReLU)
		<< MaxPooling2D().kernel(2, 2)
		<< Flatten()
		<< Dropout(0.25f)
		<< Dense(5).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::TanH)
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	model.init();
	model.init_parameters();

	skepu::Tensor4<float> x(N, 8, 8, 2);
	fill_random(x, 0, 1);
	skepu::Tensor4<float> expected = model.predict(x);

	const std::string path = (std::filesystem::temp_directory_path() / "skepu_dnn_test_model.txt").string();
	model.save(path);

	for (size_t batch : {B, (size_t)3}) // the batch size is not part of the model file
	{
		auto loaded = load_model(path, batch);
		skepu::Tensor4<float> got = loaded.predict(x);
		REQUIRE(got.size() == expected.size());
		double max_diff = 0;
		for (size_t i = 0; i < N; ++i)
			for (size_t l = 0; l < 3; ++l)
				max_diff = std::max(max_diff, (double)std::fabs(got(i, 0, 0, l) - expected(i, 0, 0, l)));
		REQUIRE(max_diff == 0.0); // parameters are written with enough digits to reproduce floats exactly
	}

	// Saving the loaded model gives the same file
	auto loaded = load_model(path, B);
	const std::string path2 = path + ".2";
	loaded.save(path2);
	REQUIRE(read_file(path) == read_file(path2));

	std::filesystem::remove(path);
	std::filesystem::remove(path2);
}

TEST_CASE("DNN pretrained(csv): Dense parameters are read from a file, weights then biases")
{
	use_sequential_cpu();
	// Dense(2) on 3 inputs: 6 weights (row i = input i, column = output), then 2 biases, one number per line
	const std::string path = (std::filesystem::temp_directory_path() / "skepu_dnn_test_pretrained.csv").string();
	{
		std::ofstream out(path);
		for (float v : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 0.5f, -0.5f}) out << v << "\n";
	}

	auto model = SequentialModel(Dimensions{2, 1, 1, 3})
		<< Flatten()
		<< Dense(2).pretrained(path).activation(Act::ReLU);
	model.init();
	model.init_parameters(); // must keep the loaded parameters

	skepu::Tensor4<float> x(2, 1, 1, 3);
	const float in[2][3] = {{1, 0, 0}, {1, 1, -3}};
	for (size_t i = 0; i < 2; ++i)
		for (size_t k = 0; k < 3; ++k)
			x(i, 0, 0, k) = in[i][k];
	skepu::Tensor4<float> y = model.predict(x);

	// sample 0: [1*1+0.5, 1*2-0.5] = [1.5, 1.5]; sample 1: [1+3-15+0.5, 2+4-18-0.5] = [-10.5, -12.5] -> ReLU 0
	REQUIRE(y(0, 0, 0, 0) == Approx(1.5f));
	REQUIRE(y(0, 0, 0, 1) == Approx(1.5f));
	REQUIRE(y(1, 0, 0, 0) == 0.f);
	REQUIRE(y(1, 0, 0, 1) == 0.f);
	std::filesystem::remove(path);
}

// The samples of two tensors as a Dataset: the rows that a part asks for are copied from the tensors
static Dataset<float> dataset_of(skepu::Tensor4<float> &x, skepu::Tensor4<float> &y)
{
	Dataset<float> data;
	data.samples = x.size_i();
	data.label_size = y.size_l();
	data.fill = [&x, &y](size_t first, skepu::Chunk4D<float> cx, skepu::Chunk4D<float> cy)
	{
		x.flush();
		y.flush();
		const size_t x_size = x.size_j() * x.size_k() * x.size_l(), y_size = y.size_j() * y.size_k() * y.size_l();
		std::copy_n(x.getAddress() + (first + cx.origin_i()) * x_size, cx.size(), cx.data());
		std::copy_n(y.getAddress() + (first + cy.origin_i()) * y_size, cy.size(), cy.data());
	};
	return data;
}

static skepu::dnn::impl::SequentialModel<float> small_classifier(size_t batch)
{
	return SequentialModel(Dimensions{batch, 1, 1, 6})
		<< Dense(5).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
}

TEST_CASE("DNN Dataset: evaluate and subset give what the tensors give, also when the size is not a multiple of the batch size")
{
	use_sequential_cpu();
	const size_t B = 4, N = 11;
	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	auto data = dataset_of(x, y);

	auto model = small_classifier(B);
	model.init();
	model.init_parameters();
	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);

	skepu::Matrix<int> from_tensors(3, 3, "confusion of the tensors", 0), from_dataset(3, 3, "confusion of the data set", 0);
	auto tensors = model.evaluate(x, y, &from_tensors);
	auto dataset = model.evaluate(data, &from_dataset);
	REQUIRE((float)std::get<0>(dataset) == Approx((float)std::get<0>(tensors)).epsilon(1e-6));
	REQUIRE((float)std::get<1>(dataset) == Approx((float)std::get<1>(tensors)).epsilon(1e-6));
	for (size_t i = 0; i < 3; ++i)
		for (size_t j = 0; j < 3; ++j)
			REQUIRE(from_dataset(i, j) == from_tensors(i, j));

	// A subset is the samples [3, 3 + 6): the tensors of those samples give the same
	skepu::Tensor4<float> sub_x(6, 1, 1, 6), sub_y(6, 1, 1, 3);
	for (size_t i = 0; i < 6; ++i)
	{
		for (size_t l = 0; l < 6; ++l) sub_x(i, 0, 0, l) = x(3 + i, 0, 0, l);
		for (size_t l = 0; l < 3; ++l) sub_y(i, 0, 0, l) = y(3 + i, 0, 0, l);
	}
	auto of_subset = model.evaluate(data.subset(3, 6));
	auto of_copy = model.evaluate(sub_x, sub_y);
	REQUIRE((float)std::get<0>(of_subset) == Approx((float)std::get<0>(of_copy)).epsilon(1e-6));
	REQUIRE((float)std::get<1>(of_subset) == Approx((float)std::get<1>(of_copy)).epsilon(1e-6));
	REQUIRE_THROWS(data.subset(8, 5));
}

TEST_CASE("DNN Dataset: fit on a data set and on its tensors train the same model")
{
	use_sequential_cpu();
	const size_t B = 4, N = 21;
	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	auto data = dataset_of(x, y);

	auto by_tensors = small_classifier(B), by_dataset = small_classifier(B);
	for (auto *model : {&by_tensors, &by_dataset})
	{
		model->init();
		model->configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	}
	by_tensors.fit(x, y, 3, 0.1f, 0.2f, "tensors", false);
	by_dataset.fit(data, 3, 0.1f, 0.2f, "data set", false);

	auto a = by_tensors.evaluate(x, y), b = by_dataset.evaluate(x, y);
	REQUIRE((float)std::get<0>(a) == Approx((float)std::get<0>(b)).epsilon(1e-6));
	REQUIRE((float)std::get<1>(a) == Approx((float)std::get<1>(b)).epsilon(1e-6));
}

TEST_CASE("DNN compile() changes no result, and no parameter")
{
	use_sequential_cpu();
	const size_t B = 4, N = 13;
	skepu::Tensor4<float> x(N, 6, 6, 1), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	auto build = [&]
	{
		return SequentialModel(Dimensions{B, 6, 6, 1})
			<< Conv2D(2).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)
			<< MaxPooling2D().kernel(2, 2)
			<< Flatten()
			<< Dropout(0.25f)
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	};
	auto plain = build(), built = build();
	for (auto *model : {&plain, &built})
	{
		model->init();
		model->configure(Loss::CategoricalCrossEntropy, Opt::Adam);
	}
	built.compile();
	plain.fit(x, y, 2, 0.01f, 0.2f, "plain", false);
	built.fit(x, y, 2, 0.01f, 0.2f, "compiled", false);

	const auto a = plain.evaluate(x, y), b = built.evaluate(x, y);
	REQUIRE((float)std::get<0>(a) == Approx((float)std::get<0>(b)).epsilon(1e-6));
	REQUIRE((float)std::get<1>(a) == Approx((float)std::get<1>(b)).epsilon(1e-6));

	// a trained model keeps its parameters
	built.compile();
	const auto c = built.evaluate(x, y);
	REQUIRE((float)std::get<0>(c) == (float)std::get<0>(b));
}

TEST_CASE("DNN fit() results do not depend on the report lag")
{
	const size_t B = 4, N = 29;
	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	std::vector<std::tuple<float, float>> scores;
	// a pair of batch containers, several, and more than there are batches
	for (size_t lag : {0, 2, 100})
	{
		auto model = SequentialModel(Dimensions{B, 1, 1, 6})
			<< Dense(5).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
		model.init();
		model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
		model.set_report_lag(lag);
		model.fit(x, y, 3, 0.05f, 0.f, "lag", false);
		const auto score = model.evaluate(x, y);
		scores.emplace_back((float)std::get<0>(score), (float)std::get<1>(score));
	}
	REQUIRE(scores[1] == scores[0]);
	REQUIRE(scores[2] == scores[0]);
}

TEST_CASE("DNN convolution and ReLU in one kernel give the results of two")
{
	use_sequential_cpu();
	const size_t B = 3, C = 2, F = 4;
	skepu::Tensor4<float> x(B, 6, 5, C), weights(3, 3, C, F), apart(B, 4, 3, F), fused(B, 4, 3, F);
	skepu::Vector<float> bias(F);
	fill_random(x, -1, 1);
	fill_random(weights, -1, 1);
	for (size_t i = 0; i < F; ++i)
		bias(i) = uniform(rng, -1, 1);

	auto configure = [](auto &skel)
	{
		skel.setOverlap(0, 1, 1, 0);
		skel.setStride(1, 1, 1, 1);
		skel.setEdgeMode(skepu::Edge::None);
	};
	configure(skel_conv_2d);
	configure(skel_conv_2d_relu);
	skel_conv_2d(apart, x, weights, bias);
	skel_act_relu(apart, apart);
	skel_conv_2d_relu(fused, x, weights, bias);

	apart.flush();
	fused.flush();
	size_t zeros = 0, different = 0;
	for (size_t i = 0; i < apart.size(); ++i)
	{
		zeros += apart.getAddress()[i] == 0;
		different += fused.getAddress()[i] != Approx(apart.getAddress()[i]).margin(1e-6);
	}
	// both sides of the activation are reached
	REQUIRE(zeros > 0);
	REQUIRE(zeros < apart.size());
	REQUIRE(different == 0);
}

TEST_CASE("DNN fuse() fuses ReLU without changing a parameter")
{
	use_sequential_cpu();
	const size_t B = 4, N = 13;
	skepu::Tensor4<float> x(N, 14, 14, 2), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	// a ReLU whose derivative each kind of next layer applies: max pooling, average pooling, and one that does not (a convolution)
	auto build = [&]
	{
		return SequentialModel(Dimensions{B, 14, 14, 2})
			<< Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)  // 12
			<< MaxPooling2D().kernel(2, 2)                                                                       // 6
			<< Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)  // 4
			<< Conv2D(2).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::ReLU)  // 2
			<< AvgPooling2D().kernel(2, 2)
			<< Flatten()
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	};
	auto plain = build(), fused = build();
	for (auto *model : {&plain, &fused})
	{
		model->init();
		model->configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	}
	fused.fuse();
	fused.compile();
	plain.fit(x, y, 3, 0.05f, 0.f, "plain", false);
	fused.fit(x, y, 3, 0.05f, 0.f, "fused", false);

	size_t parameters = 0, different = 0;
	for (size_t i = 0; i < plain.layerCount(); ++i)
	{
		auto *a = dynamic_cast<skepu::dnn::impl::Conv2D<float> *>(&plain.getLayer(i));
		auto *b = dynamic_cast<skepu::dnn::impl::Conv2D<float> *>(&fused.getLayer(i));
		if (!a)
			continue;
		auto &wa = a->get_weights(), &wb = b->get_weights();
		wa.flush();
		wb.flush();
		for (size_t k = 0; k < wa.size(); ++k, ++parameters)
			different += wb.getAddress()[k] != Approx(wa.getAddress()[k]).epsilon(1e-6).margin(1e-7);
	}
	REQUIRE(parameters == 3 * 3 * (2 * 3 + 3 * 3 + 3 * 2));
	REQUIRE(different == 0);

	const auto a = plain.evaluate(x, y), b = fused.evaluate(x, y);
	REQUIRE((float)std::get<0>(b) == Approx((float)std::get<0>(a)).epsilon(1e-6));
}

TEST_CASE("DNN SoftMax layer is over the last axis of every position")
{
	use_sequential_cpu();
	const size_t B = 3;
	skepu::dnn::impl::Activation<float> layer(Act::SoftMax);
	layer.m_batch_size = B;
	layer.setup({B, 2, 3, 5});
	skepu::Tensor4<float> input(B, 2, 3, 5);
	fill_random(input, -3, 3);
	auto &output = *layer.forward(&input);
	output.flush();
	for (size_t i = 0; i < B; ++i)
		for (size_t j = 0; j < 2; ++j)
			for (size_t k = 0; k < 3; ++k)
			{
				double sum = 0;
				for (size_t l = 0; l < 5; ++l)
					sum += std::exp((double)input(i, j, k, l));
				for (size_t l = 0; l < 5; ++l)
					REQUIRE(output(i, j, k, l) == Approx(std::exp((double)input(i, j, k, l)) / sum).epsilon(1e-5));
			}
}

TEST_CASE("DNN SoftMax in one kernel is over the last axis")
{
	use_sequential_cpu();
	skepu::Tensor4<float> input(3, 2, 2, 5), output(3, 2, 2, 5);
	fill_random(input, -3, 3);
	skel_softmax_row(output, input);
	output.flush();
	for (size_t i = 0; i < input.size_i(); ++i)
		for (size_t j = 0; j < input.size_j(); ++j)
			for (size_t k = 0; k < input.size_k(); ++k)
			{
				double sum = 0;
				for (size_t l = 0; l < input.size_l(); ++l)
					sum += std::exp((double)input(i, j, k, l));
				for (size_t l = 0; l < input.size_l(); ++l)
					REQUIRE(output(i, j, k, l) == Approx(std::exp((double)input(i, j, k, l)) / sum).epsilon(1e-5));
			}
}

TEST_CASE("DNN fuse() computes the gradient of SoftMax and cross-entropy in one step")
{
	use_sequential_cpu();
	const size_t B = 4, N = 13;
	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	auto build = [&]
	{
		return SequentialModel(Dimensions{B, 1, 1, 6})
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	};
	auto plain = build(), fused = build();
	for (auto *model : {&plain, &fused})
	{
		model->init();
		model->configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	}
	fused.fuse();
	plain.fit(x, y, 4, 0.1f, 0.f, "plain", false);
	fused.fit(x, y, 4, 0.1f, 0.f, "fused", false);

	auto &a = dynamic_cast<skepu::dnn::impl::Dense<float> &>(plain.getLayer(0)).get_d_weights();
	auto &b = dynamic_cast<skepu::dnn::impl::Dense<float> &>(fused.getLayer(0)).get_d_weights();
	a.flush();
	b.flush();
	for (size_t i = 0; i < a.size(); ++i)
		REQUIRE(b.getAddress()[i] == Approx(a.getAddress()[i]).epsilon(1e-4).margin(1e-5));
}

TEST_CASE("DNN tensors with another shape of a sample than the model input are read in order")
{
	use_sequential_cpu();
	// the samples are (2, 3, 1) images; the model takes them as (1, 2, 3)
	const size_t B = 4, N = 9;
	skepu::Tensor4<float> images(N, 2, 3, 1), sequences(N, 1, 2, 3), y(N, 1, 1, 3);
	fill_random(images, -1, 1); fill_labels(y);
	for (size_t i = 0; i < N; ++i)
		for (size_t r = 0; r < 2; ++r)
			for (size_t c = 0; c < 3; ++c)
				sequences(i, 0, r, c) = images(i, r, c, 0);

	auto model = SequentialModel(Dimensions{B, 1, 2, 3}) << Flatten()
		<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
	model.init();
	model.init_parameters();
	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	auto a = model.evaluate(images, y), b = model.evaluate(sequences, y);
	REQUIRE((float)std::get<0>(a) == Approx((float)std::get<0>(b)).epsilon(1e-6));
	REQUIRE((float)std::get<1>(a) == Approx((float)std::get<1>(b)).epsilon(1e-6));
}

TEST_CASE("DNN predict(Dataset, sink): every sample is delivered once, with the prediction of predict(tensors)")
{
	use_sequential_cpu();
	const size_t B = 4, N = 11;
	skepu::Tensor4<float> x(N, 1, 1, 6), y(N, 1, 1, 3);
	fill_random(x, -1, 1); fill_labels(y);
	auto data = dataset_of(x, y);

	auto model = small_classifier(B);
	model.init();
	model.init_parameters();

	std::vector<int> delivered(N, 0), predicted(N, -1);
	model.predict(data, [&](skepu::Chunk4D<const float> p)
	{
		for (size_t i = p.origin_i(); i < p.origin_i() + p.size_i(); ++i)
		{
			size_t best = 0;
			for (size_t c = 1; c < p.size_l(); ++c)
				if (p(i, 0, 0, c) > p(i, 0, 0, best)) best = c;
			++delivered[i];
			predicted[i] = (int)best;
		}
	});

	auto reference = model.predict(x);
	reference.updateHost();
	for (size_t i = 0; i < N; ++i)
	{
		REQUIRE(delivered[i] == 1);
		size_t best = 0;
		for (size_t c = 1; c < 3; ++c)
			if (reference(i, 0, 0, c) > reference(i, 0, 0, best)) best = c;
		REQUIRE(predicted[i] == (int)best);
	}
}

TEST_CASE("DNN model files: description without parameters, and errors")
{
	use_sequential_cpu();
	const std::string dir = std::filesystem::temp_directory_path().string();
	auto write = [&](const std::string &name, const std::string &text)
	{
		std::string path = dir + "/" + name;
		std::ofstream(path) << text;
		return path;
	};

	// A hand-written description: initialized from the layers' init attributes, 1D layers, comments
	std::string ok = write("skepu_dnn_desc.txt",
		"skepu-dnn-model 1\n"
		"input 1 32 1   # sequence of 32 samples\n"
		"layer Conv1D features=4 kernel=5 weights=He_uniform biases=Zero activation=ReLU\n"
		"layer MaxPooling1D kernel=2\n"
		"layer Flatten\n"
		"layer Dense units=3 activation=SoftMax\n");
	auto model = load_model(ok, 4);
	skepu::Tensor4<float> x(4, 1, 32, 1);
	fill_random(x, -1, 1);
	skepu::Tensor4<float> out = model.predict(x);
	REQUIRE(out.size_l() == 3);
	float sum = 0;
	for (size_t l = 0; l < 3; ++l) sum += out(0, 0, 0, l);
	REQUIRE(sum == Approx(1.f).margin(1e-5)); // softmax output

	REQUIRE_THROWS(load_model(dir + "/skepu_dnn_does_not_exist.txt", 4));
	REQUIRE_THROWS(load_model(write("skepu_dnn_bad1.txt", "not a model\n"), 4));
	REQUIRE_THROWS(load_model(write("skepu_dnn_bad2.txt", "skepu-dnn-model 1\ninput 1 1 4\nlayer Banana\n"), 4));
	REQUIRE_THROWS(load_model(write("skepu_dnn_bad3.txt", "skepu-dnn-model 1\ninput 1 1 4\nlayer Dense\n"), 4)); // units missing
	REQUIRE_THROWS(load_model(write("skepu_dnn_bad4.txt", "skepu-dnn-model 1\ninput 1 1 4\nlayer Dense units=2 activation=Swish\n"), 4));
	REQUIRE_THROWS(load_model(write("skepu_dnn_bad5.txt", "skepu-dnn-model 1\ninput 1 1 4\nlayer Dense units=2\nparams\nblock 0\n3\n1 2 3\n"), 4)); // wrong count

	for (auto name : {"skepu_dnn_desc.txt", "skepu_dnn_bad1.txt", "skepu_dnn_bad2.txt", "skepu_dnn_bad3.txt", "skepu_dnn_bad4.txt", "skepu_dnn_bad5.txt"})
		std::filesystem::remove(dir + "/" + name);
}

TEST_CASE("DNN rejects unsupported strides and padding")
{
	use_sequential_cpu();

	// Supported values are accepted
	REQUIRE_NOTHROW(Conv2D(2).kernel(3, 3).stride(1, 1).padding(false));
	REQUIRE_NOTHROW(MaxPooling2D().kernel(2, 2).stride(2, 2).padding(false));

	// Everything else is an error instead of being ignored
	REQUIRE_THROWS(Conv2D(2).kernel(3, 3).stride(2, 2));
	REQUIRE_THROWS(Conv2D(2).kernel(3, 3).padding(true));
	REQUIRE_THROWS(MaxPooling2D().kernel(2, 2).padding(true));

	// The pooling stride must equal the pool size; this is checked when the model is set up
	auto model = SequentialModel(Dimensions{4, 8, 8, 1}) << MaxPooling2D().kernel(2, 2).stride(1, 1);
	REQUIRE_THROWS(model.init());
}

TEST_CASE("DNN gradients: leaky ReLU and ELU activations")
{
	use_sequential_cpu();
	const size_t B = 4;
	for (Act act : {Act::LeakyReLU, Act::ELU})
	{
		auto model = SequentialModel(Dimensions{B, 1, 1, 8})
			<< Dense(6).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(act)
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
		skepu::Tensor4<float> x(B, 1, 1, 8), y(B, 1, 1, 3);
		fill_random(x, -1, 1); fill_labels(y);
		// Biases shifted by +0.5 to keep the units away from the kink at 0
		REQUIRE(gradcheck(std::string("MLP ") + to_string(act) + " + softmax / CCE", model, Loss::CategoricalCrossEntropy, x, y, 0.5f));
	}
}

TEST_CASE("DNN gradients: average pooling")
{
	use_sequential_cpu();
	const size_t B = 4;
	{
		auto model = SequentialModel(Dimensions{B, 9, 9, 2})   // 9 is not divisible by 2: the last row/column is not pooled
			<< Conv2D(3).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
			<< AvgPooling2D().kernel(2, 2)
			<< Flatten()
			<< Dense(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::SoftMax);
		skepu::Tensor4<float> x(B, 9, 9, 2), y(B, 1, 1, 3);
		fill_random(x, 0, 1); fill_labels(y);
		REQUIRE(gradcheck("CNN conv + avgpool2d + softmax / CCE", model, Loss::CategoricalCrossEntropy, x, y));
	}
	{
		auto model = SequentialModel(Dimensions{B, 1, 14, 2})
			<< Conv1D(3).kernel(3).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::TanH)
			<< AvgPooling1D().kernel(3)
			<< Flatten()
			<< Dense(1).weights(Init::Xavier_uniform).biases(Init::Uniform).activation(Act::Sigmoid);
		skepu::Tensor4<float> x(B, 1, 14, 2), y(B, 1, 1, 1);
		fill_random(x, -1, 1); fill_labels(y);
		REQUIRE(gradcheck("CNN1D conv1d + avgpool1d + sigmoid / BCE", model, Loss::BinaryCrossEntropy, x, y));
	}
}

TEST_CASE("DNN model files: the new activations and average pooling")
{
	use_sequential_cpu();
	const std::string path = (std::filesystem::temp_directory_path() / "skepu_dnn_test_new_layers.txt").string();
	std::ofstream(path) <<
		"skepu-dnn-model 1\n"
		"input 1 16 1\n"
		"layer Conv1D features=4 kernel=3 activation=LeakyReLU\n"
		"layer AvgPooling1D kernel=2\n"
		"layer Conv1D features=4 kernel=3 activation=ELU\n"
		"layer Flatten\n"
		"layer Dense units=3 activation=SoftMax\n";
	auto model = load_model(path, 4);
	skepu::Tensor4<float> x(4, 1, 16, 1);
	fill_random(x, -1, 1);
	skepu::Tensor4<float> out = model.predict(x);
	REQUIRE(out.size_l() == 3);

	// Saved and loaded again, the same model
	const std::string path2 = path + ".2";
	model.save(path2);
	auto loaded = load_model(path2, 4);
	skepu::Tensor4<float> out2 = loaded.predict(x);
	for (size_t l = 0; l < 3; ++l)
		REQUIRE(out2(0, 0, 0, l) == out(0, 0, 0, l));
	std::filesystem::remove(path);
	std::filesystem::remove(path2);
}


// ---------------- labels: one_hot and argmax (on the backend of the test) ----------------

static std::vector<int> read_ints(skepu::Vector<int> &v)
{
	std::vector<int> out(v.size());
	skepu::external(skepu::read(v), [&] { for (size_t i = 0; i < v.size(); ++i) out[i] = v(i); });
	return out;
}

TEST_CASE("DNN one_hot: integer and floating-point classes, into a tensor and as a result")
{
	use_sequential_cpu();
	const size_t n = 37, C = 10;
	skepu::Vector<int> classes(n, "classes");
	skepu::Tensor4<float> as_floats(n, 1, 1, 1, "float classes");
	std::vector<int> expected(n);
	for (size_t i = 0; i < n; ++i) expected[i] = (int)((i * 7 + 3) % C);
	skepu::external([&] { for (size_t i = 0; i < n; ++i) { classes(i) = expected[i]; as_floats(i, 0, 0, 0) = (float)expected[i]; } }, skepu::write(classes, as_floats));

	auto check = [&](skepu::Tensor4<float> &y, size_t rows)
	{
		REQUIRE(y.size_i() == rows);
		REQUIRE(y.size_j() == 1);
		REQUIRE(y.size_k() == 1);
		REQUIRE(y.size_l() == C);
		skepu::external(skepu::read(y), [&]
		{
			for (size_t i = 0; i < rows; ++i)
				for (size_t c = 0; c < C; ++c)
					REQUIRE(y(i, 0, 0, c) == ((int)c == expected[i] ? 1.f : 0.f));
		});
	};

	skepu::Tensor4<float> from_ints = one_hot(classes, C, "labels from ints");
	check(from_ints, n);
	skepu::Tensor4<float> from_floats = one_hot(as_floats, C);
	check(from_floats, n);

	// Into a tensor that is there, from the first classes of a longer vector
	skepu::Tensor4<float> first(20, 1, 1, C, "first labels", 7.f);
	one_hot(first, classes);
	check(first, 20);
}

TEST_CASE("DNN one_hot reports a class that is not an integer from 0 to C - 1, and wrong shapes")
{
	use_sequential_cpu();
	skepu::Vector<int> classes(8, "classes");
	skepu::Vector<float> fractions(8, "fractional classes");
	skepu::external([&] { for (size_t i = 0; i < 8; ++i) { classes(i) = (int)i % 4; fractions(i) = (float)(i % 4); } }, skepu::write(classes, fractions));

	skepu::Tensor4<float> y(8, 1, 1, 4, "labels", 0.f);
	REQUIRE_NOTHROW(one_hot(y, classes));

	skepu::external([&] { classes(5) = 4; }, skepu::write(classes));           // too large
	CHECK_THROWS_WITH(one_hot(y, classes), Catch::Contains("not integers from 0 to 3"));
	skepu::external([&] { classes(5) = -1; }, skepu::write(classes));          // negative
	CHECK_THROWS_WITH(one_hot(y, classes), Catch::Contains("not integers from 0 to 3"));
	skepu::external([&] { fractions(2) = 1.5f; }, skepu::write(fractions));    // not an integer
	CHECK_THROWS_WITH(one_hot(y, fractions), Catch::Contains("not integers from 0 to 3"));

	skepu::Tensor4<float> too_many(9, 1, 1, 4, "too many labels", 0.f);
	CHECK_THROWS_WITH(one_hot(too_many, classes), Catch::Contains("8 classes for 9 labels"));
	skepu::Tensor4<float> not_flat(8, 2, 1, 4, "not n x 1 x 1 x C", 0.f);
	CHECK_THROWS_WITH(one_hot(not_flat, classes), Catch::Contains("n x 1 x 1 x classes"));
}

TEST_CASE("DNN argmax: the class of each sample, the first of equal scores, and the inverse of one_hot")
{
	use_sequential_cpu();
	const size_t n = 50, C = 7;
	skepu::Tensor4<float> scores(n, 1, 1, C, "scores", 0.f);
	std::vector<int> expected(n);
	skepu::external([&]
	{
		for (size_t i = 0; i < n; ++i)
		{
			for (size_t c = 0; c < C; ++c)
				scores(i, 0, 0, c) = uniform01(rng);
			if (i % 5 == 0)                                  // a tie: the first one counts
				scores(i, 0, 0, 5) = scores(i, 0, 0, 2) = 2.f;
			int best = 0;
			for (size_t c = 1; c < C; ++c)
				if (scores(i, 0, 0, c) > scores(i, 0, 0, best)) best = (int)c;
			expected[i] = best;
		}
	}, skepu::write(scores));

	skepu::Vector<int> predicted = argmax(scores);
	REQUIRE(predicted.size() == n);
	CHECK(read_ints(predicted) == expected);
	CHECK(expected[0] == 2);

	skepu::Vector<int> classes(n, "classes");
	skepu::external([&] { for (size_t i = 0; i < n; ++i) classes(i) = expected[i]; }, skepu::write(classes));
	skepu::Tensor4<float> labels = one_hot(classes, C);
	skepu::Vector<int> back = argmax(labels);
	CHECK(read_ints(back) == expected);

	skepu::Tensor4<float> not_flat(4, 2, 1, 3, "not n x 1 x 1 x C", 0.f);
	CHECK_THROWS_WITH(argmax(not_flat), Catch::Contains("n x 1 x 1 x classes"));
}
