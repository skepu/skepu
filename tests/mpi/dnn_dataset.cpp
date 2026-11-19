// COMPARE_OPT: -O2
// SkePU-DNN on MPI: a model trained and evaluated on a Dataset (each process makes its own rows of every batch from the sample numbers)
// and on the same data in tensors (a skeleton call makes the batches). The number of samples is not a multiple of the batch size, and a
// batch is smaller than the number of processes. Same output on one node and on any number of processes; few digits are printed because
// float sums differ in the last digits.
#include <iomanip>
#include <iostream>
#include <skepu>
#include <skepu-lib/ml.hpp>

using namespace skepu::dnn;

constexpr size_t FEATURES = 6, CLASSES = 3;

static size_t class_of(size_t sample) { return (sample * 5 + sample / 3) % CLASSES; }

// the features of a class are high at the positions of its number, with a variation from the sample number
static float feature(size_t sample, size_t f)
{
	return (f % CLASSES == class_of(sample) ? 1.f : -0.5f) + 0.2f * (float)((sample * 37 + f * 11) % 7) / 6.f;
}

// The samples are made from their numbers: the data set has no files
static Dataset<float> synthetic(size_t samples)
{
	Dataset<float> data;
	data.samples = samples;
	data.label_size = CLASSES;
	data.fill = [](size_t first, skepu::Chunk4D<float> x, skepu::Chunk4D<float> y)
	{
		for (size_t r = 0; r < x.size_i(); ++r)
		{
			const size_t sample = first + x.origin_i() + r;
			for (size_t f = 0; f < FEATURES; ++f)
				x.data()[r * FEATURES + f] = feature(sample, f);
			for (size_t c = 0; c < CLASSES; ++c)
				y.data()[r * CLASSES + c] = c == class_of(sample) ? 1.f : 0.f;
		}
	};
	return data;
}

static auto make_model(size_t batch)
{
	return SequentialModel(Dimensions{batch, 1, 1, FEATURES})
		<< Dense(8).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::TanH)
		<< Dense(CLASSES).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
}

template<typename Score>
static void print(const char *what, Score &score)
{
	std::cout << " " << what << ": loss " << std::setprecision(3) << (float)std::get<0>(score) << ", accuracy " << (float)std::get<1>(score) << "\n";
}

static void run(size_t batch, size_t n)
{
	std::cout << "batch " << batch << ", " << n << " samples\n";
	const auto data = synthetic(n);

	auto model = make_model(batch);
	model.init();
	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	model.fit(data, 3, 0.1f, 0.2f, "synthetic", false);

	skepu::Matrix<int> confusion(CLASSES, CLASSES, "confusion", 0);
	auto score = model.evaluate(data, &confusion);
	print("data set", score);
	std::cout << " confusion:";
	for (size_t i = 0; i < CLASSES; ++i)
		for (size_t j = 0; j < CLASSES; ++j)
			std::cout << " " << confusion(i, j);
	std::cout << "\n";

	// the same data in tensors: evaluate, train a second model and predict
	skepu::Tensor4<float> x(n, 1, 1, FEATURES, "x"), y(n, 1, 1, CLASSES, "y");
	skepu::external_chunks("Make the tensors", [&](skepu::Chunk4D<float> cx, skepu::Chunk4D<float> cy) { data.fill(0, cx, cy); }, skepu::write(x, y));
	auto by_tensors = model.evaluate(x, y);
	print("tensors", by_tensors);

	auto second = make_model(batch);
	second.init();
	second.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	second.fit(x, y, 3, 0.1f, 0.2f, "tensors", false);
	auto second_score = second.evaluate(x, y);
	print("model trained on the tensors", second_score);

	auto predictions = model.predict(x);
	auto classes = argmax(predictions);
	int histogram[CLASSES] = {0, 0, 0};
	for (size_t i = 0; i < n; ++i)
		++histogram[classes(i)];
	std::cout << " predicted classes:";
	for (size_t c = 0; c < CLASSES; ++c)
		std::cout << " " << histogram[c];
	std::cout << "\n";
}

int main()
{
	skepu::BackendSpec cpu{"cpu"};
	skepu::setGlobalBackendSpec(cpu);
	run(4, 45);   // a batch smaller than the number of processes; the last batch overlaps
	run(8, 64);   // a multiple of the batch size
	return 0;
}
