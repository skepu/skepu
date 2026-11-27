// Full 10-digit MNIST classification with the SkePU DNN library.
//
// Usage: dnn_mnist10 model batch_size learning_rate epochs [backend] [--train N] [--test N] [--adam] [--fuse] [--compile] [--lag K] [--save FILE]
//
// Sequential build (no precompiler):
//   clang++ -std=c++20 -O2 -I ../../skepu-headers/src -Wno-attributes dnn_mnist10.cpp -o dnn_mnist10
#include <iostream>
#include <string>

#define SKEPU_ENABLE_EXCEPTIONS

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/ml.hpp>

#include "mnist.hpp"

using namespace skepu::dnn;

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "MNIST classification. The model is mlp, cnn, conv1d or a model file (models/mnist_cnn.dnn)");
	const std::string model_name = args.get<std::string>("model");
	const size_t batch_size = args.get<size_t>("batch_size");
	const float learning_rate = args.get<float>("learning_rate");
	const int epochs = args.get<int>("epochs");
	const size_t max_train = args.named<size_t>("train", 0, "use only the first N training samples (0: all)");
	const size_t max_test = args.named<size_t>("test", 0, "use only the first N test samples (0: all)");
	const Opt optimizer = args.flag("adam", "use Adam instead of SGD (with a smaller learning rate, e.g. 0.001)") ? Opt::Adam : Opt::SGD;
	const bool fuse = args.flag("fuse", "fuse the kernels of neighbouring layers");
	const bool compile = args.flag("compile", "build the OpenCL kernels for the layers before training");
	const size_t lag = args.named<size_t>("lag", 2, "report a training batch when this many later batches have been launched");
	const std::string save_file = args.named<std::string>("save", "", "save the model to FILE, load it again and check its test accuracy");
	args.backend().setAsGlobal();
	args.done();

	const size_t num_classes = 10;

	// Models. Input: batch x 28 x 28 x 1
	auto build_mlp = [&]
	{
		return SequentialModel(Dimensions{batch_size, 28, 28, 1})
			<< Flatten()
			<< Dense(128).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
			<< Dense(num_classes).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	};
	auto build_cnn = [&]
	{
		return SequentialModel(Dimensions{batch_size, 28, 28, 1})
			<< Conv2D(8).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
			<< MaxPooling2D().kernel(2, 2)
			<< Conv2D(16).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
			<< MaxPooling2D().kernel(2, 2)
			<< Flatten()
			<< Dense(num_classes).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	};

	// Image rows as a sequence: 28 time steps with 28 channels each (input shape batch x 1 x 28 x 28)
	auto build_conv1d = [&]
	{
		return SequentialModel(Dimensions{batch_size, 1, 28, 28})
			<< Conv1D(32).kernel(5).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 28 -> 24
			<< MaxPooling1D().kernel(2)                                                                // 24 -> 12
			<< Conv1D(32).kernel(3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 12 -> 10
			<< Flatten()
			<< Dense(num_classes).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	};

	// Each process reads its own rows of every batch
	const std::string data_path = "../data/mnist/";
	const auto train = mnist::dataset(data_path + "train-images.idx3-ubyte", data_path + "train-labels.idx1-ubyte", 0, 1.0, max_train, num_classes);
	const auto test  = mnist::dataset(data_path + "t10k-images.idx3-ubyte", data_path + "t10k-labels.idx1-ubyte", 0, 1.0, max_test, num_classes);
	const size_t n_train = train.samples, n_test = test.samples;

	skepu::io::cout << "Training on " << n_train << " samples, testing on " << n_test << " samples\n";

	auto run = [&](auto model)
	{
		model.init();
		model.configure(Loss::CategoricalCrossEntropy, optimizer);
		model.set_report_lag(lag);
		skepu::io::cout << model.summary();
		if (fuse)
			model.fuse();
		if (compile)
			model.compile();

		model.fit(train, epochs, learning_rate, 0.1, "mnist10", true);

		skepu::Matrix<int> confusion(num_classes, num_classes, "Confusion Matrix", 0);
		auto score = model.evaluate(test, &confusion);
		skepu::io::cout << "Test loss: " << std::get<0>(score) << " Test accuracy: " << std::get<1>(score) << "\n";
		skepu::io::cout << "Confusion matrix (rows: actual, columns: predicted):\n" << confusion << "\n";

		// Save, load again (the loaded model is ready for inference) and compare
		if (!save_file.empty())
		{
			model.save(save_file);
			auto loaded = load_model(save_file, batch_size);
			loaded.configure(Loss::CategoricalCrossEntropy, optimizer);
			auto loaded_score = loaded.evaluate(test);
			skepu::io::cout << "Test accuracy of the model loaded from " << save_file << ": " << std::get<1>(loaded_score) << "\n";
		}
	};

	if (model_name == "mlp") run(build_mlp());
	else if (model_name == "cnn") run(build_cnn());
	else if (model_name == "conv1d") run(build_conv1d());
	else run(load_model(model_name, batch_size)); // anything else is the name of a model file
	return 0;
}
