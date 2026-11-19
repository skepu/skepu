#pragma once
#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOf_SequentialModel_HPP;
#include <map>


namespace skepu::dnn::impl
{
// Parameter optimizers (SGD, Adam), applied per trainable layer right after its backward pass.
// Adam keeps first/second moment estimates for every parameter, allocated lazily per layer.
template<typename T = float>
class Optimizer
{
public:
	Optimizer(Opt opt_type, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f)
	: m_optimizer_type(opt_type), m_beta1(beta1), m_beta2(beta2), m_epsilon(epsilon) {}

	// Forget all optimizer state (e.g. when the parameters are re-initialized)
	void reset()
	{
		this->m_matrix_state.clear();
		this->m_tensor_state.clear();
	}

	// Update the parameters of one layer after its backward pass
	void step(Layer<T>& layer, float learning_rate)
	{
		layer.apply_update(*this, learning_rate);
	}

	// Called by layers (Layer::apply_update) with their parameters; works for any weight container
	// type that has a state map below
	template <typename Weights>
	void update(Layer<T>& layer, const std::string &kind, Weights &w, Weights &dw, Vector<T> &b, Vector<T> &db, float lr)
	{
		if (this->m_optimizer_type == Opt::SGD)
		{
			skel_update_params.setLabel(layer.label() + " " + kind + " Update Weights");
			skel_update_params(w, w, dw, lr);
			skel_update_params.setLabel(layer.label() + " " + kind + " Update Biases");
			skel_update_params(b, b, db, lr);
		}
		else if (this->m_optimizer_type == Opt::Adam)
		{
			AdamState<Weights> &st = this->state_for(this->states(w), layer, w, b);
			st.t++;
			// Bias correction of the moment estimates
			const float corr1 = 1.f - std::pow(this->m_beta1, (float)st.t);
			const float corr2 = 1.f - std::pow(this->m_beta2, (float)st.t);

			skel_adam_update.setLabel(layer.label() + " " + kind + " Adam Weights");
			skel_adam_update(w, st.m_w, st.v_w, w, dw, st.m_w, st.v_w, lr, this->m_beta1, this->m_beta2, this->m_epsilon, corr1, corr2);
			skel_adam_update.setLabel(layer.label() + " " + kind + " Adam Biases");
			skel_adam_update(b, st.m_b, st.v_b, b, db, st.m_b, st.v_b, lr, this->m_beta1, this->m_beta2, this->m_epsilon, corr1, corr2);
		}
	}

private:
	// Adam moment estimates and step counter of one layer
	template <typename Weights>
	struct AdamState
	{
		Weights m_w, v_w;
		Vector<T> m_b, v_b;
		size_t t = 0;
	};

	static Matrix<T> make_like(const Matrix<T> &w) { return Matrix<T>(w.size_i(), w.size_j(), "Adam moment"); }
	static Tensor4<T> make_like(const Tensor4<T> &w) { return Tensor4<T>(w.size_i(), w.size_j(), w.size_k(), w.size_l(), "Adam moment"); }

	template <typename Weights>
	AdamState<Weights> &state_for(std::map<const Layer<T>*, AdamState<Weights>> &states, const Layer<T> &layer, const Weights &w, const Vector<T> &b)
	{
		auto it = states.find(&layer);
		if (it == states.end())
		{
			it = states.emplace(&layer, AdamState<Weights>{make_like(w), make_like(w), Vector<T>(b.size(), "Adam moment"), Vector<T>(b.size(), "Adam moment"), 0}).first;
			skel_init_zero(it->second.m_w);
			skel_init_zero(it->second.v_w);
			skel_init_zero(it->second.m_b);
			skel_init_zero(it->second.v_b);
		}
		return it->second;
	}

	std::map<const Layer<T>*, AdamState<Matrix<T>>> &states(const Matrix<T> &) { return this->m_matrix_state; }
	std::map<const Layer<T>*, AdamState<Tensor4<T>>> &states(const Tensor4<T> &) { return this->m_tensor_state; }

	Opt m_optimizer_type;
	float m_beta1, m_beta2, m_epsilon;
	std::map<const Layer<T>*, AdamState<Matrix<T>>> m_matrix_state;
	std::map<const Layer<T>*, AdamState<Tensor4<T>>> m_tensor_state;
};


template <typename T = float>
class LossFunction
{
public:
	LossFunction(Loss type): m_loss_type(type) {}

	// Per-sample (negated) log-likelihood terms: out(i) = sum_c y_c log(p_c) for the batch item i.
	// The loss of an item is -out(i).
	void compute_log_likelihoods(Tensor4<T>& batched_train_y, Tensor4<T>& predicted, skepu::Vector<float>& out)
	{
		if (this->m_loss_type == Loss::CategoricalCrossEntropy)
			skel_cross_entropy_batched_loss_map(out, batched_train_y, predicted);
		else if (this->m_loss_type == Loss::BinaryCrossEntropy)
			skel_binary_cross_entropy_loss_map(out, batched_train_y, predicted);
	}

	// forward pass
	skepu::Scalar<float> compute_loss(Tensor4<T>& batched_train_y, Tensor4<T>& predicted, size_t batch_size)
	{
		skepu::Vector<float> temp_loss(batch_size, "Loss temp");
		skepu::Scalar<float> computed_loss = 0;

		if (this->m_loss_type == Loss::CategoricalCrossEntropy)
		{
			skel_cross_entropy_batched_loss_map(temp_loss, batched_train_y, predicted);
			computed_loss += -skel_cross_entropy_batched_loss_reduce(temp_loss) / (float)batch_size;
		}
		else if (this->m_loss_type == Loss::BinaryCrossEntropy)
		{
			skel_binary_cross_entropy_loss_map(temp_loss, batched_train_y, predicted);
			computed_loss += -skel_cross_entropy_batched_loss_reduce(temp_loss) / (float)batch_size;
		}
		return computed_loss;
	}

	// backward pass
	Tensor4<T> compute_gradient(Tensor4<T>& predicted, Tensor4<T>& batched_train_y)
	{
		Tensor4<T> initial_gradient( // move out of loop
			predicted.size_i(), predicted.size_j(),
			predicted.size_k(), predicted.size_l(),
			"Initial gradient"
		);

		if (this->m_loss_type == Loss::CategoricalCrossEntropy)
		{
			skel_delta_cce(initial_gradient, predicted, batched_train_y);
		}
		else if (this->m_loss_type == Loss::BinaryCrossEntropy)
		{
			skel_delta_bce(initial_gradient, predicted, batched_train_y);
		}
		return initial_gradient;
	}

private:
	Loss m_loss_type;
};


template <typename T = float>
class SequentialModel
{
public:
	SequentialModel(Dimensions arg_input_size)
	: m_input_size{arg_input_size}, m_batch_size{std::get<0>(arg_input_size)} {}

	SequentialModel(size_t arg_input_size, size_t arg_batch_size)
	: m_input_size{arg_input_size, 1, 1, 1}, m_batch_size{arg_batch_size} {}

	// move constructor
	SequentialModel(std::vector<std::shared_ptr<Layer<T>>> &&arg_layers)
	: m_layers{arg_layers}
	{
		this->init();
	}

	// Sets up all layers (allocates their data). Safe to call more than once.
	void init(SKEPU_CALL_SITE_PARAM_ONLY)
	{
		SKEPU_TRACE_API("Model Init");
		if (this->m_initialized)
			return;

		this->m_layers[0]->m_layer_level = Level::Input;
		this->m_layers[this->m_layers.size() - 1]->m_layer_level = Level::Output;

		// Allocate data
		Dimensions input_size = this->m_input_size;
		for (auto &current : this->m_layers)
		{
			current->setup(input_size);
			input_size = current->m_output_size;
		}

		this->m_initialized = true;
	}

	template <typename ConcreteLayer>
	void add(ConcreteLayer &&l)
	{
		Act activationFunc = l.m_act;
		l.m_batch_size = this->m_batch_size;
		l.m_layer_id = ++ this->m_layers_count;
		l.m_prng = this->m_prng.get();
		this->m_layers.push_back(std::make_shared<typename std::remove_reference<ConcreteLayer>::type>(std::forward<ConcreteLayer>(l)));

		// The activation function of a layer is a separate layer that shares its id
		if (activationFunc != Act::None)
		{
			auto act_layer = std::make_shared<Activation<T>>(activationFunc);
			act_layer->m_batch_size = this->m_batch_size;
			act_layer->m_layer_id = this->m_layers_count;
			this->m_layers.push_back(act_layer);
		}
	}

	void init_parameters(SKEPU_CALL_SITE_PARAM_ONLY)
	{
		SKEPU_TRACE_API("Model param init");
		for (auto &current : this->m_layers)
			current->init_parameters();
	}

	// Saves the model structure and its parameters to a text file (see load_model() for the format).
	// The batch size, loss and optimizer are not part of the file.
	// On MPI the layers collect their parameters on the first process, which writes the file; the call returns when it is complete.
	void save(const std::string &path SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Save");
		this->init();
		std::ostringstream os;

		os << "skepu-dnn-model 1\n";
		os << "input " << std::get<1>(this->m_input_size) << " " << std::get<2>(this->m_input_size) << " " << std::get<3>(this->m_input_size) << "\n";
		for (auto &layer : this->m_layers)
		{
			const std::string d = layer->describe();
			if (!d.empty()) os << "layer " << d << "\n";
		}
		os << "params\n";
		size_t index = 0;
		for (auto &layer : this->m_layers)
		{
			if (layer->describe().empty()) continue;
			if (layer->is_trainable())
			{
				os << "block " << index << "\n";
				layer->write_params(os);
			}
			++index;
		}

		// only the first process has all of the text: the layers collect their parameters there
		skepu::external("Save model", [&]
		{
			std::ofstream file(path);
			if (!file)
				SKEPU_ERROR("SkePU-DNN: cannot write model file " << path);
			file << os.str();
		});
	}

	void serialize(std::string base_file_name SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Serialize model parameters");
		for (auto &current : this->m_layers)
			current->serialize(base_file_name);
	}

	Tensor4<T> &forward(Tensor4<T> &inputs, bool is_training=false)
	{
		SKEPU_TRACE_SCOPE("Forward");
		if (!this->m_initialized)
			SKEPU_ERROR("SkePU-DNN: Attempting to use (forward pass) a not-initialized SequentialModel")

		Tensor4<T> *temp = &inputs;
		int i = 1;
		for (auto &current : this->m_layers)
		{
			dnn_debug << "Layer number " << i++ << ": " << current->summary() << "\n";
			temp = current->forward(temp, is_training);
		}
		this->m_result = temp;
		dnn_debug << "Final result: " << *this->m_result << "\n";
		return *temp;
	}

	// Choose the loss function and optimizer. Required before fit() and evaluate().
	// Adam hyperparameters (beta1, beta2, epsilon) are ignored by SGD.
	void configure(Loss loss_type, Opt optimizer_type, float adam_beta1 = 0.9f, float adam_beta2 = 0.999f, float adam_epsilon = 1e-8f)
	{
		loss_function = std::make_unique<LossFunction<T>>(loss_type);
		optimizer = std::make_unique<Optimizer<T>>(optimizer_type, adam_beta1, adam_beta2, adam_epsilon);
		compiled = true;
	}

	// Runs inference on a whole dataset (any number of samples, at least one batch) and returns the
	// outputs of the last layer, shape (samples, ...). On MPI the outputs of each batch are gathered to the first process;
	// predict(Dataset, sink) does not gather.
	Tensor4<T> predict(Tensor4<T> &x SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Predict");
		this->init();
		this->check_dataset_size(x.size_i(), "prediction");

		const Dimensions out = this->m_layers.back()->m_output_size;
		Tensor4<T> result(x.size_i(), std::get<1>(out), std::get<2>(out), std::get<3>(out), "Predictions");
		Tensor4<T> batched_x(this->m_batch_size, std::get<1>(this->m_input_size), std::get<2>(this->m_input_size), std::get<3>(this->m_input_size), "Batch predict data X");

		BatchPlan plan(x.size_i(), this->m_batch_size);
		for (size_t b = 0; b < plan.total; ++b)
		{
			skel_batch.setLabel("Copy batch predict data X");
			skel_batch(batched_x, x, plan.first_sample(b), batched_x.size_j(), batched_x.size_k(), batched_x.size_l());
			Tensor4<T> &predicted = this->forward(batched_x);

			// The last batch may overlap the previous one; the overlap is rewritten with identical values
			const size_t first = plan.first_sample(b);
			skepu::external("Collect predictions", skepu::read(predicted), [&]
			{
				for (size_t i = 0; i < predicted.size_i(); ++i)
					for (size_t j = 0; j < predicted.size_j(); ++j)
						for (size_t k = 0; k < predicted.size_k(); ++k)
							for (size_t l = 0; l < predicted.size_l(); ++l)
								result(first + i, j, k, l) = predicted(i, j, k, l);
			}, skepu::write(result));
		}
		return result;
	}

	// Runs inference on a data set and gives the outputs of the last layer to `sink`: a function called on every part for its rows of each
	// batch, with a Chunk4D<const T> whose origin_i() is the number of its first sample. Each sample is delivered once and nothing is gathered.
	template<typename Sink>
	void predict(const Dataset<T> &data, Sink &&sink SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Predict");
		this->init();
		this->check_dataset_size(data.samples, "prediction");

		Tensor4<T> batched_x(this->m_batch_size, std::get<1>(this->m_input_size), std::get<2>(this->m_input_size), std::get<3>(this->m_input_size), "Batch predict data X");
		Tensor4<T> batched_y(this->m_batch_size, 1, 1, data.label_size, "Batch predict data Y");
		const Batches batches = batches_of(data);

		BatchPlan plan(data.samples, this->m_batch_size);
		for (size_t b = 0; b < plan.total; ++b)
		{
			const size_t first = plan.first_sample(b), skip = plan.skip(b);
			batches.load(first, batched_x, batched_y);
			Tensor4<T> &predicted = this->forward(batched_x);

			// the items of an overlapping last batch that an earlier batch delivered are left out
			skepu::external_chunks("Deliver predictions", skepu::read(predicted), [&](Chunk4D<const T> chunk)
			{
				const size_t from = std::max(skip, chunk.origin_i()), to = chunk.origin_i() + chunk.size_i();
				if (from >= to)
					return;
				const size_t row = chunk.size() / chunk.size_i();
				sink(Chunk4D<const T>(chunk.data() + (from - chunk.origin_i()) * row, {{first + from, 0, 0, 0}}, {{to - from, chunk.size_j(), chunk.size_k(), chunk.size_l()}}));
			});
		}
	}

	// Mean loss and accuracy over a dataset; optionally fills a confusion matrix (actual x predicted).
	// Every sample is counted exactly once.
	template<typename C = int>
	std::tuple<skepu::Scalar<float>, skepu::Scalar<float>>
	evaluate(const Dataset<T> &test, skepu::Matrix<C> *confusion_matrix = nullptr SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Evaluate");
		return this->evaluate_batches(batches_of(test), confusion_matrix);
	}

	// The same for tensors (the first dimension is the sample). On MPI they are gathered to every process, once.
	template<typename C = int>
	std::tuple<skepu::Scalar<float>, skepu::Scalar<float>>
	evaluate(Tensor4<T> &test_x, Tensor4<T> &test_y, skepu::Matrix<C> *confusion_matrix = nullptr SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Evaluate");
		return this->evaluate_batches(batches_of(test_x, test_y), confusion_matrix);
	}

	// Trains the model with mini-batch gradient descent. The last validation_split fraction of the data
	// is held out for validation after every epoch (the data is used in order, it is not shuffled).
	// `name` is currently unused.
	void fit(const Dataset<T> &data, int epochs, float learning_rate, float validation_split, const std::string &/*name*/, bool print_progress=true SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Fit");
		this->fit_batches(batches_of(data), epochs, learning_rate, validation_split, print_progress);
	}

	// The same for tensors.
	void fit(Tensor4<T> &train_x, Tensor4<T> &train_y, int epochs, float learning_rate, float validation_split, const std::string &/*name*/, bool print_progress=true SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("Model Fit");
		this->fit_batches(batches_of(train_x, train_y), epochs, learning_rate, validation_split, print_progress);
	}

	std::string summary()
	{
		std::stringstream os;
		for (auto &layer : this->m_layers)
		{
			os << layer->summary() << "\n";
		}
		return os.str();
	}

	Layer<T> &getLayer(size_t i) { return *this->m_layers[i]; }

	size_t layerCount() const { return this->m_layers.size(); }

protected:
	// Splits a dataset of `samples` items into batches of `batch_size`. When `samples` is not a multiple
	// of the batch size, the last batch overlaps the previous one (it covers the final `batch_size`
	// samples) so that all batches are full; skip(b) is the number of items of batch b that were
	// already part of the previous batch.
	struct BatchPlan
	{
		size_t samples, batch_size, total, remainder;

		BatchPlan(size_t arg_samples, size_t arg_batch_size)
		: samples(arg_samples), batch_size(arg_batch_size),
		total(arg_samples / arg_batch_size + ((arg_samples % arg_batch_size) > 0 ? 1 : 0)),
		remainder(arg_samples % arg_batch_size)
		{}

		bool is_overlapping(size_t b) const { return b == total - 1 && remainder > 0; }
		size_t first_sample(size_t b) const { return is_overlapping(b) ? samples - batch_size : b * batch_size; }
		size_t skip(size_t b) const { return is_overlapping(b) ? batch_size - remainder : 0; }
	};

	// Number of elements of one sample (item along the first dimension)
	static size_t sample_size(const Tensor4<T> &t) { return t.size_j() * t.size_k() * t.size_l(); }

	// How batches are made. From a Dataset every part reads its own rows. From tensors a skeleton call reads them; on MPI they are
	// gathered to every process, once while they do not change.
	struct Batches
	{
		size_t samples, label_size;
		std::function<void(size_t first, Tensor4<T> &batch_x, Tensor4<T> &batch_y)> load;

		Batches subset(size_t offset, size_t count) const
		{
			if (offset + count > this->samples)
				SKEPU_ERROR("SkePU-DNN: the subset [" << offset << ", " << offset + count << ") is outside the data set of " << this->samples << " samples");
			return Batches{count, this->label_size, [parent = this->load, offset](size_t first, Tensor4<T> &x, Tensor4<T> &y) { parent(offset + first, x, y); }};
		}
	};

	static Batches batches_of(const Dataset<T> &data)
	{
		return Batches{data.samples, data.label_size, [data](size_t first, Tensor4<T> &batch_x, Tensor4<T> &batch_y)
		{
			skepu::external_chunks("Load batch", [&](Chunk4D<T> x, Chunk4D<T> y) { data.fill(first, x, y); }, skepu::write(batch_x, batch_y));
		}};
	}

	static Batches batches_of(Tensor4<T> &x, Tensor4<T> &y)
	{
		if (x.size_i() != y.size_i())
			SKEPU_ERROR("SkePU-DNN: " << x.size_i() << " samples of input and " << y.size_i() << " of labels");
		return Batches{x.size_i(), y.size_l(), [&x, &y](size_t first, Tensor4<T> &batch_x, Tensor4<T> &batch_y)
		{
			skel_batch.setLabel("Copy batch data X");
			skel_batch(batch_x, x, first, batch_x.size_j(), batch_x.size_k(), batch_x.size_l());
			skel_batch.setLabel("Copy batch data Y");
			skel_batch(batch_y, y, first, batch_y.size_j(), batch_y.size_k(), batch_y.size_l());
		}};
	}

	template<typename C>
	std::tuple<skepu::Scalar<float>, skepu::Scalar<float>>
	evaluate_batches(const Batches &test, skepu::Matrix<C> *confusion_matrix)
	{
		this->init();
		this->require_configured("evaluate");

		if (test.samples == 0)
			return { skepu::Scalar<float>(0.f), skepu::Scalar<float>(0.f) };
		this->check_dataset_size(test.samples, "evaluation");

		Tensor4<T> batched_test_x(
			this->m_batch_size,
			std::get<1>(this->m_input_size),
			std::get<2>(this->m_input_size),
			std::get<3>(this->m_input_size),
			"Batch eval data X"
		);
		Tensor4<T> batched_test_y(this->m_batch_size, 1, 1, test.label_size, "Batch eval data Y");

		skepu::Vector<float> temp_loss(this->m_batch_size, "Loss temp");
		skepu::Vector<int>   temp_acc(this->m_batch_size, "Accuracy temp");

		// Exact sums over the samples: the last batch overlaps the previous one when the data size is not a
		// multiple of the batch size, so its first (batch_size - remainder) items are left out of the reductions.
		// Scalars (rather than plain numbers) keep track of the skeleton calls the results come from.
		skepu::Scalar<float> sum_loss = 0, sum_correct = 0;
		size_t counted_samples = 0;

		BatchPlan plan(test.samples, this->m_batch_size);
		for (size_t mini_batch = 0; mini_batch < plan.total; ++mini_batch)
		{
			SKEPU_TRACE_SCOPE("Batch");
			test.load(plan.first_sample(mini_batch), batched_test_x, batched_test_y);

			auto &predicted = this->forward(batched_test_x);

			skel_accuracy_batched_map.setLabel("Accuracy A");
			skel_accuracy_batched_map(temp_acc, batched_test_y, predicted);
			loss_function->compute_log_likelihoods(batched_test_y, predicted, temp_loss);

			// Skip the items of an overlapping remainder batch that were already evaluated
			const size_t skip = plan.skip(mini_batch);

			if (skip > 0)
			{
				// Only the items not seen before count
				skel_mask_before_float(temp_loss, temp_loss, skip);
				skel_mask_before_int(temp_acc, temp_acc, skip);
			}
			sum_loss += -skel_cross_entropy_batched_loss_reduce(temp_loss);
			sum_correct += skel_accuracy_batched_reduce(temp_acc);
			counted_samples += this->m_batch_size - skip;

			if (confusion_matrix)
				this->accumulate_confusion(batched_test_y, predicted, skip, *confusion_matrix);
		}

		const float n = (float)std::max<size_t>(counted_samples, 1);
		return { sum_loss / n, sum_correct / n };
	}

	void fit_batches(const Batches &data, int epochs, float learning_rate, float validation_split, bool print_progress)
	{
		this->require_configured("fit");
		this->init();

		// (Re-)initialize layer trainable parameters and optimizer state
		this->init_parameters();
		optimizer->reset();

		const size_t valid_size = data.samples * validation_split;
		const size_t train_size = data.samples - valid_size;
		this->check_dataset_size(train_size, "training (after the validation split)");

		// The training and validation samples are ranges of the data set: nothing is copied
		const Batches train_split = data.subset(0, train_size), valid_split = data.subset(train_size, valid_size);

		Tensor4<T> batched_train_x(
			this->m_batch_size,
			std::get<1>(this->m_input_size),
			std::get<2>(this->m_input_size),
			std::get<3>(this->m_input_size),
			"Batch train data X"
		);
		Tensor4<T> batched_train_y(this->m_batch_size, 1, 1, data.label_size, "Batch train data Y");

		skepu::Vector<int> temp_acc(this->m_batch_size, "Accuracy temp");

		// When the training size is not a multiple of the batch size, the last batch overlaps the
		// previous one, so a few samples are trained on twice per epoch
		BatchPlan plan(train_size, this->m_batch_size);

		for (int epoch = 0; epoch < epochs; ++epoch)
		{
			SKEPU_TRACE_SCOPE("Epoch");
			skepu::Scalar<float> total_train_loss = 0, total_train_accuracy = 0;

			for (size_t mini_batch = 0; mini_batch < plan.total; ++mini_batch)
			{
				SKEPU_TRACE_SCOPE("Batch");
				train_split.load(plan.first_sample(mini_batch), batched_train_x, batched_train_y);

				// Forward
				auto &predicted = this->forward(batched_train_x, true);

				Tensor4<T> grad = loss_function->compute_gradient(predicted, batched_train_y);
				Tensor4<T> *gradient = &grad;

				skepu::Scalar<float> accuracy = 0;
				skel_accuracy_batched_map(temp_acc, batched_train_y, predicted);
				accuracy += skel_accuracy_batched_reduce(temp_acc) / (float)this->m_batch_size;
				skepu::Scalar<float> loss = loss_function->compute_loss(batched_train_y, predicted, this->m_batch_size);

				total_train_loss += loss;
				total_train_accuracy += accuracy;

				if (print_progress)
					skepu::io::cout
						<< "Epoch " << epoch
						<< " Train Batch " << mini_batch + 1
						<< " - Loss: " << loss
						<< " - Accuracy: " << accuracy << "\n";

				// Backward, updating the parameters of each layer right after its backward pass
				SKEPU_TRACE_REGION_BEGIN("Backward");
				for (auto it = this->m_layers.rbegin(); it != this->m_layers.rend(); ++it)
				{
					auto &current_layer = **it;
					Tensor4<T> *forward_inputs = ((it + 1) != this->m_layers.rend()) ? &(**(it + 1)).m_vals : &batched_train_x;

					gradient = current_layer.backward(forward_inputs, gradient, &batched_train_y);
					if (current_layer.is_trainable()) optimizer->step(current_layer, learning_rate);
				}
				SKEPU_TRACE_REGION_END();
			}

			// Validation needs at least one full batch; otherwise it is skipped (reported as 0)
			std::tuple<skepu::Scalar<float>, skepu::Scalar<float>> score{0.f, 0.f};
			if (valid_size >= this->m_batch_size)
				{
					SKEPU_TRACE_API_NO_SITE("Model Evaluate");
					score = this->template evaluate_batches<int>(valid_split, nullptr);
				}
			else if (epoch == 0 && print_progress)
				skepu::io::cout << "SkePU-DNN: validation set (" << valid_size << " samples) smaller than the batch size, skipping validation\n";

			if (print_progress)
				skepu::io::cout
					<< "Epoch " << epoch
					<< " Train Loss: " << total_train_loss / plan.total
					<< " Train Acc: " << total_train_accuracy / plan.total
					<< " Validation Loss: " << std::get<0>(score)
					<< " Validation Acc: " << std::get<1>(score)
					<< "\n";
		}
	}

	void check_dataset_size(size_t samples, const char *what)
	{
		if (samples < this->m_batch_size)
			SKEPU_ERROR("SkePU-DNN: " << what << " data (" << samples << " samples) is smaller than the batch size (" << this->m_batch_size << ")");
	}

	void require_configured(const char *what)
	{
		if (!this->compiled || !this->loss_function || !this->optimizer)
			SKEPU_ERROR("SkePU-DNN: configure(loss, optimizer) must be called before " << what << "()");
	}

	// Adds the (actual, predicted) class of the batch items from `skip` on to the confusion matrix
	template<typename C>
	void accumulate_confusion(Tensor4<T> &actual, Tensor4<T> &predicted, size_t skip, skepu::Matrix<C> &confusion_matrix)
	{
		skepu::external("Compute Confusion Matrix", skepu::read(actual, predicted), [&]
		{
			for (size_t i = skip; i < actual.size_i(); ++i)
			{
				int actual_label = 0;
				int predicted_label = 0;
				if (actual.size_l() == 1)
				{
					// Single output (binary classification): threshold at 0.5
					actual_label = (actual(i, 0, 0, 0) > 0.5f) ? 1 : 0;
					predicted_label = (predicted(i, 0, 0, 0) > 0.5f) ? 1 : 0;
				}
				else
				{
					float max_actual = -1e30f, max_predicted = -1e30f;
					for (size_t j = 0; j < actual.size_l(); ++j)
					{
						if (actual(i, 0, 0, j) > max_actual)
						{
							max_actual = actual(i, 0, 0, j);
							actual_label = j;
						}
						if (predicted(i, 0, 0, j) > max_predicted)
						{
							max_predicted = predicted(i, 0, 0, j);
							predicted_label = j;
						}
					}
				}
				confusion_matrix(actual_label, predicted_label) += 1;
			}
		}, skepu::write(confusion_matrix));
	}

	bool m_initialized = false;

	std::vector<std::shared_ptr<Layer<T>>> m_layers{};
	size_t m_layers_count = 0;
	// Heap-allocated so that the pointer given to the layers stays valid when the model is moved
	// models are usually built as temporaries and moved into place
	std::unique_ptr<skepu::PRNG> m_prng = std::make_unique<skepu::PRNG>(0); // default seed

	Dimensions m_input_size;
	size_t m_batch_size;

	Tensor4<T> *m_result = nullptr;

	std::unique_ptr<LossFunction<T>> loss_function;
	std::unique_ptr<Optimizer<T>> optimizer;
	bool compiled = false;

};


template <typename T, typename ConcreteLayer>
SequentialModel<T> &&operator<<(SequentialModel<T> &&model, ConcreteLayer &&layer)
{
	model.add(std::forward<ConcreteLayer>(layer));
	return std::move(model);
}

template <typename T, typename ConcreteLayer>
SequentialModel<T> &operator<<(SequentialModel<T> &model, ConcreteLayer &&layer)
{
	model.add(std::forward<ConcreteLayer>(layer));
	return model;
}
}

namespace skepu::dnn
{
	// Model files: a line-based text format that describes a model and, optionally, its parameters.
	//
	//   skepu-dnn-model 1
	//   input <height> <width> <channels>        (the batch size is given when loading)
	//   layer Conv2D features=8 kernel=3x3 weights=He_uniform biases=Zero activation=ReLU
	//   layer MaxPooling2D kernel=2x2 activation=None
	//   layer Flatten activation=None
	//   layer Dense units=10 weights=Xavier_uniform biases=Zero activation=SoftMax
// activation: None, ReLU, LeakyReLU, ELU, Sigmoid, TanH or SoftMax
	//   params                                    (optional section)
	//   block <layer index> / <count> / <values>  (one block per layer with parameters)
	//
	// Layer types: Dense (units), Conv2D (features, kernel=HxW), Conv1D (features, kernel=K),
	// MaxPooling2D/AvgPooling2D (kernel=HxW), MaxPooling1D/AvgPooling1D (kernel=K), Flatten, Dropout (rate).
	// Attributes that are left out get the library defaults. '#' starts a comment.
	// Without a params section the parameters are initialized according to the layers' `weights` and
	// `biases` attributes; with one they are loaded and kept by fit().
	// Under MPI every process reads the file (it only reads, and all of them need the structure of the model); the parameter
	// values are written to the containers by skepu::external, which distributes them.
	template <typename T = float>
	impl::SequentialModel<T> load_model(const std::string &path, size_t batch_size SKEPU_CALL_SITE_PARAM)
	{
	SKEPU_TRACE_API("Model Load");
	std::ifstream in(path);
	if (!in)
		SKEPU_ERROR("SkePU-DNN: cannot open model file " << path);

	size_t line_no = 0;
	std::string line;
	auto fail = [&](const std::string &what) { SKEPU_ERROR("SkePU-DNN: " << path << ":" << line_no << ": " << what); };
	auto next_line = [&](std::string &out) -> bool
	{
		while (std::getline(in, out))
		{
			++line_no;
			auto hash = out.find('#');
			if (hash != std::string::npos) out.erase(hash);
			if (out.find_first_not_of(" \t\r") != std::string::npos) return true;
		}
		return false;
	};

	if (!next_line(line) || line.compare(0, 16, "skepu-dnn-model ") != 0) fail("not a skepu-dnn-model file");
	if (std::stoi(line.substr(16)) != 1) fail("unsupported model file version");

	size_t h = 0, w = 0, c = 0;
	if (!next_line(line)) fail("missing 'input' line");
	{
		std::istringstream ss(line);
		std::string key;
		ss >> key >> h >> w >> c;
		if (key != "input" || !ss) fail("expected 'input <height> <width> <channels>'");
	}

	impl::SequentialModel<T> model(Dimensions{batch_size, h, w, c});
	bool has_params = false;

	while (next_line(line))
	{
		std::istringstream ss(line);
		std::string key, type;
		ss >> key;
		if (key == "params") { has_params = true; break; }
		if (key != "layer" || !(ss >> type)) fail("expected 'layer <Type> [key=value ...]'");

		std::map<std::string, std::string> attr;
		std::string token;
		while (ss >> token)
		{
			auto eq = token.find('=');
			if (eq == std::string::npos) fail("expected key=value, got '" + token + "'");
			attr[token.substr(0, eq)] = token.substr(eq + 1);
		}
		auto get = [&](const std::string &name) -> std::string
		{
			if (!attr.count(name)) fail(type + " needs the attribute '" + name + "'");
			return attr[name];
		};
		auto get_size = [&](const std::string &name) { return (size_t)std::stoul(get(name)); };
		auto get_kernel2d = [&]() -> std::pair<size_t, size_t>
		{
			std::string k = get("kernel");
			auto x = k.find('x');
			if (x == std::string::npos) fail("kernel must be given as HxW");
			return {std::stoul(k.substr(0, x)), std::stoul(k.substr(x + 1))};
		};
		// Common attributes, then add the layer to the model
		auto finish = [&](auto &&layer)
		{
			Init init;
			Act act;
			if (attr.count("weights")) { if (!init_from_string(attr["weights"], init)) fail("unknown init '" + attr["weights"] + "'"); layer.weights(init); }
			if (attr.count("biases"))  { if (!init_from_string(attr["biases"], init)) fail("unknown init '" + attr["biases"] + "'"); layer.biases(init); }
			if (attr.count("activation")) { if (!act_from_string(attr["activation"], act)) fail("unknown activation '" + attr["activation"] + "'"); layer.activation(act); }
			model.add(std::move(layer));
		};

		if (type == "Dense")             finish(Dense<T>(get_size("units")));
		else if (type == "Conv2D")       { auto k = get_kernel2d(); auto l = Conv2D<T>((int)get_size("features")); l.kernel(k.first, k.second); finish(std::move(l)); }
		else if (type == "Conv1D")       { auto l = Conv1D<T>((int)get_size("features")); l.kernel(get_size("kernel")); finish(std::move(l)); }
		else if (type == "MaxPooling2D") { auto k = get_kernel2d(); auto l = MaxPooling2D<T>(); l.kernel(k.first, k.second); finish(std::move(l)); }
		else if (type == "MaxPooling1D") { auto l = MaxPooling1D<T>(); l.kernel(get_size("kernel")); finish(std::move(l)); }
		else if (type == "AvgPooling2D") { auto k = get_kernel2d(); auto l = AvgPooling2D<T>(); l.kernel(k.first, k.second); finish(std::move(l)); }
		else if (type == "AvgPooling1D") { auto l = AvgPooling1D<T>(); l.kernel(get_size("kernel")); finish(std::move(l)); }
		else if (type == "Flatten")      finish(Flatten<T>());
		else if (type == "Dropout")      finish(Dropout<T>(std::stof(get("rate"))));
		else fail("unknown layer type '" + type + "'");
	}

	model.init();
	if (!has_params)
	{
		model.init_parameters();
		return model;
	}

	// Layers that are described in the file (the activation layers are not)
	std::vector<impl::Layer<T> *> described;
	for (size_t i = 0; i < model.layerCount(); ++i)
		if (!model.getLayer(i).describe().empty()) described.push_back(&model.getLayer(i));

	while (next_line(line))
	{
		std::istringstream ss(line);
		std::string key;
		size_t index = 0;
		ss >> key >> index;
		if (key != "block" || !ss || index >= described.size() || !described[index]->is_trainable())
			fail("expected 'block <index of a layer with parameters>'");
		described[index]->read_params(in);
		line_no = 0; // parameter values are not counted line by line
	}
	return model;
	}

	template <typename T = float, typename... Args>
	impl::SequentialModel<T> SequentialModel(Args &&...args)
	{
		return impl::SequentialModel<T>(std::forward<Args>(args)...);
	}
}

[[maybe_unused]] static skepu::PrecompilerMarker endOf_SequentialModel_HPP;
#endif // SKEPU_PRECOMPILED
