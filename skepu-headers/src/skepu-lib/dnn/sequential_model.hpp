#pragma once
#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOf_SequentialModel_HPP;
#include <deque>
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

	// An optimizer of the same kind, without state, whose updates change no parameter: they clear the gradients and use a learning rate of zero
	Optimizer rehearsal() const
	{
		Optimizer copy(this->m_optimizer_type, this->m_beta1, this->m_beta2, this->m_epsilon);
		copy.m_rehearsal = true;
		return copy;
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
		if (this->m_rehearsal)
		{
			skepu::fill::value(dw, T(0));
			skepu::fill::value(db, T(0));
			lr = 0;
		}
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
	bool m_rehearsal = false;
	std::map<const Layer<T>*, AdamState<Matrix<T>>> m_matrix_state;
	std::map<const Layer<T>*, AdamState<Tensor4<T>>> m_tensor_state;
};


template <typename T = float>
class LossFunction
{
public:
	LossFunction(Loss type): m_loss_type(type) {}

	// Sum over the batch items from 'skip' on of the log-likelihood terms: sum_c y_c log(p_c) for categorical cross-entropy,
	// y log(p) + (1 - y) log(1 - p) for binary cross-entropy. The loss of the items is minus this sum.
	skepu::Scalar<float> log_likelihood_sum(Tensor4<T>& batched_train_y, Tensor4<T>& predicted, size_t skip)
	{
		if (this->m_loss_type == Loss::CategoricalCrossEntropy)
			return skel_cross_entropy_batched_loss(batched_train_y, predicted, skip);
		else if (this->m_loss_type == Loss::BinaryCrossEntropy)
			return skel_binary_cross_entropy_loss(batched_train_y, predicted, skip);
		SKEPU_ERROR("LossFunction: unknown loss type");
	}

	// forward pass
	skepu::Scalar<float> compute_loss(Tensor4<T>& batched_train_y, Tensor4<T>& predicted, size_t batch_size)
	{
		skepu::Scalar<float> computed_loss = 0;
		computed_loss += -this->log_likelihood_sum(batched_train_y, predicted, 0) / (float)batch_size;
		return computed_loss;
	}

	Loss type() const { return this->m_loss_type; }

	// backward pass; the result is valid until the next call, and the layers may change it. softmax_input: with respect to the input of the
	// SoftMax that gave the predictions, for categorical cross-entropy
	Tensor4<T> &compute_gradient(Tensor4<T>& predicted, Tensor4<T>& batched_train_y, bool softmax_input = false)
	{
		if (!this->m_gradient || this->m_gradient->size_i() != predicted.size_i() || this->m_gradient->size_j() != predicted.size_j()
			|| this->m_gradient->size_k() != predicted.size_k() || this->m_gradient->size_l() != predicted.size_l())
			this->m_gradient = std::make_unique<Tensor4<T>>(
				predicted.size_i(), predicted.size_j(),
				predicted.size_k(), predicted.size_l(),
				"Initial gradient"
			);
		Tensor4<T> &initial_gradient = *this->m_gradient;

		if (softmax_input)
		{
			skel_delta_softmax_cce(initial_gradient, predicted, batched_train_y);
		}
		else if (this->m_loss_type == Loss::CategoricalCrossEntropy)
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
	std::unique_ptr<Tensor4<T>> m_gradient;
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

		for (auto &current : this->m_layers)
			this->m_passes.push_back(current.get());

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

	// fit() reads the loss and accuracy of a batch when this many later batches have been launched, 0: before the next batch. It keeps one
	// more pair of batch containers than that.
	void set_report_lag(size_t batches) { this->m_report_lag = batches; }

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
		for (Layer<T> *current : this->m_passes)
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
		m_configured = true;
	}

	// Fuses kernels of the layers: each ReLU after a convolution into it, and SoftMax into one kernel. A final SoftMax goes into the
	// gradient of categorical cross-entropy, which rounds differently. Call it before compile(), which then builds the fused kernels.
	void fuse()
	{
		this->init();
		for (size_t i = 0; i + 1 < this->m_passes.size(); ++i)
		{
			auto *activation = dynamic_cast<Activation<T> *>(this->m_passes[i + 1]);
			Layer<T> *after = i + 2 < this->m_passes.size() ? this->m_passes[i + 2] : nullptr;
			if (activation && activation->m_act == Act::ReLU && this->m_passes[i]->fuse_relu(after))
				this->m_passes.erase(this->m_passes.begin() + i + 1);
		}
		for (Layer<T> *pass : this->m_passes)
		{
			auto *activation = dynamic_cast<Activation<T> *>(pass);
			if (activation && activation->m_act == Act::SoftMax)
				activation->fuse_softmax();
		}
		this->m_fused = true;
	}

	// Builds the OpenCL kernels for the layers: their shapes and settings are constants in them (skepu::KernelSpecialization). It runs the
	// passes of inference and training on a batch of zeros, with updates that change no parameter, and changes no later result. Other
	// backends: only the passes. Requires configure().
	void compile(SKEPU_CALL_SITE_PARAM_ONLY)
	{
		SKEPU_TRACE_API("Model Compile");
		this->require_configured("compile");
		this->init();

		const Dimensions out = this->m_layers.back()->m_output_size;
		Tensor4<T> x(this->m_batch_size, std::get<1>(this->m_input_size), std::get<2>(this->m_input_size), std::get<3>(this->m_input_size), "Batch compile data X");
		Tensor4<T> y(this->m_batch_size, 1, 1, std::get<3>(out), "Batch compile data Y");

		// a stream of its own: the numbers that the model draws later are the same with and without this call
		skepu::PRNG scratch(0);
		for (auto &layer : this->m_layers)
			layer->m_prng = &scratch;

		{
			skepu::KernelSpecialization specialization;
			this->forward(x);
			Tensor4<T> &predicted = this->forward(x, true);

			Tensor4<T> *gradient = &loss_function->compute_gradient(predicted, y, this->softmax_in_loss());
			skel_accuracy_batched(y, predicted, 0);
			loss_function->compute_loss(y, predicted, this->m_batch_size);

			Optimizer<T> rehearsal = optimizer->rehearsal();
			for (auto it = this->first_backward_pass(); it != this->m_passes.rend(); ++it)
			{
				auto &current_layer = **it;
				Tensor4<T> *forward_inputs = ((it + 1) != this->m_passes.rend()) ? &(**(it + 1)).m_vals : &x;
				gradient = current_layer.backward(forward_inputs, gradient, &y);
				if (current_layer.is_trainable()) rehearsal.step(current_layer, 0);
			}
		}

		for (auto &layer : this->m_layers)
			layer->m_prng = this->m_prng.get();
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

			// Skip the items of an overlapping remainder batch that were already evaluated
			const size_t skip = plan.skip(mini_batch);

			skel_accuracy_batched.setLabel("Accuracy A");
			sum_correct += skel_accuracy_batched(batched_test_y, predicted, skip);
			sum_loss += -loss_function->log_likelihood_sum(batched_test_y, predicted, skip);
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

		// When the training size is not a multiple of the batch size, the last batch overlaps the
		// previous one, so a few samples are trained on twice per epoch
		BatchPlan plan(train_size, this->m_batch_size);

		// The pairs of batch containers are used in turn, so their uploads need not block: when a pair is loaded again, the results of the batch
		// that used it have been read, and its upload is done
		const size_t pairs = std::min(this->m_report_lag, plan.total - 1) + 1;
		std::deque<Tensor4<T>> train_x, train_y;
		for (size_t i = 0; i < pairs; ++i)
		{
			train_x.emplace_back(
				this->m_batch_size,
				std::get<1>(this->m_input_size),
				std::get<2>(this->m_input_size),
				std::get<3>(this->m_input_size),
				"Batch train data X"
			);
			train_y.emplace_back(this->m_batch_size, 1, 1, data.label_size, "Batch train data Y");
			train_x.back().setNonblockingUpload(true);
			train_y.back().setNonblockingUpload(true);
		}

		for (int epoch = 0; epoch < epochs; ++epoch)
		{
			SKEPU_TRACE_SCOPE("Epoch");
			skepu::Scalar<float> total_train_loss = 0, total_train_accuracy = 0;

			// the batches whose metrics have not been read, oldest first
			std::deque<BatchMetrics> unreported;
			auto report = [&](size_t keep)
			{
				for (; unreported.size() > keep; unreported.pop_front())
				{
					const BatchMetrics &batch = unreported.front();
					skepu::Scalar<float> accuracy = batch.correct / (float)this->m_batch_size;
					skepu::Scalar<float> loss = -batch.log_likelihood / (float)this->m_batch_size;

					total_train_loss += loss;
					total_train_accuracy += accuracy;

					if (print_progress)
						skepu::io::cout
							<< "Epoch " << epoch
							<< " Train Batch " << batch.number + 1
							<< " - Loss: " << loss
							<< " - Accuracy: " << accuracy << "\n";
				}
			};

			for (size_t mini_batch = 0; mini_batch < plan.total; ++mini_batch)
			{
				report(this->m_report_lag);
				SKEPU_TRACE_SCOPE("Batch");
				Tensor4<T> &batched_train_x = train_x[mini_batch % pairs], &batched_train_y = train_y[mini_batch % pairs];
				train_split.load(plan.first_sample(mini_batch), batched_train_x, batched_train_y);

				// Forward
				auto &predicted = this->forward(batched_train_x, true);

				Tensor4<T> *gradient = &loss_function->compute_gradient(predicted, batched_train_y, this->softmax_in_loss());

				// the accuracy is computed first
				auto correct = skel_accuracy_batched(batched_train_y, predicted, 0);
				unreported.push_back({mini_batch, correct, loss_function->log_likelihood_sum(batched_train_y, predicted, 0)});

				// Backward, updating the parameters of each layer right after its backward pass
				SKEPU_TRACE_REGION_BEGIN("Backward");
				for (auto it = this->first_backward_pass(); it != this->m_passes.rend(); ++it)
				{
					auto &current_layer = **it;
					Tensor4<T> *forward_inputs = ((it + 1) != this->m_passes.rend()) ? &(**(it + 1)).m_vals : &batched_train_x;

					gradient = current_layer.backward(forward_inputs, gradient, &batched_train_y);
					if (current_layer.is_trainable()) optimizer->step(current_layer, learning_rate);
				}
				SKEPU_TRACE_REGION_END();
			}
			report(0);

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
		if (!this->m_configured || !this->loss_function || !this->optimizer)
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

	// Whether the gradient of the loss is that of the input of the final SoftMax, whose backward pass is then not run
	bool softmax_in_loss() const
	{
		auto *last = dynamic_cast<Activation<T> *>(this->m_passes.back());
		return this->m_fused && last && last->m_act == Act::SoftMax && this->loss_function->type() == Loss::CategoricalCrossEntropy;
	}

	auto first_backward_pass() { return this->m_passes.rbegin() + (this->softmax_in_loss() ? 1 : 0); }

	struct BatchMetrics
	{
		size_t number;
		skepu::Scalar<int> correct;
		skepu::Scalar<float> log_likelihood;
	};

	bool m_initialized = false;
	size_t m_report_lag = 2;

	std::vector<std::shared_ptr<Layer<T>>> m_layers{};
	std::vector<Layer<T> *> m_passes;  // the layers that the forward and backward passes run, in order
	bool m_fused = false;
	size_t m_layers_count = 0;
	// Heap-allocated so that the pointer given to the layers stays valid when the model is moved
	// models are usually built as temporaries and moved into place
	std::unique_ptr<skepu::PRNG> m_prng = std::make_unique<skepu::PRNG>(0); // default seed

	Dimensions m_input_size;
	size_t m_batch_size;

	Tensor4<T> *m_result = nullptr;

	std::unique_ptr<LossFunction<T>> loss_function;
	std::unique_ptr<Optimizer<T>> optimizer;
	bool m_configured = false;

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
