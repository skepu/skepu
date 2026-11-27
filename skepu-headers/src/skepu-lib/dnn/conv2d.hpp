#pragma once
#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOf_Conv2D_HPP;

[[maybe_unused]] static const bool dnnConv2dBefore = skepu::setBuildAtFirstLaunch(true);


float convolutional_2d_uf(
	skepu::Index4D index,
	const skepu::Region4D<float> in,
	const skepu::Ten4<float> weights,
	const skepu::Vec<float> bias
)
{
	float res = bias(index.l);
	for (int i = -in.oj; i <= in.oj; ++i)
		for (int j = -in.ok; j <= in.ok; ++j)
		{
			for (size_t k = 0; k < weights.size_k; ++k) // loop over input features
			{
				res += weights(i + in.oj, j + in.ok, k, index.l) * in(0, i, j, k - index.l);
			}
		}
	return res;
}

// The convolution followed by ReLU
float convolutional_2d_relu_uf(
	skepu::Index4D index,
	const skepu::Region4D<float> in,
	const skepu::Ten4<float> weights,
	const skepu::Vec<float> bias
)
{
	return relu_uf(convolutional_2d_uf(index, in, weights, bias));
}

float conv_2d_backward_uf(
	skepu::Index4D index,
	skepu::Region4D<float> gradient,
	const skepu::Ten4<float> weights)
{
		float res = 0;
		for (int i = -gradient.oj; i <= gradient.oj; ++i)
			for (int j = -gradient.ok; j <= gradient.ok; ++j){
				for (size_t l = 0; l < weights.size_l; ++l) {
			res += weights(weights.size_i - (i + gradient.oj) - 1, weights.size_j - (j + gradient.ok) - 1, index.l, l) * gradient(0, i, j, l - index.l);
				}
			}
		return res;
}

// The samples of a tensor with the channels first: (batch, y, x, channel) to (batch, channel, y, x). The weight gradient reads the positions with unit stride.
float channel_major_uf(skepu::Index4D index, skepu::Slice3D<float> sample)
{
	return sample(index.k, index.l, index.j);
}

// A sample of inputs is (channel, y, x) and of gradient (feature, y, x)
float propagate_conv_2d_weight_gradient_uf(
	skepu::Index4D index,
	skepu::Slice3D<float> inputs,
	skepu::Slice3D<float> gradient,
	float inverse_batch)
{
	float sum = 0;
	for (size_t j = 0; j < gradient.size_j; ++j)
		for (size_t k = 0; k < gradient.size_k; ++k)
			sum += inputs(index.k, j + index.i, k + index.j) * gradient(index.l, j, k);
	return inverse_batch * sum;
}

float propagate_conv_2d_bias_gradient_uf(
	skepu::Index1D index,
	skepu::Slice1D<float> gradient,
	float inverse_batch)
{
	return inverse_batch * gradient(index.i);
}


auto skel_conv_2d = skepu::MapOverlap(convolutional_2d_uf);
auto skel_conv_2d_relu = skepu::MapOverlap(convolutional_2d_relu_uf);
auto skel_conv_2d_backward = skepu::MapOverlap(conv_2d_backward_uf);
auto skel_conv_channel_major = skepu::Map<0>(channel_major_uf);
auto skel_propagate_conv_2d_weight_gradient = skepu::MapReduce(propagate_conv_2d_weight_gradient_uf, sum_uf<float>);
auto skel_propagate_conv_2d_bias_gradient = skepu::MapReduce(propagate_conv_2d_bias_gradient_uf, sum_uf<float>);


namespace skepu::dnn::impl
{
	template <typename T = float>
	class Conv2D : public Layer<T>
	{
	public:
	Conv2D(int no_features) : Layer<T>(), m_no_features(no_features) {}

	// Move constructor
	Conv2D(Conv2D &&source)
	: Layer<T>(std::move(source)), m_no_features(source.m_no_features)
	{
		this->m_kernel = std::move(source.m_kernel);
		this->m_no_features = source.m_no_features;
		this->m_weights.swap(source.m_weights);
		this->m_biases.swap(source.m_biases);
	}

	~Conv2D() override = default;

	Conv2D &&weights(Init arg_init) override
	{
		Layer<T>::weights(arg_init);
		return std::move(*this);
	}

	Conv2D &&biases(Init arg_init) override
	{
		Layer<T>::biases(arg_init);
		return std::move(*this);
	}

	void setup(Dimensions input_size) override
	{
		this->m_vals.setLabel(this->label() + " Conv2D values");
		this->m_weights.setLabel(this->label() + " Conv2D weights");
		this->m_biases.setLabel(this->label() + " Conv2D biases");
		this->m_dW.setLabel(this->label() + " Conv2D weight deltas");
		this->m_db.setLabel(this->label() + " Conv2D bias deltas");
		this->m_temp.setLabel(this->label() + " Conv2D gradient");

		this->m_weights.init(
			std::get<0>(this->m_kernel),
			std::get<1>(this->m_kernel),
			std::get<3>(input_size),
			this->m_no_features
		);
		this->m_biases.init(this->m_no_features);

		this->m_output_size = {
				std::get<0>(input_size),
				std::get<1>(input_size) - ((std::get<0>(this->m_kernel) - 1)),
				std::get<2>(input_size) - ((std::get<1>(this->m_kernel) - 1)),
				this->m_no_features
		};

		this->load_pretrained();

		Layer<T>::setup(input_size);

		// Backprop temporaries
		this->m_db.init(this->m_biases.size());
		this->m_dW.init(
			this->m_weights.size_i(), this->m_weights.size_j(),
			this->m_weights.size_k(), this->m_weights.size_l()
		);
		if (this->m_layer_level != Level::Input)
		{
			this->m_temp.init(
				std::get<0>(input_size), std::get<1>(input_size),
				std::get<2>(input_size), std::get<3>(input_size)
			);
		}
		this->m_inputs_cm.setLabel(this->label() + " Conv2D inputs channel-major");
		this->m_gradient_cm.setLabel(this->label() + " Conv2D gradient channel-major");
		this->m_inputs_cm.init(std::get<0>(input_size), std::get<3>(input_size), std::get<1>(input_size), std::get<2>(input_size));
		this->m_gradient_cm.init(std::get<0>(this->m_output_size), std::get<3>(this->m_output_size), std::get<1>(this->m_output_size), std::get<2>(this->m_output_size));
	}

	virtual void serialize(std::string base_file_name) override
	{
		skepu::external(this->label() + " serialize", skepu::read(this->m_weights, this->m_biases), [&]
		{
			std::ofstream ofs(base_file_name + "_" + this->label() + ".csv");

			for (size_t i = 0; i < this->m_weights.size_i(); i++)
				for (size_t j = 0; j < this->m_weights.size_j(); j++)
					for (size_t k = 0; k < this->m_weights.size_k(); k++)
						for (size_t l = 0; l < this->m_weights.size_l(); l++)
							ofs << this->m_weights(i,j,k,l) << "\n";

			for (size_t i = 0; i < this->m_biases.size_i(); i++)
				ofs << this->m_biases(i) << "\n";
		});
	}

	bool is_trainable() const override { return true; }

	Conv2D &&pretrained(std::string fname) override
	{
		Layer<T>::pretrained(fname);
		return std::move(*this);
	}

	void load_pretrained() override
	{
		if (this->m_pretrained_params != SKEPU_DNN_NO_PRETRAINED_PARAMS)
		{
			// Load data from file
			// The elements are written on the host, in an external section (a distributed container is updated from it)
			skepu::external(this->label() + " load pretrained", [&]
			{
				std::vector<float> temp = deserialize_csv_helper<float>(this->m_pretrained_params);
				auto it = load_from_vector(this->m_weights, temp, temp.begin());
				it = load_from_vector(this->m_biases, temp, it);
			}, skepu::write(this->m_weights, this->m_biases));
		}
	}

	void init_parameters() override
	{
		// Keep pretrained parameters
		if (this->m_pretrained_params != SKEPU_DNN_NO_PRETRAINED_PARAMS || this->m_keep_params)
			return;

		// Weights
		if (this->m_init_weights == Init::Xavier_uniform)
		{
			int fan_in = this->m_weights.size_k() * std::get<0>(this->m_kernel) * std::get<1>(this->m_kernel);
			int fan_out = this->m_no_features * std::get<0>(this->m_kernel) * std::get<1>(this->m_kernel);
			double limit = std::sqrt(6.0 / (fan_in + fan_out));

			skel_init_random_uniform.setPRNG(*this->m_prng);
			skel_init_random_uniform.setLabel(this->label() + " Random-init Conv2D weights");
			skel_init_random_uniform(this->m_weights, -limit, limit);
		}
		else if (this->m_init_weights == Init::Xavier_normal){
			int fan_in = this->m_weights.size_k() * std::get<0>(this->m_kernel) * std::get<1>(this->m_kernel);
			int fan_out = this->m_no_features * std::get<0>(this->m_kernel) * std::get<1>(this->m_kernel);
			double limit = std::sqrt(6.0 / (fan_in + fan_out)); // uniform with the variance of Xavier-normal

			skel_init_random_uniform.setPRNG(*this->m_prng);
			skel_init_random_uniform.setLabel(this->label() + " Random-init Conv2D weights");
			skel_init_random_uniform(this->m_weights, -limit, limit);
		}
		else if (this->m_init_weights == Init::He_uniform){
			int fan_in = this->m_weights.size_k() * std::get<0>(this->m_kernel) * std::get<1>(this->m_kernel);
			double limit = std::sqrt(6.0 / (fan_in));

			skel_init_random_uniform.setPRNG(*this->m_prng);
			skel_init_random_uniform.setLabel(this->label() + " Random-init Conv2D weights");
			skel_init_random_uniform(this->m_weights, -limit, limit);
		}
		else if (this->m_init_weights == Init::He_normal){
			int fan_in = this->m_weights.size_k() * std::get<0>(this->m_kernel) * std::get<1>(this->m_kernel);
			double limit = std::sqrt(6.0 / (fan_in)); // uniform with the variance of He-normal

			skel_init_random_uniform.setPRNG(*this->m_prng);
			skel_init_random_uniform.setLabel(this->label() + " Random-init Conv2D weights");
			skel_init_random_uniform(this->m_weights, -limit, limit);
		}
		else if (this->m_init_weights == Init::Uniform)
		{
			skel_init_random_uniform.setPRNG(*this->m_prng);
			skel_init_random_uniform.setLabel(this->label() + " Random-init Conv2D weights");
			skel_init_random_uniform(this->m_weights, -1.0, 1.0);
		}
		else if (this->m_init_weights == Init::Zero)
		{
			skel_init_zero.setLabel(this->label() + " Zero-init Conv2D weights");
			skel_init_zero(this->m_weights);
		}

		// Biases
		if (this->m_init_biases == Init::Uniform)
		{
			skel_init_random_uniform.setPRNG(*this->m_prng);
			skel_init_random_uniform.setLabel(this->label() + " Random-init Conv2D biases");
			skel_init_random_uniform(this->m_biases, -1.0, 1.0);
		}
		else if (this->m_init_biases == Init::Zero)
		{
			skel_init_zero.setLabel(this->label() + " Zero-init Conv2D biases");
			skel_init_zero(this->m_biases);
		}
	}

	Conv2D &&activation(Act new_act) override
	{
		Layer<T>::activation(new_act);
		return std::move(*this);
	}

	Conv2D &&kernel(size_t k1, size_t k2)
	{
		this->m_kernel = {k1, k2};
		return std::move(*this);
	}

	// Only stride 1 and "valid" (unpadded) convolution are supported; other values are rejected
	// instead of being silently ignored.
	Conv2D &&stride(size_t s1, size_t s2)
	{
		if (s1 != 1 || s2 != 1)
			SKEPU_ERROR("SkePU-DNN: Conv2D supports only stride 1, got (" << s1 << ", " << s2 << ")");
		return std::move(*this);
	}

	Conv2D &&padding(bool new_padding)
	{
		if (new_padding)
			SKEPU_ERROR("SkePU-DNN: Conv2D supports only 'valid' convolution, padding is not implemented");
		return std::move(*this);
	}

	// Overridden members

	std::string summary() override
	{
		std::stringstream os;
		os << Layer<T>::summary();
		os << "Conv2D layer with " << this->m_no_features
				<< " features and kernel size ";
		os << "{" << std::get<0>(this->m_kernel) << ", "
				<< std::get<1>(this->m_kernel) << "}";
		os << " train_params{ (" << this->m_weights.size_i() << " x "
				<< this->m_weights.size_j() << " x " << this->m_weights.size_k() << " x "
				<< this->m_weights.size_l() << ")"
				<< (this->m_weights.size_i() * this->m_weights.size_j() *
						this->m_weights.size_k() * this->m_weights.size_l())
				<< " + " << this->m_biases.size() << "}";
		os << " padding{off}";
		return os.str();
	}

	bool fuse_relu(Layer<T> *after) override
	{
		this->m_relu = true;
		this->m_relu_derivative = !(after && after->fold_relu_derivative());
		return true;
	}

	Tensor4<T> *forward(Tensor4<T> *inputs, bool /*is_training*/=false) override
	{
		if (this->m_relu)
		{
			this->set_forward(skel_conv_2d_relu, " Conv2D forward with ReLU");
			skel_conv_2d_relu(this->m_vals, *inputs, this->m_weights, this->m_biases);
		}
		else
		{
			this->set_forward(skel_conv_2d, " Conv2D forward");
			skel_conv_2d(this->m_vals, *inputs, this->m_weights, this->m_biases);
		}

		return &this->m_vals;
	}

	Tensor4<T> *backward(Tensor4<T> *inputs, Tensor4<T> *gradient, Tensor4<T> */*y*/) override
	{
		if (this->m_relu && this->m_relu_derivative)
		{
			// the derivative from the output of the ReLU: it is positive where the input is
			skel_act_relu_prime.setLabel(this->label() + " ReLU derivative");
			skel_act_relu_prime(*gradient, this->m_vals, *gradient);
		}

		if (this->m_layer_level != Level::Input)
		{
			skel_conv_2d_backward.setOverlap(0, (std::get<0>(this->m_kernel) - 1) / 2, (std::get<1>(this->m_kernel) - 1) / 2, /*this->m_no_features - 1*/ 0);
			skel_conv_2d_backward.setStride(1, 1, 1, 1);
			skel_conv_2d_backward.setEdgeMode(skepu::Edge::Pad);
			skel_conv_2d_backward.setPad(0);
			skel_conv_2d_backward.setLabel(this->label() + " Conv2D backprop grad");
			skel_conv_2d_backward(this->m_temp, *gradient, this->m_weights);
		}

		skel_conv_channel_major.setLabel(this->label() + " Conv2D inputs channel-major");
		skel_conv_channel_major(this->m_inputs_cm, *inputs);
		skel_conv_channel_major.setLabel(this->label() + " Conv2D gradient channel-major");
		skel_conv_channel_major(this->m_gradient_cm, *gradient);
		skel_propagate_conv_2d_weight_gradient.setLabel(this->label() + " Conv2D backprop weights");
		skel_propagate_conv_2d_bias_gradient.setLabel(this->label() + " Conv2D backprop biases");
		skel_propagate_conv_2d_weight_gradient(this->m_dW, this->m_inputs_cm, this->m_gradient_cm, 1.0f / inputs->size_i());
		skel_propagate_conv_2d_bias_gradient(this->m_db, *gradient, 1.0f / gradient->size_i());

		return (this->m_layer_level != Level::Input) ? &this->m_temp : nullptr;
	}

	std::string describe() const override
	{
		return "Conv2D features=" + std::to_string(this->m_no_features) + " kernel=" + std::to_string(std::get<0>(this->m_kernel))
			+ "x" + std::to_string(std::get<1>(this->m_kernel)) + this->common_attributes(true);
	}

	void write_params(std::ostream &os) override
	{
		std::vector<float> v;
		skepu::external(this->label() + " write params", skepu::read(m_weights, m_biases), [&]
		{
			for (size_t i = 0; i < m_weights.size_i(); ++i)
				for (size_t j = 0; j < m_weights.size_j(); ++j)
					for (size_t k = 0; k < m_weights.size_k(); ++k)
						for (size_t l = 0; l < m_weights.size_l(); ++l) v.push_back(m_weights(i, j, k, l));
			for (size_t i = 0; i < m_biases.size(); ++i) v.push_back(m_biases(i));
		});
		write_values(os, v);
	}

	void read_params(std::istream &is) override
	{
		std::vector<float> v = read_values(is, m_weights.size() + m_biases.size());
		skepu::external(this->label() + " read params", [&]
		{
			size_t n = 0;
			for (size_t i = 0; i < m_weights.size_i(); ++i)
				for (size_t j = 0; j < m_weights.size_j(); ++j)
					for (size_t k = 0; k < m_weights.size_k(); ++k)
						for (size_t l = 0; l < m_weights.size_l(); ++l) m_weights(i, j, k, l) = v[n++];
			for (size_t i = 0; i < m_biases.size(); ++i) m_biases(i) = v[n++];
		}, skepu::write(m_weights, m_biases));
		this->m_keep_params = true;
	}

	void apply_update(Optimizer<T> &opt, float learning_rate) override
	{
		opt.update(*this, "Conv2D", m_weights, m_dW, m_biases, m_db, learning_rate);
	}

	Tensor4<T>& get_weights() { return m_weights; }
	Tensor4<T>& get_gradients() { return m_dW; }

	Vector<T>& get_biases() { return m_biases; }
	Vector<T>& get_biases_gradients() { return m_db; }


	protected:
	template<typename Skeleton>
	void set_forward(Skeleton &skel, const char *name)
	{
		skel.setOverlap(0, (std::get<0>(this->m_kernel) - 1) / 2, (std::get<1>(this->m_kernel) - 1) / 2, /*this->m_no_features - 1*/ 0);
		skel.setStride(1, 1, 1, 1);

		// "Valid" convolution: output (y, x) uses the input window starting at (y, x).
		// Must be set explicitly, the MapOverlap default (Duplicate) computes a "same"-style convolution.
		skel.setEdgeMode(skepu::Edge::None);

		skel.setLabel(this->label() + name);
	}

	int m_no_features;
	std::tuple<int, int> m_kernel{3, 3};  // default
	bool m_relu = false;             // the ReLU after the layer is fused into it
	bool m_relu_derivative = false;  // and its derivative is not folded into the layer after

	Tensor4<T> m_weights;
	Vector<T> m_biases;

	Vector<T> m_db;
	Tensor4<T> m_dW;
	Tensor4<T> m_temp;
	Tensor4<T> m_inputs_cm, m_gradient_cm; // the inputs and the gradient with the channels first, for the weight gradient
	};
}

namespace skepu::dnn
{
	template <typename T = float, typename... Args>
	impl::Conv2D<T> Conv2D(Args &&...args)
	{
	return impl::Conv2D<T>(std::forward<Args>(args)...);
	}
}

[[maybe_unused]] static const bool dnnConv2dRestore = skepu::setBuildAtFirstLaunch(dnnConv2dBefore);
[[maybe_unused]] static skepu::PrecompilerMarker endOf_Conv2D_HPP;
#endif // SKEPU_PRECOMPILED
