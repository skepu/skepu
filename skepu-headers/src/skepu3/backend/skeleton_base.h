/*! \file scan.h
 *  \brief Contains a class declaration for the skeleton base class.
 */

#ifndef SKELETON_BASE_H
#define SKELETON_BASE_H

#include <mutex>
#include <vector>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <type_traits>

#include "skepu3/backend/environment.h"
#include "skepu3/impl/chain.hpp"
#include "skepu3/backend/skeleton_common.h"

namespace skepu
{
	namespace backend
	{
		// Whether a precompiler-made user function struct says it needs double precision (a double in its signature or in that of a function it calls);
		// false if it says nothing
		template<typename F, typename = void>
		struct uf_requires_double: std::false_type {};

		template<typename F>
		struct uf_requires_double<F, std::void_t<decltype(F::requiresDouble)>>: std::integral_constant<bool, F::requiresDouble> {};

		template<typename... Fs>
		struct any_uf_requires_double: std::integral_constant<bool, (uf_requires_double<Fs>::value || ...)> {};

		// Whether an OpenCL device can run double precision. If none can, skeletons whose user functions have doubles cannot run on the OpenCL backend (their
		// kernels cannot be built); they run on another backend
		inline bool openclSupportsDouble()
		{
#ifdef SKEPU_OPENCL
			return Environment<int>::getInstance()->numDoubleDevices_CL() > 0;
#else
			return false;
#endif
		}

		class SkeletonBase: public SkeletonCommon
		{
		public:
			void finishAll()
			{
				this->m_environment->finishAll();
			}

			// Transfers ownership of ´plan´
			void setExecPlan(ExecPlan *plan)
			{
				this->m_execPlan.reset(plan);
			}

			void setBackend(BackendSpec const& spec)
			{
				this->m_user_spec = std::make_shared<const BackendSpec>(spec);
			}

			void resetBackend()
			{
				this->m_user_spec.reset();
			}

			void setLabel([[maybe_unused]] std::string&& label)
			{
#ifdef SKEPU_TRACING
				this->m_label = label;
				SKEPU_TRACE_RELABEL(this->m_object_id, this->m_label, true);   // the builds of its kernels, before its first call, have the name; its calls keep theirs
#endif
			}

			std::string getLabel()
			{
#ifdef SKEPU_TRACING
				if (this->m_label != "")
					return this->m_label;
#endif
				return skepu::debug.getObjectName(this, "Skeleton #" + std::to_string(this->m_object_id));
			}

			// The id of the instance in the traces (null without tracing)
			tracing::TraceID getObjectIDForTrace()
			{
#ifdef SKEPU_TRACING
				return this->m_object_id;
#else
				return UniqueIdentifier::null();
#endif
			}

#ifdef SKEPU_TRACING
			UniqueIdentifier::ID getObjectID()
			{
				return this->m_object_id;
			}
#endif

			// The parameters that change what a call does (overlap, strides, modes, ...): a skeleton with
			// such parameters says what they are now, and the tracer records them with each call
			virtual void traceParameters(tracing::Parameters &) const {}

			// Where the instance and its user functions are defined in the source (the tracer writes it once for each instance)
			virtual void traceDefinition(tracing::Definition &) const {}

			// How many devices a call on a GPU backend uses: the devices that the backend specification asks for, if there are that many
			size_t traceDevices() const
			{
				size_t available = 0;
#ifdef SKEPU_OPENCL
				available = this->m_environment->m_devices_CL.size();
#elif defined(SKEPU_CUDA)
				available = this->m_environment->m_devices_CU.size();
#endif
#ifdef SKEPU_METAL
				if (this->m_selected_spec && this->m_selected_spec->type() == Backend::Type::Metal)
					return 1;
#endif
				return this->m_selected_spec ? std::min(this->m_selected_spec->devices(), available) : available;
			}

			const BackendSpec& selectBackend(size_t size = 0)
			{
#ifdef SKEPU_TRACING
				tracing::LaunchingInstance::ofThread() = {this->m_object_id, this->m_label};
#endif
				if (this->m_user_spec)
					this->m_selected_spec = this->m_user_spec.get();
				else if (this->m_execPlan)
					this->m_selected_spec = &this->m_execPlan->find(size);
				else
					this->m_selected_spec = &internalGlobalBackendSpecAccessor();

			//	this->m_selected_spec = (this->m_user_spec != nullptr)
			//		? this->m_user_spec
			//		: &this->m_execPlan->find(size);
#ifdef SKEPU_METAL
				// a call that the Metal backend cannot run is an error; double precision is handled as on OpenCL devices without it
				std::string metal_reason;
				if (this->m_selected_spec->type() == Backend::Type::Metal && !this->m_needs_double)
				{
					if (!metal::available())               metal_reason = "no Metal device with unified memory";
					else if (!this->m_metal_error.empty()) metal_reason = this->m_metal_error;
					else if (!this->m_metal_capable)       metal_reason = "unsupported skeleton, arguments or settings";
				}
				this->m_metal_capable = false; // per call: the skeleton sets it again
				this->m_metal_error.clear();
				if (!metal_reason.empty())
					SKEPU_ERROR("The skeleton \"" << this->m_label << "\" cannot use the Metal backend: " << metal_reason);
				if (this->m_selected_spec->type() == Backend::Type::Metal && this->m_needs_double)
					this->m_selected_spec = this->doubleFallbackSpec(Backend::Type::Metal);
#endif
#ifdef SKEPU_OPENCL
				// A skeleton needing double precision cannot run on OpenCL devices without it: it uses the OpenMP (or CPU) backend and says so once; with
				// SKEPU_STRICT_BACKEND set (not 0) it is an error instead
				if (this->m_needs_double && this->m_environment->numDoubleDevices_CL() == 0)
				{
					const Backend::Type type = this->m_selected_spec->type();
					if (type == Backend::Type::OpenCL || type == Backend::Type::Hybrid)
						this->m_selected_spec = this->doubleFallbackSpec(type);
				}
#endif
#if defined(SKEPU_EXPECT_BACKEND) || defined(SKEPU_TEST_BUILD)
				// A test program runs on the backend it is for (SKEPU_EXPECT_BACKEND, or testExpectedBackend()): another is an error, so that a test
				// cannot pass on a backend by silently using a different one
				const Backend::Type expected = testExpectedBackend();
				if (expected != Backend::Type::Auto && this->m_selected_spec->type() != Backend::Type::Auto && this->m_selected_spec->type() != expected)
					SKEPU_ERROR("The skeleton \"" << this->m_label << "\" runs on the " << this->m_selected_spec->type() << " backend, and the program expects " << expected);
#endif
#ifdef SKEPU_OPENCL
				if (!this->m_unbuilt.empty())
				{
					const Backend::Type type = this->m_selected_spec->type();
					if (type != Backend::Type::CPU && type != Backend::Type::OpenMP && type != Backend::Type::CUDA && type != Backend::Type::Metal)
						this->buildKernels();
				}
#endif
				return *this->m_selected_spec;
			}

		protected:
			// Builds the skeleton's OpenCL kernels, unless it needs double precision and no OpenCL device has it (the build would fail, and the skeleton does not run there)
			template<typename CLKernel>
			void prepareOpenCL([[maybe_unused]] bool needsDouble)
			{
#ifdef SKEPU_OPENCL
				this->m_needs_double = needsDouble;
				if (!needsDouble || this->m_environment->numDoubleDevices_CL() > 0)
				{
					this->m_unbuilt.push_back(&CLKernel::initialize);
					if (!impl::buildAtFirstLaunch())
						this->buildKernels();
				}
#endif
			}

#ifdef SKEPU_OPENCL
			void buildKernels()
			{
				// instances can share a kernel class
				static std::mutex mutex;
				std::lock_guard<std::mutex> lock(mutex);
				// with tracing, the builds are events of this instance
				tracing::CompileScope compile_scope(this->getObjectIDForTrace(), this->getLabel());
				for (void (*build)() : this->m_unbuilt)
					build();
				this->m_unbuilt.clear();
			}
#endif

			SkeletonBase(std::string label): m_label{label}
			{
				this->m_environment = Environment<int>::getInstance();
				this->m_object_id = UniqueIdentifier::generate();
			/*
#if defined(SKEPU_OPENCL)
				BackendSpec bspec(Backend::Type::OpenCL);
				bspec.setDevices(this->m_environment->m_devices_CL.size());
				bspec.setGPUThreads(this->m_environment->m_devices_CL.at(0)->getMaxThreads());
				bspec.setGPUBlocks(this->m_environment->m_devices_CL.at(0)->getMaxBlocks());

#elif defined(SKEPU_CUDA)
				BackendSpec bspec(Backend::Type::CUDA);
				bspec.setDevices(this->m_environment->m_devices_CU.size());
				bspec.setGPUThreads(this->m_environment->m_devices_CU.at(0)->getMaxThreads());
				bspec.setGPUBlocks(this->m_environment->m_devices_CU.at(0)->getMaxBlocks());

#elif defined(SKEPU_OPENMP)
				BackendSpec bspec(Backend::Type::OpenMP);
				bspec.setCPUThreads(omp_get_max_threads());

#else
				BackendSpec bspec(Backend::Type::CPU);
#endif
				ExecPlan *plan = new ExecPlan();
				plan->setCalibrated();
				plan->add(1, SKEPU_MAX_SIZE, bspec);
				setExecPlan(plan);
			*/
			}


#ifdef SKEPU_TRACING
			template<size_t randomCount>
			UniqueIdentifier::ID randomID()
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return UniqueIdentifier::null();
				else
					return this->prng().getObjectID();
			}

			tracing::TraceID traceInstance() const override { return this->m_object_id; }
#endif

#ifdef SKEPU_OPENCL

			template<size_t randomCount>
			auto prepareRandom_CL([[maybe_unused]] size_t size, [[maybe_unused]] size_t copies, [[maybe_unused]] size_t atomic_size = 1)
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return PRNG::Placeholder{};
				else
				{
					[[maybe_unused]] auto forwarding = this->template forwardRandom<randomCount>();
					return this->prng().template asRandom_CL<randomCount>(size, copies, atomic_size);
				}
			}

			// For a kernel whose work items compute their substreams
			template<size_t randomCount>
			auto prepareSplit_CL([[maybe_unused]] size_t size, [[maybe_unused]] size_t copies)
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return PRNG::Placeholder{};
				else
				{
					[[maybe_unused]] auto forwarding = this->template forwardRandom<randomCount>();
					return this->prng().template asSplit_CL<randomCount>(size, copies);
				}
			}

			// Runs prepare on plan(i) = {elements, substreams} of each device before the call starts, as one forwarding
			template<size_t randomCount, typename Plan, typename Prepare>
			auto prepareDevices_CL(size_t devices, Plan plan, Prepare prepare)
			{
				[[maybe_unused]] auto forwarding = this->template forwardRandom<randomCount>();
				std::vector<decltype(prepare(0, 0))> random;
				random.reserve(devices);
				for (size_t i = 0; i < devices; ++i)
				{
					const std::pair<size_t, size_t> device = plan(i);
					random.push_back(prepare(device.first, device.second));
				}
				return random;
			}

			template<size_t randomCount, typename Plan>
			auto prepareDeviceRandom_CL(size_t devices, Plan plan)
			{
				return this->template prepareDevices_CL<randomCount>(devices, plan, [this](size_t size, size_t copies) { return this->template prepareRandom_CL<randomCount>(size, copies); });
			}

			template<size_t randomCount, typename Plan>
			auto prepareDeviceSplit_CL(size_t devices, Plan plan)
			{
				return this->template prepareDevices_CL<randomCount>(devices, plan, [this](size_t size, size_t copies) { return this->template prepareSplit_CL<randomCount>(size, copies); });
			}

#endif


			Environment<int>* m_environment;

			/*! this is the pointer to execution plan that is active and should be used by implementations to check numOmpThreads and cudaBlocks etc. */
			std::shared_ptr<ExecPlan> m_execPlan;   // shared by the copies of the skeleton: m_selected_spec points into it

			std::shared_ptr<const BackendSpec> m_user_spec;

public: // friend the tracer?
			const BackendSpec *m_selected_spec = nullptr;

			// The skeleton needs double precision, which a GPU may not have (see selectBackend); and what it uses instead of the GPU backend, then
			bool m_needs_double = false;
			bool m_double_fallback_logged = false;
			BackendSpec m_double_fallback_spec;

			std::vector<void (*)()> m_unbuilt;   // the builds of kernels that have not been made

			const BackendSpec *doubleFallbackSpec(Backend::Type type)
			{
				const char *api = type == Backend::Type::Metal ? "Metal" : "OpenCL";
				const char *strict = std::getenv("SKEPU_STRICT_BACKEND");
				if (strict && *strict && std::string(strict) != "0")
					SKEPU_ERROR("The skeleton \"" << this->m_label << "\" has user functions with double precision, and no " << api << " device has it (SKEPU_STRICT_BACKEND is set: no other backend is used)");

				BackendSpec spec = *this->m_selected_spec;
#ifdef SKEPU_OPENMP
				const Backend::Type fallback = Backend::Type::OpenMP;
#else
				const Backend::Type fallback = Backend::Type::CPU;
#endif
				spec.setType(fallback);
				this->m_double_fallback_spec = spec;
				if (!this->m_double_fallback_logged)
				{
					this->m_double_fallback_logged = true;
					std::cerr << "[SkePU] The skeleton \"" << this->m_label << "\" has user functions with double precision, which no " << api << " device has: it uses the "
						<< fallback << " backend instead of the " << type << " backend (SKEPU_STRICT_BACKEND=1 makes it an error)\n";
				}
				return &this->m_double_fallback_spec;
			}

			// a copy gets a new trace id
			struct InstanceID
			{
				UniqueIdentifier::ID value = UniqueIdentifier::null();

				InstanceID() = default;
				InstanceID(const InstanceID &): value(UniqueIdentifier::generate()) {}
				InstanceID(InstanceID &&) = default;
				InstanceID &operator=(const InstanceID &) { this->value = UniqueIdentifier::generate(); return *this; }
				InstanceID &operator=(InstanceID &&) = default;
				InstanceID &operator=(UniqueIdentifier::ID id) { this->value = id; return *this; }
				operator UniqueIdentifier::ID() const { return this->value; }
			};

#ifdef SKEPU_METAL
			// Whether the call being dispatched can run on Metal; the skeleton sets it before the backend is selected
			bool m_metal_capable = false;
			std::string m_metal_error; // why the call cannot use Metal, for the message
			// the kernel is built when a call first needs it
			void prepareMetal(bool needsDouble)
			{
				this->m_needs_double = needsDouble;
			}

			// records why the call cannot use Metal
			bool metalNotCapable(const char *reason)
			{
				this->m_metal_error = reason;
				return false;
			}

			// builds the kernel for the edge mode and overlaps of a MapOverlap call
			template<typename Kernel>
			bool metalKernelBuildsFor(const metal::OverlapKey &key)
			{
				tracing::CompileScope compile_scope(this->getObjectIDForTrace(), this->getLabel());
				if (!metal::pipeline<Kernel, 0>(key))
				{
					this->m_metal_error = "its Metal kernel could not be built (" + metal::pipelineError<Kernel, 0>(key) + ")";
					return false;
				}
				return true;
			}

			// Builds `Functions` kernels from `First` when first asked; false if one fails
			template<typename Kernel, int Functions = 1, int First = 0>
			bool metalKernelBuilds()
			{
				tracing::CompileScope compile_scope(this->getObjectIDForTrace(), this->getLabel());
				if (!metal::pipeline<Kernel, First>())
				{
					this->m_metal_error = "its Metal kernel could not be built (" + metal::pipelineError<Kernel, First>() + ")";
					return false;
				}
				if constexpr (Functions > 1)
					if (!metal::pipeline<Kernel, First + 1>())
					{
						this->m_metal_error = "its Metal kernel could not be built (" + metal::pipelineError<Kernel, First + 1>() + ")";
						return false;
					}
				if constexpr (Functions > 2)
					if (!metal::pipeline<Kernel, First + 2>())
					{
						this->m_metal_error = "its Metal kernel could not be built (" + metal::pipelineError<Kernel, First + 2>() + ")";
						return false;
					}
				return true;
			}
#endif

			std::string m_label;
			InstanceID m_object_id;

		}; // class SkeletonBase

	} // namespace backend

} // namespace skepu


#endif // SKELETON_BASE_H
