/*! \file reduce.h
 *  \brief Contains a class declaration for the Reduce skeleton.
 */

#ifndef REDUCE_H
#define REDUCE_H

#include "reduce_helpers.h"

namespace skepu
{
	namespace backend
	{

		/*!
		 *  \ingroup skeletons
		 */
		/*!
		 *
		 * \brief A specilalization of above class, used for 1D Reduce operation.
		 * Please note that the class name is same. The only difference is
		 * how you instantiate it either by passing 1 user function (i.e. 1D reduction)
		 * or 2 user function (i.e. 2D reduction). See code examples for more information.
		 */
		template<typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		class Reduce1D : public SkeletonBase
		{

		public:
			using T = typename ReduceFunc::Ret;

			static constexpr auto skeletonType = SkeletonType::Reduce1D;
			using ResultArg = std::tuple<>;
			using ElwiseArgs = std::tuple<T>;
			using ContainerArgs = std::tuple<>;
			using UniformArgs = std::tuple<>;
			static constexpr bool prefers_matrix = false;

		public:
			Reduce1D(std::string label, CUDAKernel kernel): SkeletonBase(label), m_cuda_kernel(kernel)
			{
#ifdef SKEPU_OPENCL
				this->template prepareOpenCL<CLKernel>(any_uf_requires_double<ReduceFunc>::value);
#endif
#ifdef SKEPU_METAL
				this->prepareMetal(any_uf_requires_double<ReduceFunc>::value);
#endif
			}

			SKEPU_CHAIN_SKELETON_SETTERS(SkeletonBase)

			auto &setReduceMode(ReduceMode mode)
			{
				this->m_mode = mode;
				return *this;
			}

			auto &setStartValue(T val)
			{
				this->m_start = val;
				return *this;
			}

			// With false, a reduction of a matrix to a vector is that of the elements alone: for partial results that are combined later
			void setApplyStartValue(bool apply)
			{
				this->m_apply_start = apply;
			}

			// Where the instance and its user functions are defined (for the tracer)
			void traceDefinition(tracing::Definition &definition) const override { definition.template describe<ReduceFunc>(); }


			void traceParameters(tracing::Parameters &parameters) const override
			{
				if (this->m_mode == ReduceMode::ColWise)     // the reduction of rows is the default
					parameters.add("mode", to_string(this->m_mode));
				parameters.addNumber("start_value", this->m_start);
			}

			template<typename... Args>
			void tune(Args&&... args)
			{
				tuner::tune(*this, std::forward<Args>(args)...);
			}

		protected:
			CUDAKernel m_cuda_kernel;

			ReduceMode m_mode = ReduceMode::RowWise;
			T m_start{};
			bool m_apply_start = true;


			void CPU(Vector<T> &res, Matrix<T>& arg);

			template<typename Iterator>
			Scalar<T> CPU(size_t size, T &res, Iterator arg);

#ifdef SKEPU_OPENMP

			void OMP(Vector<T> &res, Matrix<T>& arg);

			template<typename Iterator>
			Scalar<T> OMP(size_t size, T &res, Iterator arg);

#endif

#ifdef SKEPU_CUDA

			void reduceSingleThreadOneDim_CU(size_t deviceID, VectorIterator<T> &res, const MatrixIterator<T> &arg, size_t numRows);

			void reduceMultipleOneDim_CU(size_t numDevices, VectorIterator<T> &res, const MatrixIterator<T> &arg, size_t numRows);

			void CU(VectorIterator<T> &res, const MatrixIterator<T>& arg, size_t numRows);

			template<typename Iterator>
			Scalar<T> reduceSingleThread_CU(size_t deviceID, size_t size, T &res, Iterator arg);

			template<typename Iterator>
			Scalar<T> reduceMultiple_CU(size_t numDevices, size_t size, T &res, Iterator arg);

			template<typename Iterator>
			Scalar<T> CU(size_t size, T &res, Iterator arg);
#endif

#ifdef SKEPU_METAL

			// the partial results of the second step of a 2D reduction
			metal::SharedBuffer m_metal_partials;
			metal::ResultBuffers m_metal_results;   // the partial results of the vector reductions
			// the row results of a 2D reduction, in device memory that is not a container
			metal::SharedBuffer m_metal_scratch;

			template<typename Iterator>
			Scalar<T> MTL(size_t size, T &res, Iterator arg);

			// a threadgroup reduces each row or column of a matrix to an element of a vector
			void MTLAxis(Vector<T> &res, Matrix<T> &arg);

			// Whether a call can run on Metal; records the reason if not
			template<int Functions>
			bool metalMatrixCapable()
			{
				if constexpr (!metal::has_kernel<CLKernel>)
					return this->metalNotCapable("no Metal kernel: unsupported user function");
				else
					return this->template metalKernelBuilds<metal::kernel_of_t<CLKernel>, Functions>();
			}

#endif

#ifdef SKEPU_OPENCL

			void reduceSingleThreadOneDim_CL(size_t deviceID, VectorIterator<T> &res, const MatrixIterator<T> &arg, size_t numRows);

			void reduceMultipleOneDim_CL(size_t numDevices, VectorIterator<T> &res, const MatrixIterator<T> &arg, size_t numRows);

			void CL(VectorIterator<T> &res, const MatrixIterator<T>& arg, size_t numRows);

			template<typename Iterator>
			Scalar<T> reduceSingle_CL(size_t deviceID, size_t size, T &res, Iterator arg);

			template<typename Iterator>
			Scalar<T> reduceMultiple_CL(size_t numDevices, size_t size, T &res, Iterator arg);

			template<typename Iterator>
			Scalar<T> CL(size_t size, T &res, Iterator arg);

#endif


#ifdef SKEPU_HYBRID

			void Hybrid(Vector<T> &res, Matrix<T>& arg);

			template<typename Iterator>
			T Hybrid(size_t size, T &res, Iterator arg);

#endif


		public:
			template<template<class> class Container>
			Scalar<T> operator()(Container<T> &arg)
			{
				return this->backendDispatch(arg.size(), arg.begin());
			}

			template<template<class> class Container>
			Scalar<T> operator()(const Container<T> &arg)
			{
				return (*this)(const_cast<Container<T> &>(arg));
			}

			template<typename Iterator>
			Scalar<T> operator()(Iterator arg, Iterator arg_end)
			{
				return this->backendDispatch(arg_end - arg, arg.begin());
			}

			// The entries of each row of a sparse matrix are reduced, to an element of the output Vector
			Vector<T> &operator()(Vector<T> &res, const SparseMatrix<T> &arg)
			{
				return (*this)(res, const_cast<SparseMatrix<T> &>(arg));
			}

			Vector<T> &operator()(Vector<T> &res, SparseMatrix<T> &arg)
			{
				if (this->m_mode != ReduceMode::RowWise)
					SKEPU_ERROR("Reduce of a sparse matrix: only the reduction of the rows is supported (use the transpose for columns)");
				if (!arg.has_pattern())
					SKEPU_ERROR("Reduce: the sparse matrix has no pattern");
				const size_t rows = arg.rows();
				if (res.size() != rows)
					SKEPU_ERROR("Reduce: the output Vector has " << res.size() << " elements, and the sparse matrix " << rows << " rows");

				this->selectBackend(arg.nnz());
				arg.updateHost();
				res.invalidateDeviceData();
				SKEPU_TRACE_START_EVENT(trace_handle);
				const SparseIndex *offsets = arg.pattern()->row_offsets().data();
				const T *values = arg.values().getAddress();
				T *result = res.getAddress();

				auto row = [&](size_t r)
				{
					T inner = this->m_start;
					for (SparseIndex k = offsets[r]; k < offsets[r + 1]; ++k)
						inner = ReduceFunc::CPU(inner, values[k]);
					result[r] = inner;
				};
#ifdef SKEPU_OPENMP
				if (this->m_selected_spec->activateBackend() == Backend::Type::OpenMP)
				{
#pragma omp parallel for schedule(runtime)
					for (size_t r = 0; r < rows; ++r)
						row(r);
				}
				else
#endif
				{
					for (size_t r = 0; r < rows; ++r)
						row(r);
				}
				SKEPU_TRACE_CALL(trace_handle, "Reduce 1D-Partial", this, {rows, arg.nnz()}, {res.getObjectID()}, {arg.getObjectID()}, {}, {});
				return res;
			}

			Vector<T> &operator()(Vector<T> &res, const Matrix<T>& arg)
			{
				return (*this)(res, const_cast<Matrix<T> &>(arg));
			}

			Vector<T> &operator()(Vector<T> &res, Matrix<T>& arg)
			{
			//	assert(this->m_execPlan != NULL && this->m_execPlan->isCalibrated());

				const size_t size = arg.size();

				// The result has an element for each row (row-wise) or column (column-wise), as in the sequential skeleton: the backends write
				// all of them
				if (res.size() != (this->m_mode == ReduceMode::ColWise ? arg.total_cols() : arg.total_rows()))
					SKEPU_ERROR("Reduce: Non-matching container sizes");

#ifdef SKEPU_METAL
				this->m_metal_capable = this->template metalMatrixCapable<2>();
#endif
				this->selectBackend(size);

#ifdef SKEPU_METAL
				if (this->m_selected_spec->type() == Backend::Type::Metal)
				{
					this->MTLAxis(res, arg);
					this->applyStartToRows(res);
					return res;
				}
#endif

				[[maybe_unused]] VectorIterator<T> it = res.begin();
				Matrix<T> &arg_tr = (this->m_mode == ReduceMode::ColWise) ? arg.transpose(*this->m_selected_spec) : arg;

				switch (this->m_selected_spec->activateBackend())
				{
				case Backend::Type::Hybrid:
#ifdef SKEPU_HYBRID
					this->Hybrid(res, arg_tr);
					break;
#endif
				case Backend::Type::CUDA:
#ifdef SKEPU_CUDA
					this->CU(it, arg_tr.begin(), arg_tr.total_rows());
					break;
#endif
				case Backend::Type::OpenCL:
#ifdef SKEPU_OPENCL
					this->CL(it, arg_tr.begin(), arg_tr.total_rows());
					break;
#endif
				case Backend::Type::OpenMP:
#ifdef SKEPU_OPENMP
					this->OMP(res, arg_tr);
					break;
#endif
				default:
					this->CPU(res, arg_tr);
				}
				this->applyStartToRows(res);

				return res;
			}

		private:
			// The backends reduce the elements of a line alone. The function is associative, so f(start, f(e0, ..., en)) = f(f(start, e0), ..., en).
			void applyStartToRows(Vector<T> &res)
			{
				if (!this->m_apply_start)
					return;
				res.updateHost();
				for (size_t r = 0; r < res.size(); ++r)
					res(r) = ReduceFunc::CPU(this->m_start, res(r));
				res.invalidateDeviceData();
			}

			template<typename Iterator>
			Scalar<T> backendDispatch(size_t size, Iterator arg)
			{
			//	assert(this->m_execPlan != NULL && this->m_execPlan->isCalibrated());

				T res = this->m_start;

#ifdef SKEPU_METAL
				if constexpr (!metal::has_kernel<CLKernel>)
					this->m_metal_capable = this->metalNotCapable("no Metal kernel: unsupported user function");
				else if constexpr (!metal::is_vector_iterator<Iterator>::value)
					this->m_metal_capable = this->metalNotCapable("its container is not a vector or matrix");
				else
					this->m_metal_capable = this->template metalKernelBuilds<metal::kernel_of_t<CLKernel>>();
#endif
				this->selectBackend(size);

				switch (this->m_selected_spec->activateBackend())
				{
				case Backend::Type::Metal:
#ifdef SKEPU_METAL
					return this->MTL(size, res, arg);
#endif
				case Backend::Type::Hybrid:
#ifdef SKEPU_HYBRID
					return this->Hybrid(size, res, arg);
#endif
				case Backend::Type::CUDA:
#ifdef SKEPU_CUDA
					return this->CU(size, res, arg);
#endif
				case Backend::Type::OpenCL:
#ifdef SKEPU_OPENCL
					return this->CL(size, res, arg);
#endif
				case Backend::Type::OpenMP:
#ifdef SKEPU_OPENMP
					return this->OMP(size, res, arg);
#endif
				default:
					return this->CPU(size, res, arg);
				}
			}


		};


		/*!
		 *  \class Reduce
		 *
		 *  \brief A class representing the Reduce skeleton both for 1D and 2D reduce operation for 1D Vector, 2D Dense Matrix/Sparse matrices.
		 *
		 *  This class defines the Reduce skeleton which support following reduction operations:
		 *  (a) (1D Reduction) Each element in the input range, yielding a scalar result by applying a commutative associative binary operator.
		 *     Here we consider dense/sparse matrix as vector thus reducing all (non-zero) elements of the matrix.
		 *  (b) (1D Reduction) Dense/Sparse matrix types: Where we reduce either row-wise or column-wise by applying a commutative associative binary operator. It returns
		 *     a \em SkePU vector of results that corresponds to reduction on either dimension.
		 *  (c) (2D Reduction) Dense/Sparse matrix types: Where we reduce both row- and column-wise by applying two commutative associative
		 *     binary operators, one for row-wise reduction and one for column-wise reduction. It returns a scalar result.
		 *  Two versions of this class are created using C++ partial class-template specialization to support
		 *  (a) 1D reduction (where a "single" reduction operator is applied on all elements or to 1 direction for 2D Dense/Sparse matrix).
		 *  (b) 2D reduction that works only for matrix (where two different reduction operations are used to reduce row-wise and column-wise separately.)
		 *  Once instantiated, it is meant to be used as a function and therefore overloading
		 *  \p operator(). The Reduce skeleton needs to be created with
		 *  a 1 or 2 binary user function for 1D reduction and 2D reduction respectively.
		 */
		template<typename ReduceFuncRowWise, typename ReduceFuncColWise, typename CUDARowWise, typename CUDAColWise, typename CLKernel>
		class Reduce2D : public Reduce1D<ReduceFuncRowWise, CUDARowWise, CLKernel>
		{
			using T = typename ReduceFuncRowWise::Ret;

		public:
			using SkepuChainBase = Reduce1D<ReduceFuncRowWise, CUDARowWise, CLKernel>;
			SKEPU_CHAIN_SKELETON_SETTERS(SkepuChainBase)
			SKEPU_CHAIN(setReduceMode, SkepuChainBase)

			// The first user function reduces each line, the second one the results of the lines: each has a start value
			auto &setStartValue(T rowStart, T colStart)
			{
				this->m_row_start = rowStart;
				this->m_start = colStart;
				return *this;
			}

			static constexpr auto skeletonType = SkeletonType::Reduce2D;
			static constexpr bool prefers_matrix = true;

			// Where the instance and its user functions are defined (for the tracer)
			void traceDefinition(tracing::Definition &definition) const override { definition.template describe<ReduceFuncRowWise, ReduceFuncColWise>(); }

			void traceParameters(tracing::Parameters &parameters) const override
			{
				SkepuChainBase::traceParameters(parameters);
				parameters.addNumber("row_start_value", this->m_row_start);
			}


			Reduce2D(std::string label, CUDARowWise row, CUDAColWise col) : Reduce1D<ReduceFuncRowWise, CUDARowWise, CLKernel>(label, row), m_cuda_colwise_kernel(col) {}

		protected:
			T m_row_start{};

			// For lines reduced from their first element
			template<typename Results>
			void applyRowStart(Results &lineResults) const
			{
				for (auto &lineResult : lineResults)
					lineResult = ReduceFuncRowWise::CPU(this->m_row_start, lineResult);
			}

		private:
			CUDAColWise m_cuda_colwise_kernel;




		private:
			T CPU(T &res, Matrix<T>& arg);

#ifdef SKEPU_METAL
			// rows or columns reduced to a vector with the first function, then to a scalar with the second, from the start value
			T MTL2D(T &res, Matrix<T> &arg);
#endif

#ifdef SKEPU_OPENMP

			T OMP(T &res, Matrix<T>& arg);

#endif

#ifdef SKEPU_CUDA

			T CU(T &res, const MatrixIterator<T>& arg, size_t numRows);

			T reduceSingleThread_CU(size_t deviceID, T &res, const MatrixIterator<T>& arg, size_t numRows);

			T reduceMultiple_CU(size_t numDevices, T &res, const MatrixIterator<T>& arg, size_t numRows);

#endif

#ifdef SKEPU_OPENCL

			T CL(T &res, const MatrixIterator<T>& arg, size_t numRows);

			T reduceSingle_CL(size_t deviceID, T &res, const MatrixIterator<T>& arg, size_t numRows);

			T reduceNumDevices_CL(size_t numDevices, T &res, const MatrixIterator<T>& arg, size_t numRows);

#endif

#ifdef SKEPU_HYBRID

			T Hybrid(T &res, Matrix<T>& arg);

#endif



		public:
			T operator()(const Vector<T>& arg)
			{
				return (*this)(const_cast<Vector<T> &>(arg));
			}

			T operator()(Vector<T>& arg)
			{
				return Reduce1D<ReduceFuncRowWise, CUDARowWise, CLKernel>::operator()(arg);
			}

			T operator()(const Matrix<T>& arg)
			{
				return (*this)(const_cast<Matrix<T> &>(arg));
			}

			T operator()(Matrix<T>& arg)
			{
			//	assert(this->m_execPlan != NULL && this->m_execPlan->isCalibrated());

#ifdef SKEPU_METAL
				this->m_metal_capable = this->template metalMatrixCapable<3>();
#endif
				this->selectBackend(arg.size());

				T res = this->m_start;

#ifdef SKEPU_METAL
				if (this->m_selected_spec->type() == Backend::Type::Metal)
					return this->MTL2D(res, arg);
#endif

				Matrix<T> &arg_tr = (this->m_mode == ReduceMode::ColWise) ? arg.transpose(*this->m_selected_spec) : arg;

				switch (this->m_selected_spec->activateBackend())
				{
				case Backend::Type::Hybrid:
#ifdef SKEPU_HYBRID
					return this->Hybrid(res, arg_tr);
#endif
				case Backend::Type::CUDA:
#ifdef SKEPU_CUDA
					return this->CU(res, arg_tr.begin(), arg_tr.total_rows());
#endif
				case Backend::Type::OpenCL:
#ifdef SKEPU_OPENCL
					return this->CL(res, arg_tr.begin(), arg_tr.total_rows());
#endif
				case Backend::Type::OpenMP:
#ifdef SKEPU_OPENMP
					return this->OMP(res, arg_tr);
#endif
				default:
					return this->CPU(res, arg_tr);
				}
			}

		};

	} // end namespace backend

} // end namespace skepu


#include "impl/reduce/reduce_cpu.inl"
#include "impl/reduce/reduce_omp.inl"
#include "pending_result_cl.h"
#include "pending_result_mtl.h"
#include "impl/reduce/reduce_cl.inl"
#include "impl/reduce/reduce_cu.inl"
#include "impl/reduce/reduce_hy.inl"
#include "impl/reduce/reduce_mtl.inl"

#endif // REDUCE_H
