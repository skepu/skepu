/*! \file device_mem_pointer_cl.h
 *  \brief Contains a class declaration for an object which represents an OpenCL device memory allocation for container.
 */

#ifndef DEVICE_MEM_POINTER_CL_H
#define DEVICE_MEM_POINTER_CL_H

#ifdef SKEPU_OPENCL

#include "environment.h"
#include "device_cl.h"

#ifdef SKEPU_TRACING
#include <functional>
#endif

namespace skepu
{
	namespace backend
	{
		/*!
		 *  \ingroup helpers
		 */
		/*!
		 *  \class DeviceMemPointer_CL
		 *
		 *  \brief A class representing an OpenCL device memory allocation for container.
		 *
		 *  This class represents an OpenCL device 1D memory allocation and controls the data transfers between
		 *  host and device.
		 */
		template <typename T>
		class DeviceMemPointer_CL
		{
		public:
			DeviceMemPointer_CL(T* root, T* start, size_t numElements, Device_CL* device, std::string const& label = "", tracing::BufferOwner owner = {}, bool filled = false);
			DeviceMemPointer_CL(T* start, size_t numElements, Device_CL* device, std::string const& label = "", tracing::BufferOwner owner = {}, bool filled = false);
			~DeviceMemPointer_CL();

	/*		operator DeviceMemPointer_CL<const T>()
			{
				return *this;
			}*/

			// A copy that does not block reads the host data later, until waitForUpload returns
			void copyHostToDevice(size_t numElements = std::numeric_limits<size_t>::max(), bool copyLast=false, bool blocking=true) const;
			void waitForUpload() const;
			void copyDeviceToHost(size_t numElements = std::numeric_limits<size_t>::max(), bool copyLast=false) const;
			cl_event copyDeviceToHostLater(T *destination, size_t numElements) const;
			void copyDeviceToDevice(cl_mem copyToPointer, size_t numElements, size_t dstOffset = 0, size_t srcOffset = 0) const;

			cl_mem getDeviceDataPointer() const;

			bool hasNewerData() const { return m_deviceDataHasChanged; }
			void changeDeviceData(bool condition = true);
			void markInvalid();

			// marks first initialization, useful when want to separate actual OpenCL allocation and memory copy (HTD) such as when using mulit-GPU OpenCL.
			mutable bool m_initialized = false;

			// Which data of a container is the newest, among the device allocations of the container that overlap: the number of the last write of a
			// skeleton (m_changeSerial) and the number that the allocation was up to date at (m_syncSerial). An allocation is stale when another one
			// that overlaps it was written after that.
			static size_t& writeSerial() { static size_t serial = 0; return serial; }
			mutable size_t m_syncSerial = 0;
			size_t m_changeSerial = 0;
			bool overlaps(const DeviceMemPointer_CL<T> &other) const
			{
				return m_effectiveHostDataPointer < other.m_effectiveHostDataPointer + other.m_effectiveNumElements
					&& other.m_effectiveHostDataPointer < m_effectiveHostDataPointer + m_effectiveNumElements;
			}

			T* m_effectiveHostDataPointer;
			T* m_hostDataPointer;
			size_t m_numElements;
			std::string m_label;

		private:
			void copyHostToDevice_internal(T* src, cl_mem dest, size_t numElements, size_t offset = 0) const;

		//	T* m_rootHostDataPointer;

			size_t m_effectiveNumElements;

			cl_mem m_deviceDataPointer;
			cl_mem m_effectiveDeviceDataPointer;

			Device_CL* m_device;

			mutable bool m_deviceDataHasChanged = false;
			mutable cl_event m_upload = nullptr;   // of a copy that did not block, until it is waited for

#ifdef SKEPU_TRACING
		public:
			UniqueIdentifier::ID m_container_id;
		private:
			mutable tracing::DeviceBuffer m_trace;
			mutable std::function<void()> m_uploadWaited;   // records the wait for m_upload
#endif
		};


		/*!
		 *  The constructor allocates a certain amount of space in device memory and stores a pointer to
		 *  some data in host memory. Takes a root address as well.
		 *
		 *  \param root Pointer to starting address of data in host memory (can be same as start).
		 *  \param start Pointer to data in host memory.
		 *  \param numElements Number of elements to allocate memory for.
		 *  \param device Pointer to a valid device to allocate the space on.
		 *  \param filled Initialize from the host data at creation, without waiting for queued work. For small per-call data: on macOS, kernels are
		 *  slower with a large buffer made this way.
		 */
		template <typename T>
		DeviceMemPointer_CL<T>::DeviceMemPointer_CL(T* root, T* start, size_t numElements, Device_CL* device, std::string const& label, [[maybe_unused]] tracing::BufferOwner owner, bool filled)
		: m_effectiveHostDataPointer(start),
		  m_hostDataPointer(root),
			m_numElements(numElements),
			m_effectiveNumElements(numElements),
			m_device(device)
		{
#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
			clFinish(m_device->getQueue());
#endif
			devMemAllocTimer.start();
#endif

			cl_int err;
			assert(numElements > 0);
			size_t sizeVec = numElements * sizeof(T);
#ifdef SKEPU_TRACING
			const unsigned long created = filled ? tracing::timestamp_now() : 0;
#endif
			void *data = filled ? const_cast<void*>(static_cast<const void*>(start)) : NULL;
			m_deviceDataPointer = clCreateBuffer(m_device->getContext(), CL_MEM_READ_WRITE | (filled ? CL_MEM_COPY_HOST_PTR : 0), sizeVec, data, &err);
			SKEPU_CL_CHECK_ERROR(err, "Error allocating memory on OpenCL device, size: " << sizeVec);

			if (label == "")
			{
				SKEPU_DEBUG_TEXT_LEVEL1("Alloc OpenCL, ptr: " << m_deviceDataPointer << ", size: " << sizeVec << " B (" << numElements << " elements)");
			}
			else
			{
				SKEPU_DEBUG_TEXT_LEVEL1("Alloc OpenCL, label: " << label << ", ptr: " << m_deviceDataPointer << ", size: " << sizeVec << " B (" << numElements << " elements)");
			}

			m_label = label;
			m_effectiveDeviceDataPointer = m_deviceDataPointer;
#ifdef SKEPU_TRACING
			m_container_id = owner.container;
			traceDeviceBuffer(m_trace, device, owner, numElements, sizeof(T), tracing::type_name<T>(), label);
#endif

			if (filled)
			{
				SKEPU_DEBUG_TEXT_LEVEL1("HOST_TO_DEVICE OpenCL, label: " << this->m_label << ", size " << sizeVec << " B (" << numElements << " elements)");
				m_initialized = true;
#ifdef SKEPU_TRACING
				if (m_container_id == UniqueIdentifier::null())
					m_container_id = UniqueIdentifier::generate();
				SKEPU_TRACE_START_EVENT(trace_handle);
				trace_handle.m_time = created;
				SKEPU_TRACE_TRANSFER(trace_handle, this->m_container_id, this->m_label, __LINE__, numElements, "host-to-device", "OpenCL", &m_trace);
				m_trace.becomes(tracing::BufferState::Valid, m_label);
#endif
			}

#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
			clFinish(m_device->getQueue());
#endif
			devMemAllocTimer.stop();
#endif
		}



		/*!
		 *  The constructor allocates a certain amount of space in device memory and stores a pointer to
		 *  some data in host memory.
		 *
		 *  \param start Pointer to data in host memory.
		 *  \param numElements Number of elements to allocate memory for.
		 *  \param device Pointer to a valid device to allocate the space on.
		 */
		template <typename T>
		DeviceMemPointer_CL<T>::DeviceMemPointer_CL(T* start, size_t numElements, Device_CL* device, std::string const& label, tracing::BufferOwner owner, bool filled)
		: DeviceMemPointer_CL<T>::DeviceMemPointer_CL(start, start, numElements, device, label, owner, filled)
		{}


		//! The destructor releases the allocated device memory.
		template <typename T>
		DeviceMemPointer_CL<T>::~DeviceMemPointer_CL()
		{
			SKEPU_DEBUG_TEXT_LEVEL1("Dealloc OpenCL, label: " << this->m_label << ", ptr: " << m_deviceDataPointer << ", size: " << (this->m_numElements * sizeof(T)) << " B (" << this->m_numElements << " elements)");
			waitForUpload();   // the host data may be freed next
			clReleaseMemObject(m_deviceDataPointer);
#ifdef SKEPU_TRACING
			m_trace.released(m_label);
#endif
		}


		/*!
		 *  Copies data from device memory to another device memory.
		 *
		 *  \param copyToPointer The destination address.
		 *  \param numElements Number of elements to copy, default value -1 = all elements.
		 *  \param dstOffset Offset (if any) in destination pointer.
		 *  \param srcOffset Offset (if any) in source pointer.
		 */
		template <typename T>
		void DeviceMemPointer_CL<T>::copyDeviceToDevice(cl_mem copyToPointer, size_t numElements, size_t dstOffset, size_t srcOffset) const
		{
			if(m_hostDataPointer != NULL)
			{
#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
				clFinish(m_device->getQueue());
#endif
				copyUpTimer.start();
#endif

				size_t sizeVec = ((numElements != std::numeric_limits<size_t>::max()) ? numElements : m_numElements) * sizeof(T);
				cl_int err = clEnqueueCopyBuffer(m_device->getQueue(),m_deviceDataPointer, copyToPointer, srcOffset*sizeof(T), dstOffset*sizeof(T), sizeVec, 0, NULL, NULL);
				SKEPU_CL_CHECK_ERROR(err, "Error copying data to OpenCL device, size: " << sizeVec);

				SKEPU_DEBUG_TEXT_LEVEL1("DEVICE_TO_DEVICE OpenCL, size " << sizeVec << " B (" << (sizeVec/sizeof(T)) << " elements)");

#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
				clFinish(m_device->getQueue());
#endif
				copyUpTimer.stop();
#endif
				m_deviceDataHasChanged = true;
#ifdef SKEPU_TRACING
				m_trace.becomes(tracing::BufferState::Modified, m_label);
#endif
			}
		}


		/*!
		*  Copies data from host memory to device memory. An internal method not used publcially.
		*  It allows copying with offset
		*
		*  \param src_ptr The source address.
		*  \param dst_ptr The destination address.
		*  \param numElements Number of elements to copy, default value -1 = all elements.
		*  \param offset The offset in the device buffer.
 */
template <typename T>
		void DeviceMemPointer_CL<T>::copyHostToDevice_internal(T* src_ptr, cl_mem dest_ptr, size_t numElements, size_t offset) const
		{
#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
			clFinish(m_device->getQueue());
#endif
			copyUpTimer.start();
#endif

			size_t sizeVec = numElements*sizeof(T);
			cl_int err = clEnqueueWriteBuffer(m_device->getQueue(), dest_ptr, CL_TRUE, offset*sizeof(T), sizeVec, (void*)src_ptr, 0, NULL, NULL);
			SKEPU_CL_CHECK_ERROR(err, "Error copying data to OpenCL device, size: " << sizeVec);

			SKEPU_DEBUG_TEXT_LEVEL1("HOST_TO_DEVICE INTERNAL OpenCL, size " << sizeVec << " B (" << numElements << " elements)");
			SKEPU_TRACE_SYNC_CL(m_device, Upload, UniqueIdentifier::null(), this->m_label)

#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
			clFinish(m_device->getQueue());
#endif
			copyUpTimer.stop();
#endif

#ifdef SKEPU_TRACING
		m_trace.becomes(tracing::BufferState::Valid, m_label);
#endif
		m_initialized = true;
		m_syncSerial = writeSerial();
	//	m_deviceDataHasChanged = false;
		}


		/*!
		 *  Copies data from host memory to device memory.
		 *
		 *  \param numElements Number of elements to copy, default value -1 = all elements.
		 *  \param copyLast Boolean flag specifying whether should copy last updated copy only (default: false).
		 *  \param blocking Whether the host data has been read when the function returns (default: true).
		 */
		template <typename T>
		void DeviceMemPointer_CL<T>::copyHostToDevice(size_t numElements, bool copyLast, bool blocking) const
		{
			waitForUpload();
			cl_int err;
			size_t sizeVec;
			if (numElements == std::numeric_limits<size_t>::max())
				sizeVec = (copyLast ? m_numElements : m_effectiveNumElements) * sizeof(T);
			else
				sizeVec = numElements*sizeof(T);

#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
			clFinish(m_device->getQueue());
#endif
			copyUpTimer.start();
#endif
			SKEPU_TRACE_COPY_BEGIN_CL(m_device)
            SKEPU_TRACE_START_EVENT(trace_handle);
			cl_event copied = nullptr;
			cl_event *event = blocking ? SKEPU_TRACE_COPY_EVENT_CL(copied) : &copied;
            
			if (copyLast)
				err = clEnqueueWriteBuffer(m_device->getQueue(), m_deviceDataPointer, blocking, 0, sizeVec, m_hostDataPointer, 0, NULL, event);
			else
				err = clEnqueueWriteBuffer(m_device->getQueue(), m_effectiveDeviceDataPointer, blocking, 0, sizeVec, m_effectiveHostDataPointer, 0, NULL, event);
			SKEPU_CL_CHECK_ERROR(err, "Error copying data to OpenCL device, size: " << sizeVec);
			if (!blocking)
			{
				m_upload = copied;
				err = clFlush(m_device->getQueue());
				SKEPU_CL_CHECK_ERROR(err, "Error flushing the queue of an OpenCL device");
#ifdef SKEPU_TRACING
				clRetainEvent(copied);   // for the timer of the transfer
				m_uploadWaited = tracing::deferredWait(m_device, "upload", this->m_container_id, this->m_label);
#endif
			}

			SKEPU_DEBUG_TEXT_LEVEL1("HOST_TO_DEVICE OpenCL, label: " << this->m_label << ", size " << sizeVec << " B (" << (sizeVec/sizeof(T)) << " elements)");
			
			SKEPU_TRACE_COPY_END_CL(trace_handle, m_device, copied)
			if (blocking)
			{
				SKEPU_TRACE_SYNC_CL(m_device, Upload, this->m_container_id, this->m_label)
			}
			SKEPU_TRACE_TRANSFER(trace_handle, this->m_container_id, this->m_label, __LINE__, (sizeVec/sizeof(T)), "host-to-device", "OpenCL", &m_trace);
#ifdef SKEPU_TRACING
			m_trace.becomes(tracing::BufferState::Valid, m_label);
#endif

#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
			clFinish(m_device->getQueue());
#endif
			copyUpTimer.stop();
#endif

			m_initialized = true;
			m_syncSerial = writeSerial();
			m_deviceDataHasChanged = false;
		}


		//! Waits until a copy to the device that did not block has read the host data.
		template <typename T>
		void DeviceMemPointer_CL<T>::waitForUpload() const
		{
			if (!m_upload)
				return;
#ifdef SKEPU_TRACING
			cl_int status = CL_COMPLETE;
			clGetEventInfo(m_upload, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr);
#endif
			const cl_int err = clWaitForEvents(1, &m_upload);
			SKEPU_CL_CHECK_ERROR(err, "Error waiting for a copy to an OpenCL device");
			clReleaseEvent(m_upload);
			m_upload = nullptr;
#ifdef SKEPU_TRACING
			if (status > CL_COMPLETE)
				m_uploadWaited();
#endif
		}


		/*!
		 *  Copies data from device memory to host memory. Only copies if data on device has been marked as changed.
		 *
		 *  \param numElements Number of elements to copy, default value -1 = all elements.
		 *  \param copyLast Boolean flag specifying whether should copy last updated copy only (default: false).
		 */
		template <typename T>
		void DeviceMemPointer_CL<T>::copyDeviceToHost(size_t numElements, bool copyLast) const
		{
			waitForUpload();   // the host is about to use the data
			if (m_deviceDataHasChanged)
			{
				cl_int err;
				size_t sizeVec;
				if (numElements == std::numeric_limits<size_t>::max())
					sizeVec = (copyLast ? m_numElements : m_effectiveNumElements) * sizeof(T);
				else
					sizeVec = numElements*sizeof(T);

#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
				clFinish(m_device->getQueue());
#endif
				copyDownTimer.start();
#endif
				SKEPU_TRACE_COPY_BEGIN_CL(m_device)
				SKEPU_TRACE_START_EVENT(trace_handle);
				[[maybe_unused]] cl_event copied = nullptr;

				if(copyLast)
					err = clEnqueueReadBuffer(m_device->getQueue(), m_deviceDataPointer, CL_TRUE, 0, sizeVec, (void*)m_hostDataPointer, 0, NULL, SKEPU_TRACE_COPY_EVENT_CL(copied));
				else
					err = clEnqueueReadBuffer(m_device->getQueue(), m_effectiveDeviceDataPointer, CL_TRUE, 0, sizeVec, (void*)m_effectiveHostDataPointer, 0, NULL, SKEPU_TRACE_COPY_EVENT_CL(copied));
				SKEPU_CL_CHECK_ERROR(err, "Error copying data from OpenCL device, size: " << sizeVec);

				SKEPU_DEBUG_TEXT_LEVEL1("DEVICE_TO_HOST OpenCL, label: " << this->m_label << ", size " << sizeVec << " B (" << (sizeVec/sizeof(T)) << " elements)");

				SKEPU_TRACE_COPY_END_CL(trace_handle, m_device, copied)
				SKEPU_TRACE_TRANSFER(trace_handle, this->m_container_id, this->m_label, __LINE__, (sizeVec/sizeof(T)), "device-to-host", "OpenCL", &m_trace);
				SKEPU_TRACE_SYNC_CL(m_device, Download, this->m_container_id, this->m_label)
#ifdef SKEPU_TRACING
				m_trace.becomes(tracing::BufferState::Valid, m_label);
#endif
#ifdef SKEPU_MEASURE_TIME_DISTRIBUTION
#ifdef SKEPU_MEASURE_ONLY_COPY
				clFinish(m_device->getQueue());
#endif
				copyDownTimer.stop();
#endif
				m_deviceDataHasChanged = false;
			}
		}

		/*!
		 *  Copies the first elements to memory of the caller without waiting, and sends the queued work to the device.
		 *
		 *  \return The event of the copy, which the caller releases.
		 */
		template <typename T>
		cl_event DeviceMemPointer_CL<T>::copyDeviceToHostLater(T *destination, size_t numElements) const
		{
			const size_t sizeVec = numElements * sizeof(T);
			SKEPU_TRACE_COPY_BEGIN_CL(m_device)
			SKEPU_TRACE_START_EVENT(trace_handle);
			cl_event copied = nullptr;

			cl_int err = clEnqueueReadBuffer(m_device->getQueue(), m_effectiveDeviceDataPointer, CL_FALSE, 0, sizeVec, destination, 0, NULL, &copied);
			SKEPU_CL_CHECK_ERROR(err, "Error copying data from OpenCL device, size: " << sizeVec);
			err = clFlush(m_device->getQueue());
			SKEPU_CL_CHECK_ERROR(err, "Error flushing the queue of an OpenCL device");

			SKEPU_DEBUG_TEXT_LEVEL1("DEVICE_TO_HOST without waiting OpenCL, label: " << this->m_label << ", size " << sizeVec << " B (" << numElements << " elements)");

#ifdef SKEPU_TRACING
			clRetainEvent(copied);   // for the timer of the transfer
#endif
			SKEPU_TRACE_COPY_END_CL(trace_handle, m_device, copied)
			SKEPU_TRACE_TRANSFER(trace_handle, this->m_container_id, this->m_label, __LINE__, numElements, "device-to-host", "OpenCL", &m_trace);
#ifdef SKEPU_TRACING
			m_trace.becomes(tracing::BufferState::Valid, m_label);
#endif
			m_deviceDataHasChanged = false;
			return copied;
		}

		/// \return OpenCL memory object representing data on the device.
		template <typename T>
		cl_mem DeviceMemPointer_CL<T>::getDeviceDataPointer() const
		{
		//	std::cout << m_deviceDataPointer << std::endl;
			return m_deviceDataPointer;
		}

		//! Marks the device data as changed.
		template <typename T>
		void DeviceMemPointer_CL<T>::changeDeviceData(bool condition)
		{
			if (condition)
			{
				SKEPU_DEBUG_TEXT_LEVEL1("CHANGE_DEVICE_DATA OpenCL");
				m_deviceDataHasChanged = true;
				m_initialized = true;
				m_changeSerial = m_syncSerial = ++writeSerial();
#ifdef SKEPU_TRACING
				m_trace.becomes(tracing::BufferState::Modified, m_label);
#endif
			}
		}

		//! Discards the device data: the next read copies from the host.
		template <typename T>
		void DeviceMemPointer_CL<T>::markInvalid()
		{
			if (m_initialized)
				SKEPU_DEBUG_TEXT_LEVEL1("INVALIDATE_DEVICE_DATA OpenCL, label: " << this->m_label);
			m_initialized = false;
			m_deviceDataHasChanged = false;   // else a flush would overwrite the host data
#ifdef SKEPU_TRACING
			m_trace.becomes(tracing::BufferState::Invalid, m_label);
#endif
		}

		// Whether an allocation of a container is out of date because another allocation of the same container, which overlaps it (a slice on
		// another device, or the whole container), has been written by a skeleton since the allocation was up to date.
		template<typename Allocations, typename T>
		bool device_copy_is_stale(const Allocations &all, const DeviceMemPointer_CL<T> *self)
		{
			for (const auto &entry : all)
			{
				const DeviceMemPointer_CL<T> *other = entry.second;
				if (other != self && other->m_changeSerial > self->m_syncSerial && other->overlaps(*self))
					return true;
			}
			return false;
		}

		template<typename T>
		DeviceMemPointer_CL<const T> *device_mem_pointer_const_cast(DeviceMemPointer_CL<T> *ptr)
		{
			return (DeviceMemPointer_CL<const T> *)(ptr);
		}

	} // end namespace backend
} // end namespace skepu

#endif // SKEPU_OPENCL

#endif // DEVICE_MEM_POINTER_CL_H
