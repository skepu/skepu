#ifdef SKEPU_OPENCL

#include <algorithm>
#include <vector>

namespace skepu
{
	/*!
	 *  \brief Update device with vector content.
	 *
	 *  Update device with a vector range. If vector does not have an allocation on the device for
	 *  the current range, create a new allocation and if specified, also copy vector data to device.
	 *  Saves newly allocated ranges to \p m_deviceMemPointers_CL so vector can keep track of where
	 *  and what it has stored on devices.
	 *
	 *  \param start Pointer to first element in range to be updated with device.
	 *  \param numElements Number of elemets in range.
	 *  \param device Pointer to the device that should be synched with.
	 *  \param copy Boolean value that tells whether to only allocate or also copy vector data to device. True copies, False only allocates.
	 */
	template <typename T>
	typename Vector<T>::device_pointer_type_cl Vector<T>::updateDevice_CL(T* start, size_type numElements, backend::Device_CL* device, bool copy)
	{
#ifdef SKEPU_CUDA
		syncCUDAbeforeOpenCL(true); // the use may write: OpenCL says it only in the copy flag
#endif
#ifdef SKEPU_METAL
		syncMetalBeforeOpenCL();
#endif
		std::pair<const void *, std::pair<const T*, size_type>> key(device->getKey(), std::pair<const T*, size_type>(start, numElements));
		auto result = m_deviceMemPointers_CL.find(key);

		if (result == m_deviceMemPointers_CL.end()) //insert new, alloc mem and copy
		{
			auto temp = new backend::DeviceMemPointer_CL<T>{start, numElements, device, this->getLabel(), SKEPU_BUFFER_OWNER(start - &m_data[0])};
#ifdef SKEPU_TRACING
			temp->m_container_id = this->getObjectID();
#endif
			if (copy)
			{
				// Make sure uptodate
				updateHost_CL();
				// Copy
				temp->copyHostToDevice(std::numeric_limits<size_t>::max(), false, this->uploadBlocks_CL());
			}
			result = m_deviceMemPointers_CL.insert(m_deviceMemPointers_CL.begin(), std::make_pair(key,temp));
		}
		// already exists, update from host if needed
		else if (copy && (!result->second->m_initialized || backend::device_copy_is_stale(m_deviceMemPointers_CL, result->second))) // space allocated but data not copied (multi-GPU), or another allocation of this container has newer data
		{
#ifdef SKEPU_TRACING
			result->second->m_label = this->getLabel();
			result->second->m_container_id = this->getObjectID();
#endif
			// Make sure uptodate
			updateHost_CL(); // FIXT IT: Only check for this copy and not for all copies.
			// Copy
			result->second->copyHostToDevice(std::numeric_limits<size_t>::max(), false, this->uploadBlocks_CL());	 // internally it will set "result->second->m_initialized = true; "
		}
		return result->second;
	}


	template <typename T>
	typename Vector<T>::device_pointer_type_cl Vector<T>::updateDevice_CL(const T* start, size_type numElements, backend::Device_CL* device, bool copy) const
{
	return const_cast<Vector<T> *>(this)->updateDevice_CL(const_cast<T *>(start), numElements, device, copy);
}


	template <typename T>
	bool Vector<T>::isVectorOnDevice_CL(backend::Device_CL* device, bool multi) const
	{
		if(!multi)
		{
			typename std::map<std::pair< const void *, std::pair< const T*, size_type > >, device_pointer_type_cl >::iterator result;
			std::pair< const void *, std::pair< const T*, size_type > > key(device->getKey(), std::pair< const T*, size_type >(&m_data[0], size()));
			result = m_deviceMemPointers_CL.find(key);
			return !(result == m_deviceMemPointers_CL.end());
		}
		return false; // handle multi case here...
	}


	/*!
	 *  \brief Flushes the vector.
	 *
	 *  First it updates the vector from all its device allocations, then it releases all allocations.
	 */
	template <typename T>
	void Vector<T>::flush_CL(FlushMode mode) const
	{
		SKEPU_DEBUG_TEXT_LEVEL3("Vector flush OpenCL\n")
		this->updateHost_CL();
		if (mode == FlushMode::Dealloc)
			this->releaseDeviceAllocations_CL();
	}


	/*!
	 *  \brief Updates the host from devices.
	 *
	 *  Updates the vector from all its device allocations.
	 */
	template <typename T>
	inline void Vector<T>::updateHost_CL() const
	{
		// in the order of the writes: where allocations overlap, the last one wins
		std::vector<device_pointer_type_cl> allocations;
		for (auto &memptr : this->m_deviceMemPointers_CL)
			allocations.push_back(memptr.second);
		std::stable_sort(allocations.begin(), allocations.end(), [](auto *a, auto *b) { return a->m_changeSerial < b->m_changeSerial; });
		for (auto *allocation : allocations)
		{
#ifdef SKEPU_TRACING
			allocation->m_label = this->getLabel();
			allocation->m_container_id = this->getObjectID();
#endif
			allocation->copyDeviceToHost();
		}
	}


	// several devices have queues of their own, which do not order their copies of the same host data
	template <typename T>
	inline bool Vector<T>::uploadBlocks_CL() const
	{
		return !this->m_nonblocking_upload || backend::Environment<int>::getInstance()->m_devices_CL.size() > 1;
	}

	/*!
	 *  \brief Invalidates the device data.
	 *
	 *  The allocations are kept.
	 */
	template <typename T>
	inline void Vector<T>::invalidateDeviceData_CL() const
	{
		SKEPU_DEBUG_TEXT_LEVEL3("Invalidate device data OpenCL (" << this->size() << " elements)");
		for (auto &memptr : this->m_deviceMemPointers_CL)
		{
#ifdef SKEPU_TRACING
			memptr.second->m_label = this->getLabel();
#endif
			memptr.second->markInvalid();
		}
		for (auto &memptr : this->m_deviceConstMemPointers_CL)
			memptr.second->markInvalid();
	}


	/*!
	 *  \brief Releases device allocations.
	 *
	 *  Releases all device allocations for this vector. The memory pointers are removed.
	 */
	template <typename T>
	inline void Vector<T>::releaseDeviceAllocations_CL() const
	{
		for (auto &memptr : this->m_deviceMemPointers_CL)
			delete memptr.second;

		m_deviceMemPointers_CL.clear();

		for (auto &memptr : this->m_deviceConstMemPointers_CL)
			delete memptr.second;

		m_deviceConstMemPointers_CL.clear();
	}

#ifdef SKEPU_CUDA
	// CUDA and OpenCL in the same program (see the class declarations). The backends do not know each other's copies; without this, the second user
	// of the vector would read stale host memory or its own old copy.
	template <typename T>
	void Vector<T>::syncCUDAbeforeOpenCL(bool mayWrite) const
	{
		if (m_noValidDeviceCopy)
			return; // CUDA has no copy
		SKEPU_DEBUG_TEXT_LEVEL1("BACKEND SWITCH CUDA -> OpenCL, label: " << this->getLabel() << ": the vector goes through the host memory"
			<< (m_valid ? ", CUDA has no changes" : ", CUDA has changes that are transferred to the host") << (mayWrite ? ", the CUDA copies are invalidated" : ""));
		if (!m_valid)
		{
			updateHost_CU(); // the transfers are traced by the CUDA device pointers
			m_valid = true;
		}
		if (mayWrite)
		{
			invalidateDeviceData_CU();
			m_noValidDeviceCopy = true;
		}
	}

	template <typename T>
	void Vector<T>::syncOpenCLbeforeCUDA(bool mayWrite) const
	{
		if (m_deviceMemPointers_CL.empty() && m_deviceConstMemPointers_CL.empty())
			return; // OpenCL has no copy
		SKEPU_DEBUG_TEXT_LEVEL1("BACKEND SWITCH OpenCL -> CUDA, label: " << this->getLabel() << ": the vector goes through the host memory"
			<< (mayWrite ? ", the OpenCL copies are invalidated" : ""));
		updateHost_CL();
		if (mayWrite)
			invalidateDeviceData_CL();
	}
#endif
}

#endif
