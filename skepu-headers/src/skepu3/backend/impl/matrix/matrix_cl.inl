/*! \file matrix_cl.inl
 *  \brief Contains the definitions of OpenCL specific member functions of the Matrix class.
 */

#ifdef SKEPU_OPENCL

namespace skepu
{
	/*!
	 *  \brief Update device with matrix content.
	 *
	 *  Update device with a Matrix range by specifying rowsize and column size. This allows to create rowwise paritions.
	 *  If Matrix does not have an allocation on the device for
	 *  the current range, create a new allocation and if specified, also copy Matrix data to device.
	 *  Saves newly allocated ranges to \p m_deviceMemPointers_CL so matrix can keep track of where
	 *  and what it has stored on devices.
	 *
	 *  \param start Pointer to first element in range to be updated with device.
	 *  \param rows Number of rows.
	 *  \param cols Number of columns.
	 *  \param device Pointer to the device that should be synched with.
	 *  \param copy Boolean value that tells whether to only allocate or also copy matrix data to device. True copies, False only allocates.
	 */
	template <typename T>
	typename Matrix<T>::device_pointer_type_cl Matrix<T>::updateDevice_CL(T* start, size_type rows, size_type cols, backend::Device_CL* device, bool copy)
	{
#ifdef SKEPU_CUDA
		syncCUDAbeforeOpenCL(true); // the use may write: OpenCL says it only in the copy flag
#endif
		SKEPU_DEBUG_TEXT_LEVEL3("Matrix updating device OpenCL\n")
		
		std::pair<const void *, std::pair<const T*, size_type>> key(device->getKey(), std::pair<const T*, size_type>(start, rows * cols));
		auto result = m_deviceMemPointers_CL.find(key);
		
		if (result == m_deviceMemPointers_CL.end()) //insert new, alloc mem and copy
		{
			auto temp = new backend::DeviceMemPointer_CL<T>(start, rows * cols, device);
#ifdef SKEPU_TRACING
			temp->m_label = this->getLabel();
			temp->m_container_id = this->getObjectID();
#endif
			if(copy)
			{
				// Make sure uptodate
				updateHost_CL();
				// Copy
				temp->copyHostToDevice();
			}
			result = m_deviceMemPointers_CL.insert(m_deviceMemPointers_CL.begin(), std::make_pair(key,temp));
		}
		else if (copy && (!result->second->m_initialized || backend::device_copy_is_stale(m_deviceMemPointers_CL, result->second))) // space allocated but data not copied (multi-GPU), or another allocation of this container has newer data
		{
#ifdef SKEPU_TRACING
			result->second->m_label = this->getLabel();
			result->second->m_container_id = this->getObjectID();
#endif
			// Make sure uptodate
			updateHost_CL(); // FIX IT: Only check for this copy and not for all copies.
			// Copy
			result->second->copyHostToDevice();	 // internally it will set "result->second->m_initialized = true; "
		}
		return result->second;
	}
	
	
	template <typename T>
	typename Matrix<T>::device_const_pointer_type_cl Matrix<T>::updateDevice_CL(const T* start, size_type rows, size_type cols, backend::Device_CL* device, bool copy) const
	{
#ifdef SKEPU_CUDA
		syncCUDAbeforeOpenCL(false);
#endif
		SKEPU_DEBUG_TEXT_LEVEL3("Matrix updating device OpenCL\n")
			
		std::pair<const void *, std::pair<const T*, size_type>> key(device->getKey(), std::pair<const T*, size_type>(start, rows * cols));
		auto result = m_deviceMemPointers_CL.find(key);
		
		if (result == this->m_deviceConstMemPointers_CL.end()) //insert new, alloc mem and copy
		{
			auto temp = new device_const_pointer_type_cl(start, rows * cols, device);
#ifdef SKEPU_TRACING
			temp->m_label = this->getLabel();
			temp->m_container_id = this->getObjectID();
#endif
			if (copy)
				temp->copyHostToDevice();
			
			result = this->m_deviceConstMemPointers_CL.insert(m_deviceMemPointers_CL.begin(), std::make_pair(key, temp));
		}
		else if (copy && !result->second->m_initialized) // we check for case when space is allocated but data was not copied, Multi-GPU case
		{
#ifdef SKEPU_TRACING
			result->second->m_label = this->getLabel();
			result->second->m_container_id = this->getObjectID();
#endif
			result->second->copyHostToDevice();	 // internally it will set "result->second->m_initialized = true; "
		}
		return result->second;
	}
	
	
	/*!
	 *  \brief Update device with matrix content.
	 *
	 *  Update device with a Matrix range by specifying rowsize only as number of rows is assumed to be 1 in this case.
	 *  Helper function, useful for scenarios where matrix need to be treated like Vector 1D.
	 *  If Matrix does not have an allocation on the device for
	 *  the current range, create a new allocation and if specified, also copy Matrix data to device.
	 *  Saves newly allocated ranges to \p m_deviceMemPointers_CL so matrix can keep track of where
	 *  and what it has stored on devices.
	 *
	 *  \param start Pointer to first element in range to be updated with device.
	 *  \param cols Number of columns.
	 *  \param device Pointer to the device that should be synched with.
	 *  \param copy Boolean value that tells whether to only allocate or also copy matrix data to device. True copies, False only allocates.
	 */
	template <typename T>
	typename Matrix<T>::device_pointer_type_cl Matrix<T>::updateDevice_CL(T* start, size_type cols, backend::Device_CL* device, bool copy)
	{
		return updateDevice_CL(start, (size_type)1, cols, device, copy);
	}
	
	template <typename T>
	typename Matrix<T>::device_const_pointer_type_cl Matrix<T>::updateDevice_CL(const T* start, size_type cols, backend::Device_CL* device, bool copy) const
	{
		return updateDevice_CL(start, (size_type)1, cols, device, copy);
	}
	
	/*!
	 *  \brief Flushes the matrix.
	 *
	 *  First it updates the matrix from all its device allocations, then it releases all allocations.
	 */
	template <typename T>
	void Matrix<T>::flush_CL(FlushMode mode)
	{
		SKEPU_DEBUG_TEXT_LEVEL3("Matrix flush OpenCL\n")
		this->updateHost_CL();
		if (mode == FlushMode::Dealloc)
			this->releaseDeviceAllocations_CL();
	}

	/*!
	*  \brief Updates the host from devices.
	*
	*  Updates the matrix from all its device allocations.
 */
template <typename T>
	inline void Matrix<T>::updateHost_CL() const
	{
		SKEPU_DEBUG_TEXT_LEVEL3("Matrix updating host OpenCL\n")

			if (!this->m_deviceMemPointers_CL.empty())
				for (auto &memptr : this->m_deviceMemPointers_CL)
				{
#ifdef SKEPU_TRACING
					memptr.second->m_label = this->getLabel();
					memptr.second->m_container_id = this->getObjectID();
#endif
					memptr.second->copyDeviceToHost();
				}
	}

	/*!
	*  \brief Invalidates the device data.
	*
	*  Invalidates the device data by releasing all allocations. This way the matrix is updated
	*  and then data must be copied back to devices if used again.
 */
template <typename T>
	inline void Matrix<T>::invalidateDeviceData_CL() const
	{
		SKEPU_DEBUG_TEXT_LEVEL3("Matrix invalidating device data OpenCL\n")

   //deallocs all device mem for matrix for now
			if (!this->m_deviceMemPointers_CL.empty() || !this->m_deviceConstMemPointers_CL.empty())
				releaseDeviceAllocations_CL();
   //Could maybe be made better by only setting a flag that data is not valid
	}

	/*!
	*  \brief Releases device allocations.
	*
	*  Releases all device allocations for this matrix. The memory pointers are removed.
 */
template <typename T>
	inline void Matrix<T>::releaseDeviceAllocations_CL() const
	{
		SKEPU_DEBUG_TEXT_LEVEL3("Matrix releasing device allocations OpenCL\n")

			for (auto &memptr : this->m_deviceMemPointers_CL)
				delete memptr.second;
   
		m_deviceMemPointers_CL.clear();

		for (auto &memptr : this->m_deviceConstMemPointers_CL)
			delete memptr.second;

		m_deviceConstMemPointers_CL.clear();
	}


#ifdef SKEPU_CUDA
	// CUDA and OpenCL in the same program (see the class declarations). The backends do not know each other's copies; without this, the second user
	// of the matrix would read stale host memory or its own old copy.
	template <typename T>
	void Matrix<T>::syncCUDAbeforeOpenCL(bool mayWrite) const
	{
		if (m_noValidDeviceCopy)
			return; // CUDA has no copy
		SKEPU_DEBUG_TEXT_LEVEL1("BACKEND SWITCH CUDA -> OpenCL, label: " << this->getLabel() << ": the matrix goes through the host memory"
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
	void Matrix<T>::syncOpenCLbeforeCUDA(bool mayWrite) const
	{
		if (m_deviceMemPointers_CL.empty() && m_deviceConstMemPointers_CL.empty())
			return; // OpenCL has no copy
		SKEPU_DEBUG_TEXT_LEVEL1("BACKEND SWITCH OpenCL -> CUDA, label: " << this->getLabel() << ": the matrix goes through the host memory"
			<< (mayWrite ? ", the OpenCL copies are released" : ""));
		updateHost_CL();
		if (mayWrite)
			releaseDeviceAllocations_CL();
	}
#endif
}

#endif
