namespace skepu
{
	/*!
	 *  \brief Saves content of vector to a file.
	 *
	 *  Outputs the vector as text on one line with space between elements to the specified file.
	 *  Mainly for testing purposes.
	 *
	 *  \param filename Name of file to save to.
	 */
	template<typename T>
	void Vector<T>::save(const std::string& filename, const std::string& delimiter)
	{
		std::ofstream file(filename.c_str());
		
		if (file.is_open())
		{
			for (size_type i = 0; i < size(); ++i)
			{
				file << at(i) << delimiter;
			}
			file.close();
		}
		else
		{
			std::cout<<"Unable to open file\n";
		}
	}
	
	
	/*!
	 *  \brief Loads the vector from a file.
	 *
	 *  Reads a variable number of elements from a file. In the file, all elemets should be in ASCII
	 *  on one line with whitespace between each element. Mainly for testing purposes.
	 *
	 *  \param filename Name of file to save to.
	 *  \param numElements The number of elements to load. Default value 0 means all values.
	 */
	template<typename T>
	void Vector<T>::load(const std::string& filename, size_type numElements)
	{
		std::ifstream file(filename.c_str());

		if (file.is_open())
		{
			std::string line;
			getline (file,line);
			std::istringstream ss(line);
			T num;
			
			// Load all elements
			if (numElements == 0)
			{
				while (ss >> num)
					push_back(num);
			}
			// Load only numElements elements
			else
			{
				for (size_type i = 0; i < numElements; ++i)
				{
					ss >> num;
					push_back(num);
				}
			}
			
			file.close();
		}
		else
		{
			std::cout<<"Unable to open file\n";
		}
	}
	
///////////////////////////////////////////////
// Constructors START
///////////////////////////////////////////////

	/*!
	 *  Constructs an empty vector.
	 */
	template <typename T>
	inline Vector<T>::Vector()
	:	m_data(nullptr),
		m_valid(false),
		m_size(0),
		m_deallocEnabled(false),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor to an empty state");
	}

	template <typename T>
	inline Vector<T>::Vector(std::string label)
	:	Vector<T>{}
	{
	    this->setLabel(label);
	}
	
	/*!
	 *  The copy occurs w.r.t. elements. As copy constructor creates a new storage.
	 *
	 *  Updates vector \p c before copying.
	 */
	template <typename T>
	inline Vector<T>::Vector(const Vector& c)
	:	m_valid(true),
		m_size(c.m_size),
		m_deallocEnabled(true),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Copy constructor with " << this->m_size << " elements");
		
		this->init(this->m_size);
		SKEPU_TRACE_START_EVENT(trace_handle);
		c.updateHost();
		std::copy(c.m_data, c.m_data + this->m_size, this->m_data);
		SKEPU_TRACE_COPY(trace_handle, c.m_object_id, this->m_object_id, this->getLabel(), this->m_size);
	}
	
	
	template <typename T>
	inline Vector<T>::Vector(Vector&& move):
		m_data(nullptr),
		m_valid(false),
		m_size(0),
		m_deallocEnabled(false),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Move constructor with " << move.size() << " elements");
		this->swap(move);
	}
	
	
	template <typename T>
	inline Vector<T>::Vector(std::initializer_list<T> l)
	:	m_valid(true),
		m_size(l.size()),
		m_deallocEnabled(true),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor from initializer list with " << this->m_size << " elements");
		this->init(this->m_size);
		
		int i = 0;
		for (const T& elem : l)
			this->m_data[i++] = elem;
	}
	
	
	/**!
	 * Used to construct vector on a raw data pointer passed to it as its payload data.
	 * Useful when creating the vector object with existing raw data pointer.
	 */
	template <typename T>
	inline Vector<T>::Vector(T * const ptr, size_type size, bool deallocEnabled)
	:	m_valid(true),
		m_size (size),
		m_deallocEnabled(deallocEnabled),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor from existing pointer with " << this->m_size << " elements");
		
		if (this->m_size < 1)
			SKEPU_ERROR("The vector size must be positive.");
		
		if (!ptr)
		{
			SKEPU_ERROR("Error: The supplied pointer for initializing vector object is invalid");
			return;
		}
		
		this->m_data = ptr;
		SKEPU_TRACE_ALLOCATION(this->m_object_id, this->getLabel(), __LINE__, this->m_size, sizeof(T), skepu::tracing::type_name<T>());
	}
	
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	template <typename T>
	inline Vector<T>::Vector(size_type num)
	:	m_valid(true),
		m_size(num),
		m_deallocEnabled(true),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor with " << num << " elements");
		this->init(num);
	}

	template <typename T>
	inline Vector<T>::Vector(size_type num, std::string label)
	:	m_valid(true),
		m_size(num),
		m_deallocEnabled(true),
		m_noValidDeviceCopy(true),
		m_label(new std::string(label)),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor with label and " << num << " elements");
		this->init(num);
	}

	template <typename T>
	inline Vector<T>::Vector(size_type num, const T& val)
	:	m_valid(true),
		m_size(num),
		m_deallocEnabled(true),
		m_noValidDeviceCopy(true),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor with " << num << " elements");
		this->init(num, val);
	}

	template <typename T>
	inline Vector<T>::Vector(size_type num, std::string label, const T& val)
	:	m_valid(true),
		m_size(num),
		m_deallocEnabled(true),
		m_noValidDeviceCopy(true),
		m_label(new std::string(label)),
		m_object_id(UniqueIdentifier::generate())
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Constructor with label and " << num << " elements");
		this->init(num, val);
	}


	// Init
	
	template <typename T>
	void Vector<T>::init(size_type size)
	{
		SKEPU_DEBUG_TEXT_LEVEL1("Vector: Allocating with " << size << " elements");
		
		if (!this->m_data)
		{
			if (size < 1)
				SKEPU_ERROR("The container size must be positive.");
			this->m_size = size;
			backend::allocateHostMemory<T>(this->m_data, this->m_size);
			this->m_allocated = true;
	    this->m_deallocEnabled = true;
			this->m_valid = true;

			SKEPU_TRACE_ALLOCATION(this->getObjectID(), this->getLabel(), __LINE__, this->m_size, sizeof(T), skepu::tracing::type_name<T>());
		}
		else SKEPU_ERROR("Container is already initialized");
	}

	template <typename T>
	void Vector<T>::init(size_type size, const T& val)
	{
		this->init(size);
		if constexpr (backend::host_memory_from_calloc<T> && std::is_trivially_default_constructible_v<T>)
			if (backend::all_zero_bytes(val))
				return; // the memory is zeroed
		std::fill(this->m_data, this->m_data + m_size, val);
	}
	
///////////////////////////////////////////////
// Constructors END
///////////////////////////////////////////////

///////////////////////////////////////////////
// Destructor START
///////////////////////////////////////////////
	
	/*!
	 *  Releases all allocations made on device.
	 */
	template <typename T>
	Vector<T>::~Vector()
	{
		releaseDeviceAllocations();

		if (this->m_data && this->m_deallocEnabled)
		{
			backend::deallocateHostMemory<T>(this->m_data, this->m_allocated);
			SKEPU_TRACE_DEALLOCATION(this->getObjectID(), this->getLabel(), __LINE__, this->m_size, sizeof(T), skepu::tracing::type_name<T>());
			SKEPU_DEBUG_TEXT_LEVEL1("Vector: Destroyed with " << this->m_size << " elements");
		}
		else
	  {
	    // memory that the vector does not own: its life ends
	    if (this->m_data)
	    {
	      SKEPU_TRACE_DEALLOCATION(this->getObjectID(), this->getLabel(), __LINE__, this->m_size, sizeof(T), skepu::tracing::type_name<T>());
	    }
	    SKEPU_DEBUG_TEXT_LEVEL1("Vector: Note, did not deallocate data.");
	  }

		if (this->m_label != nullptr) delete this->m_label;
	}
	
///////////////////////////////////////////////
// Destructor END
///////////////////////////////////////////////


///////////////////////////////////////////////
// Public Helpers START
///////////////////////////////////////////////

	/*!
	 *  Updates the vector from its device allocations.
	 */
	template <typename T>
	inline void Vector<T>::updateHost(bool enable) const
	{
		if (!enable)
			return;
	
#ifdef SKEPU_METAL
		m_metal.sync();
#endif

#ifdef SKEPU_OPENCL
		updateHost_CL();
#endif

#ifdef SKEPU_CUDA
   /*! the m_valid logic is only implemented for CUDA backend. The OpenCL still uses the old memory management mechanism */
		if(m_valid) // if already up to date then no need to check...
			return;
   
		updateHost_CU();
#endif

		m_valid = true;
	}

	/*!
	 *  Whether the host copy is current. Checks the device allocations; copies nothing.
	 */
	template <typename T>
	inline bool Vector<T>::isHostValid() const
	{
#ifdef SKEPU_OPENCL
		for (const auto &memptr : this->m_deviceMemPointers_CL)
			if (memptr.second->hasNewerData())
				return false;
#endif

#ifdef SKEPU_CUDA
		if (!m_valid)
			return false;
#endif

		return true;
	}

	/*!
	 *  Invalidates (mark copies data invalid) all device data that this vector has allocated.
	 */
	template <typename T>
	inline void Vector<T>::invalidateDeviceData(bool enable) const
	{
		if (!enable)
			return;
	
#ifdef SKEPU_METAL
		m_metal.sync();
#endif

#ifdef SKEPU_OPENCL
		invalidateDeviceData_CL();
#endif

#ifdef SKEPU_CUDA
		if(m_noValidDeviceCopy)
			assert(m_valid);
   
		if(!m_noValidDeviceCopy)
		{
			invalidateDeviceData_CU();
			m_noValidDeviceCopy = true;
			m_valid = true;
		}
#endif
	}

	/*!
	 *  First updates the vector from its device allocations. Then invalidates (mark copies data invalid) the data allocated on devices.
	 */
	template <typename T>
	inline void Vector<T>::updateHostAndInvalidateDevice() const
	{
		updateHost();
		invalidateDeviceData();
	}

	/*!
	 *  Removes the data copies allocated on devices.
	 */
	template <typename T>
	inline void Vector<T>::releaseDeviceAllocations()
	{
#ifdef SKEPU_METAL
		m_metal.reset();
#endif

#ifdef SKEPU_OPENCL
		releaseDeviceAllocations_CL();
#endif

#ifdef SKEPU_CUDA
		m_valid = true;
   
		releaseDeviceAllocations_CU();
#endif
	}

	/*!
	 *  First updates the vector from its device allocations. Then removes the data copies allocated on devices.
	 */
	template <typename T>
	inline void Vector<T>::updateHostAndReleaseDeviceAllocations()
	{
		updateHost();
		releaseDeviceAllocations();
	}


///////////////////////////////////////////////
// Public Helpers END
///////////////////////////////////////////////


///////////////////////////////////////////////
// Operators START
///////////////////////////////////////////////

#ifdef SKEPU_ENABLE_DEPRECATED_OPERATOR

	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	template <typename T>
	const T& Vector<T>::operator[](const size_type index) const
	{
		updateHost();
//    updateHostAndInvalidateDevice();

		return m_data[index];
	}

#ifdef SKEPU_PRECOMPILED
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 *
	 *  Returns a proxy_elem instead of an ordinary element. The proxy_elem usually
	 *  behaves like an ordinary, but there might be exceptions.
	 */
	template <typename T>
	typename Vector<T>::proxy_elem Vector<T>::operator[](const size_type index)
	{
		return proxy_elem(*this, index);
	}
	
#else
	
	template<typename T>
	T& Vector<T>::operator[](const size_type index)
	{
		return this->m_data[index];
	}
	
#endif // SKEPU_PRECOMPILED
#endif // SKEPU_ENABLE_DEPRECATED_OPERATOR
	
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	template <typename T>
	Vector<T>& Vector<T>::operator=(const Vector<T>& other)
	{
		if (*this == other)
			return *this;
		 
		updateHostAndReleaseDeviceAllocations();
		SKEPU_TRACE_START_EVENT(trace_handle);
		other.updateHost();
		
		if (m_size < other.m_size)
		{
			// a vector that is empty, or was moved from, gets its memory here: its life starts
			const bool first = !m_data;
			if (m_data && m_deallocEnabled)
				backend::deallocateHostMemory<T>(m_data, this->m_allocated);
			
			m_size = other.m_size;
			
			backend::allocateHostMemory<T>(m_data, m_size);
			this->m_allocated = true;
			m_deallocEnabled = true;
			if (first)
			{
				SKEPU_TRACE_ALLOCATION(this->m_object_id, this->getLabel(), __LINE__, this->m_size, sizeof(T), skepu::tracing::type_name<T>());
			}
		}
		else
		{
			m_size = other.m_size;
		}
		
		std::copy(other.m_data, other.m_data + m_size, m_data);
		SKEPU_TRACE_COPY(trace_handle, other.m_object_id, this->m_object_id, this->getLabel(), m_size);
		
		return *this;
	}

///////////////////////////////////////////////
// Operators END
///////////////////////////////////////////////


///////////////////////////////////////////////
// Regular interface functions START
///////////////////////////////////////////////
	
	template <typename T>
	typename Vector<T>::iterator Vector<T>::begin()
	{
		return iterator(*this, &this->m_data[0]);
	}
	
	template <typename T>
	typename Vector<T>::iterator Vector<T>::end()
	{
		return iterator(*this, &this->m_data[this->m_size]);
	}
	
	// Returns begin() if s >= 0, else returns end() - 1
	template <typename T>
	typename Vector<T>::strided_iterator Vector<T>::stridedBegin(size_t n, int s)
	{
		return strided_iterator(*this, &this->m_data[(s < 0) ? (-n + 1) * s : 0], s);
	}
	
	template <typename T>
	typename Vector<T>::const_iterator Vector<T>::begin() const
	{
		return const_iterator(*this, &this->m_data[0]);
	}
	
	template <typename T>
	typename Vector<T>::const_iterator Vector<T>::end() const
	{
		return const_iterator(*this, &this->m_data[this->m_size]);
	}
	
	// Returns begin() if s >= 0, else returns end() - 1
	template <typename T>
	typename Vector<T>::const_strided_iterator Vector<T>::stridedBegin(size_t n, int s) const
	{
		return const_strided_iterator(*this, &this->m_data[(s < 0) ? (-n + 1) * s : 0], s);
	}
	
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	template <typename T>
	const T& Vector<T>::at(size_type loc) const
	{
		updateHost();
		return this->m_data[loc];
	}
	
#ifdef SKEPU_PRECOMPILED
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 *
	 *  Returns a \p proxy_elem instead of an ordinary element. The \p proxy_elem usually
	 *  behaves like an ordinary, but there might be exceptions.
	 */
	template <typename T>
	typename Vector<T>::proxy_elem Vector<T>::at(size_type loc)
	{
		return proxy_elem(*this, loc);
	}
	
#else
	
	template <typename T>
	T& Vector<T>::at(size_type loc)
	{
		return this->m_data[loc];
	}
	
#endif // SKEPU_PRECOMPILED

    template <typename T>
	const Scalar<T> Vector<T>::elem(size_type index SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM_INNER)
	{
	    updateHost();
		auto res = Scalar<T>(this->m_data[index]);
		SKEPU_TRACE_ELEMENT_ACCESS(res.m_ids[0], this->m_object_id, index, this->getLabel(), SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS);
		return res;
	}
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	/*!
	 *  Move assignment: the vectors exchange their memory (as with swap), so that nothing is copied. The identity of the
	 *  memory in a trace, and its label, go with it. A vector that wraps memory it does not own keeps it, as with copy
	 *  assignment: the elements are copied into the memory.
	 */
	template <typename T>
	Vector<T>& Vector<T>::operator=(Vector<T>&& other)
	{
		if (this == &other)
			return *this;
		if (this->m_data && !this->m_deallocEnabled)
			return *this = static_cast<const Vector<T>&>(other);
		this->swap(other);
		return *this;
	}

	/*!
	 *  Swaps host memory, device allocations and their validity, trace identity and label. Nothing is copied or updated: flush() a vector before
	 *  reading its memory directly.
	 */
	template <typename T>
	void Vector<T>::swap(Vector<T>& from)
	{
		std::swap(this->m_data, from.m_data);
		std::swap(this->m_allocated, from.m_allocated);
		std::swap(this->m_size, from.m_size);
		std::swap(this->m_index_origin, from.m_index_origin);
		std::swap(this->m_deallocEnabled, from.m_deallocEnabled);
		std::swap(this->m_valid, from.m_valid);
		std::swap(this->m_noValidDeviceCopy, from.m_noValidDeviceCopy);
		std::swap(this->m_nonblocking_upload, from.m_nonblocking_upload);
		std::swap(this->m_label, from.m_label);
		std::swap(this->m_object_id, from.m_object_id);

		// device allocations point into the moved host memory
#ifdef SKEPU_METAL
		this->m_metal.swap(from.m_metal);
#endif

#ifdef SKEPU_OPENCL
		std::swap(this->m_deviceMemPointers_CL, from.m_deviceMemPointers_CL);
		std::swap(this->m_deviceConstMemPointers_CL, from.m_deviceConstMemPointers_CL);
#endif

#ifdef SKEPU_CUDA
		std::swap(this->m_deviceMemPointers_CU, from.m_deviceMemPointers_CU);
		std::swap(this->m_deviceMemPointers_Modified_CU, from.m_deviceMemPointers_Modified_CU);
#endif
	}

///////////////////////////////////////////////
// Regular interface functions END
///////////////////////////////////////////////


///////////////////////////////////////////////
// Additions to interface START
///////////////////////////////////////////////

	/*!
	 *  Flushes the vector, synchronizing it with the device.
	 *
	 *  Then release all device allocations if deallocDevice is `true`.
	 */
	template <typename T>
	void Vector<T>::flush([[maybe_unused]] FlushMode mode) const
	{
#ifdef SKEPU_METAL
		// the device uses the memory of the vector, so a flush waits for the device
		this->m_metal.sync();
		if (mode == FlushMode::Dealloc)
			this->m_metal.reset();
#endif

#ifdef SKEPU_OPENCL
		this->flush_CL(mode);
#endif

#ifdef SKEPU_CUDA
		this->flush_CU(mode);
#endif
	}
	

///////////////////////////////////////////////
// Additions to interface END
///////////////////////////////////////////////


///////////////////////////////////////////////
// Comparison operators START
///////////////////////////////////////////////

	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	template <typename T>
	bool Vector<T>::operator==(const Vector<T>& c1)
	{
		c1.updateHost();
		updateHost();
		
		if (m_size != c1.m_size)
			return false;
		
		if (m_data == c1.m_data)
			return true;
		
		for (size_type i = 0; i < m_size; i++)
		{
			if (m_data[i] != c1.m_data[i])
				return false;
		}
		return true;
	}
	
	
	/*!
	 *  Please refer to the documentation of \p std::vector.
	 */
	template <typename T>
	bool Vector<T>::operator!=(const Vector<T>& c1)
	{
		c1.updateHost();
		updateHost();
		
		if (m_size != c1.m_size)
			return true;
		
		if (m_data == c1.m_data && m_size == c1.m_size)
			return false;
		
		for (size_type i = 0; i < m_size; i++)
		{
			if (m_data[i] != c1.m_data[i])
				return true;
		}
		return false;
	}
	

///////////////////////////////////////////////
// Comparison operators END
///////////////////////////////////////////////

}


#include "vector_iterator.inl"

#ifdef SKEPU_PRECOMPILED

#include "vector_proxy.inl"
#include "vector_cl.inl"
#include "vector_cu.inl"

#endif // SKEPU_PRECOMPILED
