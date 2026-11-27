/*! \file vector.h
*  \brief Contains a class declaration for the Vector container.
 */

#ifndef SCALAR_H
#define SCALAR_H

#include <functional>
#include <memory>
#include <mutex>
#include <optional>


namespace skepu
{

namespace impl
{
// A value that a device delivers after its Scalar is made. The copies of the Scalar share it.
template<typename T>
class PendingValue
{
public:
	// compute: waits for the device. on_read: runs after the first wait of the program for the value.
	PendingValue(std::function<T()> compute, std::function<void()> on_read = {})
	: m_compute{std::move(compute)}, m_on_read{std::move(on_read)} {}

	T get()
	{
		T value = this->peek();
		std::call_once(this->m_read, [this] { if (this->m_on_read) this->m_on_read(); });
		return value;
	}

	// for the tracer: waits too, but is not a read by the program
	T peek()
	{
		std::lock_guard<std::mutex> lock(this->m_mutex);
		if (!this->m_value)
		{
			this->m_value.emplace(this->m_compute());
			this->m_compute = nullptr;
		}
		return *this->m_value;
	}

private:
	std::function<T()> m_compute;
	std::function<void()> m_on_read;
	std::optional<T> m_value;
	std::mutex m_mutex;
	std::once_flag m_read;
};
}

// Whether making a scalar logs its value. A scalar derived from others (operator result) has their ids and no event.
// Yes: the value is logged as a later value of the id (blas::nrm2 of a sum).
enum class LogValue { No, Yes };

template<typename T>
class Scalar
{
public:
	using ID = UniqueIdentifier::ID;

private:
	T m_value;
	std::shared_ptr<impl::PendingValue<T>> m_pending;   // null: the value is m_value

	// waits for a pending value and makes it m_value
	void settle()
	{
		if (this->m_pending)
		{
			this->m_value = this->m_pending->get();
			this->m_pending.reset();
		}
	}

	// The value goes to the trace when the scalar is made: the result of a reduction, a norm of a sum (it has the id of the sum, and its value
	// is the later one). A scalar of several ids (a combination of scalars) has no event.
	void trace_value() const
	{
		if (this->m_ids.size() != 1)
			return;
		if (this->m_pending)
		{
			SKEPU_TRACE_SCALAR_PENDING(this->m_ids[0], [pending = this->m_pending] { return pending->peek(); });
		}
		else
		{
			SKEPU_TRACE_SCALAR_VALUE(this->m_ids[0], this->m_value);
		}
	}

public:
	std::vector<ID> m_ids;

	Scalar(T value, ID id, LogValue log = LogValue::No): m_value{value}, m_ids{id}
	{
		if (log == LogValue::Yes)
			this->trace_value();
	}

	Scalar(T value, std::vector<ID> id, LogValue log = LogValue::No): m_value{value}, m_ids{id}
	{
		if (log == LogValue::Yes)
			this->trace_value();
	}

	Scalar(T value, std::vector<ID> id1, std::vector<ID> id2): m_value{value}
	{
		this->m_ids = id1;
		this->m_ids.insert(this->m_ids.end(), id2.begin(), id2.end());
	}

public:

	Scalar(T value): m_value{value}, m_ids{UniqueIdentifier::generate()}
	{
		this->trace_value();
	}

	// The result of a device that may still be at work
	Scalar(std::shared_ptr<impl::PendingValue<T>> pending, ID id): m_value{}, m_pending{std::move(pending)}, m_ids{id}
	{
		this->trace_value();
	}

	// Waits if the value is pending
	T value() const
	{
		return this->m_pending ? this->m_pending->get() : this->m_value;
	}

	// Whether the value was pending when the Scalar was made, and the Scalar has not been changed since
	bool deferred() const
	{
		return this->m_pending != nullptr;
	}

	operator T() const
	{
		return this->value();
	}

	template<typename Raw>
	void operator+=(Raw rhs)
	{
		this->settle();
		this->m_value += rhs;
	}

	template<typename Raw>
	void operator-=(Raw rhs)
	{
		this->settle();
		this->m_value -= rhs;
	}

	template<typename Raw>
	void operator*=(Raw rhs)
	{
		this->settle();
		this->m_value *= rhs;
	}

	template<typename Raw>
	void operator/=(Raw rhs)
	{
		this->settle();
		this->m_value /= rhs;
	}


	
	template<typename Raw>
	void operator+=(Scalar<Raw> rhs)
	{
		this->settle();
		this->m_value += rhs.value();
		this->m_ids.insert(this->m_ids.end(), rhs.m_ids.begin(), rhs.m_ids.end());
	}

	template<typename Raw>
	void operator-=(Scalar<Raw> rhs)
	{
		this->settle();
		this->m_value -= rhs.value();
		this->m_ids.insert(this->m_ids.end(), rhs.m_ids.begin(), rhs.m_ids.end());
	}

	template<typename Raw>
	void operator*=(Scalar<Raw> rhs)
	{
		this->settle();
		this->m_value *= rhs.value();
		this->m_ids.insert(this->m_ids.end(), rhs.m_ids.begin(), rhs.m_ids.end());
	}

	template<typename Raw>
	void operator/=(Scalar<Raw> rhs)
	{
		this->settle();
		this->m_value /= rhs.value();
		this->m_ids.insert(this->m_ids.end(), rhs.m_ids.begin(), rhs.m_ids.end());
	}

	

//	friend std::ostream &operator<< <T>(std::ostream &, Scalar<T>);
};



// Metafunctions for handling scalars in the general case of skepu::multiple

template<typename T>
struct scalar_wrapper
{
	using type = skepu::Scalar<T>;
};

template<typename... Ts>
struct scalar_wrapper<skepu::multiple<Ts...>>
{
	using type = skepu::multiple<skepu::Scalar<Ts>...>;
};

template<typename T>
using scalar_wrapper_t = typename scalar_wrapper<T>::type;



template<typename T>
struct is_skepu_scalar: std::false_type {};

template<typename T>
struct is_skepu_scalar<skepu::Scalar<T>>: std::true_type {};



// Operator overloads

template<typename T>
Scalar<T> operator+(Scalar<T> scal)
{
	return scal;
}

template<typename T>
Scalar<T> operator-(Scalar<T> scal)
{
	return Scalar<T>(-(scal.value()), scal.m_ids);
}



template<typename T, typename Raw>
decltype(auto) operator+(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() + rhs)>(lhs_scal.value() + rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator-(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() - rhs)>(lhs_scal.value() - rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator*(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() * rhs)>(lhs_scal.value() * rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator/(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() / rhs)>(lhs_scal.value() / rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator%(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() % rhs)>(lhs_scal.value() % rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator&(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() & rhs)>(lhs_scal.value() & rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator|(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() | rhs)>(lhs_scal.value() | rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator^(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() ^ rhs)>(lhs_scal.value() ^ rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator<(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<bool>(lhs_scal.value() < rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator>(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<bool>(lhs_scal.value() > rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator==(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<bool>(lhs_scal.value() == rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator<=(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<bool>(lhs_scal.value() <= rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator>=(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<bool>(lhs_scal.value() >= rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator<<(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() << rhs)>(lhs_scal.value() << rhs, lhs_scal.m_ids);
}

template<typename T, typename Raw>
decltype(auto) operator>>(Scalar<T> lhs_scal, Raw rhs)
{
	return Scalar<decltype(lhs_scal.value() >> rhs)>(lhs_scal.value() >> rhs, lhs_scal.m_ids);
}




template<typename T, typename Raw>
Scalar<T> operator+(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs + rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator-(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs - rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator*(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs * rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator/(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs / rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator%(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs % rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator&(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs & rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator|(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs | rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator^(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs ^ rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator<(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<bool>(lhs < rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator>(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<bool>(lhs > rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator==(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<bool>(lhs == rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator<=(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<bool>(lhs <= rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<bool> operator>=(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<bool>(lhs >= rhs_scal.value(), rhs_scal.m_ids);
}

/*
template<typename T, typename Raw>
Scalar<T> operator<<(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs << rhs_scal.value(), rhs_scal.m_ids);
}

template<typename T, typename Raw>
Scalar<T> operator>>(Raw lhs, Scalar<T> rhs_scal)
{
	return Scalar<T>(lhs << rhs_scal.value(), rhs_scal.m_ids);
}
*/






template<typename T, typename U>
Scalar<T> operator+(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() + rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator-(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() - rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator*(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() * rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator/(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() / rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator%(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() % rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator&(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() & rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator|(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() | rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator^(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() ^ rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<bool> operator<(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<bool>(lhs_scal.value() < rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<bool> operator>(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<bool>(lhs_scal.value() > rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<bool> operator==(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<bool>(lhs_scal.value() == rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<bool> operator<=(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<bool>(lhs_scal.value() <= rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<bool> operator>=(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<bool>(lhs_scal.value() >= rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator<<(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() << rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}

template<typename T, typename U>
Scalar<T> operator>>(Scalar<T> lhs_scal, Scalar<U> rhs_scal)
{
	return Scalar<T>(lhs_scal.value() >> rhs_scal.value(), lhs_scal.m_ids, rhs_scal.m_ids);
}








template<typename T>
std::ostream &operator<<(std::ostream &os, Scalar<T> scalar)
{
	os << scalar.value();
	return os;
}

} // namespace skepu


#endif // SCALAR_H
