#pragma once

#include <iostream>

namespace skepu {
namespace io {

template<typename T>
class is_skepu_ostream: std::false_type {};

template<typename T>
class is_skepu_istream: std::false_type {};


class ostream
{
public:
  static constexpr bool is_skepu_ostream = true;
  std::ostream &m_stream;

  explicit ostream(std::ostream &dest)
  : m_stream(dest) {}
};


class istream
{
public:
  static constexpr bool is_skepu_istream = true;
  std::istream &m_stream;

  explicit istream(std::istream &source)
  : m_stream(source) {}

  explicit operator bool() const { return static_cast<bool>(m_stream); }
};


template<>
class is_skepu_ostream<ostream>: std::true_type {};

template<>
class is_skepu_istream<istream>: std::true_type {};


template<typename T>
ostream &operator<<(ostream &s, T const& arg)
{
  s.m_stream << arg;
  return s;
}

template<typename C, SKEPU_REQUIRES_VALUE(is_skepu_io_container<C>)>
ostream &operator<<(ostream &s, C &arg)
{
  skepu::external("I/O", skepu::read(arg), [&]{
    s.m_stream << arg;
  });
  return s;
}

template<typename C, SKEPU_REQUIRES_VALUE(is_skepu_scalar<C>)>
ostream &operator<<(ostream &s, C &arg)
{
    SKEPU_TRACE_SCALAR_IO(arg.m_ids, "Output", __FILE__, __LINE__);
    s.m_stream << arg;
    return s;
}

// const and temporary scalars: the generic overload would win
template<typename T>
ostream &operator<<(ostream &s, Scalar<T> const& arg)
{
    SKEPU_TRACE_SCALAR_IO(arg.m_ids, "Output", __FILE__, __LINE__);
    s.m_stream << arg;
    return s;
}

template<typename T>
ostream &&operator<<(ostream &&s, T const& arg)
{
  s.m_stream << arg;
  return std::forward<ostream>(s);
}

template<typename C, SKEPU_REQUIRES_VALUE(is_skepu_io_container<C>)>
ostream &&operator<<(ostream &&s, C &arg)
{
  skepu::external("I/O", skepu::read(arg), [&]{
    s.m_stream << arg;
  });
  return std::forward<ostream>(s);
}




// Input. A value is read as a standard stream reads it. A container is read with as many white-space-separated values as it has elements, in element
// order (a matrix by rows): the host writes it, as with skepu::external, so the backends have the values afterwards. With the MPI backend the first process reads
// and all processes get the value and the state of the stream.
template<typename T, typename = std::enable_if_t<!is_skepu_io_container<T>::value>>
istream &operator>>(istream &s, T &arg)
{
#ifdef SKEPU_MPI
  mpi::read_replicated(s.m_stream, arg);
#else
  s.m_stream >> arg;
#endif
  return s;
}

template<typename C, SKEPU_REQUIRES_VALUE(is_skepu_io_container<C>)>
istream &operator>>(istream &s, C &arg)
{
  skepu::external("I/O", [&]{
    for (size_t i = 0; i < arg.size(); ++i)
      s.m_stream >> arg.data()[i];
  }, skepu::write(arg));
#ifdef SKEPU_MPI
  mpi::replicate_state(s.m_stream);
#endif
  return s;
}

// inline: one stream per program, not per translation unit
inline ostream cout{std::cout};
inline istream cin{std::cin};

}} // skepu::io
