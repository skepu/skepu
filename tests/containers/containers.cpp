#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <math.h>
#include <sstream>
#include <test_helper_automatic_setup.hpp>

// ======== containers ========
namespace containers
{

// ======== containers ========

namespace containers_part
{
int test0(int a)
{
	return a + 1;
}

int test1(skepu::Index1D in, int a)
{
	return a * 2 + in.i;
}

int test2(skepu::Index2D in, int a)
{
	return a * 2 + in.row + in.col;
}

int test3(skepu::Index3D in, int a)
{
	return a * 2 + in.k;
}

int test4(skepu::Index4D in, int a)
{
	return a * 2 + in.l;
}

int test1_ver2(skepu::Index1D in, int a)
{
	return a * 2 + in.i;
}

int test2_ver2(skepu::Index2D in, int a)
{
	return a * 2 + in.row + in.col;
}

int test3_ver2(skepu::Index3D in, int a)
{
	return a * 2 + in.k;
}

int test4_ver2(skepu::Index4D in, int a)
{
	return a * 2 + in.l;
}

int redfn(int lhs, int rhs)
{
	return lhs + rhs;
}

int test_combo()
{
	return 0;
}

auto skel0 = skepu::Map(test0);
auto skel1 = skepu::Map(test1);
auto skel2 = skepu::Map(test2);
auto skel3 = skepu::Map(test3);
auto skel4 = skepu::Map(test4);

TEST_CASE("containers: containers: Container fundamentals")
{
	const size_t size{10};
	
	skepu::Vector<int> vec(size);
	skepu::Matrix<int> mat(size, size+1);
	skepu::Tensor3<int> ten3(size, size+1, size+2);
	skepu::Tensor4<int> ten4(size, size+1, size+2, size+3);
	
	CHECK(vec.size() == size);
	
	CHECK(mat.size() == size * (size + 1));
	CHECK(mat.total_rows() == size);
	CHECK(mat.total_cols() == size + 1);
	
	CHECK(ten3.size() == size * (size + 1) * (size + 2));
	CHECK(ten3.size_i() == size);
	CHECK(ten3.size_j() == size + 1);
	CHECK(ten3.size_k() == size + 2);
	
	CHECK(ten4.size() == size  * (size + 1) * (size + 2) * (size + 3));
	CHECK(ten4.size_i() == size);
	CHECK(ten4.size_j() == size + 1);
	CHECK(ten4.size_k() == size + 2);
	CHECK(ten4.size_l() == size + 3);
	
	for (size_t i = 0; i < vec.size(); ++i)
		vec(i) = i;
	
	for (size_t i = 0; i < mat.total_rows(); ++i)
		for (size_t j = 0; j < mat.total_cols(); ++j)
			mat(i, j) = i * mat.total_cols() + j;
	
	for (size_t i = 0; i < ten3.size_i(); ++i)
		for (size_t j = 0; j < ten3.size_j(); ++j)
			for (size_t k = 0; k < ten3.size_k(); ++k)
				ten3(i, j, k) = i * size*size + j * size + k;
	
	for (size_t i = 0; i < ten4.size_i(); ++i)
		for (size_t j = 0; j < ten4.size_j(); ++j)
			for (size_t k = 0; k < ten4.size_k(); ++k)
				for (size_t l = 0; l < ten4.size_l(); ++l)
					ten4(i, j, k, l) = i * size*size*size + j * size*size + k * size + l;

	auto it1 = vec.begin();
	auto in1 = it1.getIndex();
	
	auto it2 = mat.begin() + 9;
	auto in2 = it2.getIndex();
	
	auto it3 = ten3.begin() + 99;
	auto in3 = it3.getIndex();
	
	auto it4 = ten4.begin() + 999;
	auto in4 = it4.getIndex();

	CHECK(in1.i == 0);
	CHECK((in2.row == 9 / mat.total_cols() && in2.col == 9 % mat.total_cols()));
	CHECK((in3.i == 99 / (ten3.size_j() * ten3.size_k()) && in3.j == 99 / ten3.size_k() % ten3.size_j() && in3.k == 99 % ten3.size_k()));
	CHECK((in4.i == 999 / (ten4.size_j() * ten4.size_k() * ten4.size_l()) && in4.j == 999 / (ten4.size_k() * ten4.size_l()) % ten4.size_j()
		&& in4.k == 999 / ten4.size_l() % ten4.size_k() && in4.l == 999 % ten4.size_l()));

	{
		mat(size-1, size-1) = 56;

		skepu::Vector<int> vecB = vec;
		skepu::Matrix<int> matB = mat;
		skepu::Tensor3<int> ten3B = ten3;
		skepu::Tensor4<int> ten4B = ten4;
		
		CHECK(vecB.size() == vec.size());
		CHECK(matB.size() == mat.size());
		CHECK(ten3B.size() == ten3.size());
		CHECK(ten4B.size() == ten4.size());
		
		CHECK(matB(size-1, size-1) == 56);
		
		skepu::Vector<int> vecC(vec);
		skepu::Matrix<int> matC(mat);
		skepu::Tensor3<int> ten3C(ten3);
		skepu::Tensor4<int> ten4C(ten4);
		
		CHECK(vecC.size() == vec.size());
		CHECK(matC.size() == mat.size());
		CHECK(ten3C.size() == ten3.size());
		CHECK(ten4C.size() == ten4.size());

		CHECK(matC(size-1, size-1) == 56);

		skepu::Vector<int> vecD = std::move(vecB);
		skepu::Matrix<int> matD = std::move(matB);
		skepu::Tensor3<int> ten3D = std::move(ten3B);
		skepu::Tensor4<int> ten4D = std::move(ten4B);
		
		CHECK(vecD.size() == vec.size());
		CHECK(matD.size() == mat.size());
		CHECK(ten3D.size() == ten3.size());
		CHECK(ten4D.size() == ten4.size());
		
		CHECK(vecB.size() == 0);
		CHECK(matB.size() == 0);
		CHECK(ten3B.size() == 0);
		CHECK(ten4B.size() == 0);
		
		CHECK(ten4D.size_i() == size);
		
		CHECK(matD(size-1, size-1) == 56);

		skepu::Vector<int> vecE(std::move(vecC));
		skepu::Matrix<int> matE(std::move(matC));
		skepu::Tensor3<int> ten3E(std::move(ten3C));
		skepu::Tensor4<int> ten4E(std::move(ten4C));

		CHECK(vecE.size() == vec.size());
		CHECK(matE.size() == mat.size());
		CHECK(ten3E.size() == ten3.size());
		CHECK(ten4E.size() == ten4.size());
		
		CHECK(vecC.size() == 0);
		CHECK(matC.size() == 0);
		CHECK(ten3C.size() == 0);
		CHECK(ten4C.size() == 0);
		
		CHECK(matE(size-1, size-1) == 56);

		skepu::Tensor3<float> source(2,3,4);
		skepu::Vector<float> destination = std::move(source);
		CHECK(source.size() == 0);
		CHECK(destination.size() == 2*3*4);

	}

	{
		int *vecbuf = new int[size];
		int *matbuf = new int[size * size];
		int *ten3buf = new int[size * size * size];
		int *ten4buf = new int[size * size * size * size];
		
		skepu::Vector<int> vecP(vecbuf, size, skepu::no_dealloc);
		skepu::Matrix<int> matP(matbuf, size, size, skepu::no_dealloc);
		skepu::Tensor3<int> ten3P(ten3buf, size, size, size, skepu::no_dealloc);
		skepu::Tensor4<int> ten4P(ten4buf, size, size, size, size, skepu::no_dealloc);
	}

	skel0(vec, vec);
	skel0(mat, mat);
	skel0(ten3, ten3);
	skel0(ten4, ten4);
	
	skel1(vec, vec);
	skel2(mat, mat);
	skel3(ten3, ten3);
	skel4(ten4, ten4);
	
}
}

// ======== flatmap ========

namespace flatmap_part
{
auto flatmap = skepu::Map([](int e){ return e; });

TEST_CASE("containers: flatmap: Flat map")
{
	const size_t size{10};

	skepu::Matrix<int> mat(size, size, 2);
	skepu::Tensor3<int> ten3(size, size, size, "", 3);
	skepu::Tensor4<int> ten4(size, size, size, size, "", 4);
	
	skepu::Vector<int> dest_A(size*size), dest_B(size*size*size), dest_C(size*size*size*size);

	flatmap(dest_A, mat);
	flatmap(dest_B, ten3);
	flatmap(dest_C, ten4);
	
	skepu::external(skepu::read(dest_A, dest_B, dest_C), [&]
	{
		CHECK(dest_A(0) == 2);
		CHECK(dest_A(size*size-1) == 2);
		CHECK(dest_B(0) == 3);
		CHECK(dest_B(size*size*size-1) == 3);
		CHECK(dest_C(0) == 4);
		CHECK(dest_C(size*size*size*size-1) == 4);
	});
	
}
}

// ======== lifecycle ========

namespace lifecycle_part
{
TEST_CASE("containers: lifecycle: Vector lifecycle")
{
	skepu::Vector<float> v1(100);
	CHECK(v1.size() == 100);
	v1(0) = 3.142f;
	CHECK(v1(0) == 3.142f);
	CHECK_THROWS(v1.init(1));
	
	skepu::Vector<float> v2;
	CHECK(v2.size() == 0);
	v2.init(100);
	CHECK(v2.size() == 100);
	v2(0) = 3.142f;
	CHECK(v2(0) == 3.142f);
	CHECK_THROWS(v2.init(1));

	skepu::Vector<float> v3(100, 3.142f);
	CHECK(v3.size() == 100);
	CHECK(v3(0) == 3.142f);
	
	skepu::Vector<float> v4;
	CHECK(v4.size() == 0);
	v4.init(100, 3.142f);
	CHECK(v4.size() == 100);
	CHECK(v4(0) == 3.142f);
	
	skepu::Vector<float> v5(v4);
	CHECK(v5.size() == 100);
	CHECK(v5(0) == 3.142f);
	v5(0) = 2.71f;
	CHECK(v5(0) == 2.71f);
	CHECK(v4(0) == 3.142f);
	
	skepu::Vector<float> v6 = {5,4,3,2,1};
	CHECK(v6.size() == 5);
	CHECK(v6(0) == 5);
}

TEST_CASE("containers: lifecycle: Matrix lifecycle")
{
	skepu::Matrix<float> m1(100, 100);
	CHECK(m1.size() == 100 * 100);
	m1(0, 0) = 3.142f;
	CHECK(m1(0, 0) == 3.142f);
	CHECK_THROWS(m1.init(1, 1));
	
	skepu::Matrix<float> m2;
	CHECK(m2.size() == 0);
	m2.init(100, 100);
	CHECK(m2.size() == 100 * 100);
	m2(0, 0) = 3.142f;
	CHECK(m2(0, 0) == 3.142f);
	CHECK_THROWS(m2.init(1, 1));

	skepu::Matrix<float> m3(100, 100, 3.142f);
	CHECK(m3.size() == 100 * 100);
	CHECK(m3(0, 0) == 3.142f);
	
	skepu::Matrix<float> m4;
	CHECK(m4.size() == 0);
	m4.init(100, 100, 3.142f);
	CHECK(m4.size() == 100 * 100);
	CHECK(m4(0, 0) == 3.142f);
	
	skepu::Matrix<float> m5(m4);
	CHECK(m5.size() == 100 * 100);
	CHECK(m5(0, 0) == 3.142f);
	m5(0, 0) = 2.71f;
	CHECK(m5(0, 0) == 2.71f);
	CHECK(m4(0, 0) == 3.142f);
}

TEST_CASE("containers: lifecycle: Tensor3 lifecycle")
{
	skepu::Tensor3<float> t1(10, 10, 10);
	CHECK(t1.size() == 10 * 10 * 10);
	t1(0, 0, 0) = 3.142f;
	CHECK(t1(0, 0, 0) == 3.142f);
	CHECK_THROWS(t1.init(1, 1, 1));
	
	skepu::Tensor3<float> t2;
	CHECK(t2.size() == 0);
	CHECK_NOTHROW(t2.init(10, 10, 10));
	CHECK(t2.size() == 10 * 10 * 10);
	t2(0, 0, 0) = 3.142f;
	CHECK(t2(0, 0, 0) == 3.142f);
	CHECK_THROWS(t2.init(1, 1, 1));

	skepu::Tensor3<float> t3(10, 10, 10, "", 3.142f);
	CHECK(t3.size() == 10 * 10 * 10);
	CHECK(t3(0, 0, 0) == 3.142f);
	
	skepu::Tensor3<float> t4;
	CHECK(t4.size() == 0);
	t4.init(10, 10, 10, 3.142f);
	CHECK(t4.size() == 10 * 10 * 10);
	CHECK(t4(0, 0, 0) == 3.142f);
	
	skepu::Tensor3<float> t5(t4);
	CHECK(t5.size() == 10 * 10 * 10);
	CHECK(t5(0, 0, 0) == 3.142f);
	t5(0, 0, 0) = 2.71f;
	CHECK(t5(0, 0, 0) == 2.71f);
	CHECK(t4(0, 0, 0) == 3.142f);
}

TEST_CASE("containers: lifecycle: Tensor4 lifecycle")
{
	skepu::Tensor4<float> t1(10, 10, 10, 10);
	CHECK(t1.size() == 10 * 10 * 10 * 10);
	t1(0, 0, 0, 0) = 3.142f;
	CHECK(t1(0, 0, 0, 0) == 3.142f);
	CHECK_THROWS(t1.init(1, 1, 1, 1));
	
	skepu::Tensor4<float> t2;
	CHECK(t2.size() == 0);
	t2.init(10, 10, 10, 10);
	CHECK(t2.size() == 10 * 10 * 10 * 10);
	t2(0, 0, 0, 0) = 3.142f;
	CHECK(t2(0, 0, 0, 0) == 3.142f);
	CHECK_THROWS(t2.init(1, 1, 1, 1));

	skepu::Tensor4<float> t3(10, 10, 10, 10, "", 3.142f);
	CHECK(t3.size() == 10 * 10 * 10 * 10);
	CHECK(t3(0, 0, 0, 0) == 3.142f);
	
	skepu::Tensor4<float> t4;
	CHECK(t4.size() == 0);
	t4.init(10, 10, 10, 10, 3.142f);
	CHECK(t4.size() == 10 * 10 * 10 * 10);
	CHECK(t4(0, 0, 0, 0) == 3.142f);
	
	skepu::Tensor4<float> t5(t4);
	CHECK(t5.size() == 10 * 10 * 10 * 10);
	CHECK(t5(0, 0, 0, 0) == 3.142f);
	t5(0, 0, 0, 0) = 2.71f;
	CHECK(t5(0, 0, 0, 0) == 2.71f);
	CHECK(t4(0, 0, 0, 0) == 3.142f);
}

// Move construction, move assignment and std::swap exchange the memory of the containers: nothing is copied (the pointer to the
// elements is the same afterwards). A container that wraps memory it does not own keeps it: the elements are copied into it.

TEST_CASE("containers: lifecycle: Vector lifecycle: move construction, move assignment and std::swap")
{
	skepu::Vector<float> a(100, 1.f), b(50, 2.f);
	float *pa = a.getAddress(), *pb = b.getAddress();

	std::swap(a, b);
	CHECK(a.size() == 50);
	CHECK(b.size() == 100);
	CHECK(a.getAddress() == pb);
	CHECK(b.getAddress() == pa);
	CHECK(a(0) == 2.f);
	CHECK(b(99) == 1.f);

	skepu::Vector<float> c(std::move(a));
	CHECK(c.size() == 50);
	CHECK(c.getAddress() == pb);
	CHECK(c(49) == 2.f);
	CHECK(a.size() == 0);

	skepu::Vector<float> d(7, 5.f);
	d = std::move(b);
	CHECK(d.size() == 100);
	CHECK(d.getAddress() == pa);
	CHECK(d(0) == 1.f);

	// A vector that wraps memory of the program keeps it
	float buffer[10] = {};
	skepu::Vector<float> wrapper(buffer, 10, false);
	skepu::Vector<float> source(10, 4.f);
	wrapper = std::move(source);
	CHECK(wrapper.getAddress() == buffer);
	CHECK(buffer[0] == 4.f);
	CHECK(buffer[9] == 4.f);
}

TEST_CASE("containers: lifecycle: Matrix lifecycle: move construction, move assignment and std::swap")
{
	skepu::Matrix<float> a(10, 12, 1.f), b(5, 7, 2.f);
	float *pa = a.getAddress(), *pb = b.getAddress();

	std::swap(a, b);
	CHECK(a.size_i() == 5);
	CHECK(a.size_j() == 7);
	CHECK(b.size_i() == 10);
	CHECK(b.size_j() == 12);
	CHECK(a.getAddress() == pb);
	CHECK(b.getAddress() == pa);
	CHECK(a(0, 0) == 2.f);
	CHECK(b(9, 11) == 1.f);

	skepu::Matrix<float> c(std::move(a));
	CHECK(c.size_i() == 5);
	CHECK(c.size_j() == 7);
	CHECK(c.getAddress() == pb);
	CHECK(a.size() == 0);

	skepu::Matrix<float> d(3, 3, 5.f);
	d = std::move(b);
	CHECK(d.size_i() == 10);
	CHECK(d.size_j() == 12);
	CHECK(d.getAddress() == pa);
	CHECK(d(0, 0) == 1.f);

	// A matrix that wraps memory of the program keeps it
	float buffer[6] = {};
	skepu::Matrix<float> wrapper(buffer, 2, 3, false);
	skepu::Matrix<float> source(2, 3, 4.f);
	wrapper = std::move(source);
	CHECK(wrapper.getAddress() == buffer);
	CHECK(buffer[0] == 4.f);
	CHECK(buffer[5] == 4.f);
}

TEST_CASE("containers: lifecycle: Tensor3 lifecycle: move construction, move assignment and std::swap")
{
	skepu::Tensor3<float> a(4, 5, 6, "", 1.f), b(2, 3, 4, "", 2.f);
	float *pa = a.getAddress(), *pb = b.getAddress();

	std::swap(a, b);
	CHECK(a.size_i() == 2);
	CHECK(a.size_j() == 3);
	CHECK(a.size_k() == 4);
	CHECK(b.size_i() == 4);
	CHECK(b.size_j() == 5);
	CHECK(b.size_k() == 6);
	CHECK(a.getAddress() == pb);
	CHECK(b.getAddress() == pa);
	CHECK(a(1, 2, 3) == 2.f);
	CHECK(b(3, 4, 5) == 1.f);

	skepu::Tensor3<float> c(std::move(a));
	CHECK(c.size() == 2 * 3 * 4);
	CHECK(c.getAddress() == pb);
	CHECK(a.size() == 0);

	skepu::Tensor3<float> d(2, 2, 2, "", 5.f);
	d = std::move(b);
	CHECK(d.size_i() == 4);
	CHECK(d.size_k() == 6);
	CHECK(d.getAddress() == pa);
	CHECK(d(0, 0, 0) == 1.f);
}

TEST_CASE("containers: lifecycle: Tensor4 lifecycle: move construction, move assignment and std::swap")
{
	skepu::Tensor4<float> a(3, 4, 5, 6, "", 1.f), b(2, 2, 3, 4, "", 2.f);
	float *pa = a.getAddress(), *pb = b.getAddress();

	std::swap(a, b);
	CHECK(a.size_i() == 2);
	CHECK(a.size_l() == 4);
	CHECK(b.size_i() == 3);
	CHECK(b.size_l() == 6);
	CHECK(a.getAddress() == pb);
	CHECK(b.getAddress() == pa);
	CHECK(a(1, 1, 2, 3) == 2.f);
	CHECK(b(2, 3, 4, 5) == 1.f);

	skepu::Tensor4<float> c(std::move(a));
	CHECK(c.size() == 2 * 2 * 3 * 4);
	CHECK(c.getAddress() == pb);
	CHECK(a.size() == 0);

	skepu::Tensor4<float> d(2, 2, 2, 2, "", 5.f);
	d = std::move(b);
	CHECK(d.size_j() == 4);
	CHECK(d.getAddress() == pa);
	CHECK(d(0, 0, 0, 0) == 1.f);
}
}
}

// ======== print_format ========
namespace print_format
{
// The stream output of the containers and of the proxies of user functions: Type[dims]: and the elements.

namespace
{
template<typename T>
std::string text(T &&x)
{
	std::ostringstream os;
	os << x;
	return os.str();
}
}

TEST_CASE("print_format: print_format: containers")
{
	skepu::Vector<int> v{1, 2, 3};
	skepu::Matrix<int> m(2, 3, 7);
	REQUIRE(text(v) == "Vector[3]: 1 2 3 ");
	REQUIRE(text(m) == "Matrix[2×3]:\n7 7 7 \n7 7 7 \n");

	skepu::Tensor3<int> t3(1, 2, 2, "", 5);
	skepu::Tensor4<int> t4(1, 1, 1, 2, "", 5);
	REQUIRE(text(t3).rfind("Tensor3[1×2×2]:\n", 0) == 0);
	REQUIRE(text(t4).rfind("Tensor4[1×1×1×2]:\n", 0) == 0);
}

TEST_CASE("print_format: print_format: proxies of user functions")
{
	int data[6] = {0, 1, 2, 3, 4, 5};
	REQUIRE(text(skepu::Vec<int>(data, 3)) == "Vec[3]: 0 1 2 ");
	REQUIRE(text(skepu::Mat<int>{data, 2, 3}) == "Mat[2×3]:\n0 1 2 \n3 4 5 \n");
	REQUIRE(text(skepu::MatRow<int>{data + 3, 3}) == "MatRow[3]: 3 4 5 ");
	REQUIRE(text(skepu::MatCol<int>{data + 1, 2, 3}) == "MatCol[2]: 1 4 ");
	REQUIRE(text(skepu::Ten3<int>(data, 1, 2, 3)).rfind("Ten3[1×2×3]:\n", 0) == 0);
	REQUIRE(text(skepu::Ten4<int>(data, 1, 1, 2, 3)).rfind("Ten4[1×1×2×3]:\n", 0) == 0);
}
}

// ======== external ========
namespace external
{
TEST_CASE("external: External calls the supplied operator")
{
	bool operator_called{false};

	skepu::external([&]
	{
		operator_called = true;
	});

	CHECK(operator_called);
}

struct container_stub
{
	bool flushed;
	bool invalidated;

	auto inline
	flush()
	-> void
	{
		flushed = true;
	}
	
	auto inline
	invalidateDeviceData() noexcept
	-> void
	{
		invalidated = true;
	}
};

TEST_CASE("external: One container is flushed")
{
	container_stub c{false, false};

	REQUIRE_FALSE(c.flushed);
	REQUIRE_NOTHROW(
		skepu::external(
			skepu::read(c),
			[&]{}
	));
	CHECK(c.flushed);
}

TEST_CASE("external: Two containers are flushed")
{
	container_stub c1{false, false};
	container_stub c2{false, false};

	REQUIRE_FALSE(c1.flushed);
	REQUIRE_FALSE(c2.flushed);
	REQUIRE_NOTHROW(
		skepu::external(
			skepu::read(c1, c2),
			[&]{}
	));
	CHECK(c1.flushed);
	CHECK(c2.flushed);
}

TEST_CASE("external: Write only containers are not flushed")
{
	container_stub c1{false, false};
	container_stub c2{false, false};

	REQUIRE_FALSE(c1.flushed);
	REQUIRE_FALSE(c2.flushed);
	REQUIRE_NOTHROW(
		skepu::external(
			[&]{},
			skepu::write(c1, c2)
	));

	CHECK_FALSE(c1.flushed);
	CHECK_FALSE(c2.flushed);
}
}

// ======== external_chunks ========
namespace external_chunks
{
// skepu::external_chunks on one node: one call with every row. tests/mpi/external_chunks.cpp is the MPI version, where each process is
// called for its own rows.

static int g_value(size_t i, size_t j, size_t k, size_t l) { return (int)(1000 * i + 100 * j + 10 * k + l); }

TEST_CASE("external_chunks: external_chunks gives one chunk with every row, for containers of every rank")
{
	skepu::Vector<int> v(5);
	skepu::Matrix<int> m(5, 3);
	skepu::Tensor3<int> t3(5, 3, 2);
	skepu::Tensor4<int> t4(5, 3, 2, 4);

	int calls = 0;
	skepu::external_chunks("Fill", [&](skepu::Chunk1D<int> cv, skepu::Chunk2D<int> cm, skepu::Chunk3D<int> c3, skepu::Chunk4D<int> c4)
	{
		++calls;
		CHECK(cv.origin_i() == 0); CHECK(cv.size_i() == 5); CHECK(cv.size() == 5);
		CHECK(cm.origin_i() == 0); CHECK(cm.size_i() == 5); CHECK(cm.size_j() == 3); CHECK(cm.origin_j() == 0); CHECK(cm.size() == 15);
		CHECK(c3.size_i() == 5); CHECK(c3.size_j() == 3); CHECK(c3.size_k() == 2); CHECK(c3.size() == 30);
		CHECK(c4.size_i() == 5); CHECK(c4.size_j() == 3); CHECK(c4.size_k() == 2); CHECK(c4.size_l() == 4); CHECK(c4.size() == 120);
		for (size_t i = 0; i < 5; ++i)
		{
			cv[i] = g_value(i, 0, 0, 0);
			for (size_t j = 0; j < 3; ++j)
			{
				cm(i, j) = g_value(i, j, 0, 0);
				for (size_t k = 0; k < 2; ++k)
				{
					c3(i, j, k) = g_value(i, j, k, 0);
					for (size_t l = 0; l < 4; ++l)
						c4(i, j, k, l) = g_value(i, j, k, l);
				}
			}
		}
	}, skepu::write(v, m, t3, t4));
	CHECK(calls == 1);

	for (size_t i = 0; i < 5; ++i)
	{
		CHECK(v(i) == g_value(i, 0, 0, 0));
		for (size_t j = 0; j < 3; ++j)
		{
			CHECK(m(i, j) == g_value(i, j, 0, 0));
			for (size_t k = 0; k < 2; ++k)
			{
				CHECK(t3(i, j, k) == g_value(i, j, k, 0));
				for (size_t l = 0; l < 4; ++l)
					CHECK(t4(i, j, k, l) == g_value(i, j, k, l));
			}
		}
	}
}

TEST_CASE("external_chunks: The data of a chunk is dense and row-major, and what the chunk writes is what the container has")
{
	skepu::Tensor4<float> t(3, 2, 2, 2);
	skepu::external_chunks("Linear", [&](skepu::Chunk4D<float> c)
	{
		for (size_t k = 0; k < c.size(); ++k)
			c.data()[k] = (float)k;
	}, skepu::write(t));
	for (size_t i = 0; i < 3; ++i)
		for (size_t j = 0; j < 2; ++j)
			for (size_t k = 0; k < 2; ++k)
				for (size_t l = 0; l < 2; ++l)
					CHECK(t(i, j, k, l) == (float)(((i * 2 + j) * 2 + k) * 2 + l));
}

TEST_CASE("external_chunks: A read list gives const chunks, a read and a write list in one call, and containers of different ranks")
{
	skepu::Matrix<int> source(4, 3);
	skepu::Vector<int> row_sums(4);
	for (size_t i = 0; i < 4; ++i)
		for (size_t j = 0; j < 3; ++j)
			source(i, j) = (int)(10 * i + j);

	skepu::external_chunks("Row sums", skepu::read(source), [&](skepu::Chunk2D<const int> in, skepu::Chunk1D<int> out)
	{
		static_assert(std::is_const<std::remove_pointer_t<decltype(in.data())>>::value, "a chunk of a read list has const elements");
		for (size_t i = in.origin_i(); i < in.origin_i() + in.size_i(); ++i)
		{
			int sum = 0;
			for (size_t j = 0; j < in.size_j(); ++j)
				sum += in(i, j);
			out[i] = sum;
		}
	}, skepu::write(row_sums));
	for (size_t i = 0; i < 4; ++i)
		CHECK(row_sums(i) == (int)(30 * i + 3));
}

TEST_CASE("external_chunks: The container that a skeleton wrote is current for the chunk, and a skeleton sees what the chunk wrote")
{
	skepu::BackendSpec spec{"cpu"};
	skepu::setGlobalBackendSpec(spec);
	skepu::Vector<float> v(6, 1.f);
	auto twice = skepu::Map<1>([](float a) { return 2.f * a; });
	twice(v, v);

	float seen = 0;
	skepu::external_chunks("Read", skepu::read(v), [&](skepu::Chunk1D<const float> c) { seen = c[3]; });
	CHECK(seen == 2.f);

	skepu::external_chunks("Write", [&](skepu::Chunk1D<float> c) { for (size_t i = 0; i < c.size_i(); ++i) c[i] = 10.f + (float)i; }, skepu::write(v));
	twice(v, v);
	for (size_t i = 0; i < 6; ++i)
		CHECK(v(i) == 2.f * (10.f + (float)i));
}

TEST_CASE("external_chunks: The containers of a call must have the same number of rows")
{
	skepu::Vector<int> a(5);
	skepu::Matrix<int> b(4, 2);
	REQUIRE_THROWS(skepu::external_chunks("Different", [&](skepu::Chunk1D<int>, skepu::Chunk2D<int>) {}, skepu::write(a, b)));
}

TEST_CASE("external_chunks: The indices of a chunk are those of the container, and its data is the container's")
{
	skepu::Vector<int> v(4);
	skepu::external_chunks("Index", [&](skepu::Chunk1D<int> c)
	{
		CHECK(&c(2) == c.data() + 2);
		CHECK(&c[3] == c.data() + 3);
	}, skepu::write(v));
}
}
