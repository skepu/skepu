#include <user_type_checks.hpp>
#include <test_helper_automatic_setup.hpp>

// User-defined POD structs as elements, uniform arguments and results of every skeleton. The types differ in member types (mixed widths, bool, enum),
// padding between and after the members, array members and nesting. Each type has make (a value from an index), fold (a weighted sum of all
// members, so a misplaced member shows) and comb (commutative and associative: sum, or maximum for the narrow members that a sum would overflow).
// The host computes the expected values with the same functions.
namespace user_types
{

// No padding
struct Pair2i { int a, b; };
Pair2i fill_val(Pair2i o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(Pair2i x) { return x.a + 2 * x.b; }
Pair2i comb_val(Pair2i x, Pair2i y) { Pair2i r; r.a = x.a + y.a; r.b = x.b + y.b; return r; }

// 3 bytes, alignment 1
struct Rgb { unsigned char r, g, b; };
Rgb fill_val(Rgb o, size_t i) { o.r = ut::val(i, 0); o.g = ut::val(i, 1); o.b = ut::val(i, 2); return o; }
int fold_val(Rgb x) { return x.r + 2 * x.g + 3 * x.b; }
Rgb comb_val(Rgb x, Rgb y) { Rgb r; r.r = x.r > y.r ? x.r : y.r; r.g = x.g > y.g ? x.g : y.g; r.b = x.b > y.b ? x.b : y.b; return r; }

// 6 bytes, alignment 2
struct Shorts3 { short a, b, c; };
Shorts3 fill_val(Shorts3 o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); o.c = ut::val(i, 2); return o; }
int fold_val(Shorts3 x) { return x.a + 2 * x.b + 3 * x.c; }
Shorts3 comb_val(Shorts3 x, Shorts3 y) { Shorts3 r; r.a = x.a + y.a; r.b = x.b + y.b; r.c = x.c + y.c; return r; }

// 12 bytes of float (a float3 of OpenCL and Metal has 16)
struct Vec3 { float x, y, z; };
Vec3 fill_val(Vec3 o, size_t i) { o.x = ut::val(i, 0); o.y = ut::val(i, 1); o.z = ut::val(i, 2); return o; }
int fold_val(Vec3 x) { return (int)x.x + 2 * (int)x.y + 3 * (int)x.z; }
Vec3 comb_val(Vec3 x, Vec3 y) { Vec3 r; r.x = x.x + y.x; r.y = x.y + y.y; r.z = x.z + y.z; return r; }

// 3 bytes of padding after the first member
struct CharInt { char c; int i; };
CharInt fill_val(CharInt o, size_t i) { o.c = ut::val(i, 0); o.i = ut::val(i, 1); return o; }
int fold_val(CharInt x) { return x.c + 2 * x.i; }
CharInt comb_val(CharInt x, CharInt y) { CharInt r; r.c = x.c > y.c ? x.c : y.c; r.i = x.i + y.i; return r; }

// padding between and after
struct IntCharInt { int a; char c; int b; };
IntCharInt fill_val(IntCharInt o, size_t i) { o.a = ut::val(i, 0); o.c = ut::val(i, 1); o.b = ut::val(i, 2); return o; }
int fold_val(IntCharInt x) { return x.a + 2 * x.c + 3 * x.b; }
IntCharInt comb_val(IntCharInt x, IntCharInt y) { IntCharInt r; r.a = x.a + y.a; r.c = x.c > y.c ? x.c : y.c; r.b = x.b + y.b; return r; }

// tail padding of 3
struct IntChar { int a; char c; };
IntChar fill_val(IntChar o, size_t i) { o.a = ut::val(i, 0); o.c = ut::val(i, 1); return o; }
int fold_val(IntChar x) { return x.a + 2 * x.c; }
IntChar comb_val(IntChar x, IntChar y) { IntChar r; r.a = x.a + y.a; r.c = x.c > y.c ? x.c : y.c; return r; }

// 64-bit member after narrower ones
struct ShortCharLong { short s; char c; long long l; };
ShortCharLong fill_val(ShortCharLong o, size_t i) { o.s = ut::val(i, 0); o.c = ut::val(i, 1); o.l = ut::val(i, 2); return o; }
int fold_val(ShortCharLong x) { return x.s + 2 * x.c + 3 * (int)x.l; }
ShortCharLong comb_val(ShortCharLong x, ShortCharLong y) { ShortCharLong r; r.s = x.s > y.s ? x.s : y.s; r.c = x.c > y.c ? x.c : y.c; r.l = x.l + y.l; return r; }

// tail padding of 7
struct LongChar { long long l; char c; };
LongChar fill_val(LongChar o, size_t i) { o.l = ut::val(i, 0); o.c = ut::val(i, 1); return o; }
int fold_val(LongChar x) { return (int)x.l + 2 * x.c; }
LongChar comb_val(LongChar x, LongChar y) { LongChar r; r.l = x.l + y.l; r.c = x.c > y.c ? x.c : y.c; return r; }

// unsigned 64-bit members
struct SizeChar { size_t n; unsigned char c; unsigned short s; };
SizeChar fill_val(SizeChar o, size_t i) { o.n = ut::val(i, 0); o.c = ut::val(i, 1); o.s = ut::val(i, 2); return o; }
int fold_val(SizeChar x) { return (int)x.n + 2 * x.c + 3 * x.s; }
SizeChar comb_val(SizeChar x, SizeChar y) { SizeChar r; r.n = x.n + y.n; r.c = x.c > y.c ? x.c : y.c; r.s = x.s > y.s ? x.s : y.s; return r; }

// bool members (1 byte on the host)
struct Flags { bool a; int n; bool b; };
Flags fill_val(Flags o, size_t i) { o.a = ut::val(i, 0) % 2 == 0; o.n = ut::val(i, 1); o.b = ut::val(i, 2) % 3 == 0; return o; }
int fold_val(Flags x) { return (x.a ? 1 : 0) + 2 * x.n + 3 * (x.b ? 1 : 0); }
Flags comb_val(Flags x, Flags y) { Flags r; r.a = x.a || y.a; r.n = x.n + y.n; r.b = x.b || y.b; return r; }

// array member
struct Floats3 { float v[3]; };
Floats3 fill_val(Floats3 o, size_t i) { for (int k = 0; k < 3; ++k) o.v[k] = ut::val(i, k); return o; }
int fold_val(Floats3 x) { int s = 0; for (int k = 0; k < 3; ++k) s += (k + 1) * (int)x.v[k]; return s; }
Floats3 comb_val(Floats3 x, Floats3 y) { Floats3 r; for (int k = 0; k < 3; ++k) r.v[k] = x.v[k] + y.v[k]; return r; }

// array of 5 chars followed by an int
struct CharArray { char name[5]; int n; };
CharArray fill_val(CharArray o, size_t i) { for (int k = 0; k < 5; ++k) o.name[k] = ut::val(i, k); o.n = ut::val(i, 5); return o; }
int fold_val(CharArray x) { int s = 0; for (int k = 0; k < 5; ++k) s += (k + 1) * x.name[k]; return s + 6 * x.n; }
CharArray comb_val(CharArray x, CharArray y) { CharArray r; for (int k = 0; k < 5; ++k) r.name[k] = x.name[k] > y.name[k] ? x.name[k] : y.name[k]; r.n = x.n + y.n; return r; }

// scalars around an array
struct Mixed { int id; float v[4]; char tag; };
Mixed fill_val(Mixed o, size_t i) { o.id = ut::val(i, 0); for (int k = 0; k < 4; ++k) o.v[k] = ut::val(i, k + 1); o.tag = ut::val(i, 5); return o; }
int fold_val(Mixed x) { int s = x.id; for (int k = 0; k < 4; ++k) s += (k + 2) * (int)x.v[k]; return s + 6 * x.tag; }
Mixed comb_val(Mixed x, Mixed y) { Mixed r; r.id = x.id + y.id; for (int k = 0; k < 4; ++k) r.v[k] = x.v[k] + y.v[k]; r.tag = x.tag > y.tag ? x.tag : y.tag; return r; }

// two-dimensional array member
struct Matrix23 { int m[2][3]; };
Matrix23 fill_val(Matrix23 o, size_t i) { for (int p = 0; p < 2; ++p) for (int q = 0; q < 3; ++q) o.m[p][q] = ut::val(i, p * 3 + q); return o; }
int fold_val(Matrix23 x) { int s = 0; for (int p = 0; p < 2; ++p) for (int q = 0; q < 3; ++q) s += (p * 3 + q + 1) * x.m[p][q]; return s; }
Matrix23 comb_val(Matrix23 x, Matrix23 y) { Matrix23 r; for (int p = 0; p < 2; ++p) for (int q = 0; q < 3; ++q) r.m[p][q] = x.m[p][q] + y.m[p][q]; return r; }

// 64 bytes
struct Ints16 { int v[16]; };
Ints16 fill_val(Ints16 o, size_t i) { for (int k = 0; k < 16; ++k) o.v[k] = ut::val(i, k); return o; }
int fold_val(Ints16 x) { int s = 0; for (int k = 0; k < 16; ++k) s += (k + 1) * x.v[k]; return s; }
Ints16 comb_val(Ints16 x, Ints16 y) { Ints16 r; for (int k = 0; k < 16; ++k) r.v[k] = x.v[k] + y.v[k]; return r; }

// struct member with padding of its own
struct Inner { char c; int i; };
struct Nested { Inner in; float x; };
Nested fill_val(Nested o, size_t i) { o.in.c = ut::val(i, 0); o.in.i = ut::val(i, 1); o.x = ut::val(i, 2); return o; }
int fold_val(Nested x) { return x.in.c + 2 * x.in.i + 3 * (int)x.x; }
Nested comb_val(Nested x, Nested y) { Nested r; r.in.c = x.in.c > y.in.c ? x.in.c : y.in.c; r.in.i = x.in.i + y.in.i; r.x = x.x + y.x; return r; }

// array of structs, then a narrower member
struct InnerArray { Inner arr[2]; short s; };
InnerArray fill_val(InnerArray o, size_t i) { for (int k = 0; k < 2; ++k) { o.arr[k].c = ut::val(i, 2 * k); o.arr[k].i = ut::val(i, 2 * k + 1); } o.s = ut::val(i, 4); return o; }
int fold_val(InnerArray x) { int s = 0; for (int k = 0; k < 2; ++k) s += (2 * k + 1) * x.arr[k].c + (2 * k + 2) * x.arr[k].i; return s + 5 * x.s; }
InnerArray comb_val(InnerArray x, InnerArray y) { InnerArray r; for (int k = 0; k < 2; ++k) { r.arr[k].c = x.arr[k].c > y.arr[k].c ? x.arr[k].c : y.arr[k].c; r.arr[k].i = x.arr[k].i + y.arr[k].i; } r.s = x.s > y.s ? x.s : y.s; return r; }

// double members
struct CharDouble { char c; double d; };
CharDouble fill_val(CharDouble o, size_t i) { o.c = ut::val(i, 0); o.d = ut::val(i, 1); return o; }
int fold_val(CharDouble x) { return x.c + 2 * (int)x.d; }
CharDouble comb_val(CharDouble x, CharDouble y) { CharDouble r; r.c = x.c > y.c ? x.c : y.c; r.d = x.d + y.d; return r; }

struct DoubleChar { double d; char c; };
DoubleChar fill_val(DoubleChar o, size_t i) { o.d = ut::val(i, 0); o.c = ut::val(i, 1); return o; }
int fold_val(DoubleChar x) { return (int)x.d + 2 * x.c; }
DoubleChar comb_val(DoubleChar x, DoubleChar y) { DoubleChar r; r.d = x.d + y.d; r.c = x.c > y.c ? x.c : y.c; return r; }


TEST_CASE("user_types: Pair2i: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Pair2i>(); }
TEST_CASE("user_types: Pair2i: Reduce, MapReduce and Scan") { ut::check_reductions<Pair2i>(); }
TEST_CASE("user_types: Pair2i: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Pair2i>(); }
TEST_CASE("user_types: Rgb: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Rgb>(); }
TEST_CASE("user_types: Rgb: Reduce, MapReduce and Scan") { ut::check_reductions<Rgb>(); }
TEST_CASE("user_types: Rgb: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Rgb>(); }
TEST_CASE("user_types: Shorts3: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Shorts3>(); }
TEST_CASE("user_types: Shorts3: Reduce, MapReduce and Scan") { ut::check_reductions<Shorts3>(); }
TEST_CASE("user_types: Shorts3: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Shorts3>(); }
TEST_CASE("user_types: Vec3: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Vec3>(); }
TEST_CASE("user_types: Vec3: Reduce, MapReduce and Scan") { ut::check_reductions<Vec3>(); }
TEST_CASE("user_types: Vec3: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Vec3>(); }
TEST_CASE("user_types: CharInt: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<CharInt>(); }
TEST_CASE("user_types: CharInt: Reduce, MapReduce and Scan") { ut::check_reductions<CharInt>(); }
TEST_CASE("user_types: CharInt: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<CharInt>(); }
TEST_CASE("user_types: IntCharInt: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<IntCharInt>(); }
TEST_CASE("user_types: IntCharInt: Reduce, MapReduce and Scan") { ut::check_reductions<IntCharInt>(); }
TEST_CASE("user_types: IntCharInt: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<IntCharInt>(); }
TEST_CASE("user_types: IntChar: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<IntChar>(); }
TEST_CASE("user_types: IntChar: Reduce, MapReduce and Scan") { ut::check_reductions<IntChar>(); }
TEST_CASE("user_types: IntChar: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<IntChar>(); }
TEST_CASE("user_types: ShortCharLong: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<ShortCharLong>(); }
TEST_CASE("user_types: ShortCharLong: Reduce, MapReduce and Scan") { ut::check_reductions<ShortCharLong>(); }
TEST_CASE("user_types: ShortCharLong: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<ShortCharLong>(); }
TEST_CASE("user_types: LongChar: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<LongChar>(); }
TEST_CASE("user_types: LongChar: Reduce, MapReduce and Scan") { ut::check_reductions<LongChar>(); }
TEST_CASE("user_types: LongChar: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<LongChar>(); }
TEST_CASE("user_types: SizeChar: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<SizeChar>(); }
TEST_CASE("user_types: SizeChar: Reduce, MapReduce and Scan") { ut::check_reductions<SizeChar>(); }
TEST_CASE("user_types: SizeChar: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<SizeChar>(); }
TEST_CASE("user_types: Flags: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Flags>(); }
TEST_CASE("user_types: Flags: Reduce, MapReduce and Scan") { ut::check_reductions<Flags>(); }
TEST_CASE("user_types: Flags: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Flags>(); }
TEST_CASE("user_types: Floats3: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Floats3>(); }
TEST_CASE("user_types: Floats3: Reduce, MapReduce and Scan") { ut::check_reductions<Floats3>(); }
TEST_CASE("user_types: Floats3: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Floats3>(); }
TEST_CASE("user_types: CharArray: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<CharArray>(); }
TEST_CASE("user_types: CharArray: Reduce, MapReduce and Scan") { ut::check_reductions<CharArray>(); }
TEST_CASE("user_types: CharArray: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<CharArray>(); }
TEST_CASE("user_types: Mixed: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Mixed>(); }
TEST_CASE("user_types: Mixed: Reduce, MapReduce and Scan") { ut::check_reductions<Mixed>(); }
TEST_CASE("user_types: Mixed: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Mixed>(); }
TEST_CASE("user_types: Matrix23: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Matrix23>(); }
TEST_CASE("user_types: Matrix23: Reduce, MapReduce and Scan") { ut::check_reductions<Matrix23>(); }
TEST_CASE("user_types: Matrix23: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Matrix23>(); }
TEST_CASE("user_types: Ints16: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Ints16>(); }
TEST_CASE("user_types: Ints16: Reduce, MapReduce and Scan") { ut::check_reductions<Ints16>(); }
TEST_CASE("user_types: Ints16: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Ints16>(); }
TEST_CASE("user_types: Nested: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<Nested>(); }
TEST_CASE("user_types: Nested: Reduce, MapReduce and Scan") { ut::check_reductions<Nested>(); }
TEST_CASE("user_types: Nested: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<Nested>(); }
TEST_CASE("user_types: InnerArray: Map, generating, consuming, with a uniform of the type, with random access") { ut::check_map<InnerArray>(); }
TEST_CASE("user_types: InnerArray: Reduce, MapReduce and Scan") { ut::check_reductions<InnerArray>(); }
TEST_CASE("user_types: InnerArray: MapOverlap, MapPairs and a Matrix") { ut::check_overlap_pairs_matrix<InnerArray>(); }
TEST_CASE("user_types: CharDouble: Map, generating, consuming, with a uniform of the type, with random access", "[fp64]") { ut::check_map<CharDouble>(); }
TEST_CASE("user_types: CharDouble: Reduce, MapReduce and Scan", "[fp64]") { ut::check_reductions<CharDouble>(); }
TEST_CASE("user_types: CharDouble: MapOverlap, MapPairs and a Matrix", "[fp64]") { ut::check_overlap_pairs_matrix<CharDouble>(); }
TEST_CASE("user_types: DoubleChar: Map, generating, consuming, with a uniform of the type, with random access", "[fp64]") { ut::check_map<DoubleChar>(); }
TEST_CASE("user_types: DoubleChar: Reduce, MapReduce and Scan", "[fp64]") { ut::check_reductions<DoubleChar>(); }
TEST_CASE("user_types: DoubleChar: MapOverlap, MapPairs and a Matrix", "[fp64]") { ut::check_overlap_pairs_matrix<DoubleChar>(); }
}
