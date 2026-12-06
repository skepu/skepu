#include <user_type_checks.hpp>
#include <test_helper_automatic_setup.hpp>
#include <cstdint>

// Layouts that differ from the plain member-by-member struct: alignment and packing attributes, unions, enumerations, fixed-width and
// plain integer members, an anonymous struct member, a large struct.

#define MAXC(a, b) ((a) > (b) ? (a) : (b))

struct alignas(16) Aligned16 { float x, y, z; };
Aligned16 fill_val(Aligned16 o, size_t i) { o.x = ut::val(i, 0); o.y = ut::val(i, 1); o.z = ut::val(i, 2); return o; }
int fold_val(Aligned16 x) { return (int)x.x + 2 * (int)x.y + 3 * (int)x.z; }
Aligned16 comb_val(Aligned16 x, Aligned16 y) { Aligned16 r; r.x = x.x + y.x; r.y = x.y + y.y; r.z = x.z + y.z; return r; }

struct AlignedMember { char c; alignas(8) int i; };
AlignedMember fill_val(AlignedMember o, size_t i) { o.c = ut::val(i, 0); o.i = ut::val(i, 1); return o; }
int fold_val(AlignedMember x) { return x.c + 2 * x.i; }
AlignedMember comb_val(AlignedMember x, AlignedMember y) { AlignedMember r; r.c = MAXC(x.c, y.c); r.i = x.i + y.i; return r; }

struct __attribute__((packed)) Packed { char c; int i; short s; };
Packed fill_val(Packed o, size_t i) { o.c = ut::val(i, 0); o.i = ut::val(i, 1); o.s = ut::val(i, 2); return o; }
int fold_val(Packed x) { return x.c + 2 * x.i + 3 * x.s; }
Packed comb_val(Packed x, Packed y) { Packed r; r.c = MAXC(x.c, y.c); r.i = x.i + y.i; r.s = MAXC(x.s, y.s); return r; }

struct WithUnion { int tag; union { int i; float f; } u; };
WithUnion fill_val(WithUnion o, size_t i) { o.tag = ut::val(i, 0); o.u.i = ut::val(i, 1); return o; }
int fold_val(WithUnion x) { return x.tag + 2 * x.u.i; }
WithUnion comb_val(WithUnion x, WithUnion y) { WithUnion r; r.tag = x.tag + y.tag; r.u.i = x.u.i + y.u.i; return r; }

struct AnonUnion { int tag; union { int i; float f; }; };
AnonUnion fill_val(AnonUnion o, size_t i) { o.tag = ut::val(i, 0); o.i = ut::val(i, 1); return o; }
int fold_val(AnonUnion x) { return x.tag + 2 * x.i; }
AnonUnion comb_val(AnonUnion x, AnonUnion y) { AnonUnion r; r.tag = x.tag + y.tag; r.i = x.i + y.i; return r; }

enum Color { Red = 1, Green = 2, Blue = 4 };
struct Tagged { Color col; char c; };
Tagged fill_val(Tagged o, size_t i) { o.col = (Color)(1 << (i % 3)); o.c = ut::val(i, 1); return o; }
int fold_val(Tagged x) { return (int)x.col + 2 * x.c; }
Tagged comb_val(Tagged x, Tagged y) { Tagged r; r.col = (Color)((int)x.col | (int)y.col); r.c = MAXC(x.c, y.c); return r; }

enum class Mode : unsigned char { A = 1, B = 2, C = 3 };
struct ModeS { Mode m; int n; };
ModeS fill_val(ModeS o, size_t i) { o.m = (Mode)(1 + i % 3); o.n = ut::val(i, 1); return o; }
int fold_val(ModeS x) { return (int)x.m + 2 * x.n; }
ModeS comb_val(ModeS x, ModeS y) { ModeS r; r.m = (int)x.m > (int)y.m ? x.m : y.m; r.n = x.n + y.n; return r; }

struct Fixed { int8_t a; uint16_t b; int32_t c; int64_t d; uint64_t e; };
Fixed fill_val(Fixed o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); o.c = ut::val(i, 2); o.d = ut::val(i, 3); o.e = ut::val(i, 4); return o; }
int fold_val(Fixed x) { return x.a + 2 * x.b + 3 * x.c + 4 * (int)x.d + 5 * (int)x.e; }
Fixed comb_val(Fixed x, Fixed y) { Fixed r; r.a = MAXC(x.a, y.a); r.b = MAXC(x.b, y.b); r.c = x.c + y.c; r.d = x.d + y.d; r.e = x.e + y.e; return r; }

struct Wide { long a; unsigned long b; signed char c; unsigned short d; };
Wide fill_val(Wide o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); o.c = ut::val(i, 2); o.d = ut::val(i, 3); return o; }
int fold_val(Wide x) { return (int)x.a + 2 * (int)x.b + 3 * x.c + 4 * x.d; }
Wide comb_val(Wide x, Wide y) { Wide r; r.a = x.a + y.a; r.b = x.b + y.b; r.c = MAXC(x.c, y.c); r.d = MAXC(x.d, y.d); return r; }

struct AnonStruct { struct { int x, y; } p; int z; };
AnonStruct fill_val(AnonStruct o, size_t i) { o.p.x = ut::val(i, 0); o.p.y = ut::val(i, 1); o.z = ut::val(i, 2); return o; }
int fold_val(AnonStruct x) { return x.p.x + 2 * x.p.y + 3 * x.z; }
AnonStruct comb_val(AnonStruct x, AnonStruct y) { AnonStruct r; r.p.x = x.p.x + y.p.x; r.p.y = x.p.y + y.p.y; r.z = x.z + y.z; return r; }

struct Big { float v[256]; };
Big fill_val(Big o, size_t i) { for (int k = 0; k < 256; ++k) o.v[k] = ut::val(i, k); return o; }
int fold_val(Big x) { int s = 0; for (int k = 0; k < 256; ++k) s += (k % 7 + 1) * (int)x.v[k]; return s; }
Big comb_val(Big x, Big y) { Big r; for (int k = 0; k < 256; ++k) r.v[k] = x.v[k] + y.v[k]; return r; }

#define LAYOUT_CASES(NAME, TYPE) \
TEST_CASE("user_types_layout: " NAME ": Map", "") { ut::check_map<TYPE>(); } \
TEST_CASE("user_types_layout: " NAME ": Reduce, MapReduce and Scan", "") { ut::check_reductions<TYPE>(); } \
TEST_CASE("user_types_layout: " NAME ": MapOverlap, MapPairs and a Matrix", "") { ut::check_overlap_pairs_matrix<TYPE>(); }

LAYOUT_CASES("alignas(16)", Aligned16)
LAYOUT_CASES("alignas member", AlignedMember)
LAYOUT_CASES("packed", Packed)
LAYOUT_CASES("union member", WithUnion)
LAYOUT_CASES("anonymous union member", AnonUnion)
LAYOUT_CASES("enumeration", Tagged)
LAYOUT_CASES("enum class", ModeS)
LAYOUT_CASES("fixed-width members", Fixed)
LAYOUT_CASES("long and unsigned long members", Wide)
LAYOUT_CASES("anonymous struct member", AnonStruct)
LAYOUT_CASES("1 KB", Big)
