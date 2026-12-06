#include <user_type_checks.hpp>
#include <test_helper_automatic_setup.hpp>

// User types declared in different ways: global, nested and anonymous namespaces, the same name in two namespaces, typedef of an anonymous struct, class,
// default member initializers, a base class, a class template, a nested declaration, a typedef of an array.

struct GlobalS { int a; char b; };
GlobalS fill_val(GlobalS o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(GlobalS x) { return x.a + 2 * x.b; }
GlobalS comb_val(GlobalS x, GlobalS y) { GlobalS r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }

typedef struct { int a; char b; } AnonTypedef;
AnonTypedef fill_val(AnonTypedef o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(AnonTypedef x) { return x.a + 2 * x.b; }
AnonTypedef comb_val(AnonTypedef x, AnonTypedef y) { AnonTypedef r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }

typedef struct TagS { short a; float b; } AliasTag;
AliasTag fill_val(AliasTag o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(AliasTag x) { return x.a + 2 * (int)x.b; }
AliasTag comb_val(AliasTag x, AliasTag y) { AliasTag r; r.a = x.a > y.a ? x.a : y.a; r.b = x.b + y.b; return r; }

namespace outer { namespace inner {
struct Deep { char c; int i; };
Deep fill_val(Deep o, size_t i) { o.c = ut::val(i, 0); o.i = ut::val(i, 1); return o; }
int fold_val(Deep x) { return x.c + 2 * x.i; }
Deep comb_val(Deep x, Deep y) { Deep r; r.c = x.c > y.c ? x.c : y.c; r.i = x.i + y.i; return r; }
} }

namespace n1 {
struct Same { int a; char b; };
Same fill_val(Same o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(Same x) { return x.a + 2 * x.b; }
Same comb_val(Same x, Same y) { Same r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }
}
namespace n2 {
struct Same { float a; short b; };
Same fill_val(Same o, size_t i) { o.a = ut::val(i, 2); o.b = ut::val(i, 3); return o; }
int fold_val(Same x) { return (int)x.a + 2 * x.b; }
Same comb_val(Same x, Same y) { Same r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }
}

namespace {
struct InAnon { int a; char b; };
InAnon fill_val(InAnon o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(InAnon x) { return x.a + 2 * x.b; }
InAnon comb_val(InAnon x, InAnon y) { InAnon r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }
}

class ClassS { public: int a; char b; };
ClassS fill_val(ClassS o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
int fold_val(ClassS x) { return x.a + 2 * x.b; }
ClassS comb_val(ClassS x, ClassS y) { ClassS r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }

struct Base { int a; char b; };
struct Derived : Base { int c; };
Derived fill_val(Derived o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); o.c = ut::val(i, 2); return o; }
int fold_val(Derived x) { return x.a + 2 * x.b + 3 * x.c; }
Derived comb_val(Derived x, Derived y) { Derived r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; r.c = x.c + y.c; return r; }

template<typename T> struct Gen { T a; char b; };
using GenInt = Gen<int>;
using GenFloat = Gen<float>;
template<typename T> Gen<T> fill_val(Gen<T> o, size_t i) { o.a = ut::val(i, 0); o.b = ut::val(i, 1); return o; }
template<typename T> int fold_val(Gen<T> x) { return (int)x.a + 2 * x.b; }
template<typename T> Gen<T> comb_val(Gen<T> x, Gen<T> y) { Gen<T> r; r.a = x.a + y.a; r.b = x.b > y.b ? x.b : y.b; return r; }

struct Outer { struct In { char c; int i; }; In in; short s; };
Outer fill_val(Outer o, size_t i) { o.in.c = ut::val(i, 0); o.in.i = ut::val(i, 1); o.s = ut::val(i, 2); return o; }
int fold_val(Outer x) { return x.in.c + 2 * x.in.i + 3 * x.s; }
Outer comb_val(Outer x, Outer y) { Outer r; r.in.c = x.in.c > y.in.c ? x.in.c : y.in.c; r.in.i = x.in.i + y.in.i; r.s = x.s > y.s ? x.s : y.s; return r; }

typedef int IntArr4[4];
struct ArrTypedef { IntArr4 v; char c; };
ArrTypedef fill_val(ArrTypedef o, size_t i) { for (int k = 0; k < 4; ++k) o.v[k] = ut::val(i, k); o.c = ut::val(i, 4); return o; }
int fold_val(ArrTypedef x) { int s = 0; for (int k = 0; k < 4; ++k) s += (k + 1) * x.v[k]; return s + 5 * x.c; }
ArrTypedef comb_val(ArrTypedef x, ArrTypedef y) { ArrTypedef r; for (int k = 0; k < 4; ++k) r.v[k] = x.v[k] + y.v[k]; r.c = x.c > y.c ? x.c : y.c; return r; }

#define DECL_CASES(NAME, TYPE) \
TEST_CASE("user_types_decl: " NAME ": Map", "") { ut::check_map<TYPE>(); } \
TEST_CASE("user_types_decl: " NAME ": Reduce, MapReduce and Scan", "") { ut::check_reductions<TYPE>(); } \
TEST_CASE("user_types_decl: " NAME ": MapOverlap, MapPairs and a Matrix", "") { ut::check_overlap_pairs_matrix<TYPE>(); }

DECL_CASES("global", GlobalS)
DECL_CASES("typedef of an anonymous struct", AnonTypedef)
DECL_CASES("typedef with a tag", AliasTag)
DECL_CASES("nested namespaces", outer::inner::Deep)
DECL_CASES("same name, first namespace", n1::Same)
DECL_CASES("same name, second namespace", n2::Same)
DECL_CASES("anonymous namespace", InAnon)
DECL_CASES("class", ClassS)
DECL_CASES("derived", Derived)
DECL_CASES("template, int", GenInt)
DECL_CASES("template, float", GenFloat)
DECL_CASES("nested declaration", Outer)
DECL_CASES("typedef of an array member", ArrTypedef)
