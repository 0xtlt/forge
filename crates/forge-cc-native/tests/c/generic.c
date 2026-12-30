int printf(const char *, ...);
static int add(int x) { return x + 7; }
typedef int (*Callback)(int);
typedef int Row[3];
struct Item { int x; };
#define KIND(e) _Generic((e), char:1, unsigned char:2, signed char:3, int:4, \
    long:5, long long:6, unsigned long long:7, float:8, double:9, long double:10, \
    int*:11, const int*:12, volatile int*:13, int (*)[3]:14, Callback:15, \
    struct Item:16, char*:17, default:18)
_Static_assert(KIND(3LL)==6, "long long rank");
_Static_assert(KIND("text")==17, "array conversion");
_Static_assert(KIND(add)==15, "function conversion");
typedef int (*Old)();
_Static_assert(_Generic(add, Old: 1, default: 0), "default argument promotions");
_Static_assert(_Generic((int (*)(float))0, Old: 0, default: 1), "float promotes to double");
enum A { A1=-1 };
enum B { B1=-1 };
_Static_assert(_Generic((enum B)0, enum A:0, enum B:1), "distinct enumerations");
_Static_assert(_Generic((enum A)0, int:1), "enum-compatible integer");
_Static_assert(_Generic((int*)0, int *const:0, int*:1), "pointer qualifiers");
_Static_assert(KIND(1 ? (int *)0 : (const int *)0)==12, "composite qualifiers");
_Static_assert(KIND(1 ? (void *)0 : (int *)0)==11, "null pointer");
typedef double Real;
double apply(double (*)(double), int);
_Static_assert(_Generic(apply, double (*)(double(Real), int):1, default:0), "typedef parameter");
_Static_assert(_Generic(apply, double (*)(double(), int):1, default:0), "empty parameter list");
_Static_assert(_Generic(apply, double (*)(double(int), int):0, default:1), "different callback");
_Static_assert(_Generic(apply, double (*)(double (x), int):0, default:1), "grouped name");
static int n = _Generic((double)1, int: 5, double: 77);
int main(void) {
    int a=1, b=2;
    const int c=3;
    int *const ptr=&a;
    const Row r={1,2,3};
    Row table[2]={{0}};
    struct Item item={123};
    Callback fp=add;
    void *vp=&a;
    _Static_assert(_Generic(a ? fp : vp, void *:1, default:0), "function and void pointers");
    _Static_assert(_Generic(a ? vp : fp, void *:1, default:0), "void and function pointers");
    _Static_assert(KIND(a ? fp : (void *)0)==15, "null pointer preserves function type");
    volatile int v=4;
    _Generic(a++, int: b, default: a)=9;
    _Generic(add, Callback: a, default: b) += 3;
    __builtin_prefetch(&table[0][a++ & 1], 0, 2);
    printf("%d %d %d %d %d %d %d\n", a,b,n,(*add)(1),(**add)(2),(**fp)(3),
        _Generic(*add, Callback: add, default: fp)(4));
    printf("%d %d %d %d %d %d %d %d %d %d\n", KIND((char)1),KIND((unsigned char)1),
        KIND((signed char)1),KIND(c),KIND(1L),KIND(1LL),KIND(1ull),KIND(1.f),KIND(1.),KIND(*(long double *)0));
    printf("%d %d %d %d %d %d %d %d %d\n", KIND(ptr),KIND(r),KIND(&v),KIND(table),
        KIND(*fp),KIND(item),KIND("test"),KIND(&item),KIND(v));
    return a!=5 || b!=9 || n!=77 || sizeof(_Generic(0, int: table))!=sizeof(table);
}
