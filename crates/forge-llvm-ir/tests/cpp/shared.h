// What two C++ files share. Each object has a copy of all of it, and a
// program one.
#pragma once
#include <algorithm>
#include <string>
#include <vector>

template <class T> struct Box {
    T v;
    static int live;
    Box(T x) : v(std::move(x)) { ++live; }
    virtual ~Box() { --live; }
    virtual T get() const { return v; }
};
template <class T> int Box<T>::live = 0;

inline int counter() { static int n = 0; return ++n; }
inline std::string &name() { static std::string s = "guard"; return s; }
inline int plain_inline = 41;
int expensive();
inline int dynamic_inline = expensive();
template <class T> __attribute__((noinline)) T largest(T a, T b) { return a < b ? b : a; }

// Instantiated in `shared_b.cpp` only.
template <class T> struct Matrix {
    T m[4];
    Matrix(T a);
    virtual ~Matrix();
    T trace() const;
};
extern template struct Matrix<double>;

// Constructors and destructors out of line: `C1` and `C2` can be one function.
struct Base { int x; Base(int); ~Base(); };
struct Derived : Base { int y; Derived(int); ~Derived(); };
struct Top { int top = 1; virtual int f() { return top; } virtual ~Top() {} };
struct L : virtual Top { int l = 2; int f() override { return top + l; } };
struct R : virtual Top { int r = 3; int f() override { return top * r; } };
struct Diamond : L, R { int d = 4; Diamond(); ~Diamond(); int f() override; };

#ifdef __APPLE__
// (A `thread_local` one has a wrapper there that Forge does not define.)
#define TLS __thread
#else
#define TLS thread_local
#endif
extern TLS int shared_tls;
int bump_tls();
int other();
const void *address(int which);
int order(std::vector<int> &v);
