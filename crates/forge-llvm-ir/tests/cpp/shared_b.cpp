#include "shared.h"
#include <cstdio>

static int hidden_helper() { return 2; }
namespace { struct Hello { Hello() { std::puts("start b"); } ~Hello() { std::puts("end b"); } } hello; }

template <class T> Matrix<T>::Matrix(T a) : m{a, a + 1, a + 2, a + 3} {}
template <class T> Matrix<T>::~Matrix() { std::printf("~Matrix %g\n", double(m[0])); }
template <class T> T Matrix<T>::trace() const { return m[0] + m[3]; }
template struct Matrix<double>;

int expensive() { std::puts("once"); return 6; }
Base::Base(int v) : x(v * 2) {}
Base::~Base() { std::printf("~Base %d\n", x); }
Derived::Derived(int v) : Base(v + 1), y(v) {}
Derived::~Derived() { std::puts("~Derived"); }
Diamond::Diamond() { std::puts("Diamond"); }
Diamond::~Diamond() { std::puts("~Diamond"); }
int Diamond::f() { return L::f() * 10 + R::f() + d; }

TLS int shared_tls = 40;
int bump_tls() { return ++shared_tls; }
int other() {
    Box<int> b(1);
    name() += "?";
    return counter() * 100 + Box<int>::live * 10 + hidden_helper();
}
const void *address(int which) {
    switch (which) {
    case 0: return &plain_inline;
    case 1: return (void *)&largest<int>;
    case 2: return &name();
    default: return &Box<int>::live;
    }
}
int order(std::vector<int> &v) {
    unsigned s = 0;
    for (int x : v) s = s * 3 + x;
    std::sort(v.begin(), v.end(), [](int a, int b) { return a < b; });
    return int(s % 100000) + v[0] + largest(v[1], v[2]);
}
