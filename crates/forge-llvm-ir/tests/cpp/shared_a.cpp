#include "shared.h"
#include <cstdio>
#include <iostream>

static std::string prefix("pre");
static int hidden_helper() { return 1; }
namespace { struct Hello { Hello() { std::puts("start a"); } ~Hello() { std::puts("end a"); } } hello; }
int (*const pointer)(int, int) = largest<int>;

int main() {
    std::vector<int> v;
    for (int i = 0; i < 20; i++) v.push_back((i * 7919) % 23);
    std::sort(v.begin(), v.end(), [](int a, int b) { return a > b; });
    for (int x : v) std::printf("%d ", x);
    std::printf("\n%d\n", order(v));
    Box<int> b(3);
    Box<std::string> s("hello");
    std::printf("%d %s %d\n", b.get(), s.get().c_str(), Box<int>::live);
    std::printf("%d %d %d\n", counter(), other(), counter());
    name() += "!";
    std::printf("%s %s %d %d\n", prefix.c_str(), name().c_str(), dynamic_inline, hidden_helper());
    static_assert(sizeof(pointer) == sizeof(void *));
    std::printf("%d%d%d%d\n", address(0) == &plain_inline, address(1) == (void *)pointer, address(2) == &name(), address(3) == &Box<int>::live);
    Matrix<double> m(1.5);
    std::printf("%g\n", m.trace());
    Derived d(5);
    Diamond diamond;
    Top *top = &diamond;
    std::printf("%d %d %d\n", d.x, d.y, top->f());
    top = new Diamond;
    std::printf("%d\n", top->f());
    delete top;
    shared_tls += 2;
    std::printf("%d %d\n", bump_tls(), shared_tls);
    std::cout << "stream" << std::endl;
}
