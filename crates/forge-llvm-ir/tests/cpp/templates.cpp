// Instantiations, lambdas, static members, variable templates, overloads.
#include <cstddef>
#include <cstdio>
#include <tuple>
#include <type_traits>
#include <utility>

template <class T, int N> struct Ring {
    T items[N] = {};
    int at = 0;
    static int pushes;
    void push(T v) { items[at++ % N] = v, ++pushes; }
    T total() const { T t{}; for (const T &v : items) t += v; return t; }
};
template <class T, int N> int Ring<T, N>::pushes = 0;

template <class D> struct Countable {
    static inline int live = 0;
    Countable() { ++live; }
    Countable(const Countable &) { ++live; }
    ~Countable() { --live; }
    int twice() const { return 2 * static_cast<const D *>(this)->value(); }
};
struct Apple : Countable<Apple> { int value() const { return 21; } };
struct Pear : Countable<Pear> { int value() const { return 4; } };

template <class T> constexpr T cube = T(3) * T(3) * T(3);
template <class... T> constexpr auto sum(T... v) { return (v + ... + 0); }
template <class T> const char *kind() {
    if constexpr (std::is_integral_v<T>) return "integer";
    else if constexpr (std::is_floating_point_v<T>) return "float";
    else return "other";
}
template <std::size_t... I, class Tuple> void print(const Tuple &t, std::index_sequence<I...>) {
    (std::printf("%g ", double(std::get<I>(t))), ...);
    std::printf("\n");
}
constexpr int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

template <class F> __attribute__((noinline)) auto fold(const int *v, int n, int start, F f) {
    for (int i = 0; i < n; i++) start = f(start, v[i]);
    return start;
}
template struct Ring<unsigned, 5>; // explicit: every member is in the object

struct Big { long v[6]; };
inline Big operator+(const Big &a, const Big &b) { Big r; for (int i = 0; i < 6; i++) r.v[i] = a.v[i] + b.v[i]; return r; }
namespace { struct Hidden { int x; int get() const { return x * x; } }; }
template <class T> __attribute__((noinline)) int get(const T &t) { return t.get(); }

int main() {
    Ring<int, 4> a;
    Ring<double, 3> b;
    for (int i = 0; i < 9; i++) a.push(i), b.push(i * 0.5);
    std::printf("%d %g %d %d\n", a.total(), b.total(), Ring<int, 4>::pushes, Ring<double, 3>::pushes);
    {
        Apple x, y(x);
        Pear p;
        std::printf("%d %d %d %d\n", x.twice(), p.twice(), Apple::live, Pear::live);
    }
    std::printf("%d %d\n", Apple::live, Pear::live);
    std::printf("%d %g %d %s %s %s\n", cube<int>, cube<double>, sum(1, 2, 3, 4), kind<char>(), kind<float>(), kind<int *>());
    print(std::make_tuple(1, 2.5, 'a', 7L), std::make_index_sequence<4>{});
    static_assert(fib(15) == 610);
    int v[] = {3, 1, 4, 1, 5, 9, 2, 6}, seen = 0;
    int big = fold(v, 8, 0, [&](int x, int y) { seen++; return x > y ? x : y; });
    auto counter = [n = 10]() mutable { return n++; };
    std::printf("%d %d %d %d\n", big, seen, counter(), counter());
    Big r = Big{{1, 2, 3, 4, 5, 6}} + Big{{6, 5, 4, 3, 2, 1}};
    std::printf("%ld %ld\n", r.v[0], r.v[5]);
    std::printf("%d\n", get(Hidden{9}));
    auto generic = [](auto x, auto y) { return x * y; };
    std::printf("%d %g\n", generic(6, 7), generic(1.5, 4));
}
