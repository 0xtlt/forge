// Array loops as C++ writes them: templates over the element and the index,
// references, iterators, members and algorithms, on disjoint and on
// overlapping ranges.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

#define NOINLINE __attribute__((noinline))

template <class T, class I> NOINLINE void axpy(T *y, const T *x, const T &k, I n) {
    for (I i = 0; i < n; ++i) y[i] = k * x[i] + y[i];
}
template <class T> NOINLINE T total(const std::vector<T> &v) {
    T s = 0;
    for (T x : v) s += x;
    return s;
}
template <class T> NOINLINE int64_t dot(const std::vector<T> &a, const std::vector<T> &b) {
    int64_t s = 0;
    for (int i = 0; i < (int)a.size(); i++) s += (int64_t)a[i] * b[i];
    return s;
}
template <class It, class Out> NOINLINE void next(It first, It last, Out out) {
    for (; first != last; ++first, ++out) *out = *first + 1;
}

struct Image {
    int width, height;
    std::vector<uint8_t> bytes;
    NOINLINE void blend(const Image &other, int y) {
        for (int x = 0; x < width; x++) bytes[y * width + x] = (uint8_t)((bytes[y * width + x] + other.bytes[y * width + x] + 1) >> 1);
    }
    NOINLINE int brighter(int y, uint8_t than) const {
        int n = 0;
        for (int x = 0; x < width; x++) n += bytes[y * width + x] > than;
        return n;
    }
};

template <class T> static void show(const char *what, const std::vector<T> &v) {
    uint64_t h = 1;
    for (T x : v) h = (h ^ (uint64_t)(int64_t)x) * 0x9e3779b97f4a7c15u, h ^= h >> 29;
    std::printf("%s %zu %016llx\n", what, v.size(), (unsigned long long)h);
}

template <class T> static std::vector<T> numbers(int n, int seed) {
    std::vector<T> v(n);
    for (int i = 0; i < n; i++) v[i] = (T)((i * 37 + seed) % 251 - 100);
    return v;
}

template <class T> static void run(const char *name, int n) {
    std::printf("%s %d\n", name, n);
    auto a = numbers<T>(n, 5), b = numbers<T>(n, 11);
    axpy(a.data(), b.data(), (T)3, n);
    show("axpy", a);
    axpy(a.data(), b.data(), (T)5, a.size());
    show("axpy size_t", a);
    // The factor is an element of the array that the loop writes.
    if (n > 4) axpy(a.data(), b.data(), a[n / 2], n);
    show("axpy of itself", a);
    a = numbers<T>(n, 3);
    if (n > 8) axpy(a.data() + 1, a.data(), (T)1, n - 1), axpy(a.data(), a.data() + 3, (T)1, n - 3);
    show("axpy overlapping", a);
    a = numbers<T>(n, 7);
    std::printf("total %lld\n", (long long)total(a));
    std::printf("dot %lld\n", (long long)dot(a, b));
    next(a.begin(), a.end(), b.begin());
    if (n > 8) next(b.data(), b.data() + n - 5, b.data() + 5);
    show("next", b);
    std::transform(a.begin(), a.end(), b.begin(), b.begin(), [](T x, T y) { return (T)(x - y); });
    std::printf("%lld %d\n", (long long)std::accumulate(b.begin(), b.end(), (T)0), (int)std::count(b.begin(), b.end(), (T)0));
    if (n) std::printf("%lld %lld\n", (long long)*std::min_element(a.begin(), a.end()), (long long)*std::max_element(a.begin(), a.end()));
}

int main() {
    for (int n : { 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 1000 }) {
        run<float>("float", n);
        run<double>("double", n);
        run<int32_t>("int32_t", n);
        run<int16_t>("int16_t", n);
        Image one{ n, 3, numbers<uint8_t>(n * 3, 1) }, two{ n, 3, numbers<uint8_t>(n * 3, 77) };
        for (int y = 0; y < 3; y++) one.blend(y == 1 ? one : two, y), std::printf("%d ", one.brighter(y, 99));
        show("image", one.bytes);
    }
}
