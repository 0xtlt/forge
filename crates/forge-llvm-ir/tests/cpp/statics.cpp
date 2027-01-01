// What runs before and after `main`, guards, and thread-local variables.
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <thread>

struct Trace {
    const char *name;
    explicit Trace(const char *n) : name(n) { std::printf("+%s\n", name); }
    ~Trace() { std::printf("-%s\n", name); }
};
__attribute__((init_priority(2000))) static Trace late("second");
__attribute__((init_priority(1000))) static Trace early("first");
static Trace plain("third");
inline Trace shared_inline("inline");
static std::string text = std::string("dynamic ") + "text";
static int computed = std::atoi("41") + 1;

Trace &once(const char *n) {
    static Trace t(n);
    return t;
}
template <class T> T &of_type() {
    static T value = T(computed);
    return value;
}
int &local_array(int i) {
    static int v[4] = {computed, 2, 3, 4};
    return v[i & 3];
}

static int made = 0;
static int next() { return ++made; }
static thread_local int lazy = next();
static thread_local int constant = 7;
static thread_local std::string per_thread = "main";

static long allocated = 0;
void *operator new(std::size_t n) { allocated++; if (void *p = std::malloc(n)) return p; std::abort(); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct Item { int v = 1; ~Item() { made += 100; } };

int main() {
    std::printf("%s %d\n", text.c_str(), computed);
    std::printf("%s %s\n", once("guarded").name, once("never").name);
    of_type<int>() += 1, of_type<double>() += 0.5;
    std::printf("%d %g %d\n", of_type<int>(), of_type<double>(), local_array(0) + local_array(5));
    std::printf("%d %d %s\n", lazy, constant, per_thread.c_str());
    std::thread([] {
        constant = 8, per_thread += " other";
        std::printf("%d %d %s\n", lazy, constant, per_thread.c_str());
    }).join();
    std::printf("%d %d %s\n", lazy, constant, per_thread.c_str());
    Item *items = new Item[3];
    items[1].v = 5;
    std::printf("%d\n", items[0].v + items[1].v + items[2].v);
    delete[] items;
    alignas(Item) unsigned char room[sizeof(Item)];
    Item *placed = new (room) Item;
    placed->~Item();
    std::printf("%d %d\n", made, allocated > 0);
    std::atexit([] { std::printf("at exit\n"); });
}
