// The order of destructors, handlers and what follows them.
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#define NOINLINE __attribute__((noinline))
#define ALWAYS __attribute__((always_inline)) inline

static int depth = 0;
static void say(const char *what, int n) { std::printf("%*s%s %d\n", depth, "", what, n); }

struct Guard {
    int n;
    explicit Guard(int n) : n(n) { say("enter", n); depth++; }
    ~Guard() { depth--; say(std::uncaught_exceptions() ? "unwind" : "leave", n); }
};

// Throws from a destructor while nothing else is in flight.
struct Thrower {
    int n;
    ~Thrower() noexcept(false) { if (n) { int m = n; n = 0; say("throw from destructor", m); throw m; } }
};

NOINLINE void maybe(int k, int at) { if (k == at) { say("throw", k); throw k; } say("pass", at); }

ALWAYS void leaf(int k) { Guard g(1); maybe(k, 1); Guard h(2); maybe(k, 2); }
ALWAYS void middle(int k) {
    Guard g(3);
    try { leaf(k); maybe(k, 3); } catch (long) { say("never", 0); }
    Guard h(4);
    maybe(k, 4);
}
NOINLINE int top(int k) {
    Guard g(5);
    try {
        middle(k);
        maybe(k, 5);
    } catch (int i) {
        Guard c(6);
        say("caught", i);
        if (i == 2) throw;
        if (i == 3) throw std::string("three");
        try { maybe(i == 4 ? 6 : 0, 6); } catch (int j) { say("nested", j); }
    }
    maybe(k, 7);
    return k;
}

// Loops leave scopes in the middle of an unwind.
NOINLINE int loop(int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        Guard g(i);
        try {
            if (i % 3 == 0) continue;
            if (i % 7 == 6) break;
            maybe(i % 2 ? i : -1, i);
            sum += i;
        } catch (int v) {
            sum += 100 * v;
            if (v == 5) return sum;
        }
    }
    return -sum;
}

// Values that change before and after each call must be the right ones in the
// handler, whatever register or slot they are in.
NOINLINE long values(int k) {
    long a = k, b = 2, c = 3;
    double d = 0.5;
    std::string s = "s";
    unsigned __int128 wide = 1;
    try {
        a += 10; maybe(k, 1);
        b *= a; d += (double)b; s += "x"; wide <<= 70; maybe(k, 2);
        c -= b; d *= 2; s += "a much longer string than the small buffer"; wide += 5; maybe(k, 3);
        a = b = c = 0;
    } catch (int) {
        return a * 1000000 + b * 1000 + c + (long)(d * 10) + (long)s.size() + (long)(wide >> 68) + (long)(wide & 7);
    }
    return (long)s.size();
}

// Inlined, the first one's handler does not match and its frame has nothing to
// destroy: the exception must still stop in it, for the destructor outside.
ALWAYS void picky(int k) { try { maybe(k, 1); } catch (long) { say("never", 0); } }
NOINLINE void outside(int k) { Guard g(8); picky(k); }
NOINLINE void outside_handler(int k) { Guard g(9); try { picky(k); } catch (double) { say("never", 1); } }

struct Array { Guard g; int k; explicit Array(int n) : g(n), k(n) { maybe(n == 13 ? 13 : 0, 13); } };
struct Counter { static int next; Array a{next++}; };
int Counter::next = 10;

struct Node { std::unique_ptr<Node> left, right; Guard g; Node(int n, int bad) : left(n > 1 ? new Node(n / 2, bad) : nullptr), right(n > 2 ? new Node(n / 2 - 1, bad) : nullptr), g(n) { maybe(bad == n ? n : 0, n); } };

// A big structure returned through memory, whose temporaries are destroyed on
// both ways out.
struct Big { std::string a, b; std::vector<int> v; };
NOINLINE Big big(int k) { Big x{"left", std::string(40, 'r'), {1, 2, 3}}; maybe(k, 1); x.v.push_back(k); return x; }
NOINLINE std::size_t combine(int j, int k) {
    auto use = [](const Big &p, const Big &q) { return p.a.size() + q.b.size() * p.v.size() + q.v.size(); };
    return use(big(j), big(k));
}

__attribute__((noreturn, noinline)) void always(int n) { Guard g(n); throw n; }
NOINLINE int no_return(int k) { Guard g(20); if (k) always(k); return 1; }

struct Small { int a; short b; bool c; };
NOINLINE Small small(int k) { maybe(k, 1); return {k, (short)(k + 1), k > 1}; }
NOINLINE bool flag(int k) { maybe(k, 1); return k & 2; }
NOINLINE unsigned char byte(int k) { maybe(k, 1); return (unsigned char)(k * 77); }
// Results with a conversion right after the call, in a function that unwinds.
NOINLINE int results(int k) {
    Guard g(30);
    Small s = small(k);
    int r = s.a + s.b * 10 + s.c * 100;
    r += flag(k) ? 1000 : 0;
    r += byte(k) * 10000;
    try { r += flag(k + 1) ? 7 : 0; } catch (...) { r = -r; }
    return r;
}

int main() {
    alarm(60);
    for (int k = 0; k <= 7; k++) {
        try { std::printf("top: %d\n", top(k)); } catch (int i) { std::printf("main: int %d\n", i); } catch (const std::string &s) { std::printf("main: %s\n", s.c_str()); }
    }
    std::printf("loop %d\n", loop(5));
    std::printf("loop %d\n", loop(20));
    for (int k = 0; k <= 4; k++) std::printf("values %ld\n", values(k));
    for (int k = 0; k <= 1; k++) for (auto f : {outside, outside_handler}) { try { f(k); } catch (int i) { std::printf("picky %d\n", i); } }
    try { Counter three[5]; } catch (int i) { std::printf("array %d\n", i); }
    try { std::vector<Array> v; for (int i = 11; i < 20; i++) v.emplace_back(i); } catch (int i) { std::printf("vector %d\n", i); }
    for (int bad : {0, 2, 4, 9}) { try { Node n(9, bad); std::puts("built"); } catch (int i) { std::printf("tree %d\n", i); } }
    for (int j = 0; j < 2; j++) for (int k = 0; k < 2; k++) { try { std::printf("combine %zu\n", combine(j, k)); } catch (int) { std::puts("combine failed"); } }
    for (int k = 0; k < 3; k++) { try { std::printf("no_return %d\n", no_return(k)); } catch (int i) { std::printf("%d\n", i); } }
    for (int k = 0; k < 5; k++) { try { std::printf("results %d\n", results(k)); } catch (int i) { std::printf("%d\n", i); } }
    try { Guard g(40); Thrower t{41}; Guard h(42); } catch (int i) { std::printf("destructor %d\n", i); }
    try { Thrower t{43}; maybe(0, 1); Thrower u{0}; } catch (int i) { std::printf("destructor %d\n", i); }
    std::function<int(int)> f = [](int x) { Guard g(50); maybe(x, 51); return x; };
    for (int x : {50, 51}) { try { std::printf("function %d\n", f(x)); } catch (int i) { std::printf("function threw %d\n", i); } }
    std::printf("depth %d\n", depth);
}
