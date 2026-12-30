// What catches what: types, bases, pointer adjustment, order of the handlers,
// rethrowing, exceptions of the runtime.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <unistd.h>

#define NOINLINE __attribute__((noinline))
#define ALWAYS __attribute__((always_inline)) inline

struct Base { virtual ~Base() {} int b = 1; virtual const char *name() const { return "Base"; } };
struct Other { virtual ~Other() {} int o = 2; virtual int other() const { return o; } };
struct Derived : Base { int d = 3; const char *name() const override { return "Derived"; } };
struct Both : Derived, Other { int x = 4; const char *name() const override { return "Both"; } int other() const override { return o * 10 + x; } };
struct Left : virtual Base { int l = 5; };
struct Right : virtual Base { int r = 6; };
struct Diamond : Left, Right { int dd = 7; const char *name() const override { return "Diamond"; } };
struct Private : private Base { int p = 8; };
struct Twice1 : Base {};
struct Twice2 : Base {};
struct Ambiguous : Twice1, Twice2 {};
enum class Color { red = 11, blue };
namespace { struct Hidden { int h; }; }

NOINLINE void fling(int k) {
    switch (k) {
    case 0: throw 42;
    case 1: throw Derived();
    case 2: throw Both();
    case 3: throw Diamond();
    case 4: throw Private();
    case 5: throw Ambiguous();
    case 6: throw Color::blue;
    case 7: throw Hidden{77};
    case 8: throw "text";
    case 9: { static Both both; throw &both; }
    case 10: throw 2.5;
    case 11: throw std::runtime_error("runtime");
    case 12: throw std::out_of_range("range");
    case 13: throw std::string("a string too long for the small buffer of any library");
    case 14: throw nullptr;
    case 15: throw 'c';
    case 16: throw 1L << 40;
    case 17: { int (*f)(const char *) = std::atoi; throw f; }
    case 18: throw Base();
    case 19: throw (const Base *)nullptr;
    default: std::puts("no exception");
    }
}

NOINLINE int first(int k) {
    try {
        fling(k);
        return 0;
    } catch (int i) {
        return i;
    } catch (const Diamond &d) {
        return 1000 + d.l + d.r + d.b + d.dd;
    } catch (Other &o) {
        return 2000 + o.other();
    } catch (Derived d) {
        return 3000 + d.d;
    } catch (Base &b) {
        std::printf("%s ", b.name());
        return 4000 + b.b;
    } catch (Other *o) {
        return o ? 5000 + o->other() : 5999;
    } catch (const void *p) {
        return 6000 + (p == nullptr);
    } catch (const std::exception &e) {
        std::printf("%s ", e.what());
        return 7000;
    } catch (Color c) {
        return 8000 + (int)c;
    } catch (Hidden &h) {
        return 9000 + h.h;
    } catch (...) {
        return -1;
    }
}

// The handlers of two functions that one becomes when the inner one is
// inlined: the inner ones first, then the outer ones.
ALWAYS int inner(int k) {
    try {
        fling(k);
        return 0;
    } catch (Derived &d) {
        return 100 + d.d;
    } catch (double f) {
        return (int)(f * 10);
    }
}
NOINLINE int outer(int k) {
    try {
        return inner(k);
    } catch (Base &b) {
        return 200 + b.b;
    } catch (int i) {
        return 300 + i;
    } catch (const char *s) {
        return 400 + (s ? s[0] : 0);
    }
}

NOINLINE int rethrow(int k) {
    try {
        try {
            fling(k);
        } catch (Base &b) {
            b.b += 50;
            throw;
        } catch (int &i) {
            i++;
            throw;
        } catch (const char *) {
            throw std::logic_error("another");
        }
    } catch (Derived &d) {
        return d.b;
    } catch (int i) {
        return i;
    } catch (std::exception &e) {
        std::printf("%s ", e.what());
        return -2;
    } catch (Base &b) {
        return -b.b;
    }
    return -3;
}

NOINLINE std::exception_ptr keep(int k) {
    try {
        fling(k);
    } catch (...) {
        return std::current_exception();
    }
    return nullptr;
}

NOINLINE const char *classify(std::exception_ptr p) {
    if (!p) return "none";
    try {
        std::rethrow_exception(p);
    } catch (const std::out_of_range &) {
        return "out_of_range";
    } catch (const std::exception &) {
        return "exception";
    } catch (const std::string &s) {
        return s.size() > 20 ? "long string" : "string";
    } catch (int) {
        return "int";
    } catch (...) {
        return "unknown";
    }
}

struct Copied {
    static int copies, alive;
    int v;
    explicit Copied(int v) : v(v) { alive++; }
    Copied(const Copied &o) : v(o.v) { copies++; alive++; }
    Copied(Copied &&o) : v(o.v) { alive++; }
    ~Copied() { alive--; }
};
int Copied::copies = 0, Copied::alive = 0;
NOINLINE void fling_copied(int v) { Copied c(v); throw c; }

NOINLINE int by_value() {
    try { fling_copied(5); } catch (Copied c) { return c.v + (Copied::alive > 0); }
    return 0;
}
NOINLINE int by_reference() {
    try { fling_copied(6); } catch (Copied &c) { return c.v; }
    return 0;
}

int global_of(int k) try {
    fling(k);
    return 1;
} catch (int i) {
    return i * 2;
}

struct Member {
    std::string name;
    explicit Member(int k) try : name((fling(k), "made")) {
    } catch (int) {
        std::puts("constructor of Member failed");
    }
};

template <class T> NOINLINE bool caught(int k) {
    try { fling(k); } catch (T) { return true; } catch (...) {}
    return false;
}

int main() {
    alarm(60);
    for (int k = 0; k <= 20; k++) std::printf("first(%d) = %d\n", k, first(k));
    for (int k = 0; k <= 20; k++) {
        int v;
        try { v = outer(k); } catch (...) { v = -100; }
        std::printf("outer(%d) = %d\n", k, v);
    }
    for (int k : {0, 1, 2, 3, 8, 11, 18, 20}) std::printf("rethrow(%d) = %d\n", k, rethrow(k));
    for (int k = 0; k <= 20; k++) {
        std::exception_ptr p = keep(k), q = p;
        p = nullptr;
        std::printf("kept(%d): %s, %s\n", k, classify(q), classify(p));
    }
    std::printf("%d %d\n", by_value(), by_reference());
    std::printf("alive %d\n", Copied::alive);
    std::printf("%d", global_of(0));
    try { global_of(1); } catch (Base &b) { std::printf(" %s\n", b.name()); }
    try { Member m(0); } catch (int i) { std::printf("Member: %d\n", i); }
    try { Member m(20); std::printf("%s\n", m.name.c_str()); } catch (...) { std::puts("unexpected"); }
    std::printf("%d%d%d%d%d\n", caught<char>(15), caught<int>(15), caught<long>(16), caught<const Both *>(9), caught<Derived *>(9));
    std::printf("%d%d%d\n", caught<std::nullptr_t>(14), caught<Base *>(14), caught<int (*)(const char *)>(17));

    Base *b = new Both, *plain = new Base;
    try {
        std::printf("%d\n", dynamic_cast<Other &>(*b).other());
        std::printf("%d\n", dynamic_cast<Other &>(*plain).other());
    } catch (const std::bad_cast &e) {
        std::puts("bad_cast");
    }
    std::printf("%d %d\n", dynamic_cast<Other *>(plain) == nullptr, dynamic_cast<Derived *>(b) == b);
    try {
        Base *none = keep(20) ? b : nullptr;
        std::printf("%d\n", typeid(*none) == typeid(Both));
    } catch (const std::bad_typeid &) {
        std::puts("bad_typeid");
    }
    delete b;
    delete plain;
    try {
        std::size_t huge = (std::size_t)-1 / 2;
        char *volatile p = new char[huge + (first(20) == 0)];
        std::printf("%p\n", (void *)p);
    } catch (const std::bad_alloc &) {
        std::puts("bad_alloc");
    }
    std::printf("uncaught %d\n", std::uncaught_exceptions());
}
