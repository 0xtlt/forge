// Three C++ files that throw into each other, and what they share: the types
// of the exceptions, inline functions with landing pads (each object has a copy
// of their code, of their tables and of the type information), and calls back.
#pragma once
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

void note(const char *what, int n);

struct Guard {
    int n;
    explicit Guard(int n) : n(n) { note("+", n); }
    ~Guard() { note("-", n); }
};

// Type information that every file has (no key function), that one file has (a
// key function), and that each file has for itself.
struct Shared { int v; };
struct SharedChild : Shared { std::string text; SharedChild(int n, const char *t) : Shared{n}, text(t) {} };
struct Keyed { virtual ~Keyed(); virtual int value() const; int k = 1; };
struct KeyedSecond : SharedChild, Keyed { KeyedSecond(int n); int value() const override; };
template <class T> struct Wrapped { T value; };

// Inline functions that clean up, catch, and end in std::terminate.
inline int with_cleanup(int (*f)(int), int k) { Guard g(100 + k); return f(k) + 1; }
inline int with_catch(int (*f)(int), int k) {
    Guard g(200 + k);
    try { return f(k); } catch (const Shared &s) { return 1000 + s.v; } catch (Wrapped<int> &w) { return 2000 + w.value; }
}
inline int no_throw(int (*f)(int), int k) noexcept { try { return f(k); } catch (...) { return -k; } }
template <class T> __attribute__((noinline)) int only(int (*f)(int), int k) {
    try { Guard g(300 + k); return f(k); } catch (T &) { return 3000 + k; }
}
inline int counter(int (*f)(int), int k) { static int calls = 0; struct Count { ~Count() { calls++; } } count; f(k); return calls; }

int throw_a(int k);
int throw_b(int k);
int throw_c(int k);
int relay_a(int k);
int relay_b(int k);
int relay_c(int k);
const char *hidden_a(int (*f)(int), int k);
const char *hidden_b(int (*f)(int), int k);
