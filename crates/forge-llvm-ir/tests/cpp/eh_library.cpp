// The standard library with exceptions: its own, and those that pass through
// its containers, algorithms, threads and streams.
#include <algorithm>
#include <any>
#include <atomic>
#include <cstdio>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>
#include <unistd.h>
#include <vector>

// Counts its objects, and throws when the copy number reaches a limit.
struct Item {
    static int alive, copies, limit;
    int v;
    Item(int v = 0) : v(v) { alive++; }
    Item(const Item &o) : v(o.v) { if (++copies == limit) throw std::runtime_error("copy " + std::to_string(copies)); alive++; }
    Item &operator=(const Item &o) { if (++copies == limit) throw std::runtime_error("assignment " + std::to_string(copies)); v = o.v; return *this; }
    ~Item() { alive--; }
    bool operator<(const Item &o) const { return v < o.v; }
};
int Item::alive = 0, Item::copies = 0, Item::limit = -1;

template <class F> void attempt(const char *name, F f) {
    try {
        f();
        std::printf("%s: done", name);
    } catch (const std::exception &e) {
        std::string what = e.what();
        // (The libraries do not agree on every text.)
        std::printf("%s: %s", name, what.find("copy") == 0 || what.find("assignment") == 0 || what.find("mine") == 0 ? what.c_str() : "library exception");
    } catch (int i) {
        std::printf("%s: int %d", name, i);
    } catch (...) {
        std::printf("%s: unknown", name);
    }
    std::printf(" (alive %d)\n", Item::alive);
}

template <class F> void limits(const char *name, int n, F f) {
    for (int limit = 1; limit <= n; limit++) {
        Item::copies = 0;
        Item::limit = limit;
        attempt(name, f);
    }
    Item::limit = -1;
}

struct Visitor {
    std::string operator()(int i) const { if (i == 3) throw std::logic_error("mine: three"); return "int " + std::to_string(i); }
    std::string operator()(const std::string &s) const { return "string " + s; }
    std::string operator()(double d) const { return "double " + std::to_string((int)(d * 100)); }
};

struct Parser {
    const std::string &text;
    std::size_t at = 0;
    long expr() { long v = term(); while (at < text.size() && (text[at] == '+' || text[at] == '-')) { char c = text[at++]; long w = term(); v = c == '+' ? v + w : v - w; } return v; }
    long term() { long v = atom(); while (at < text.size() && (text[at] == '*' || text[at] == '/')) { char c = text[at++]; long w = atom(); if (c == '/' && w == 0) throw std::domain_error("mine: division by zero"); v = c == '*' ? v * w : v / w; } return v; }
    long atom() {
        if (at < text.size() && text[at] == '(') { at++; long v = expr(); if (at >= text.size() || text[at] != ')') throw std::invalid_argument("mine: expected ) at " + std::to_string(at)); at++; return v; }
        std::size_t start = at;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') at++;
        if (start == at) throw std::invalid_argument("mine: expected a number at " + std::to_string(at));
        return std::stol(text.substr(start, at - start));
    }
};

int main() {
    alarm(60);
    std::ios::sync_with_stdio(true);
    attempt("vector::at", [] { std::vector<int> v(3); v.at(3) = 1; });
    attempt("string::at", [] { std::string s = "abc"; std::printf("%c", s.at(9)); });
    attempt("substr", [] { std::string s = "abc"; std::printf("%s", s.substr(5).c_str()); });
    attempt("length_error", [] { std::vector<int> v; v.reserve((std::size_t)-1); });
    attempt("stoi", [] { std::printf("%d", std::stoi("x12")); });
    attempt("stoi range", [] { std::printf("%d", std::stoi("99999999999999")); });
    attempt("map::at", [] { std::map<std::string, int> m{{"a", 1}}; m.at("b")++; });
    attempt("unordered_map::at", [] { std::unordered_map<std::string, int> m{{"a", 1}}; m.at("b")++; });
    attempt("bad_any_cast", [] { std::any a = std::string("x"); std::printf("%d", std::any_cast<int>(a)); });
    attempt("bad_variant_access", [] { std::variant<int, std::string> v = 1; std::printf("%s", std::get<1>(v).c_str()); });
    attempt("bad_optional_access", [] { std::optional<int> o; std::printf("%d", o.value()); });
    attempt("bad_function_call", [] { std::function<void()> f; f(); });
    attempt("weak_ptr", [] { std::weak_ptr<int> w; std::shared_ptr<int> s(w); });

    limits("push_back", 9, [] { std::vector<Item> v; for (int i = 0; i < 4; i++) v.push_back(Item(i)); });
    limits("insert", 6, [] { std::vector<Item> v(3); v.insert(v.begin() + 1, 2, Item(9)); });
    limits("fill", 4, [] { std::vector<Item> v(5, Item(1)); });
    limits("map", 4, [] { std::map<int, Item> m; for (int i = 0; i < 4; i++) m.emplace(i * 7 % 5, Item(i)); });
    limits("unordered_map", 4, [] { std::unordered_map<int, Item> m; for (int i = 0; i < 4; i++) m.insert({i, Item(i)}); });
    limits("deque", 4, [] { std::deque<Item> d; for (int i = 0; i < 4; i++) d.push_front(Item(i)); });
    limits("any", 3, [] { std::any a = Item(1); std::any b = a; });
    limits("function", 3, [] { Item i(1); std::function<int()> f = [i] { return i.v; }; std::function<int()> g = f; g(); });
    limits("sort", 5, [] { std::vector<Item> v; v.reserve(8); for (int i = 0; i < 8; i++) v.emplace_back(i * 5 % 8); std::sort(v.begin(), v.end()); });
    attempt("make_shared", [] { struct Bad { Item i; Bad() : i(1) { throw 5; } }; auto p = std::make_shared<Bad>(); });

    std::vector<std::variant<int, std::string, double>> values{1, std::string("two"), 2.5, 3, 4};
    for (auto &v : values) attempt("visit", [&] { std::printf("%s ", std::visit(Visitor{}, v).c_str()); });
    attempt("valueless", [] {
        struct Bad { Bad() = default; Bad(const Bad &) { throw 1; } Bad &operator=(const Bad &) = default; };
        std::variant<int, Bad> v = 1;
        Bad b;
        try { v.emplace<1>(b); } catch (int) { std::printf("valueless %d ", v.valueless_by_exception()); }
        std::printf("%d", std::get<0>(v));
    });

    for (const char *text : {"1+2*3", "(4+5)*(6-2)/3", "8/(2-2)", "(1+2", "7*", "((((((1))))))", ""}) {
        std::string s = text;
        attempt(text, [&] { Parser p{s}; std::printf("%ld ", p.expr()); });
    }

    std::mutex lock;
    std::atomic<int> caught{0};
    long sum = 0;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++) threads.emplace_back([&, t] {
        for (int i = 0; i < 500; i++) {
            try {
                std::lock_guard<std::mutex> hold(lock);
                sum += i;
                if (i % 5 == t) throw i;
                sum++;
            } catch (int) { caught++; }
        }
    });
    for (auto &t : threads) t.join();
    std::printf("threads %ld %d\n", sum, caught.load());
    std::promise<int> promise;
    auto future = promise.get_future();
    std::thread([p = std::move(promise)]() mutable { try { throw std::runtime_error("mine: from a thread"); } catch (...) { p.set_exception(std::current_exception()); } }).join();
    attempt("future", [&] { std::printf("%d", future.get()); });
    attempt("async", [] { std::printf("%d ", std::async(std::launch::async, [](int x) { if (x > 1) throw x; return x; }, 8).get()); });

    attempt("stream", [] { std::istringstream in("1 2 x"); in.exceptions(std::ios::failbit); int a = 0, sum = 0; for (int i = 0; i < 3; i++) { in >> a; sum += a; } std::printf("%d", sum); });
    std::ostringstream out;
    out << "text " << 12 << ' ' << 2.5 << ' ' << std::hex << 255 << std::dec << ' ' << true;
    std::cout << out.str() << std::endl;
    std::unique_lock<std::mutex> unlocked;
    attempt("system_error", [&] { unlocked.lock(); });
    attempt("nested", [] {
        try { try { throw std::runtime_error("mine: inner"); } catch (...) { std::throw_with_nested(std::logic_error("mine: outer")); } }
        catch (const std::exception &e) { std::printf("%s <- ", e.what()); std::rethrow_if_nested(e); }
    });
}
