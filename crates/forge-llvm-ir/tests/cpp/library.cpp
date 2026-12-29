// The standard library: containers, strings, algorithms, smart pointers.
#include <algorithm>
#include <array>
#include <deque>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

struct Node {
    std::string name;
    std::vector<std::unique_ptr<Node>> children;
    explicit Node(std::string n) : name(std::move(n)) {}
    int depth() const { int d = 0; for (auto &c : children) d = std::max(d, c->depth()); return d + 1; }
    std::string text() const { std::string s = name; if (!children.empty()) { s += "("; for (auto &c : children) s += c->text() + ","; s.back() = ')'; } return s; }
};

struct Loud {
    int n;
    Loud(int n) : n(n) {}
    Loud(const Loud &o) : n(o.n) { std::cout << "copy " << n << "\n"; }
    Loud(Loud &&o) noexcept : n(o.n) { o.n = -1; }
    Loud &operator=(const Loud &o) { n = o.n; std::cout << "assign " << n << "\n"; return *this; }
    Loud &operator=(Loud &&o) noexcept { n = o.n, o.n = -1; return *this; }
    ~Loud() { if (n == 3) std::cout << "gone 3\n"; }
};

int main() {
    std::map<std::string, int> words;
    std::istringstream in("the quick brown fox jumps over the lazy dog the end");
    for (std::string w; in >> w;) words[w]++;
    for (auto &[w, n] : words) std::cout << w << "=" << n << " ";
    std::cout << "\n";

    std::unordered_map<int, std::string> squares;
    for (int i = 0; i < 200; i++) squares.emplace(i * i, std::to_string(i) + std::string(i % 30, '.'));
    size_t chars = 0;
    for (auto &[k, v] : squares) chars += v.size() * (k % 7 + 1);
    std::cout << chars << " " << squares.at(144) << " " << squares.count(145) << "\n";

    std::vector<int> v(40);
    std::iota(v.begin(), v.end(), -20);
    std::sort(v.begin(), v.end(), [](int a, int b) { return a * a % 17 != b * b % 17 ? a * a % 17 < b * b % 17 : a < b; });
    v.erase(std::remove_if(v.begin(), v.end(), [](int x) { return x % 3 == 0; }), v.end());
    for (int x : v) std::cout << x << " ";
    std::cout << "\n" << std::accumulate(v.begin(), v.end(), 0L) << " " << *std::max_element(v.begin(), v.end()) << "\n";

    std::vector<std::string> names{"zeta", "alpha", "a string that is too long for the buffer", "mu", "beta"};
    std::stable_sort(names.begin(), names.end(), [](auto &a, auto &b) { return a.size() < b.size(); });
    for (auto &n : names) std::cout << n << ";";
    std::cout << "\n";

    Node root("a");
    root.children.push_back(std::make_unique<Node>("b"));
    root.children.push_back(std::make_unique<Node>("c"));
    root.children[1]->children.push_back(std::make_unique<Node>("d"));
    std::cout << root.text() << " " << root.depth() << "\n";

    std::vector<Loud> loud;
    for (int i = 0; i < 5; i++) loud.emplace_back(i);
    loud.insert(loud.begin(), loud[2]);
    loud.erase(loud.begin() + 4);
    for (auto &l : loud) std::cout << l.n << " ";
    std::cout << "\n";

    std::set<int> s{5, 1, 4, 1, 5, 9, 2, 6};
    std::list<int> l(s.rbegin(), s.rend());
    std::deque<int> d(l.begin(), l.end());
    d.push_front(100), d.pop_back();
    for (int x : d) std::cout << x << " ";
    std::cout << s.size() << "\n";

    std::variant<int, double, std::string> var = 4;
    auto show = [](const auto &x) { std::cout << x << " "; };
    std::visit(show, var), var = 2.5, std::visit(show, var), var = "text", std::visit(show, var);
    std::optional<std::string> o;
    std::cout << o.value_or("none") << " ";
    o = "some";
    std::cout << *o << "\n";

    std::function<int(int)> f = [&](int x) { return x + (int)v.size(); };
    auto shared = std::make_shared<std::string>("shared");
    std::weak_ptr<std::string> weak = shared;
    { auto again = shared; std::cout << f(1) << " " << weak.use_count() << " "; }
    shared.reset();
    std::cout << weak.expired() << "\n";

    std::array<double, 4> a{1.5, 2.25, -3.125, 1e10};
    std::ostringstream out;
    out.precision(12);
    for (double x : a) out << x << "|";
    out << std::hex << 255 << std::boolalpha << true;
    std::cout << out.str() << "\n";
}
