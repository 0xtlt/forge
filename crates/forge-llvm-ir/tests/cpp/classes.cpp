// Virtual tables, inheritance of every kind, thunks, run-time types.
#include <cstdio>
#include <typeinfo>

struct Shape {
    int id;
    explicit Shape(int i) : id(i) { std::printf("Shape(%d) ", id); }
    virtual ~Shape() { std::printf("~Shape(%d)\n", id); }
    virtual double area() const = 0;
    virtual Shape *self() { return this; }
    virtual const char *name() const { return "shape"; }
};
struct Named {
    char tag[12] = "named";
    virtual ~Named() { std::printf("~Named "); }
    virtual const char *label() const { return tag; }
    virtual Named *again() { return this; }
};
struct Square : Shape, Named {
    double side;
    Square(int i, double s) : Shape(i), side(s) { std::printf("Square\n"); }
    ~Square() override { std::printf("~Square "); }
    double area() const override { return side * side; }
    Square *self() override { return this; }
    Square *again() override { return this; } // through a covariant thunk
    const char *label() const override { return "square"; }
};
struct Circle final : Shape {
    double r;
    Circle(int i, double r) : Shape(i), r(r) { std::printf("Circle\n"); }
    double area() const override { return 3.0 * r * r; }
    const char *name() const override { return "circle"; }
};

struct Root {
    long root = 1;
    Root() { std::printf("Root "); show(); }
    virtual ~Root() { show(); std::printf("~Root\n"); }
    virtual void show() const { std::printf("<root %ld> ", root); }
};
struct Left : virtual Root {
    long left = 2;
    Left() { show(); }
    ~Left() override { show(); }
    void show() const override { std::printf("<left %ld %ld> ", left, root); }
    virtual long sum() const { return left + root; }
};
struct Right : virtual Root {
    long right = 3;
    Right() { root += 10; show(); }
    void show() const override { std::printf("<right %ld %ld> ", right, root); }
    virtual long product() const { return right * root; }
};
struct Bottom : Left, Right {
    long bottom = 4;
    Bottom() { show(); std::printf("\n"); }
    ~Bottom() override { show(); }
    void show() const override { std::printf("<bottom %ld %ld %ld %ld> ", bottom, left, right, root); }
    long sum() const override { return Left::sum() + bottom; }
    long product() const override { return Right::product() * bottom; }
};

struct Pair {
    int a, b;
    int plus(int x) const { return a + b + x; }
    int minus(int x) const { return a - b - x; }
    virtual int twice(int x) const { return 2 * x + a; }
};
struct PairChild : Pair {
    int twice(int x) const override { return 3 * x + b; }
};

__attribute__((noinline)) static int apply(const Pair &p, int (Pair::*f)(int) const, int x) { return (p.*f)(x); }
__attribute__((noinline)) static int field(const Pair &p, int Pair::*f) { return p.*f; }

int main() {
    Shape *shapes[] = {new Square(1, 2.5), new Circle(2, 2.0), new Square(3, 1.5)};
    for (Shape *s : shapes) {
        std::printf("%s %.3f %d %d\n", s->name(), s->area(), s->self() == s, s->self()->id);
        if (auto *n = dynamic_cast<Named *>(s)) std::printf("%s %d\n", n->label(), n->again() == n);
        std::printf("%d %d\n", typeid(*s) == typeid(Circle), dynamic_cast<Circle *>(s) != nullptr);
    }
    for (Shape *s : shapes) delete s;

    Root *root = new Bottom;
    Left *left = dynamic_cast<Left *>(root);
    Right *right = dynamic_cast<Right *>(left);
    std::printf("%ld %ld %s\n", left->sum(), right->product(), typeid(*right).name());
    delete root;
    { Bottom copy; Bottom other(copy); other.root = 5; copy = other; std::printf("%ld\n", copy.product()); }

    PairChild c;
    c.a = 7, c.b = 5;
    std::printf("%d %d %d\n", apply(c, &Pair::plus, 1), apply(c, &Pair::minus, 1), apply(c, &Pair::twice, 1));
    std::printf("%d %d\n", field(c, &Pair::a), field(c, &Pair::b));
    return 3;
}
