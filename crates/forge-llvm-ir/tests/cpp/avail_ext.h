// A template whose instantiation for `int` one object makes, and that the
// others only declare: `extern template`. Clang writes its inline members
// `available_externally` in those others.
#include <stdexcept>

template <class T> struct Box {
    T v;
    T get() const;
    void add(T x);
};

template <class T> inline T Box<T>::get() const {
    if (v < 0) throw std::range_error("negative box");
    return v;
}

template <class T> inline void Box<T>::add(T x) {
    v += x;
}

extern template struct Box<int>;

using Getter = int (Box<int>::*)() const;
using Adder = void (*)(Box<int> &, int);

// From the object that instantiates `Box<int>`.
Getter library_getter();
const void *library_add();
