/* GNU `extern inline` functions: Clang writes them `available_externally`,
 * and another object defines them (extern_inline_lib.c). Forge inlines
 * `twice`; the address of `twice` must be the library's; `copy_asm` has
 * assembly Forge does not lower, so it stays a call and the rest of the file
 * is compiled all the same. */
#include <stdio.h>

extern inline __attribute__((gnu_inline)) int twice(int x) {
    return 2 * x;
}

extern inline __attribute__((gnu_inline)) int copy_asm(int x) {
    int r;
#if defined(__aarch64__)
    __asm__ volatile("mov %w0, %w1" : "=r"(r) : "r"(x));
#else
    __asm__ volatile("movl %1, %0" : "=r"(r) : "r"(x));
#endif
    return r;
}

typedef int (*unary)(int);
unary library_twice(void);
unary library_copy_asm(void);

int main(void) {
    int sum = 0;
    for (int i = 0; i < 100; i++) sum += twice(i) + copy_asm(i);
    unary volatile p = twice;
    printf("%d %d\n", sum, p(21));
    printf("same twice: %d, same copy_asm: %d\n", library_twice() == twice, library_copy_asm() == copy_asm);
    return 0;
}
