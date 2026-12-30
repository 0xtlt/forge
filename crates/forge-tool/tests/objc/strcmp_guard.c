// The last accessible byte is a terminator. A speculative second byte
// or a widened first load faults when the input is the empty string.
#include <sys/mman.h>
#include <unistd.h>

extern int predicates(const char *);

int main(void) {
    long n = sysconf(_SC_PAGESIZE);
    if (n < 3) return 1;
    char *base = mmap(NULL, 2 * n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED || mprotect(base + n, n, PROT_NONE)) return 2;
    base[n - 1] = 0;
    if (predicates(base + n - 1)) return 3;
    for (int i = 1; i <= 255; ++i) {
        base[n - 2] = (char)i;
        if (predicates(base + n - 2) != 2 + (i == 'X') + 4 * (i == 255)) return 4;
        base[n - 3] = (char)i;
        if (predicates(base + n - 3) != 2) return 5;
    }
    return munmap(base, 2 * n);
}
