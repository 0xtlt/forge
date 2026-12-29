// -fstack-clash-protection: a frame larger than what is left of the stack must
// fault on the guard page, and not write to what is mapped below it.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define NOINLINE __attribute__((noinline))
#define STACK (128 << 10)
#define BELOW (1 << 20)

// Writes the low end of the caller's buffer only.
static NOINLINE void touch(unsigned char *p, int n) { for (int i = 0; i < n; i++) p[i] = (unsigned char)(i | 1); }
#define FRAME(name, size) \
    static NOINLINE int name(int n) { unsigned char a[size]; touch(a, n); return a[n / 2] + a[n - 1]; }
FRAME(f1000, 1000) FRAME(f4000, 4000) FRAME(f5000, 5000) FRAME(f20k, 20000) FRAME(f100k, 100000)
FRAME(f160k, 160 << 10) FRAME(f256k, 256 << 10) FRAME(f700k, 700 << 10)
static NOINLINE int aligned(int n) { _Alignas(8192) unsigned char a[200000]; touch(a, n); return a[n - 1] + (int)((uintptr_t)a % 8192); }
// Several frames of less than a page add up.
static NOINLINE int deep(int depth) { unsigned char a[3000]; touch(a, 8); return depth ? deep(depth - 1) + a[depth & 7] : a[1]; }
static int deep1000(int n) { return deep(125 * n); }

static int (*const frames[])(int) = { f1000, f4000, f5000, f20k, f100k, f160k, f256k, f700k, aligned, deep1000 };
static int which;
static void *run(void *arg) { *(volatile int *)arg = frames[which](8); return 0; }

int main(void) {
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    for (which = 0; which < (int)(sizeof frames / sizeof frames[0]); which++) {
        // What lies below, the guard page, the stack.
        unsigned char *base = mmap(0, BELOW + page + STACK, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
        int *result = mmap(0, page, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
        if (base == MAP_FAILED || result == MAP_FAILED || mprotect(base + BELOW, page, PROT_NONE)) return 2;
        pid_t pid = fork();
        if (pid == 0) {
            pthread_attr_t attr;
            pthread_t t;
            if (pthread_attr_init(&attr) || pthread_attr_setstack(&attr, base + BELOW + page, STACK) || pthread_create(&t, &attr, run, result)) _exit(3);
            pthread_join(t, 0);
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        size_t dirty = 0;
        for (size_t i = 0; i < BELOW; i++) dirty += base[i] != 0;
        printf("%d: %s, result %d, %zu bytes written below the stack\n", which, WIFSIGNALED(status) ? "fault" : "done", *result, dirty);
        munmap(base, BELOW + page + STACK);
        munmap(result, page);
    }
    return 0;
}
