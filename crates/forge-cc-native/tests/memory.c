/* Compile the OS harness with the reference compiler. The accesses live
   in a separately compiled translation unit, including at -O3. */
#define _GNU_SOURCE
#include "c/api.h"
#include <stdio.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    long page = sysconf(_SC_PAGESIZE);
    char *mem = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                     MAP_ANON | MAP_SHARED, -1, 0);
    if (mem == MAP_FAILED || mprotect(mem + page, page, PROT_NONE)) return 1;
    struct Byte *last = (struct Byte *)(mem + page - 1);
    last->other = 17;
    int result = update(last, 5);
    if (result != 175 || last->bits != 5 || last->other != 17) return 2;
    // A read-modify-write touching the following ordinary member faults,
    // even if it would otherwise restore its original byte.
    if (mprotect(mem + page, page, PROT_READ | PROT_WRITE)) return 5;
    struct Neighbor *p = (struct Neighbor *)(mem + page - 1);
    p->mark = 42;
    if (mprotect(mem + page, page, PROT_READ)) return 6;
    if (change_low(p) != 6 || p->mark != 42) return 7;
    volatile struct Device *d = (volatile struct Device *)mem;
    d->flag[0] = 0;
    pid_t pid = fork();
    if (pid < 0) return 3;
    if (!pid) {
        alarm(3);
        wait_for(d);
        _exit(0);
    }
    usleep(30000);
    d->flag[0] = 1;
    int status;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status)) return 4;
    printf("%d %d\n", result, d->flag[0]);
    return munmap(mem, 2 * page) != 0;
}
