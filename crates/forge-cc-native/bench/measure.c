/* Keep the Python process's resident set out of the Linux child's peak RSS.
 * Only the interval from posix_spawn to wait4 is timed. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
        exit(1);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 3)
        return 1;
    int fd = atoi(argv[1]);
    if (fd < 3 || fcntl(fd, F_SETFD, FD_CLOEXEC) < 0)
        return 1;
    pid_t pid, result;
    struct rusage usage;
    int status;
    int64_t start = now();
    if (posix_spawn(&pid, argv[2], NULL, NULL, argv + 2, environ) != 0)
        return 1;
    do {
        result = wait4(pid, &status, 0, &usage);
    } while (result < 0 && errno == EINTR);
    int64_t elapsed = now() - start;
    if (result != pid)
        return 1;
    return dprintf(fd, "%d %" PRId64 " %ld\n", status, elapsed, usage.ru_maxrss * 1024) < 0;
}
