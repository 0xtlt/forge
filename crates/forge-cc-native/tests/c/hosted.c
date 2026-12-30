#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <setjmp.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

int main(void) {
    printf("%lld %d %d %zu %zu %zu %zu %zu\n",
           LLONG_MAX, DBL_MANT_DIG, FLT_MANT_DIG,
           sizeof(jmp_buf), sizeof(va_list), sizeof(struct stat),
           offsetof(struct stat, st_size), sizeof(pthread_mutex_t));
    char text[32];
    snprintf(text, sizeof(text), "%s %d", "system", 42);
    printf("%s %zu %d\n", text, strlen(text), O_RDONLY);
    return 0;
}
