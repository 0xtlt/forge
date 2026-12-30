// _FORTIFY_SOURCE and string functions: every __*_chk call must see a legal object size.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct msg { char head[8]; char body[24]; };
static char global_buf[64];

__attribute__((noinline)) char *join(char *out, size_t n, const char *a, const char *b) {
    size_t la = strlen(a);
    if (la + strlen(b) + 1 > n) return NULL;
    memcpy(out, a, la);
    strcpy(out + la, b);
    return out;
}

int main(void) {
    char local[32];
    struct msg m;
    memset(&m, 0, sizeof m);
    strcpy(local, "hello");
    strcat(local, ", world");
    strncpy(m.head, "header-too-long", sizeof m.head - 1);
    snprintf(m.body, sizeof m.body, "%s/%zu", local, strlen(local));
    sprintf(global_buf + 4, "%d|%s", 12, m.body);
    memcpy(global_buf, "pre:", 4);
    memmove(global_buf + 30, global_buf + 2, 10);
    printf("%s %s %s %s %.10s\n", local, m.head, m.body, global_buf, global_buf + 30);
    char *heap = malloc(40);
    printf("%s\n", join(heap, 40, "left+", "right"));
    strncat(heap, "-tail-cut", 5);
    printf("%s %d\n", heap, join(local, 4, "abc", "def") == NULL);
    heap = realloc(heap, 100);
    memset(heap + 10, 'z', 5);
    heap[15] = 0;
    char *end = stpcpy(local, heap);
    printf("%s %td %d %d\n", heap, end - local, strcmp(heap, local), memcmp("abc", "abd", 3) < 0);
    char *dup = strdup(global_buf);
    for (char *t = strtok(dup, "|:/"); t; t = strtok(NULL, "|:/")) printf("[%s]", t);
    printf(" %s %s\n", strrchr(global_buf, '/'), strstr(global_buf, "world"));
    free(dup);
    free(heap);
    return (int)strspn("aabbcc", "ab");
}
