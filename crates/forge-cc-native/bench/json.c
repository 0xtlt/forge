/* Compile next to the unmodified jsmn v1.1.0 header. */
#include "jsmn.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    const char *input[] = {
        "{\"name\":\"abc\",\"ids\":[1,2,-3],\"ok\":true}",
        "[null,{\"tags\":[\"a\",\"b\\n\",\"\\u00ff\"]}]",
        "[", "{\"end\":", "[1,2}", "\"bad\\x\""
    };
    unsigned checksum = 17;
    for (unsigned r = 0; r < 1000; r++) {
        for (unsigned k = 0; k < sizeof input / sizeof input[0]; k++) {
            jsmn_parser parser;
            jsmntok_t tokens[64];
            jsmn_init(&parser);
            int n = jsmn_parse(&parser, input[k], strlen(input[k]), tokens, 64);
            checksum = checksum * 31u + (unsigned)n;
            for (int j = 0; j < n; j++) {
                jsmntok_t t = tokens[j];
                checksum = checksum * 33u + t.type * 13u + (unsigned)t.start
                         + 7u * (unsigned)t.end + 101u * (unsigned)t.size;
            }
        }
    }
    printf("%u\n", checksum);
    return 0;
}
