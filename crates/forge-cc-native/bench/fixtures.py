"""Deterministic C inputs. No generated files in the checkout."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAMS = HERE.parents[1] / "forge-llvm-ir/tests/c/programs.c"


def records(count):
    # A family of record parsers with different field positions, multipliers,
    # limits and mode transitions. The dispatch table keeps every handler live.
    source = """#include <stdio.h>
#include <stdint.h>
#define ROT(x,k) (((x) << (k)) | ((x) >> (32 - (k))))
typedef enum { RAW, DELTA, PACKED } Mode;
typedef struct {
    uint32_t sum;
    uint32_t mask;
    Mode mode;
} State;
typedef void (*Handler)(State *, const unsigned char *);
"""
    for i in range(count):
        source += f"""
void record_{i}(State *s, const unsigned char *p)
{{
    uint32_t a = p[{i % 23}];
    uint32_t b = p[{(i * 3 + 1) % 29}];
    uint32_t key = (a << 8) | b;
    uint32_t x = s->sum;
    uint32_t y = s->mask;
    x += key * {i * 2 + 17}u;
    x = ROT(x, {i % 30 + 1});
    if (s->mode == DELTA) {{
        x ^= y;
    }} else {{
        y += key + {i}u;
    }}
    s->mask = y;
    s->sum = x;
    s->mode = (Mode)((x >> {i % 17}) % 3u);
}}
"""
    source += "static Handler handlers[] = {\n"
    source += "".join(f"    record_{i},\n" for i in range(count))
    source += """};
int main(int argc, char **argv)
{
    State state = { 17u, 41u, RAW };
    unsigned char input[64];
    for (unsigned i = 0; i < sizeof input; ++i)
        input[i] = (unsigned char)(i * 53u + (unsigned)argc);
    for (unsigned i = 0; i < sizeof handlers / sizeof handlers[0]; ++i)
        handlers[i](&state, input + (i & 31u));
    printf("%u %u %u\\n", state.sum, state.mask, (unsigned)state.mode);
    return 0;
}
"""
    return source


def make(directory):
    cases = {}
    for key, n in (("tiny", 1), ("medium", 80), ("large", 500)):
        path = directory / (key + ".c")
        path.write_text(records(n))
        cases[key] = path
    cases["programs"] = PROGRAMS
    return cases


if __name__ == "__main__":
    import sys

    for key, path in make(Path(sys.argv[1])).items():
        print(key, len(path.read_bytes().splitlines()), path)
