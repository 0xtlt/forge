#pragma once
enum Tag { FIRST = 3, SECOND, LAST = (1 << SECOND) + 2 };
#define CAT(a,b) a##b
#define SHOW(x) #x
#define PLUS(a,b) ((a) + \
                   (b))
#define ALIAS PLUS
#define RAW 9
#define INNER(x) PLUS(x, RAW)
#define HERE __LINE__
#ifndef FLAG
#error missing define
#elif defined(REMOVED) || FLAG != 42 || (0 && 1/0)
#error wrong flags
#elif defined(__LP64__) && __STDC_VERSION__ >= 201112L
#define MAGIC 11
#else
#error wrong platform
#endif
