#include "tls.h"
static int made = 0;
Log::Log() : n(++made) { std::printf("Log %d\n", n); }
Log::~Log() { std::printf("~Log %d\n", n); }
thread_local Log journal;
thread_local std::string words = "words:";
thread_local int plain = 5;
#ifdef __APPLE__
thread_local int everywhere = plain + 1;
#endif
void touch() { everywhere += 2, journal.n++, words += "."; }
