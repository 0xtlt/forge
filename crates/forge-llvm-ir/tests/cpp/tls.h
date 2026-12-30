#include <cstdio>
#include <string>
struct Log { int n; Log(); ~Log(); };
extern thread_local Log journal;
extern thread_local std::string words;
extern thread_local int plain;
#ifdef __APPLE__
extern thread_local int everywhere;
#else
inline thread_local int everywhere = plain + 1;
#endif
void touch();
