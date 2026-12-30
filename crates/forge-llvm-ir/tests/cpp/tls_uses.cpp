#include "tls.h"
#include <thread>
static void work(const char *who) {
    plain++, journal.n += 10, words += who;
    touch();
    std::printf("%s: %d %d %s %d\n", who, plain, journal.n, words.c_str(), everywhere);
}
int main() {
    work("main");
    std::thread(work, "one").join();
    std::thread(work, "two").join();
    work("main");
}
