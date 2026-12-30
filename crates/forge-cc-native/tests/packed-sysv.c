/* SysV AMD64 classifies the inner object at offset 2 as unaligned.
   Clang passes this value in memory. GCC 14 passes it in a register. */
typedef struct __attribute__((packed)) {
    short h;
    struct { int x:17; } b;
} Packet;
Packet update(Packet);
#ifdef CALLEE
Packet update(Packet p) { p.b.x += p.h; ++p.h; return p; }
#else
int main(void) {
    Packet p = {12, {-1234}};
    Packet r = update(p);
    return r.b.x != -1222 || r.h != 13;
}
#endif
