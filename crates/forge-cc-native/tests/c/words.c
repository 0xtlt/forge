/* Integers put together from the bytes of a buffer. */
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long u64;

u32 le32(const u8 *p) {
    return (u32)p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}
u32 be32(const u8 *p) {
    return (u32)p[3] | (u32)p[2] << 8 | (u32)p[1] << 16 | (u32)p[0] << 24;
}
u64 le64(const u8 *p) {
    return (u64)p[0] | (u64)p[1] << 8 | (u64)p[2] << 16 | (u64)p[3] << 24 |
           (u64)p[4] << 32 | (u64)p[5] << 40 | (u64)p[6] << 48 | (u64)p[7] << 56;
}
u64 be64(const u8 *p) {
    return (u64)p[7] | (u64)p[6] << 8 | (u64)p[5] << 16 | (u64)p[4] << 24 |
           (u64)p[3] << 32 | (u64)p[2] << 40 | (u64)p[1] << 48 | (u64)p[0] << 56;
}
/* One byte is also read for itself. */
u32 reuse32(const u8 *p) {
    u32 a = p[0];
    return (a | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24) * (a + 1);
}
/* One read once the loop is unrolled. */
u32 loop32(const u8 *p) {
    u32 v = 0;
    for (int i = 0; i != 4; ++i)
        v |= (u32)p[i] << (8 * i);
    return v;
}

/* Each byte is read where the program says. */
u32 volatile32(const volatile u8 *p) {
    return (u32)p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}
u32 written32(const u8 *p, u8 *q) {
    u32 v = p[0];
    *q = 9;
    return v | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}
u32 fenced32(const u8 *p) {
    u32 v = p[0];
    __asm__ volatile("" ::: "memory");
    return v | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}
u32 shuffled32(const u8 *p) {
    return (u32)p[0] | (u32)p[2] << 8 | (u32)p[1] << 16 | (u32)p[3] << 24;
}

int main(void) {
    static u8 b[12] = {0x91, 0x22, 0xb3, 0x44, 0xd5, 0x66, 0xf7, 0x08, 0x19, 0x2a, 0x3b, 0x4c};
    for (int at = 0; at != 4; ++at) {
        const u8 *p = b + at;
        u32 le = 0, be = 0;
        u64 lel = 0, bel = 0;
        for (int i = 0; i != 8; ++i) {
            u64 v = ((volatile u8 *)p)[i];
            lel |= v << (8 * i);
            bel = bel << 8 | v;
        }
        le = (u32)lel;
        be = (u32)(bel >> 32);
        if (le32(p) != le || be32(p) != be || le64(p) != lel || be64(p) != bel) return 1;
        if (reuse32(p) != le * (p[0] + 1u) || loop32(p) != le) return 2;
        if (volatile32(p) != le || fenced32(p) != le) return 3;
        if (shuffled32(p) != ((le & 0xff0000ff) | (u32)p[2] << 8 | (u32)p[1] << 16)) return 4;
        /* The store goes into the word. */
        u8 old = b[at + 2];
        if (written32(p, b + at + 2) != ((le & 0xff00ffff) | 9u << 16)) return 5;
        b[at + 2] = old;
    }
    return 0;
}
