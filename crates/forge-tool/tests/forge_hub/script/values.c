static values_Item echo_item(values_Item item) { return item; }
static values_Kind echo_kind(values_Kind k) { return k; }
static bool echo_bool(bool b) { return b; }
static int64_t signed64(int64_t n) { return n; }
static uint64_t unsigned64(uint64_t n) { return n; }
static intptr_t offset(intptr_t n) { return n; }
static double floats(float x, double y) { return x + y; }
static int32_t narrow(uint8_t a, int16_t b, uint16_t c, int32_t d) {
    return a == 255 && b == -32768 && c == 65535 ? d : 0;
}
static bool flags(const bool *b, size_t n, const values_Kind *k, size_t m) {
    if (!n && !m) return b == NULL && k == NULL;
    return n && m && b[0] && k[0] == values_Kind_last;
}
static bool try_records(const values_Sample *s, size_t n, values_Sample *out) {
    if (!n) return false;
    *out = s[n - 1];
    return true;
}
static uint64_t words(const int64_t *w, size_t n, const uint8_t *b, size_t m, values_Sample s) {
    return (n ? (uint64_t)w[0] : 0) + (m ? b[0] : 0) + s.wide;
}
static bool try_last_item(const values_Item *items, size_t n, values_Item *out) {
    if (!n) return false;
    *out = items[n - 1];
    return true;
}
static double mixed(const float *xs, size_t n, const double *ys, size_t m, const uint64_t *ids, size_t k) {
    return n && m && k && ids[0] == UINT64_MAX ? xs[0] + ys[0] : 0;
}
static void noop(void) {}
