// A JSON writer on std::string. `extern template` leaves its members
// (`push_back`, `append`, `size`, `operator[]`, `c_str`) to the C++ library:
// Clang writes their bodies `available_externally`.
#include <cstdio>
#include <string>
#include <vector>

static void escape(std::string &out, const std::string &s) {
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        switch (c) {
        case '"':
            out.append("\\\"", 2);
            break;
        case '\\':
            out.append("\\\\", 2);
            break;
        case '\n':
            out.append("\\n", 2);
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out.append(buf);
            } else {
                out.push_back(c);
            }
        }
    }
    out.push_back('"');
}

static void number(std::string &out, unsigned long v) {
    char digits[24];
    int n = 0;
    do {
        digits[n++] = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v);
    while (n) out.push_back(digits[--n]);
}

int main() {
    std::vector<std::string> keys;
    for (int i = 0; i < 40; ++i) {
        std::string k = "key\"";
        number(k, static_cast<unsigned long>(i) * 7919);
        k.append("\n\x01", 2);
        keys.push_back(k);
    }
    std::string out;
    unsigned long sum = 0;
    for (unsigned long round = 0; round < 300; ++round) {
        out.clear();
        out.push_back('{');
        for (size_t k = 0; k < keys.size(); ++k) {
            if (k) out.push_back(',');
            escape(out, keys[k]);
            out.push_back(':');
            number(out, round * k);
        }
        out.push_back('}');
        for (size_t i = 0; i < out.size(); ++i) sum = sum * 31 + static_cast<unsigned char>(out[i]);
    }
    std::printf("%zu %lu\n%s\n", out.size(), sum, out.c_str());
    return 0;
}
