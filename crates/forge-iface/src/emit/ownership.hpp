#ifndef FH1_OWNERSHIP_HPP
#define FH1_OWNERSHIP_HPP
#include <concepts>
#include <utility>
#include <cstring>
namespace fh1 {
template <typename T, bool Text = false> class Buffer {
    fa_buffer_v1 cell;

  public:
    explicit Buffer(fa_buffer_v1 b) noexcept : cell(b) {}
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    Buffer(Buffer &&other) noexcept : cell(other.take()) {}
    Buffer &operator=(Buffer &&other) noexcept {
        if (this != &other) {
            close();
            cell = other.take();
        }
        return *this;
    }
    ~Buffer() noexcept { close(); }
    void close() noexcept { fh1_destroy(&cell); }
    fa_buffer_v1 take() noexcept { return fh1_move(&cell); }
    fa_buffer_v1 *wire() noexcept { return &cell; }
    std::span<const T> view() const noexcept {
        if (!cell.len)
            return {};
        return {static_cast<const T *>(cell.data), cell.len / sizeof(T)};
    }
    static std::optional<Buffer> copy_from(std::span<const T> src, size_t capacity) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        fa_buffer_v1 b;
        if (capacity > INTPTR_MAX / sizeof(T) || src.size() > capacity ||
            !fh1_alloc(&b, src.size_bytes(), capacity * sizeof(T), alignof(T)))
            return {};
        if (!src.empty())
            std::memcpy(b.data, src.data(), src.size_bytes());
        return Buffer(b);
    }
};
template <uint64_t Tag> class Owner {
    uint64_t cell;

  public:
    explicit Owner(uint64_t h) noexcept : cell(h) {}
    Owner(const Owner &) = delete;
    Owner &operator=(const Owner &) = delete;
    Owner(Owner &&other) noexcept : cell(other.take()) {}
    Owner &operator=(Owner &&other) noexcept {
        if (this != &other) {
            close();
            cell = other.take();
        }
        return *this;
    }
    ~Owner() noexcept { close(); }
    void close() noexcept { fh1_close(&cell); }
    uint64_t take() noexcept { return fh1_take(&cell); }
    uint64_t *wire() noexcept { return &cell; }
    uint64_t borrow() const noexcept { return cell; }
    static std::optional<Owner> create(void *p, fh1_drop_fn drop) noexcept {
        uint64_t h = fh1_create(Tag, p, drop, 0);
        if (!h)
            return {};
        return Owner(h);
    }
};
// Providers receive the C handle. Neither conversion takes ownership.
template <uint64_t Tag> struct Borrow {
    uint64_t handle;
    Borrow(const Owner<Tag> &owner) noexcept : handle(owner.borrow()) {}
    Borrow(std::same_as<uint64_t> auto h) noexcept : handle(h) {}
};
} // namespace fh1
#endif
