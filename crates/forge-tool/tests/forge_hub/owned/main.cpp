#include <cassert>
int main() {
    static_assert(!std::is_copy_constructible_v<dsp::OwnedString>);
    assert(dsp::domain_address() == (uintptr_t)fh1_domain());
    assert(dsp::pass_bytes(dsp::make_bytes()).view()[0] == 42);
    assert(dsp::pass_text(dsp::make_text()).view()[1] == 0);
    assert(dsp::pass_vec(dsp::make_vec()).view()[0].value == 42);
    auto h = dsp::relay_meter(dsp::create_meter());
    assert(dsp::read_meter(h) == 42);
    h.close();
    h.close();
    assert(dsp::fail_after(dsp::make_bytes(), dsp::create_meter()).error() == 9);
    assert(!fh1_live());
}
