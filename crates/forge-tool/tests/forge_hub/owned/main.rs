use crate::dsp::*;
fn main() {
    assert_eq!(domain_address(), unsafe { fh1_domain() } as usize);
    assert_eq!(pass_bytes(make_bytes()).as_slice(), &[42]);
    assert_eq!(pass_text(make_text()).as_str(), "A\0B");
    assert_eq!(pass_vec(make_vec()).as_slice()[0].value, 42);
    let mut m = relay_meter(create_meter());
    assert_eq!(read_meter(&m), 42);
    m.close();
    m.close();
    assert!(matches!(fail_after(make_bytes(), create_meter()), Err(Fault::invalid)));
    assert_eq!(unsafe { fh1_live() }, 0);
}
