//! `FORGE_NO_EDGE_CSEL=1` keeps the edge blocks whose registers are live on
//! the branch's other side; unset, empty or `0` leaves the selects on. The
//! knob is read once per process: each value runs in a process of its own
//! (this test binary, run again on `child`).

mod common;

use common::guards::*;
use forge_aarch64::inst::*;
use forge_aarch64::regs::xr;

/// `x2 = x0 < x1 ? x3 : x2; return x0 + x2`, emitted: is there a `csel`?
/// (And what it computes, on Apple Arm64.)
fn selects() -> bool {
    let add = MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(0), rn: xr(0), rm: xr(2) };
    let w = emit(&[
        &[cmp(0, 1), br(Cond::Lo, 3, 1)],
        &[MInst::Jump { target: 2 }],
        &[add, RET],
        &[MInst::Mov { rd: xr(2), rm: xr(3) }, MInst::Jump { target: 2 }],
    ]);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let jit = Jit::new(&w);
        for args in inputs() {
            let [a, b, x, d] = args;
            assert_eq!(jit.call(args), a.wrapping_add(if a < b { d } else { x }), "{args:x?}: {w:08x?}");
        }
    }
    w.iter().any(|&w| w & 0x1fe0_0000 == 0x1a80_0000)
}

/// Run by `the_knob_turns_selects_off` in a process of its own.
#[test]
#[ignore]
fn child() {
    println!("selects={}", selects());
}

#[test]
fn the_knob_turns_selects_off() {
    let exe = std::env::current_exe().unwrap();
    for (value, want) in [(None, true), (Some(""), true), (Some("0"), true), (Some("1"), false)] {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", "child", "--ignored", "--nocapture", "--test-threads=1"]);
        cmd.env_remove("FORGE_NO_EDGE_CSEL");
        if let Some(v) = value {
            cmd.env("FORGE_NO_EDGE_CSEL", v);
        }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{value:?}: {stdout}{}", String::from_utf8_lossy(&out.stderr));
        assert!(stdout.contains(&format!("selects={want}")), "{value:?}: {stdout}");
    }
}
