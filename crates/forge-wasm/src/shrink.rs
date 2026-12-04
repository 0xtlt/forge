//! Post-link size reduction for linked `.wasm` modules.
//!
//! `wasm-ld` writes every relocated immediate (`call`, `global.get
//! $__stack_pointer`, `i32.const @data`, `call_indirect` type indices, ...)
//! as a 5-byte padded LEB128 so it can patch it in place, and leaves the
//! padding in the final module. [`shrink_wasm`] re-encodes every LEB128
//! immediate of the Code section, every function body size and every section
//! size in its minimal canonical form. Instruction semantics, function and
//! type indices are untouched.
//!
//! Safety rules:
//! * a function body holding an opcode this decoder does not know is copied
//!   verbatim;
//! * a module carrying custom sections that refer to code offsets (DWARF
//!   `.debug_*`, `sourceMappingURL`, `linking` / `reloc.*`) is returned
//!   unchanged, since moving code would invalidate them.

/// Re-encode the LEB128s of a linked module minimally. Returns the input
/// unchanged when the module carries offset-dependent custom sections.
pub fn shrink_wasm(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() < 8 || &bytes[..4] != b"\0asm" || bytes[4..8] != [1, 0, 0, 0] {
        return Err("not a WebAssembly 1.0 module".into());
    }
    let mut sections = Vec::new();
    let mut r = Reader { b: bytes, p: 8 };
    while !r.done() {
        let id = r.byte()?;
        let size = r.u32()? as usize;
        let payload = r.take(size)?;
        if id == 0 {
            let mut c = Reader { b: payload, p: 0 };
            let len = c.u32()? as usize;
            let name = c.take(len)?;
            if name.starts_with(b".debug")
                || name.starts_with(b"reloc.")
                || name == b"linking"
                || name == b"sourceMappingURL"
            {
                return Ok(bytes.to_vec());
            }
        }
        sections.push((id, payload));
    }
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..8]);
    for (id, payload) in sections {
        let body = if id == 10 {
            shrink_code(payload)?
        } else {
            payload.to_vec()
        };
        out.push(id);
        uleb(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
    }
    Ok(out)
}

fn shrink_code(payload: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32()?;
    let mut out = Vec::with_capacity(payload.len());
    uleb(&mut out, count as u64);
    for _ in 0..count {
        let size = r.u32()? as usize;
        let body = r.take(size)?;
        let new = shrink_body(body).unwrap_or_else(|| body.to_vec());
        uleb(&mut out, new.len() as u64);
        out.extend_from_slice(&new);
    }
    if !r.done() {
        return Err("trailing bytes in the code section".into());
    }
    Ok(out)
}

fn is_valtype(b: u8) -> bool {
    matches!(b, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F)
}

/// Canonicalize one function body, or `None` when it uses an encoding this
/// decoder does not cover.
fn shrink_body(body: &[u8]) -> Option<Vec<u8>> {
    let mut r = Reader { b: body, p: 0 };
    let mut o = Vec::with_capacity(body.len());
    let groups = r.u32().ok()?;
    uleb(&mut o, groups as u64);
    for _ in 0..groups {
        let n = r.u32().ok()?;
        let t = r.byte().ok()?;
        if !is_valtype(t) {
            return None;
        }
        uleb(&mut o, n as u64);
        o.push(t);
    }
    macro_rules! u32_ {
        () => {{
            let v = r.u32().ok()?;
            uleb(&mut o, v as u64);
        }};
    }
    macro_rules! memarg {
        () => {{
            let align = r.u32().ok()?;
            uleb(&mut o, align as u64);
            if align & 0x40 != 0 {
                u32_!();
            }
            let off = r.u64().ok()?;
            uleb(&mut o, off);
        }};
    }
    while !r.done() {
        let op = r.byte().ok()?;
        o.push(op);
        match op {
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x02..=0x04 => {
                let b = *body.get(r.p)?;
                if b == 0x40 || is_valtype(b) {
                    r.p += 1;
                    o.push(b);
                } else {
                    let v = r.sleb().ok()?;
                    if !(0..=u32::MAX as i128).contains(&v) {
                        return None;
                    }
                    sleb(&mut o, v);
                }
            }
            0x0C | 0x0D | 0x10 | 0x12 | 0x20..=0x26 | 0x3F | 0x40 | 0xD2 => u32_!(),
            0x11 | 0x13 => {
                u32_!();
                u32_!();
            }
            0x0E => {
                let n = r.u32().ok()?;
                uleb(&mut o, n as u64);
                for _ in 0..=n {
                    u32_!();
                }
            }
            0x1C => {
                let n = r.u32().ok()?;
                uleb(&mut o, n as u64);
                for _ in 0..n {
                    let t = r.byte().ok()?;
                    if !is_valtype(t) {
                        return None;
                    }
                    o.push(t);
                }
            }
            0x28..=0x3E => memarg!(),
            0x41 => {
                let v = r.sleb().ok()?;
                if !(i32::MIN as i128..=i32::MAX as i128).contains(&v) {
                    return None;
                }
                sleb(&mut o, v);
            }
            0x42 => {
                let v = r.sleb().ok()?;
                if !(i64::MIN as i128..=i64::MAX as i128).contains(&v) {
                    return None;
                }
                sleb(&mut o, v);
            }
            0x43 => o.extend_from_slice(r.take(4).ok()?),
            0x44 => o.extend_from_slice(r.take(8).ok()?),
            0xD0 => {
                let t = r.byte().ok()?;
                if t != 0x70 && t != 0x6F {
                    return None;
                }
                o.push(t);
            }
            0xFC => {
                let sub = r.u32().ok()?;
                uleb(&mut o, sub as u64);
                match sub {
                    0..=7 => {}
                    9 | 11 | 13 | 15..=17 => u32_!(),
                    8 | 10 | 12 | 14 => {
                        u32_!();
                        u32_!();
                    }
                    _ => return None,
                }
            }
            0xFD => {
                let sub = r.u32().ok()?;
                uleb(&mut o, sub as u64);
                match sub {
                    0..=11 | 92 | 93 => memarg!(),
                    12 | 13 => o.extend_from_slice(r.take(16).ok()?),
                    21..=34 => o.push(r.byte().ok()?),
                    84..=91 => {
                        memarg!();
                        o.push(r.byte().ok()?);
                    }
                    14..=20 | 35..=83 | 94..=0x113 => {}
                    _ => return None,
                }
            }
            0xFE => {
                let sub = r.u32().ok()?;
                uleb(&mut o, sub as u64);
                match sub {
                    0x03 => o.push(r.byte().ok()?),
                    0x00..=0x02 | 0x10..=0x4E => memarg!(),
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    Some(o)
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn done(&self) -> bool {
        self.p >= self.b.len()
    }
    fn byte(&mut self) -> Result<u8, String> {
        let v = *self.b.get(self.p).ok_or("unexpected end of input")?;
        self.p += 1;
        Ok(v)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .p
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or("unexpected end of input")?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.byte()?;
            v |= ((b & 0x7F) as u64).checked_shl(7 * i).unwrap_or(0);
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("LEB128 too long".into())
    }
    fn u32(&mut self) -> Result<u32, String> {
        u32::try_from(self.u64()?).map_err(|_| "u32 LEB128 out of range".into())
    }
    fn sleb(&mut self) -> Result<i128, String> {
        let mut v: i128 = 0;
        let mut shift = 0;
        loop {
            let b = self.byte()?;
            v |= ((b & 0x7F) as i128) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if b & 0x40 != 0 {
                    v |= -1i128 << shift;
                }
                return Ok(v);
            }
            if shift >= 70 {
                return Err("LEB128 too long".into());
            }
        }
    }
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn sleb(out: &mut Vec<u8>, mut v: i128) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0) {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(sections: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut m = b"\0asm\x01\0\0\0".to_vec();
        for (id, p) in sections {
            m.push(*id);
            uleb(&mut m, p.len() as u64);
            m.extend_from_slice(p);
        }
        m
    }

    fn padded5(v: u32) -> Vec<u8> {
        let mut o = Vec::new();
        for i in 0..5 {
            let b = ((v >> (7 * i)) & 0x7F) as u8;
            o.push(if i < 4 { b | 0x80 } else { b });
        }
        o
    }

    fn code(bodies: &[Vec<u8>]) -> Vec<u8> {
        let mut c = Vec::new();
        uleb(&mut c, bodies.len() as u64);
        for b in bodies {
            c.extend_from_slice(&padded5(b.len() as u32));
            c.extend_from_slice(b);
        }
        c
    }

    #[test]
    fn leb_roundtrip() {
        for v in [
            0i128,
            1,
            -1,
            63,
            64,
            -64,
            -65,
            i32::MIN as i128,
            i32::MAX as i128,
            i64::MIN as i128,
            i64::MAX as i128,
        ] {
            let mut o = Vec::new();
            sleb(&mut o, v);
            assert_eq!(Reader { b: &o, p: 0 }.sleb().unwrap(), v);
        }
        for v in [0u64, 127, 128, u32::MAX as u64, u64::MAX] {
            let mut o = Vec::new();
            uleb(&mut o, v);
            assert_eq!(Reader { b: &o, p: 0 }.u64().unwrap(), v);
        }
        // Padded negative i32 (5 bytes) decodes to the same value.
        assert_eq!(
            Reader {
                b: &[0xFF, 0xFF, 0xFF, 0xFF, 0x7F],
                p: 0
            }
            .sleb()
            .unwrap(),
            -1
        );
    }

    #[test]
    fn unpads_call_const_global_and_sizes() {
        // locals: 1 group of 1 i32; call 3 (padded); i32.const 1024 (padded);
        // global.get 0 (padded); i32.load offset=8 (padded); drop; drop; end
        let mut body = vec![0x01, 0x01, 0x7F];
        body.push(0x10);
        body.extend(padded5(3));
        body.push(0x41);
        body.extend([0x80, 0x88, 0x80, 0x80, 0x00]);
        body.push(0x23);
        body.extend(padded5(0));
        body.extend([0x28, 0x02]);
        body.extend(padded5(8));
        body.extend([0x1A, 0x1A, 0x0B]);
        let m = module(&[(1, vec![0x01, 0x60, 0, 0]), (10, code(&[body]))]);
        let s = shrink_wasm(&m).unwrap();
        let want_body = vec![
            0x01, 0x01, 0x7F, 0x10, 3, 0x41, 0x80, 0x08, 0x23, 0, 0x28, 0x02, 8, 0x1A, 0x1A, 0x0B,
        ];
        let want = module(&[
            (1, vec![0x01, 0x60, 0, 0]),
            (10, {
                let mut c = vec![1, want_body.len() as u8];
                c.extend(&want_body);
                c
            }),
        ]);
        assert_eq!(s, want);
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
    }

    #[test]
    fn unknown_opcode_copies_body_verbatim() {
        let body = vec![
            0x00, 0x10, 0x80, 0x80, 0x80, 0x80, 0x00, 0x06, 0x40, 0x0B, 0x0B,
        ];
        let m = module(&[(10, code(std::slice::from_ref(&body)))]);
        let s = shrink_wasm(&m).unwrap();
        assert_eq!(&s[s.len() - body.len()..], &body[..]);
    }

    #[test]
    fn debug_info_module_is_untouched() {
        let mut custom = vec![12];
        custom.extend_from_slice(b".debug_info\0");
        let m = module(&[
            (0, custom),
            (
                10,
                code(&[vec![0, 0x10, 0x80, 0x80, 0x80, 0x80, 0x00, 0x0B]]),
            ),
        ]);
        assert_eq!(shrink_wasm(&m).unwrap(), m);
    }

    #[test]
    fn rejects_garbage() {
        assert!(shrink_wasm(b"nope").is_err());
        assert!(shrink_wasm(b"\0asm\x01\0\0\0\x0a\x05\x01").is_err());
    }

    /// Shrinks every `.wasm` under `FORGE_SHRINK_CORPUS` and checks it with
    /// `WebAssembly.validate` in Node.
    #[test]
    fn corpus_validates_in_node() {
        let Ok(dir) = std::env::var("FORGE_SHRINK_CORPUS") else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("forge-shrink-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mut n = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_none_or(|x| x != "wasm") {
                continue;
            }
            let src = std::fs::read(&p).unwrap();
            let out = shrink_wasm(&src).unwrap();
            assert!(out.len() <= src.len());
            assert_eq!(shrink_wasm(&out).unwrap(), out);
            let dst = tmp.join(p.file_name().unwrap());
            std::fs::write(&dst, &out).unwrap();
            let ok = std::process::Command::new("node")
                .arg("-e")
                .arg("process.exit(WebAssembly.validate(require('fs').readFileSync(process.argv[1]))?0:1)")
                .arg(&dst)
                .status()
                .unwrap()
                .success();
            assert!(ok, "{} fails validation after shrinking", p.display());
            n += 1;
        }
        std::fs::remove_dir_all(&tmp).unwrap();
        assert!(n > 0);
    }
}
