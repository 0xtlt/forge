//! Small register and memory-barrier subset of GNU asm. Keep the constraints and
//! instruction validation together: never treat unknown code as a hint.
use super::*;
use forge_ir::{Signature, Type};

impl Parser<'_> {
    fn asm_string(&mut self) -> Res<String> {
        if !self.peek().starts_with('"') {
            fail!("expected assembly string");
        }
        let mut bytes = self.string()?;
        bytes.pop();
        String::from_utf8(bytes).map_err(|_| "invalid assembly string".into())
    }

    pub(super) fn assembly(&mut self) -> Res<Stmt> {
        self.pos += 1;
        let volatile = self.eat("volatile");
        self.expect("(")?;
        let text = self.asm_string()?;
        let mut asm = Assembly {
            unary: None,
            callee: None,
            outputs: vec![],
            inputs: vec![],
            tied: 0,
            clear_low: 0,
            memory: false,
        };
        let mut operands = Vec::new();
        let mut memory_operand = false;
        let mut clobbers = Vec::new();
        for group in 0..3 {
            if !self.eat(":") {
                break;
            }
            if matches!(self.peek(), ":" | ")") {
                continue;
            }
            loop {
                let constraint = self.asm_string()?;
                if group == 2 {
                    match constraint.as_str() {
                        "memory" => asm.memory = true,
                        "cc" => {}
                        _ => clobbers.push(constraint),
                    }
                } else {
                    self.expect("(")?;
                    let e = self.expr(1)?;
                    self.expect(")")?;
                    // An empty template with a memory operand only observes
                    // the address. It makes no C load or store (in particular,
                    // no volatile access), and can invalidate cached memory.
                    if text.trim().is_empty()
                        && matches!((group, constraint.as_str()), (0, "=m" | "+m") | (1, "m"))
                    {
                        let ty = self.lvalue(e, group == 0)?;
                        if self.ts.size(ty) == 0 {
                            fail!("expected complete assembly memory operand");
                        }
                        asm.inputs.push(self.address_of(e)?);
                        asm.memory = true;
                        memory_operand = true;
                        if self.eat(",") {
                            continue;
                        }
                        break;
                    }
                    if self.ts.x86 && matches!((group, constraint.as_str()), (0, "=m") | (1, "m")) {
                        let ty = self.lvalue(e, group == 0)?;
                        if self.ts.size(ty) != 8 {
                            fail!("unsupported assembly memory width");
                        }
                        asm.inputs.push(self.address_of(e)?);
                        operands.push((constraint, Type::I64));
                        if self.eat(",") {
                            continue;
                        }
                        break;
                    }
                    let ty = if group == 0 {
                        if constraint.starts_with('+') && asm.tied == asm.outputs.len() {
                            asm.tied += 1;
                        } else if !constraint.starts_with('=') {
                            fail!("unsupported assembly output constraint");
                        }
                        asm.outputs.push(e);
                        self.lvalue(e, true)?
                    } else {
                        asm.inputs.push(e);
                        self.ts.decay(self.body.ty(e))
                    };
                    let register = match constraint.trim_start_matches(['+', '=']) {
                        // Only an empty template takes these registers.
                        "x" | "v" if self.ts.x86 => ty.float() || ty.lanes().is_some(),
                        _ => ty.integer() || self.ts.base(ty).is_some(),
                    };
                    if !register || ty.ir().bytes() < 4 {
                        fail!("unsupported assembly operand type");
                    }
                    operands.push((constraint, ty.ir()));
                }
                if !self.eat(",") {
                    break;
                }
            }
        }
        self.expect(")")?;
        self.expect(";")?;
        if text.trim().is_empty()
            && clobbers.is_empty()
            && asm.tied == asm.outputs.len()
            && operands
                .iter()
                .enumerate()
                .all(|(i, (c, _))| match c.strip_prefix('+') {
                    Some(c) => i < asm.tied && matches!(c, "r" | "x" | "v"),
                    None => i >= asm.tied && matches!(c.as_str(), "r" | "x" | "v"),
                })
        {
            // Empty read/write constraints are identity operations. Still
            // evaluate every input and output address exactly once.
            return Ok(Stmt::Asm(Box::new(asm)));
        }
        if memory_operand {
            fail!("incompatible assembly memory operands");
        }
        if !self.ts.x86 {
            if !clobbers.is_empty() {
                fail!("unsupported assembly clobber");
            }
            // The input and result must name the same register width. The
            // typed operation is pure, so leave volatile templates out.
            if !volatile
                && !asm.memory
                && let [(out, width), (input, ty)] = operands.as_slice()
                && out == "=r"
                && matches!(input.as_str(), "r" | "0")
                && width == ty
                && matches!(
                    (text.trim(), *width),
                    ("rbit %w0, %w1", Type::I32) | ("rbit %0, %1" | "rbit %x0, %x1", Type::I64)
                )
            {
                asm.unary = Some(forge_ir::UnaryOp::Bitrev);
                return Ok(Stmt::Asm(Box::new(asm)));
            }
            // The input accumulator is tied to the output in the source.
            // One instruction reads both inputs before writing Wd, so the
            // backend can assign the three registers independently.
            if !asm.memory
                && let [(out, acc), (input, value)] = operands.as_slice()
                && out == "+r"
                && input == "r"
                && let Some((op, rest)) = text.trim().split_once(char::is_whitespace)
                && rest.split_whitespace().eq([
                    "%w0,",
                    "%w0,",
                    if op.ends_with('x') { "%x1" } else { "%w1" },
                ])
                && let Some(name) = forge_ir::a64_intrinsic::crc_asm(op, *acc, *value)
            {
                asm.callee = Some(self.m.declare_func(
                    &name,
                    Signature::new(&[*acc, *value], &[*acc]),
                    Linkage::Import,
                ));
                return Ok(Stmt::Asm(Box::new(asm)));
            }
            let (code, results) = match text.trim() {
                "wfe" if operands.is_empty() => ("d503205f_", vec![]),
                "yield" if operands.is_empty() => ("d503203f_", vec![]),
                "nop" if operands.is_empty() => ("d503201f_", vec![]),
                text if operands == [("=r".to_owned(), Type::I64)] => {
                    let mut lines = text.split([';', '\n']).map(str::trim);
                    let code = match lines.next() {
                        Some("mrs %0, tpidrro_el0") => "d53bd060_D_l",
                        Some("mrs %0, tpidr_el0") => "d53bd040_D_l",
                        _ => fail!("unsupported assembly instruction"),
                    };
                    if let Some(bic) = lines.next() {
                        asm.clear_low = bic
                            .strip_prefix("bic %0, %0, #")
                            .and_then(|n| n.parse::<u64>().ok())
                            .filter(|m| *m != 0 && m.wrapping_add(1).is_power_of_two())
                            .ok_or("unsupported bit clear mask")?;
                        if lines.next().is_some() {
                            fail!("unsupported assembly sequence");
                        }
                    }
                    (code, vec![Type::I64])
                }
                _ => fail!("unsupported assembly for this target"),
            };
            let name = format!("{}{code}", forge_ir::a64_intrinsic::A64_ASM_PREFIX);
            asm.callee = Some(self.m.declare_func(
                &name,
                Signature::new(&[], &results),
                Linkage::Import,
            ));
            return Ok(Stmt::Asm(Box::new(asm)));
        }
        let n = asm.outputs.len();
        // AT&T segment-relative moves. Keep the memory operand as the
        // offset, not a dereference in the default address space. The
        // descriptor uses rax for the offset and rcx for the stored word.
        if clobbers.is_empty() && operands.len() == 2 && operands.iter().all(|o| o.1 == Type::I64) {
            let text = text.trim();
            let op = match (text, operands[0].0.as_str(), operands[1].0.as_str()) {
                ("movq %%fs:%1, %0" | "movq %%gs:%1, %0", "=r", "m") => {
                    Some(("488b00_iq0_oq0", false))
                }
                ("movq %1,%%fs:%0" | "movq %1,%%gs:%0", "=m", "rn" | "r") => {
                    Some(("488908_iq0_iq1", true))
                }
                _ => None,
            };
            if let Some((code, store)) = op {
                let seg = if text.contains("%%fs") { "64" } else { "65" };
                let name = format!("{}{seg}{code}", forge_ir::x86_intrinsic::X86_ASM_PREFIX);
                let sig = if store {
                    Signature::new(&[Type::I64, Type::I64], &[])
                } else {
                    Signature::new(&[Type::I64], &[Type::I64])
                };
                asm.callee = Some(self.m.declare_func(&name, sig, Linkage::Import));
                return Ok(Stmt::Asm(Box::new(asm)));
            }
        }
        if operands.iter().any(|o| matches!(o.0.as_str(), "m" | "=m")) {
            fail!("unsupported memory assembly");
        }
        let suffix = encode(&text, &operands, n, &clobbers)?;
        let name = format!("{}{suffix}", forge_ir::x86_intrinsic::X86_ASM_PREFIX);
        let params: Vec<_> = operands[..asm.tied]
            .iter()
            .chain(&operands[n..])
            .map(|o| o.1)
            .collect();
        let results: Vec<_> = operands[..n].iter().map(|o| o.1).collect();
        let sig = Signature::new(&params, &results);
        asm.callee = Some(self.m.declare_func(&name, sig, Linkage::Import));
        Ok(Stmt::Asm(Box::new(asm)))
    }
}

// AT&T syntax, legacy GPRs. The backend descriptor names fixed hardware
// registers, performs the parallel moves and accounts for clobbers.
fn encode(
    text: &str,
    operands: &[(String, Type)],
    outputs: usize,
    clobbers: &[String],
) -> Res<String> {
    let mut regs = Vec::new();
    let mut suffix = String::new();
    let mut occupied = [false; 8];
    let mut written = [false; 8];
    let mut defined = [false; 8];
    for c in clobbers {
        let reg = match c.as_str() {
            "eax" | "rax" => 0,
            "ecx" | "rcx" => 1,
            "edx" | "rdx" => 2,
            "ebx" | "rbx" => 3,
            "esi" | "rsi" => 6,
            "edi" | "rdi" => 7,
            _ => fail!("unsupported assembly clobber '{c}'"),
        };
        occupied[reg] = true;
        suffix += &format!("_kg{reg}");
    }
    // Reserve fixed operands before choosing any scratch registers. Keep
    // the original order for template indices and the backend descriptor.
    let mut fixed = [false; 8];
    let mut constraints = Vec::with_capacity(operands.len());
    let tied_to = |c: &str, outputs: usize| c.parse().ok().filter(|&o: &usize| o < outputs);
    for (i, (c, ty)) in operands.iter().enumerate() {
        let output = i < outputs;
        let reg = match if output { &c[1..] } else { c } {
            "a" => Some(0),
            "c" => Some(1),
            "d" => Some(2),
            "b" => Some(3),
            "S" => Some(6),
            "D" => Some(7),
            "r" => None,
            // The register of an output, found below.
            c if !output && tied_to(c, outputs).is_some_and(|o| operands[o].1 == *ty) => None,
            _ => fail!("unsupported assembly constraint '{c}'"),
        };
        if let Some(r) = reg {
            fixed[r] = true;
        }
        constraints.push(reg);
    }
    for (i, (c, ty)) in operands.iter().enumerate() {
        let output = i < outputs;
        let input = !output || c.starts_with('+');
        let reg = constraints[i]
            .or_else(|| Some(regs[tied_to(c, outputs)?]))
            .or_else(|| {
                [0, 1, 2, 3, 6, 7]
                    .into_iter()
                    .find(|&r| !occupied[r] && !fixed[r])
            })
            .ok_or("too many assembly registers")?;
        if (occupied[reg] && !written[reg]) || (input && defined[reg]) || (output && written[reg]) {
            fail!("conflicting assembly constraints");
        }
        occupied[reg] = true;
        defined[reg] |= input;
        written[reg] |= output;
        regs.push(reg);
        let width = if *ty == Type::I64 { "q" } else { "l" };
        if input {
            suffix += &format!("_i{width}{reg}");
        }
        if output {
            suffix += &format!("_o{width}{reg}");
        }
    }
    let mut code = String::new();
    let mut flags = false;
    let mut initialized = [false; 8];
    // An instruction that reads and writes fixed registers.
    let fixed_registers = |reads: &[usize],
                           writes: &[usize],
                           defined: &mut [bool; 8],
                           initialized: &mut [bool; 8]| {
        let taken = |&r: &usize| occupied[r] && (written[r] || !defined[r]);
        if !reads.iter().all(|&r| defined[r]) || !writes.iter().all(taken) {
            fail!("missing assembly input, output or clobber");
        }
        for &r in writes {
            initialized[r] = true;
            defined[r] = true;
        }
        Ok(())
    };
    let index = |arg: &str| {
        arg.strip_prefix('%')
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&i| i < regs.len())
            .ok_or("invalid assembly operand")
    };
    for line in text
        .split(['\n', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mut words = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty());
        let op = words.next().ok_or("missing assembly instruction")?;
        let args: Vec<_> = words.collect();
        match (op, args.as_slice()) {
            ("nop", []) => code += "90",
            ("pause", []) => code += "f390",
            (".p2align", [p]) if code.is_empty() && operands.is_empty() => {
                let power = p
                    .parse::<u32>()
                    .ok()
                    .filter(|n| (1..=6).contains(n))
                    .ok_or("invalid assembly alignment")?;
                suffix += &format!("_a{}", 1 << power);
            }
            ("cpuid", []) if operands.iter().all(|v| v.1 == Type::I32) => {
                code += "0fa2";
                fixed_registers(&[0], &[0, 1, 2, 3], &mut defined, &mut initialized)?;
            }
            // Old assemblers know xgetbv only as bytes.
            ("xgetbv", []) | (".byte", ["0x0f", "0x01", "0xd0"]) => {
                code += "0f01d0";
                fixed_registers(&[1], &[0, 2], &mut defined, &mut initialized)?;
            }
            ("rdtsc", []) => {
                code += "0f31";
                fixed_registers(&[], &[0, 2], &mut defined, &mut initialized)?;
            }
            ("bswap" | "bswapl" | "bswapq", [a]) => {
                let i = index(a)?;
                let long = operands[i].1 == Type::I64;
                if op == "bswapl" && long || op == "bswapq" && !long {
                    fail!("invalid assembly register types or inputs");
                }
                let r = regs[i];
                if !defined[r] || !written[r] {
                    fail!("missing assembly input, output or clobber");
                }
                code += &format!("{}0f{:02x}", if long { "48" } else { "" }, 0xc8 | r);
                initialized[r] = true;
            }
            (_, [a, b]) => {
                let (src, dst) = (index(a)?, index(b)?);
                let (s, d) = (regs[src], regs[dst]);
                if operands[src].1 != operands[dst].1 || !defined[s] || !defined[d] {
                    fail!("invalid assembly register types or inputs");
                }
                if operands[src].1 == Type::I64 {
                    code += "48";
                }
                if matches!(op, "cmp" | "test") {
                    let opcode = if op == "cmp" { "39" } else { "85" };
                    code += &format!("{opcode}{:02x}", 0xc0 | (s << 3) | d);
                    flags = true;
                } else if let Some(cc) = op.strip_prefix("cmov")
                    && flags
                    && written[d]
                {
                    let cond = [
                        "o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l",
                        "ge", "le", "g",
                    ]
                    .iter()
                    .position(|&s| s == cc)
                    .ok_or("unsupported assembly condition")?;
                    code += &format!("0f4{cond:x}{:02x}", 0xc0 | (d << 3) | s);
                    initialized[d] = true;
                } else {
                    fail!("unsupported assembly instruction '{op}'");
                }
            }
            _ => fail!("unsupported assembly instruction '{op}'"),
        }
    }
    if written.iter().zip(initialized).any(|(&w, i)| w && !i) {
        fail!("unwritten assembly output");
    }
    Ok(code + &suffix)
}
