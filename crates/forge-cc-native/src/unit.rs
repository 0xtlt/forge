use super::{Config, abi, lex::*, sema::*};

#[test]
fn tokens_and_splices() {
    let mut p = Pool::default();
    let src = "val\\\nue /* stripped */ += \"//\";\nvalue >>= 2;";
    let s = lex(&mut p, 0, src).unwrap();
    assert_eq!(s[0].id, s[4].id);
    assert_eq!((s[0].line, s[1].line, s[4].line), (1, 2, 3));
    assert!(s[4].bol && s[1].space);
    assert_eq!(p.get(s[2].id), "\"//\"");
    assert_eq!(p.get(s[5].id), ">>=");
}

#[test]
fn physical_lines_and_spliced_tokens() {
    for (ending, lines) in [("\n", 1), ("\r", 1), ("\r\n", 1), ("\n\r", 2)] {
        for h in ["", " ", "\t\x0b\x0c"] {
            let input =
                format!("val\\{h}{ending}ue x{ending}// note\\{h}{ending} hidden{ending}after");
            let mut p = Pool::default();
            let tokens = lex(&mut p, 0, &input).unwrap();
            assert_eq!(tokens.len(), 3, "{input:?}");
            assert_eq!(p.get(tokens[0].id), "value");
            assert_eq!(p.get(tokens[1].id), "x");
            assert_eq!(p.get(tokens[2].id), "after");
            assert_eq!(tokens[0].line, 1);
            assert_eq!(tokens[1].line, 1 + lines);
            assert_eq!(tokens[2].line, 1 + 4 * lines);
            assert!(tokens[2].bol);
        }
    }
    let mut p = Pool::default();
    let t = lex(&mut p, 0, "A\\\n\r\nB C\\\r\nD \"λ\\\nμ\"").unwrap();
    assert_eq!(p.get(t[1].id), "B");
    assert_eq!(t[1].line, 3);
    assert_eq!(p.get(t[2].id), "CD");
    assert_eq!(p.get(t[3].id), "\"λμ\"");
}

#[test]
fn numbers_and_escapes() {
    assert_eq!(
        number("0xFFFFFFFF").unwrap(),
        (u32::MAX.into(), true, false)
    );
    assert_eq!(
        number("4294967295").unwrap(),
        (u32::MAX.into(), false, true)
    );
    assert_eq!(number("010UL").unwrap(), (8, true, true));
    for text in ["18uLL", "18llU", "18Ull", "18LLu"] {
        assert_eq!(number(text).unwrap(), (18, true, true));
    }
    for text in ["18LLL", "18lL", "18ULl", "18LlU", "18uLu"] {
        assert!(number(text).is_err(), "{text}");
    }
    assert_eq!(literal(r#""a\t\141\x21\"""#).unwrap(), b"a\ta!\"");
}

#[test]
fn promotions_at_lp64_width() {
    let ts = Types::new(&Config::default());
    assert_eq!(ts.common(I8, U16).unwrap(), INT);
    assert_eq!(ts.common(INT, UINT).unwrap(), UINT);
    assert_eq!(ts.common(UINT, LONG).unwrap(), LONG);
    assert_eq!(ts.common(ULONG, LONG).unwrap(), ULONG);
    assert_eq!(ts.binary(">>", I8, ULONG).unwrap(), INT);
    assert_eq!(ts.common(FLOAT, INT).unwrap(), FLOAT);
    assert_eq!(ts.common(FLOAT, DOUBLE).unwrap(), DOUBLE);
    assert_eq!(int_op(">>", -8, 2, false).unwrap(), -2);
    assert_eq!(int_op(">>", -8, 2, true).unwrap(), i64::MAX / 2 - 1);
}

#[test]
fn array_stride_and_pointer_interning() {
    let mut ts = Types::new(&Config::default());
    let row = ts.array(INT, 11).unwrap();
    let table = ts.array(row, 7).unwrap();
    assert_eq!(ts.size(table), 308);
    assert_eq!(ts.align(table), 4);
    let p = ts.ptr(row);
    assert_eq!(ts.ptr(row), p);
    assert_eq!(ts.decay(table), p);
    assert_eq!(ts.binary("-", p, p).unwrap(), LONG);
    assert!(ts.binary("+", p, p).is_err());
    assert!(ts.array(DOUBLE, u32::MAX).is_err());
}

#[test]
fn variadic_signature_and_extensions() {
    let mut ts = Types::new(&Config::default());
    let fmt = ts.ptr(I8.qual(CONST));
    ts.protos.push(Prototype {
        ret: INT,
        params: vec![(0, I8), (0, U16), (0, fmt)],
        var: true,
        unspecified: false,
    });
    let sig = abi::plan(&ts, 0).unwrap().sig;
    assert_eq!(sig.variadic_from, Some(3));
    assert_eq!(sig.params[0].ext, forge_ir::ArgExt::Sext);
    assert_eq!(sig.params[1].ext, forge_ir::ArgExt::Zext);
    assert_eq!(sig.params[2].ty, forge_ir::Type::I64);
}

#[test]
fn unprototyped_calls_use_the_sysv_variadic_abi_only_on_x86() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/unprototyped.c");
    for (target, expected) in [
        ("x86_64-unknown-linux-gnu", Some(0)),
        ("aarch64-unknown-linux-gnu", None),
        ("aarch64-apple-darwin", None),
    ] {
        let config = Config {
            target: target.into(),
            ..Config::default()
        };
        let (pool, tokens) = crate::pp::preprocess(&config, &source).unwrap();
        let m = crate::parse::parse(&config, &pool, &tokens).unwrap().module;
        let count = m.decls.func_by_name("xmm_count").unwrap();
        assert_eq!(m.decls.func(count).sig.variadic_from, expected);
        let main = m.body(m.decls.func_by_name("main").unwrap()).unwrap();
        assert!(!main.sigs.is_empty());
        for sig in &main.sigs {
            assert_eq!(sig.variadic_from, expected, "{target}");
        }
    }
}

#[test]
fn noreturn_is_about_the_type_where_it_is_written() {
    let source =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/noreturn-positions.c");
    let config = Config::default();
    let (pool, tokens) = crate::pp::preprocess(&config, &source).unwrap();
    let m = crate::parse::parse(&config, &pool, &tokens).unwrap().module;
    let mut seen = [0, 0];
    for f in &m.decls.funcs {
        let ends = f.name.starts_with("ends_");
        assert!(ends || f.name.starts_with("returns_"), "{}", f.name);
        assert_eq!(f.noreturn, ends, "{}", f.name);
        seen[usize::from(ends)] += 1;
    }
    assert_eq!(seen, [22, 19]);
}

#[test]
fn noreturn_is_what_each_name_of_the_symbol_says() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/noreturn-names.c");
    let config = Config {
        target: "x86_64-unknown-linux-gnu".into(),
        ..Config::default()
    };
    let (pool, tokens) = crate::pp::preprocess(&config, &source).unwrap();
    let m = crate::parse::parse(&config, &pool, &tokens).unwrap().module;
    let mut seen = [0, 0];
    for f in m.decls.funcs.iter().filter(|f| f.name.contains('_')) {
        let ends = f.name.starts_with("ends_");
        assert_eq!(f.noreturn, ends, "{}", f.name);
        seen[usize::from(ends)] += 1;
    }
    assert_eq!(seen, [4, 2]);
}

#[test]
fn bit_chunks_cover_exactly_the_field() {
    for shift in 0..8 {
        for width in 1..=64 {
            let bits = Bits {
                shift,
                width,
                signed: false,
            };
            let mut covered = 0u128;
            let mut next = 0;
            for part in bits.chunks() {
                assert_eq!(part.offset, next);
                assert_eq!(part.mask & !part.ty.mask(), 0);
                assert_eq!(
                    part.offset * 8 + i32::from(part.shift),
                    i32::from(shift) + i32::from(part.consumed)
                );
                covered |= u128::from(part.mask) << (part.offset * 8);
                next += part.ty.bytes() as i32;
            }
            assert_eq!(next, i32::from(width + shift + 7) / 8);
            assert_eq!(covered, ((1u128 << width) - 1) << shift);
        }
    }
}

#[test]
fn qualifiers_reach_nested_array_elements_and_decay() {
    let mut ts = Types::new(&Config::default());
    let row = ts.array(INT, 2).unwrap();
    let grid = ts.array(row, 3).unwrap();
    let qualified = ts.qualified(grid, CONST | VOL).unwrap();
    let inner = ts.base(ts.decay(qualified)).unwrap();
    assert_eq!(ts.base(inner), Some(INT.qual(CONST | VOL)));
    assert_eq!(ts.base(ts.decay(inner)), ts.base(inner));
    assert_eq!(ts.base(row), Some(INT));
}

#[test]
fn typedef_alignment_is_independent_of_value_type_and_size() {
    let ts = Types::new(&Config::default());
    for power in 0..=29 {
        let n = 1 << power;
        let alias = INT.aligned(n).qual(VOL);
        assert!(ts.compatible(alias, INT));
        assert_eq!(ts.size(alias), 4);
        assert_eq!(ts.align(alias), n);
        assert_eq!(alias.plain(), INT);
        assert_eq!(alias.0 & VOL, VOL);
        assert_eq!(ts.align(alias.aligned(2)), 2);
    }
}

#[test]
fn recursive_type_obligations_do_not_hide_a_mismatch() {
    let mut ts = Types::new(&Config::default());
    let mut ptrs = Vec::new();
    for id in 0..2 {
        let f = ts.add(Kind::Func(id));
        let p = ts.ptr(f);
        ptrs.push(p);
        ts.protos.push(Prototype {
            ret: INT,
            params: vec![(0, p)],
            var: false,
            unspecified: false,
        });
    }
    assert!(ts.compatible(ptrs[0], ptrs[1]));
    ts.protos[1].ret = LONG;
    assert!(!ts.compatible(ptrs[0], ptrs[1]));
}

#[test]
fn hexadecimal_rounding_and_subnormals() {
    assert_eq!(hex_float("0x1p1008", false), Some(2.0f64.powi(1008)));
    assert_eq!(hex_float("0x1p-1074", false), Some(f64::from_bits(1)));
    assert_eq!(hex_float("0x1p-1075", false), Some(0.0));
    assert_eq!(hex_float("0x1.000001p0", true), Some(1.0));
    assert_eq!(
        hex_float("0x1.00000100000000001p0", true),
        Some(f32::from_bits(0x3f800001) as f64)
    );
    assert_eq!(hex_float("0x1.fffffffffffffp1023", false), Some(f64::MAX));
    assert_eq!(hex_float("0x1p1024", false), Some(f64::INFINITY));
    assert_eq!(hex_float("0x.p3", false), None);
    assert_eq!(hex_float("0x1.0", false), None);
}

#[test]
fn sysv_nested_bit_record_is_an_unaligned_field() {
    use forge_ir::ArgPurpose;
    let config = Config {
        target: "x86_64-unknown-linux-gnu".into(),
        ..Config::default()
    };
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/packed-sysv.c");
    let (pool, tokens) = crate::pp::preprocess(&config, &src).unwrap();
    let m = crate::parse::parse(&config, &pool, &tokens).unwrap().module;
    let sig = &m.decls.func(m.decls.func_by_name("update").unwrap()).sig;
    assert!(sig.returns.is_empty());
    assert_eq!(sig.params.len(), 2);
    assert!(matches!(
        sig.params[1].purpose,
        ArgPurpose::ByVal { size: 6, .. }
    ));
}

#[test]
fn trigraphs_overlap_and_digit_separators_are_contextual() {
    assert_eq!(trigraphs("???= ??x ??/\n"), "?# ??x \\\n");
    for valid in ["1'000", "0b0111'0011", "0xAA'BB", "1.02'03e1'2"] {
        assert_eq!(digits(valid, true).unwrap(), valid.replace('\'', ""));
        assert!(digits(valid, false).is_err());
    }
    for invalid in ["1''0", "0x'a", "2'e1", "0x1p1'f", "1'u"] {
        assert!(digits(invalid, true).is_err());
    }
    assert_eq!(number("0B101u").unwrap(), (5, true, false));
    assert!(number("0b2").is_err());
}

#[test]
fn c23_keywords_and_conditionals_on_all_object_targets() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c/dialects.c");
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        let opt = Config {
            target: target.into(),
            standard: crate::Standard::C23,
            ..Config::default()
        };
        opt.compile(&src).unwrap();
    }
}

#[test]
fn gnu_atomic_widths_on_linux_targets() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c");
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        let opt = Config {
            target: target.into(),
            ..Config::default()
        };
        for file in ["atomic_ops.c", "atomic_flags.c"] {
            opt.compile(&dir.join(file)).unwrap();
        }
    }
}

#[test]
fn simplify_only_hosted_output_with_builtins() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/stdio-output.c");
    for target in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
    ] {
        for (hosted, no_builtin, level) in [
            (true, false, crate::OptLevel::O2),
            (false, false, crate::OptLevel::O2),
            (true, true, crate::OptLevel::O2),
            (true, false, crate::OptLevel::O0),
        ] {
            let config = Config {
                target: target.into(),
                hosted,
                no_builtin,
                level,
                ..Config::default()
            };
            let (pool, tokens) = crate::pp::preprocess(&config, &source).unwrap();
            let m = crate::parse::parse(&config, &pool, &tokens).unwrap().module;
            forge_ir::verify::verify_module(&m).unwrap();
            let optimized = hosted && !no_builtin && level == crate::OptLevel::O2;
            for name in ["puts", "putchar"] {
                assert_eq!(
                    m.decls.func_by_name(name).is_some(),
                    optimized,
                    "{name} on {target}"
                );
            }
        }
    }
}
