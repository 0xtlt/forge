use super::*;
use crate::lower::streamed;

const HEADER: &str = r#"
    target datalayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
    target triple = "x86_64-unknown-linux-gnu"
"#;

const FUNCTIONS: &str = r#"
    declare void @external()
    define i32 @f(i32 %x) #0 {
        %a = call i32 @"plus}one"(i32 %x) ; } unmatched in a comment
        %b = call i32 @mul(i32 %a)
        ret i32 %b
    }
    declare i32 @unused(i32)
    define internal i32 @"plus}one"(i32 %x) {
    "label{":
        %pair = insertvalue {i32, i16} zeroinitializer, i32 %x, 0
        %y = extractvalue {i32, i16} %pair, 0
        %z = add i32 %y, 1
        ret i32 %z
    }
    define available_externally i32 @mul(i32 %x) {
        %z = mul i32 %x, -7
        ret i32 %z
    }
    attributes #0 = { nounwind "frame-pointer"="all" }
"#;

#[test]
fn body_ranges_keep_declarations_and_absolute_offsets() {
    let src = format!("{HEADER}{FUNCTIONS}");
    let eager = parse_module(&src).unwrap();
    let (headers, bodies) = parse::headers(&src).unwrap();
    assert_eq!(headers.functions.len(), 5);
    assert!(headers.functions.iter().all(|f| f.blocks.is_empty()));
    for (i, header) in headers.functions.iter().enumerate().rev() {
        let expected = &eager.functions[i];
        assert_eq!(header.name, expected.name);
        if !header.is_declaration {
            let f = bodies.read(i, header).unwrap();
            assert_eq!(format!("{f:?}"), format!("{expected:?}"));
        }
    }
}

#[test]
fn streamed_definitions_match_the_complete_module() {
    let src = format!("{HEADER}{FUNCTIONS}");
    let opts = LowerOptions::default();
    let full = lower_module(&parse_module(&src).unwrap(), &opts).unwrap();
    let small = streamed(&src, &opts).unwrap();
    forge_ir::verify::verify_module(&small.module).unwrap();
    assert_eq!(small.stats, full.stats);
    assert_eq!(small.stats.available_externally, 1);
    assert_eq!(small.frame_pointers, full.frame_pointers);
    assert_eq!(small.unwind_tables, full.unwind_tables);
    assert_eq!(small.defined_globals, full.defined_globals);
    assert_eq!(small.discardable_globals, full.discardable_globals);
    let encode = |m| forge_ir::sidecar::encode_wire_module(m).unwrap();
    assert_eq!(encode(&small.module), encode(&full.module));
}

#[test]
fn module_wide_body_queries_keep_the_complete_tree() {
    let src = format!("{HEADER}define void @f() {{ ret void }}\n");
    let opts = LowerOptions::default();
    assert!(streamed(&src, &opts).is_some());
    assert!(streamed(&src, &LowerOptions { indirect_branches: true, ..opts.clone() }).is_none());
    for extra in [
        "!llvm.module.flags = !{!0}\n!0 = !{i32 1, !\"Swift Version\", i32 7}",
        "declare swifttailcc void @resume()",
        "@llvm.global_ctors = appending global [0 x {i32, ptr, ptr}] []",
        "@llvm.global_dtors = appending global [0 x {i32, ptr, ptr}] []",
    ] {
        let input = format!("{src}{extra}\n");
        parse_module(&input).unwrap();
        assert!(streamed(&input, &opts).is_none(), "{extra}");
    }
}

#[test]
fn stream_errors_preserve_parse_priority_and_source_context() {
    let padding = format!(";{}\n", "}".repeat(1 << 20));
    let opts = LowerOptions::default();
    // Missing target information would fail lowering before any body is read.
    let bad = "define available_externally void @bad() { %r = load i32, i32* null ret void }";
    for head in [HEADER, ""] {
        let src = format!("{padding}{head}{FUNCTIONS}{bad}");
        let err = parse_module(&src).unwrap_err();
        assert!(streamed(&src, &opts).is_none());
        let TextError::Parse(actual) = lower_text(&src, &opts).unwrap_err() else {
            panic!("expected a syntax error")
        };
        assert_eq!(format!("{actual:?}"), format!("{err:?}"));
    }
    let src = format!("{padding}{FUNCTIONS}");
    let err = lower_module(&parse_module(&src).unwrap(), &opts).unwrap_err();
    let TextError::Lower(actual) = lower_text(&src, &opts).unwrap_err() else {
        panic!("expected a target error")
    };
    assert_eq!(actual.to_string(), err.to_string());
}
