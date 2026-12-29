use super::prepare;

const HEADER: &str = r#"target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "aarch64-apple-macosx14.0.0"
"#;

fn checked(body: &str) -> String {
    let rewritten = prepare(&format!("{HEADER}{body}")).unwrap();
    let ast = forge_llvm_ir::parse_module(&rewritten).unwrap();
    let lowered = forge_llvm_ir::lower_module(&ast, &Default::default()).unwrap();
    forge::ir::verify::verify_module(&lowered.module).unwrap();
    rewritten
}

#[test]
fn words_keep_high_bits_and_reject_unproven_shifts() {
    let body = r#"@hi = private unnamed_addr constant i256 18446744073709551617, align 16
define private fastcc i256 @read(ptr %0) {
1:
  %2 = load i256, ptr %0, align 1
  %3 = zext i8 8 to i256
  %4 = shl nuw i256 %2, %3
  ret i256 %4
}
define i1 @less(ptr %0) {
1:
  %2 = call fastcc i256 @read(ptr %0)
  %3 = icmp ult i256 %2, 18446744073709551617
  ret i1 %3
}
"#;
    let ir = checked(body);
    assert!(ir.contains("[i64 1, i64 1, i64 0, i64 0]"));
    assert_eq!(ir.matches("icmp ult i64").count(), 4);
    assert_eq!(ir.matches("lshr i64").count(), 3);
    assert!(ir.contains("load [4 x i64], ptr %0, align 1"));
    assert_eq!(checked(&body.replace("i256", "i384")).matches("icmp ult i64").count(), 6);
    for other in [
        body.replace("zext i8 8", "zext i8 64"),
        body.replace("zext i8 8", "zext i8 %0"),
        body.replace("shl nuw i256 %2, %3", "shl nuw i256 %2, %2"),
        body.replace("18446744073709551617", &"9".repeat(90)),
        body.replace("icmp ult", "icmp slt"),
        body.replace("@read", "@forge.sdk.read"),
    ] {
        assert!(prepare(&format!("{HEADER}{other}")).is_none(), "{other}");
    }
    assert!(prepare(body).is_none());
}

#[test]
fn volatile_operations_visit_each_byte_and_non_tail_calls_keep_a_continuation() {
    let ir = checked(
        r#"declare ptr @identity(ptr)
define ptr @copy(ptr %0, ptr %1, i64 %2) {
3:
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 304, i1 true)
  call void @llvm.memset.p0.i64(ptr align 1 %1, i8 0, i64 %2, i1 true)
  %4 = notail call ptr @identity(ptr %0)
  ret ptr %4
}
"#,
    );
    assert!(ir.contains("load volatile i8"));
    assert_eq!(ir.matches("store volatile i8").count(), 3);
    assert_eq!(ir.matches("%empty = icmp eq i64 %len, 0").count(), 2);
    assert!(ir.contains("call ptr @identity(ptr %0)\n  store volatile i8 0"));
}

#[test]
fn short_vector_loads_do_not_overread() {
    let source = r#"define i8 @last(ptr %0) {
1:
  %2 = load <12 x i8>, ptr %0, align 1
  %3 = extractelement <12 x i8> %2, i64 11
  ret i8 %3
}
"#;
    let ir = checked(source);
    assert!(ir.contains("load i96, ptr %0, align 1"));
    assert!(ir.contains("lshr i96 %2, 88"));
    for other in [source.replace("i64 11", "i64 12"), source.replace("load <", "load volatile <")] {
        assert!(prepare(&format!("{HEADER}{other}")).is_none());
    }
}

#[test]
fn overflow_requires_both_projections_and_preserves_every_threshold() {
    let constants = (0..16).map(|k| format!("i16 {k}")).collect::<Vec<_>>().join(", ");
    let body = r#"define i1 @checked(ptr %0) {
1:
  %2 = load <16 x i16>, ptr %0, align 2
  %3 = call { <16 x i16>, <16 x i1> } @llvm.umul.with.overflow.v16i16(<16 x i16> %2, <16 x i16> <VALUES>)
  %4 = extractvalue { <16 x i16>, <16 x i1> } %3, 1
  %5 = call i1 @llvm.vector.reduce.or.v16i1(<16 x i1> %4)
  %6 = extractvalue { <16 x i16>, <16 x i1> } %3, 0
  store <16 x i16> %6, ptr %0, align 2
  ret i1 %5
}
"#
    .replace("VALUES", &constants);
    let ir = checked(&body);
    assert!(ir.contains("icmp ugt <16 x i16> %2, <i16 65535, i16 65535, i16 32767, i16 21845,"));
    assert!(ir.contains("i16 4369>"));
    for other in [
        body.replace("i16 15>", "i16 65536>"),
        body.replace("} %3, 1", "} %3, 0"),
        body.replace("  ret i1", "  %7 = extractvalue { <16 x i16>, <16 x i1> } %3, 0\n  ret i1"),
    ] {
        assert!(prepare(&format!("{HEADER}{other}")).is_none(), "{other}");
    }
}
