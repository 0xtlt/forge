//! End-to-end tests for memory ops, data/TLS/atomics, switches/branches,
//! narrow-bit/loop invariants, large frames/spills, leaf/record CFI unwinding,
//! stack-clash probing, and stack protector canaries.

mod common;

use forge::OptLevel::{O0, O1, O2, O3};
use std::fmt::Write as _;

#[test]
fn mem_loads_stores_carries_aliases_zeroes_and_ops() {
    require_cc!();
    let mut ir = String::from(r#"
func @ld(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i8 v0+3
  v3 = sext.i64 v2
  v4 = load.i16 v0-2
  v5 = uext.i64 v4
  v6 = iconst.i64 3
  v7 = ishl v1, v6
  v8 = iadd v0, v7
  v9 = load.i64 v8
  v10 = load.i32 v0+4092
  v11 = sext.i64 v10
  v12 = load.i64 v0+40000
  v13 = load.i64 v0+5
  v14 = trunc.i32 v1
  v15 = sext.i64 v14
  v16 = iadd v0, v15
  v17 = load.i8 v16
  v18 = uext.i64 v17
  v19 = iadd v3, v5
  v20 = iadd v19, v9
  v21 = iadd v20, v11
  v22 = iadd v21, v12
  v23 = bxor v22, v13
  v24 = iadd v23, v18
  return v24
}
func @st(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = trunc.i8 v1
  store v2, v0+1
  v3 = trunc.i16 v1
  store v3, v0+3
  v4 = trunc.i32 v1
  store v4, v0+5
  store v1, v0+9
  v5 = iconst.i64 0
  store v5, v0+17
  v6 = bitcast.f64 v1
  store v6, v0+25
  v7 = fconst.f32 0x40490fdb
  store v7, v0+33
  v12 = iconst.i64 40000
  v13 = iadd v0, v12
  store v1, v13
  v14 = load.f32 v0+33
  v15 = fpromote.f64 v14
  store v15, v0+48
  return
}
func @carry(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = icmp ult v1, v2
  v4 = uext.i64 v3
  v5 = iadd v0, v4
  v6 = icmp uge v1, v2
  v7 = uext.i64 v6
  v8 = iadd v7, v5
  v9 = icmp ugt v1, v2
  v10 = uext.i64 v9
  v11 = iadd v8, v10
  v12 = icmp ule v1, v2
  v13 = uext.i64 v12
  v14 = iadd v11, v13
  v15 = iconst.i64 7
  v16 = icmp ult v15, v1
  v17 = uext.i64 v16
  v18 = iadd v14, v17
  v19 = icmp ult v1, v15
  v20 = uext.i64 v19
  v21 = iadd v18, v20
  v22 = trunc.i32 v1
  v23 = trunc.i32 v2
  v24 = trunc.i32 v21
  v25 = icmp ult v22, v23
  v26 = uext.i32 v25
  v27 = iadd v24, v26
  v28 = uext.i64 v27
  return v28
}
func @count(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2, block3
block2:
  v7 = iconst.i64 3
  v8 = ishl v4, v7
  v9 = iadd v0, v8
  v10 = load.i64 v9
  v11 = icmp uge v2, v10
  v12 = ishl v5, v7
  v13 = iadd v0, v12
  v14 = load.i64 v13
  store v14, v9
  store v10, v13
  v15 = uext.i64 v11
  v16 = iadd v5, v15
  v17 = iconst.i64 1
  v18 = iadd v4, v17
  jump block1(v18, v16)
block3:
  return v5
}
func @swapidx(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 3
  v4 = ishl v1, v3
  v5 = iadd v0, v4
  v6 = load.i64 v5
  store v2, v5
  v7 = iadd v0, v1
  v8 = load.i8 v7
  v9 = uext.i64 v8
  v10 = trunc.i8 v2
  store v10, v7
  v11 = load.i8 v7
  v12 = uext.i64 v11
  v13 = iadd v6, v9
  v14 = iadd v13, v12
  return v14
}
func @minmax(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = icmp ult v1, v2
  v4 = select v3, v1, v2
  v5 = select v3, v2, v1
  store v4, v0
  store v5, v0+8
  return
}
func @halves(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i32 v0
  v3 = load.i32 v0+4
  v4 = uext.i64 v2
  v5 = uext.i64 v3
  v6 = iconst.i64 32
  v7 = ishl v5, v6
  v8 = bor v4, v7
  store v8, v1
  v9 = iconst.i64 -1
  store v9, v0
  v10 = bor v7, v4
  v11 = load.i64 v0
  v12 = bxor v10, v11
  return v12
}
func @volatile_reads(i64) -> i64 export {
block0(p: i64):
  a = load.i64 volatile p
  b = load.i64 volatile p+128
  c = load.i64 volatile p+8
  ab = iadd a, b
  sum = iadd ab, c
  return sum
}
func @volatile_writes(i64, i64) export {
block0(p: i64, x: i64):
  store volatile x, p
  store volatile x, p+128
  store volatile x, p+8
  return
}
func @read_after_store(i64, f64) -> f64 export {
block0(v0: i64, v1: f64):
  v2 = iconst.i64 9223372036854775792
  v3 = iadd v0, v2
  v4 = load.f64 v3
  v5 = iconst.i64 9223372036854775799
  v6 = iadd v0, v5
  store v1, v6+1
  v7 = iconst.i64 9223372036854775800
  v8 = iadd v0, v7
  v9 = load.f64 v8
  v10 = fadd v4, v9
  return v10
}
func @overlap_wrap(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 9223372036854775804
  v2 = iadd v0, v1
  v3 = iconst.i64 0
  store v3, v2
  v4 = iconst.i64 -9223372036854775808
  v5 = iadd v0, v4
  v6 = iconst.i8 42
  store v6, v5
  v7 = load.i64 v2
  return v7
}
func @sink_slot_reuse(i64, i64) export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(dst: i64, init: i64):
  a = stack_addr ss0
  x = stack_addr ss1
  i0 = load.i64 init
  i1 = load.i64 init+8
  store i0, a
  store i1, a+8
  v0 = load.i64 notrap a
  v1 = load.i64 notrap a+8
  t = iconst.i64 153
  store t, x
  store v0, dst
  store v1, dst+8
  r = load.i64 notrap x
  store r, dst+16
  return
}
func @shift_slot_to_slot(i64, i64) export {
  ss0 = slot 32 align 16
  ss1 = slot 48 align 16
block0(dst: i64, init: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  i0 = load.i64 init
  i1 = load.i64 init+8
  i2 = load.i64 init+16
  i3 = load.i64 init+24
  store i0, a
  store i1, a+8
  store i2, a+16
  store i3, a+24
  v0 = load.i64 notrap a
  v1 = load.i64 notrap a+8
  v2 = load.i64 notrap a+16
  v3 = load.i64 notrap a+24
  store v0, b+8
  store v1, b+16
  store v2, b+24
  store v3, b+32
  w0 = load.i64 notrap b+8
  store w0, dst
  w1 = load.i64 notrap b+16
  store w1, dst+8
  w2 = load.i64 notrap b+24
  store w2, dst+16
  w3 = load.i64 notrap b+32
  store w3, dst+24
  return
}
func @zero100(i64) export {
block0(p: i64):
  v1 = iconst.i8 0
  v2 = iconst.i64 100
  memset p, v1, v2
  return
}
func @zero9(i64) export {
block0(p: i64):
  v1 = iconst.i64 0
  store.i64 v1, p+16
  store.i64 v1, p+24
  store.i64 v1, p+32
  store.i64 v1, p+40
  store.i64 v1, p+48
  store.i64 v1, p+56
  store.i64 v1, p+64
  store.i64 v1, p+72
  store.i64 v1, p+80
  return
}
func @cpyv(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  memcpy v0, v1, v2
  return
}
"#);
    let field_offs = [0x123458i64, -0x123458, 0x123003, 0x123ffe];
    for (i, off) in field_offs.into_iter().enumerate() {
        writeln!(ir, "func @field{i}(i64, i64) -> i64 export {{\nblock0(p: i64, v: i64):\n  old = load.i64 p{off:+}\n  store v, p{off:+}\n  return old\n}}").unwrap();
    }
    let sizes = [1u32, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 127, 128, 129, 192, 193, 255, 256, 383, 384, 385, 1000];
    for &n in &sizes {
        writeln!(
            ir,
            "func @cpy{n}(i64, i64) export {{\nblock0(a: i64, b: i64):\n  n = iconst.i64 {n}\n  memcpy a, b, n\n  return\n}}\n\
             func @set{n}(i64, i8) export {{\nblock0(a: i64, b: i8):\n  n = iconst.i64 {n}\n  memset a, b, n\n  return\n}}\n\
             func @setc{n}(i64) export {{\nblock0(a: i64):\n  v = iconst.i8 -85\n  n = iconst.i64 {n}\n  memset a, v, n\n  return\n}}\n\
             func @mov{n}(i64, i64) export {{\nblock0(a: i64, b: i64):\n  n = iconst.i64 {n}\n  memmove a, b, n\n  return\n}}"
        )
        .unwrap();
    }
    let mut c = String::from(r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t ld(uint8_t*,int64_t), volatile_reads(int64_t*);
void st(uint8_t*,int64_t), minmax(uint64_t*,uint64_t,uint64_t), volatile_writes(int64_t*,int64_t), sink_slot_reuse(uint64_t*,const uint64_t*), shift_slot_to_slot(uint64_t*,const uint64_t*), zero100(unsigned char*), zero9(unsigned char*), cpyv(void*,const void*,uint64_t);
uint64_t carry(uint64_t,uint64_t,uint64_t), count(uint64_t*,uint64_t,uint64_t), swapidx(uint8_t*,uint64_t,uint64_t), halves(uint64_t*,uint64_t*), overlap_wrap(uint64_t);
double read_after_store(uint64_t, double);
"#);
    for i in 0..field_offs.len() { writeln!(c, "uint64_t field{i}(void*, uint64_t);").unwrap(); }
    for &n in &sizes { writeln!(c, "void cpy{n}(void*,const void*), set{n}(void*,uint8_t), setc{n}(void*), mov{n}(void*,const void*);").unwrap(); }
    c += r#"
static uint8_t buf[50000], src[2048], ma[2048], mb[2048], bigdata[0x400000];
static int fails;
static void chk_m(const char *w, int n) { if (memcmp(ma, mb, sizeof ma)) { printf("FAIL %s %d\n", w, n); fails++; } }
static void rst(void) { for (int i = 0; i < 2048; i++) { src[i] = (uint8_t)(i*13+1); ma[i] = mb[i] = (uint8_t)(i*5); } }
static uint64_t wcarry(uint64_t x, uint64_t a, uint64_t b) { return (uint32_t)((uint32_t)(x+(a<b)+(a>=b)+(a>b)+(a<=b)+(7<a)+(a<7)) + ((uint32_t)a<(uint32_t)b)); }
static void showz(const unsigned char *b, int n) { int f=-1,l=-1,h=0; for(int i=0;i<n;i++) if(!b[i]){if(f<0)f=i;l=i;} for(int i=f;i<=l;i++) h+=b[i]!=0; printf("%d %d %d ",f,l,h); }
int main(void) {
  for (int i=0;i<50000;i++) buf[i]=(uint8_t)(i*7+3);
  uint8_t *p = buf + 1000; int16_t h; int32_t w; int64_t tb, tc, td;
  memcpy(&h,p-2,2); memcpy(&w,p+4092,4); memcpy(&tb,p+40000,8); memcpy(&tc,p+5,8); memcpy(&td,p-24,8);
  int64_t wld = (((int64_t)(int8_t)p[3]+(uint16_t)h+td+w+tb)^tc)+p[-3];
  if (ld(p, -3) != wld) fails++;
  memset(buf, 0, sizeof buf); st(buf, 0x1122334455667788);
  uint64_t x; double dd; memcpy(&x,buf+9,8); memcpy(&dd,buf+48,8);
  printf("%02x %02x%02x %02x%02x%02x%02x %llx %d %.5f %llx\n", buf[1],buf[4],buf[3],buf[8],buf[7],buf[6],buf[5],(unsigned long long)x,buf[17]|buf[24],dd,(unsigned long long)*(uint64_t*)(buf+40000));
  uint64_t cv[]={0,1,6,7,8,0x7fffffffffffffffull,0x8000000000000000ull,~0ull,0x100000000ull,0xfffffffful};
  for(int i=0;i<10;i++) for(int j=0;j<10;j++) if(carry(cv[(i+j)%10]*3,cv[i],cv[j])!=wcarry(cv[(i+j)%10]*3,cv[i],cv[j])) fails++;
  uint64_t pa[9]={5,9,1,7,3,8,2,6,4}, pn=count(pa,9,4), psum=0;
  for(uint64_t i=0;i<9;i++){if((i<pn)!=(pa[i]<=4))fails++; psum+=pa[i];} if(pn!=4||psum!=45)fails++;
  uint8_t sbuf[64]; for(int i=0;i<64;i++) sbuf[i]=(uint8_t)(i+1);
  uint64_t old, now; memcpy(&old,sbuf+24,8);
  if(swapidx(sbuf,3,0x1122334455667788ull)!=old+4+0x88) fails++;
  memcpy(&now,sbuf+24,8); if(now!=0x1122334455667788ull||sbuf[3]!=0x88) fails++;
  uint64_t mm[2], m2[2], hs=0x0123456789abcdefull, hd=0; minmax(mm,9,4); minmax(m2,4,9);
  if(mm[0]!=4||mm[1]!=9||m2[0]!=4||m2[1]!=9||halves(&hs,&hd)!=0xfedcba9876543210ull||hd!=0x0123456789abcdefull||hs!=~0ull) fails++;
  int64_t vv[17]={0}; volatile_writes(vv,7); if(volatile_reads(vv)!=21) fails++;
  double dp[]={1.0,2.0}; if(read_after_store((uintptr_t)dp-UINT64_C(9223372036854775792),42.0)!=43.0) fails++;
  uint64_t ow=0; if(overlap_wrap((uintptr_t)&ow-UINT64_C(9223372036854775804))!=(UINT64_C(42)<<32)) fails++;
  uint64_t init[4]={0x1111111111111111ULL,0x2222222222222222ULL,0x3333333333333333ULL,0x4444444444444444ULL}, sd[4]={0}, se[4]={0};
  sink_slot_reuse(sd,init); shift_slot_to_slot(se,init);
  if(sd[0]!=init[0]||sd[1]!=init[1]||sd[2]!=153ULL||memcmp(se,init,32)) fails++;
  unsigned char za[128], zb[128]; memset(za,0xaa,128); memset(zb,0xbb,128); zero100(za+8); zero9(zb);
  showz(za,128); showz(zb,128); printf("\n");
"#;
    for (i, off) in field_offs.into_iter().enumerate() {
        writeln!(c, "  {{ uint64_t fx=0x123456789abcdef0ull, fy; unsigned char *fp=bigdata+0x200000; memcpy(fp+({off}),&fx,8); if(field{i}(fp,~fx)!=fx)fails++; memcpy(&fy,fp+({off}),8); if(fy!=~fx)fails++; }}").unwrap();
    }
    for &n in &sizes {
        writeln!(c, "  rst(); cpy{n}(ma+3,src+1); memcpy(mb+3,src+1,{n}); chk_m(\"cpy\",{n}); rst(); set{n}(ma+1,0x5c); memset(mb+1,0x5c,{n}); chk_m(\"set\",{n}); rst(); setc{n}(ma+2); memset(mb+2,0xab,{n}); chk_m(\"setc\",{n}); rst(); mov{n}(ma+7,ma+3); memmove(mb+7,mb+3,{n}); chk_m(\"mf\",{n}); rst(); mov{n}(ma+3,ma+7); memmove(mb+3,mb+7,{n}); chk_m(\"mb\",{n});").unwrap();
    }
    c += "  rst(); cpyv(ma,src,777); memcpy(mb,src,777); chk_m(\"cpyv\",777);\n  printf(\"fails %d\\n\", fails);\n}\n";
    let want = "88 7788 55667788 1122334455667788 0 3.14159 1122334455667788\n8 107 0 16 87 0 \nfails 0\n";
    common::run_opts("mem_core", &ir, &c, &[O0, O2, O3], want);
    let dis = common::disasm_ir(&ir);
    if !dis.is_empty() {
        let fb = |n: &str| common::func_body(&dis, n).unwrap();
        let vol = format!("{}{}", fb("volatile_reads"), fb("volatile_writes"));
        assert!(!vol.contains("ldp\t") && !vol.contains("stp\t") && !vol.contains("dmb\t") && vol.matches("ldr\t").count() == 3 && vol.matches("str\t").count() == 3);
        let z = format!("{}{}", fb("zero100"), fb("zero9"));
        assert_eq!((z.matches("movi").count(), z.matches("stp\tq").count(), z.matches("xzr").count()), (2, 5, 2));
    }
}

#[test]
fn mem_data_relocs_atomics_and_tls() {
    require_cc!();
    let mut ir = String::from(r#"
decl @c_helper(i64) -> i64 import
data @table hidden rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @c_helper reloc 8 @counter reloc 16 @msg+6
data @msg local rodata align 1 = "hello world\00"
data @counter export data align 8 = "\05\00\00\00\00\00\00\00"
data @zeros export bss align 16 zero 4096
data @weak_val weak data align 4 = "\2a\00\00\00"
data @c_data import data align 8 zero 8
data @tls_counter export tls align 8 = "\07\00\00\00\00\00\00\00"
data @tls_zero hidden tls align 8 zero 16
data @c_tls import tls align 8 zero 8
func @get_counter_addr() -> i64 export { block0: v0 = symbol_addr @counter
  return v0
}
func @bump() -> i64 export { block0: v0 = symbol_addr @counter
  v1 = load.i64 v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store v3, v0
  return v3
}
func @via_table(i64) -> i64 export { sig0 = (i64) -> i64
block0(v0: i64):
  v1 = symbol_addr @table
  v2 = load.i64 v1
  v3 = call_indirect sig0, v2(v0)
  v4 = load.i64 v1+8
  v5 = load.i64 v4
  v6 = iadd v3, v5
  v7 = load.i64 v1+16
  v8 = load.i8 v7
  v9 = uext.i64 v8
  v10 = iadd v6, v9
  return v10
}
func @zeros_sum() -> i64 export { block0:
  v0 = symbol_addr @zeros+4088
  v1 = load.i64 v0
  v2 = symbol_addr @zeros
  v3 = iconst.i64 9
  store v3, v2+4000
  v4 = load.i64 v2+4000
  v5 = iadd v1, v4
  return v5
}
func @local_fn(i64) -> i64 local { block0(v0: i64): v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
func @hidden_fn(i64) -> i64 hidden { block0(v0: i64): v1 = call @local_fn(v0)
  return v1
}
func @weak_fn() -> i64 weak { block0:
  v0 = symbol_addr @weak_val
  v1 = load.i32 v0
  v2 = uext.i64 v1
  v3 = symbol_addr @c_data
  v4 = load.i64 v3
  v5 = iadd v2, v4
  return v5
}
func @far_offset() -> i64 export { block0: v0 = symbol_addr @zeros+1048576
  v1 = symbol_addr @zeros
  v2 = isub v0, v1
  return v2
}
func @adec(i64) -> i64 export { block0(p: i64): k = iconst.i64 1
  o = atomic_rmw.i64 sub seqcst p, k
  return o
}
func @amask8(i64) -> i64 export { block0(p: i64): k = iconst.i8 15
  o = atomic_rmw.i8 and seqcst p, k
  r = uext.i64 o
  return r
}
func @adec32(i64) -> i64 export { block0(p: i64): k = iconst.i32 3
  o = atomic_rmw.i32 sub seqcst p, k
  r = uext.i64 o
  return r
}
func @counter_thread(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = iconst.i64 1
  v5 = atomic_rmw.i64 add relaxed v0, v4
  v6 = iadd v3, v4
  v7 = icmp ult v6, v1
  brif v7, block1(v6), block2
block2:
  return
}
func @tls_counter_addr() -> ptr export { block0: p = tls_addr @tls_counter
  return p
}
func @tls_bump(i64) -> i64 export {
block0(v0: i64):
  v1 = tls_addr @tls_counter
  v2 = load.i64 v1
  v3 = iadd v2, v0
  store v3, v1
  v4 = tls_addr @tls_zero
  v5 = load.i64 v4+8
  v6 = iconst.i64 1
  v7 = iadd v5, v6
  store v7, v4+8
  v8 = iadd v3, v7
  v9 = tls_addr @c_tls
  v10 = load.i64 v9
  v11 = iadd v8, v10
  return v11
}
"#);
    let ops = ["xchg", "add", "sub", "and", "nand", "or", "xor", "smin", "smax", "umin", "umax"];
    let tys = [("i8", 8, "uint8_t"), ("i16", 16, "uint16_t"), ("i32", 32, "uint32_t"), ("i64", 64, "uint64_t")];
    for &(ty, bits, _) in &tys {
        let tr = |v: &str| if bits == 64 { format!("band {v}, {v}") } else { format!("trunc.{ty} {v}") };
        let ex = |v: &str| if bits == 64 { format!("band {v}, {v}") } else { format!("uext.i64 {v}") };
        for op in ops {
            writeln!(ir, "func @rmw_{op}_{ty}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = {}\n  v3 = atomic_rmw.{ty} {op} seqcst v0, v2\n  v4 = {}\n  return v4\n}}", tr("v1"), ex("v3")).unwrap();
        }
        writeln!(ir, "func @cas_{ty}(i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = {}\n  v4 = {}\n  v5 = atomic_cas.{ty} acqrel v0, v3, v4\n  v6 = {}\n  return v6\n}}\nfunc @swap_{ty}(i64, i64, i64) -> i64 export {{\nblock0(e: i64, d: i64, a: i64):\n  ev = {}\n  dv = {}\n  o = atomic_cas.{ty} acqrel a, ev, dv\n  r = {}\n  return r\n}}\nfunc @ld_{ty}(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = atomic_load.{ty} acquire v0\n  v2 = {}\n  return v2\n}}\nfunc @ldr_{ty}(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = atomic_load.{ty} relaxed v0\n  v2 = {}\n  return v2\n}}\nfunc @st_{ty}(i64, i64) export {{\nblock0(v0: i64, v1: i64):\n  v2 = {}\n  atomic_store seqcst v2, v0\n  fence seqcst\n  fence acquire\n  return\n}}", tr("v1"), tr("v2"), ex("v5"), tr("e"), tr("d"), ex("o"), ex("v1"), ex("v1"), tr("v1")).unwrap();
    }
    let mut c = String::from(r#"
#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#ifdef _WIN64
__attribute__((section(".tls$C"), aligned(8))) int64_t c_tls = 1000;
extern int64_t *tls_counter_addr(void);
#define tls_counter (*tls_counter_addr())
#else
_Thread_local int64_t c_tls = 1000;
extern _Thread_local int64_t tls_counter;
#endif
int64_t c_helper(int64_t x){return x+1000;} int64_t c_data = 77; extern int64_t counter;
int64_t *get_counter_addr(void), bump(void), via_table(int64_t), zeros_sum(void), hidden_fn(int64_t), weak_fn(void), far_offset(void), tls_bump(int64_t);
int64_t adec(int64_t*), amask8(uint8_t*), adec32(uint32_t*); void counter_thread(int64_t*, int64_t);
"#);
    for &(ty, _, _) in &tys {
        for op in ops { writeln!(c, "uint64_t rmw_{op}_{ty}(void*, uint64_t);").unwrap(); }
        writeln!(c, "uint64_t cas_{ty}(void*,uint64_t,uint64_t), swap_{ty}(uint64_t,uint64_t,void*), ld_{ty}(void*), ldr_{ty}(void*); void st_{ty}(void*,uint64_t);").unwrap();
    }
    c += r#"
static int64_t ctr; static void *worker(void *p){(void)p;counter_thread(&ctr,100000);return 0;}
static void *th(void *p){(void)p;int64_t a=tls_bump(1),b=tls_bump(2);return (void*)(intptr_t)(a*100000+b);}
int main(void) {
  int64_t b1=bump(), b2=bump();
  printf("%d %lld %lld %lld %lld %lld %lld %lld %lld\n", get_counter_addr()==&counter, (long long)b1,(long long)b2,(long long)counter,(long long)via_table(5),(long long)zeros_sum(),(long long)hidden_fn(21),(long long)weak_fn(),(long long)far_offset());
  int64_t ax=10; uint8_t ab=0xab; uint32_t aw=2;
  int64_t aa=adec(&ax), am=amask8(&ab), ad=adec32(&aw);
  printf("%lld %lld %lld %u %lld %u\n", (long long)aa,(long long)ax,(long long)am,ab,(long long)ad,aw);
  int fails = 0; uint64_t old;
"#;
    let vals: [(u64, u64); 3] = [(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210), (5, 3), (0x80, 0x7f)];
    for &(ty, bits, cty) in &tys {
        let mask: u64 = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
        let sx = |v: u64| if bits == 64 { v as i64 } else { ((v << (64 - bits)) as i64) >> (64 - bits) };
        for op in ops {
            for &(a, b) in &vals {
                let (am, bm) = (a & mask, b & mask);
                let new = match op {
                    "xchg" => bm, "add" => am.wrapping_add(bm), "sub" => am.wrapping_sub(bm), "and" => am & bm,
                    "nand" => !(am & bm), "or" => am | bm, "xor" => am ^ bm,
                    "smin" => if sx(am) < sx(bm) { am } else { bm }, "smax" => if sx(am) > sx(bm) { am } else { bm },
                    "umin" => am.min(bm), _ => am.max(bm),
                } & mask;
                writeln!(c, "  {{{cty} x=({cty}){am:#x}ull;old=rmw_{op}_{ty}(&x,{b:#x}ull|0xdead000000000000ull*({bits}<64));if(old!={am:#x}ull||x!=({cty}){new:#x}ull)fails++;}}").unwrap();
            }
        }
        writeln!(c, "  {{{cty} x=7;old=cas_{ty}(&x,7|({bits}<64?0xbeef000000000000ull:0),9);if(old!=7||x!=9)fails++;old=cas_{ty}(&x,7,11);if(old!=9||x!=9)fails++;st_{ty}(&x,{mask:#x}ull);if(ld_{ty}(&x)!={mask:#x}ull||ldr_{ty}(&x)!={mask:#x}ull)fails++;x=128;old=swap_{ty}(128|({bits}<64?0xbeef000000000000ull:0),7,&x);if(old!=128||x!=7)fails++;old=swap_{ty}(128,9,&x);if(old!=7||x!=7)fails++;}}").unwrap();
    }
    c += r#"
  pthread_t t[4], tt; void *tr;
  for(int i=0;i<4;i++) pthread_create(&t[i],0,worker,0);
  for(int i=0;i<4;i++) pthread_join(t[i],0);
  int64_t ta=tls_bump(10), tb=tls_bump(10);
  pthread_create(&tt,0,th,0); pthread_join(tt,&tr);
  printf("%d %lld | %lld %lld %lld %lld\n", fails, (long long)ctr, (long long)ta, (long long)tb, (long long)(int64_t)(intptr_t)tr, (long long)tls_counter);
}
"#;
    let want = "1 6 7 7 1131 9 42 119 1048576\n10 9 171 11 2 4294967295\n0 400000 | 1018 1029 100901012 27\n";
    common::run_opts("data_atom_tls", &ir, &c, &[O0, O2], want);
    let dis = common::disasm_ir(&ir);
    if !dis.is_empty() {
        for f in ["adec", "amask8", "adec32"] {
            let b = common::func_body(&dis, f).unwrap();
            assert!(!b.contains("neg\t") && !b.contains("mvn\t"), "{f}:\n{b}");
        }
    }
    if common::test_triple().starts_with("x86_64") && common::test_triple().contains("linux") {
        for opt_level in [O0, O2] {
            let opts = forge::CompileOptions { opt_level, verify: true, threads: 1, tls: forge::TlsOptions::executable(), ..common::options() };
            assert_eq!(common::run_object("tls-exec", common::compile_ir_with(&ir, &opts), &c), want, "{opt_level:?}");
        }
    }
}

#[test]
fn mem_switches_jump_tables_and_branch_tails() {
    require_cc!();
    let mut ir = String::from("decl @c_bump(i64) -> i64 import\ndecl @c_side(i64) -> i64 import\ndecl @c_note(i64) -> i64 import\ndecl @ext(i64) -> i64 import\nfunc @dense(i32) -> i64 export {\nblock0(v0: i32):\n  switch v0, block99 [");
    ir += &(0..20).filter(|k| k % 7 != 3).map(|k| format!("{}: block{}", k + 10, k + 1)).collect::<Vec<_>>().join(", ");
    ir += "]\n";
    for k in (0..20).filter(|k| k % 7 != 3) { writeln!(ir, "block{}:\n  r{k} = iconst.i64 {}\n  return r{k}", k + 1, k * 11 + 1).unwrap(); }
    ir += "block99:\n  d = iconst.i64 -1\n  return d\n}\n";
    for (name, n) in [("jt_byte", 3usize), ("jt_half", 400), ("jt_word", 40000)] {
        let cs = (0..10).map(|k| format!("{k}: block{}", k + 1)).collect::<Vec<_>>().join(", ");
        writeln!(ir, "func @{name}(i64, i64) -> i64 export {{\nblock0(sel: i64, x: i64):\n  switch sel, block11 [{cs}]\nblock1:\n  a0 = call @c_bump(x)").unwrap();
        for k in 1..n { writeln!(ir, "  a{k} = call @c_bump(a{})", k - 1).unwrap(); }
        writeln!(ir, "  return a{}", n - 1).unwrap();
        for k in 2..=10 { writeln!(ir, "block{k}:\n  k{k} = iconst.i64 {}\n  r{k} = iadd x, k{k}\n  return r{k}", k * 100).unwrap(); }
        ir += "block11:\n  d = iconst.i64 -1\n  return d\n}\n";
    }
    for (name, tags, vals) in [("uniform", [0, 1, 2, 3], [42, 42, 42, 42]), ("hole", [0, 1, 3, 4], [42, 42, 42, 42]), ("distinct", [0, 1, 2, 3], [42, 43, 44, 45])] {
        writeln!(ir, "func @{name}(i64) -> i64 export {{\nblock0(tag: i64):\n  switch tag, block5 [{}: block1, {}: block2, {}: block3, {}: block4]", tags[0], tags[1], tags[2], tags[3]).unwrap();
        for (i, v) in vals.iter().enumerate() { writeln!(ir, "block{}:\n  v{i} = iconst.i64 {v}\n  jump block6(v{i})", i + 1).unwrap(); }
        ir += "block5:\n  miss = iconst.i64 7\n  return miss\nblock6(res: i64):\n  return res\n}\n";
    }
    ir += r#"
func @sparse(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1
  switch v0, block9(v1) [0: block1, 7: block2, 100: block3, 4096: block4, 100000: block5, 18446744073709551615: block6, 9223372036854775808: block7, 33: block8(v0)]
block1: v10 = iconst.i64 10
  return v10
block2: v11 = iconst.i64 11
  return v11
block3: v12 = iconst.i64 12
  return v12
block4: v13 = iconst.i64 13
  return v13
block5: v14 = iconst.i64 14
  return v14
block6: v15 = iconst.i64 15
  return v15
block7: v16 = iconst.i64 16
  return v16
block8(v17: i64): v18 = iconst.i64 1000
  v19 = iadd v17, v18
  jump block9(v19)
block9(v20: i64): return v20
}
func @narrow_sw(i8) -> i64 export {
block0(v0: i8):
  switch v0, block3 [255: block1, 1: block2, 2: block2, 3: block1, 4: block2]
block1: v1 = iconst.i64 1
  return v1
block2: v2 = iconst.i64 2
  return v2
block3: v3 = iconst.i64 3
  return v3
}
func @tree(i64) -> i64 export {
block0(v0: i64): switch v0, block3 [0: block1, 100: block2]
block1: v1 = iconst.i64 10
  return v1
block2: v2 = iconst.i64 20
  return v2
block3: v3 = iconst.i64 30
  return v3
}
func @xjump(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(a: i64, n: i64):
  p = stack_addr ss0
  brif a, block1, block2
block1: r1 = call @c_side(a)
  store r1, p
  jump block3
block2: r2 = call @c_side(n)
  store r2, p
  jump block3
block3: v = load.i64 p
  k = iconst.i64 1
  r = iadd v, k
  return r
}
func @xloop(i64, i64) -> i64 export {
block0(n: i64, m: i64): z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64): c = icmp ult i, n
  brif c, block2, block5
block2: o = iconst.i64 1
  b = band i, o
  brif b, block3, block4
block3: t3 = iadd acc, m
  i3 = iadd i, o
  jump block1(i3, t3)
block4: t4 = isub acc, i
  i4 = iadd i, o
  jump block1(i4, t4)
block5: return acc
}
func @cfw(i64, i64) -> i64 export {
block0(a: i64, b: i64): brif a, block1, block2
block1: z = iconst.i64 0
  o = iconst.i64 7
  jump block5(z, o, b)
block2: brif b, block3, block4
block3: k = iconst.i64 70000
  jump block5(k, k, a)
block4: w = call @c_side(a)
  m = iconst.i64 -1
  h = iconst.i64 0x123456789abcdef0
  jump block5(m, h, w)
block5(x: i64, y: i64, q: i64): t = iadd x, x
  u = iadd t, y
  r = bxor u, q
  return r
}
func @sib(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, p: i64): brif a, block1, block2
block1: x1 = call @c_side(a)
  store b, p
  store b, p+24
  store b, p+48
  store b, p+72
  jump block4(x1)
block2: brif b, block3, block5
block3: x3 = call @c_side(b)
  store b, p
  store b, p+24
  store b, p+48
  store b, p+72
  jump block4(x3)
block5: k = iconst.i64 5
  jump block4(k)
block4(r: i64): v = load.i64 p+48
  s = iadd r, v
  return s
}
func @calltail(i64, i64) -> i64 export {
block0(a: i64, b: i64): brif a, block1, block2
block1: x = iadd a, b
  r1 = call @c_side(x)
  jump block4(r1)
block2: brif b, block3, block5
block3: cold
  y = isub b, a
  r3 = call @c_side(y)
  jump block4(r3)
block5: k = iconst.i64 5
  jump block4(k)
block4(r: i64): s = iadd r, a
  return s
}
func @inv(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64): brif b, block1, block5
block5: trap 1
block1: brif c, block6, block7
block6: brif a, block3, block4
block2: trap 1
block3: v1 = iconst.i64 10
  return v1
block4: v2 = iconst.i64 20
  return v2
block7: brif a, block2, block4
}
func @pick(i64, i64, i64) export {
block0(p: i64, a: i64, b: i64): r = call @c_note(a)
  brif a, block1, block2
block1: m = iconst.i64 -1
  store m, p
  return
block2: brif b, block3, block4
block3: n = iconst.i64 9
  store n, p+8
  jump block5
block4: r2 = call @c_note(b)
  m2 = iconst.i64 -1
  store m2, p
  jump block5
block5: return
}
func @skip(i64, i64) -> i64 export {
block0(p: i64, end: i64): v0 = iconst.i64 32
  v1 = iadd p, v0
  jump block1(v1)
block1(q: i64): v2 = load.i32 q
  v3 = iconst.i32 5
  v4 = icmp eq v2, v3
  brif v4, block2, block3
block2: v5 = icmp eq q, end
  brif v5, block3, block4
block4: v6 = iconst.i64 32
  v7 = iadd q, v6
  jump block1(v7)
block3: return q
}
func @fill(i64, i64, i64) -> i64 export {
block0(p: i64, n: i64, x: i64): jump block1(p, n)
block1(q: i64, i: i64): v0 = iconst.i64 16
  v1 = iadd q, v0
  store.i64 x, v1
  v2 = iconst.i64 1
  v3 = isub i, v2
  brif v3, block1(v1, v3), block2
block2: return v1
}
func @chain(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, p: i64): brif a, block1, block2
block2: v2 = call @ext(p)
  jump block3(v2)
block1: brif b, block4, block3(a)
block4: v1 = iconst.i64 7
  return v1
block3(x: i64): v3 = load.i64 p
  v4 = iadd v3, x
  v5 = call @ext(v4)
  v6 = iadd v5, x
  return v6
}
func @either(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64): v1 = icmp eq a, b
  brif v1, block2, block1
block1: v2 = icmp ult c, d
  brif v2, block2, block3
block3: v3 = iconst.i64 0
  return v3
block2: v4 = iconst.i64 1
  return v4
}
func @both(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64): v1 = icmp eq a, b
  brif v1, block2, block1
block1: v2 = icmp ult c, d
  brif v2, block2, block3
block2: v4 = iconst.i64 10
  return v4
block3: v3 = iconst.i64 20
  return v3
}
func @any3(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64): v1 = icmp slt a, b
  brif v1, block2, block1
block1: v2 = iconst.i64 7
  v3 = icmp eq c, v2
  brif v3, block2, block4
block4: v5 = iconst.i64 -3
  v6 = icmp eq d, v5
  brif v6, block2, block3
block3: v7 = iconst.i64 0
  return v7
block2: v8 = iconst.i64 1
  return v8
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t c_bump(int64_t x){return x+1;} int64_t c_side(int64_t x){return x*3+1;} int64_t c_note(int64_t x){return x+1;} int64_t ext(int64_t x){return x>1000?5:x*2;}
int64_t dense(int32_t), sparse(int64_t), narrow_sw(int64_t), jt_byte(int64_t,int64_t), jt_half(int64_t,int64_t), jt_word(int64_t,int64_t);
int64_t xjump(int64_t,int64_t), xloop(int64_t,int64_t), cfw(int64_t,int64_t), sib(int64_t,int64_t,int64_t*), calltail(int64_t,int64_t), inv(int64_t,int64_t,int64_t), chain(int64_t,int64_t,int64_t*);
int64_t either(int64_t,int64_t,uint64_t,uint64_t), both(int64_t,int64_t,uint64_t,uint64_t), any3(int64_t,int64_t,int64_t,int64_t);
uint64_t uniform(uint64_t), hole(uint64_t), distinct(uint64_t), *fill(uint64_t*,uint64_t,uint64_t);
void pick(int64_t*,int64_t,int64_t);
struct e { uint32_t tag, pad[7]; }; struct e *skip(struct e*, struct e*);
#define L(x) (long long)(x)
int main(void) {
  int bad = 0;
  for (int i=5;i<35;i++) { int k=i-10; int64_t w=(k>=0&&k<20&&k%7!=3)?k*11+1:-1; if(dense(i)!=w) bad++; }
  if (dense(-2147483647-1)!=-1) bad++;
  int64_t sx[]={0,7,100,4096,100000,-1,(int64_t)0x8000000000000000ull,33,34,5}, sw[]={10,11,12,13,14,15,16,1033,1,1};
  for(int i=0;i<10;i++) if(sparse(sx[i])!=sw[i]) bad++;
  int64_t nx[]={0x7700,1,0x102,3,0xff04,0xff,5}, nw[]={3,2,2,1,2,1,3};
  for(int i=0;i<7;i++) if(narrow_sw(nx[i])!=nw[i]) bad++;
  int64_t (*jts[])(int64_t,int64_t)={jt_byte,jt_half,jt_word}; int64_t jn[]={3,400,40000};
  for(int j=0;j<3;j++) for(int64_t s=-1;s<12;s++) { int64_t w=s==0?7+jn[j]:(s>=1&&s<=9?(s+1)*100+7:-1); if(jts[j](s,7)!=w) bad++; }
  for(uint64_t x=0;x<8;x++) { if(uniform(x)!=(x<4?42:7)||hole(x)!=((x<2||x==3||x==4)?42:7)||distinct(x)!=(x<4?42+x:7)) bad++; }
  if(uniform(~0ull)!=7||hole(~0ull)!=7||distinct(~0ull)!=7) bad++;
  int64_t sbuf[10]={0}, pk[6]={0}, m=100;
  int64_t r1=sib(2,7,sbuf), r2=sib(0,3,sbuf), r3=sib(0,0,sbuf);
  pick(&pk[0],1,0); pick(&pk[2],0,1); pick(&pk[4],0,0);
  struct e es[8]={{1},{5},{5},{5},{7},{5},{5},{5}}; uint64_t fw[9]={0}, *fr=fill(fw,4,9);
  printf("%d | %lld %lld %lld %lld | %lld %lld %lld | %lld %lld %lld %lld %lld | %lld %lld %lld | %lld %lld %lld\n", bad,
         L(xjump(5,7)),L(xjump(0,7)),L(xloop(10,100)),L(xloop(0,5)), L(cfw(1,9)),L(cfw(0,5)),L(cfw(0,0)),
         L(r1),L(r2),L(r3),L(sbuf[0]),L(sbuf[9]), L(calltail(2,3)),L(calltail(0,4)),L(calltail(0,0)), L(inv(1,1,1)),L(inv(0,1,1)),L(inv(0,1,0)));
  printf("%lld %lld %lld %lld %lld %lld | %ld %ld %ld %ld %llu %llu %llu %llu %llu | %lld %lld %lld\n",
         L(pk[0]),L(pk[1]),L(pk[2]),L(pk[3]),L(pk[4]),L(pk[5]),
         (long)(skip(es,es+7)-es),(long)(skip(es+4,es+7)-es),(long)(skip(es+4,es+6)-es),(long)(fr-fw),(unsigned long long)fw[0],(unsigned long long)fw[1],(unsigned long long)fw[2],(unsigned long long)fw[8],(unsigned long long)fw[7],
         L(chain(1,1,&m)),L(chain(3,0,&m)),L(chain(0,0,&m)));
  printf("%lld%lld%lld%lld %lld %lld %lld %lld %lld%lld%lld%lld%lld\n",
         L(either(1,1,5,2)),L(either(1,2,2,5)),L(either(1,2,5,2)),L(either(3,3,1,9)),
         L(both(1,1,5,2)),L(both(1,2,2,5)),L(both(1,2,5,2)),L(both(1,2,5,5)),
         L(any3(1,2,0,0)),L(any3(2,1,7,0)),L(any3(2,1,0,-3)),L(any3(2,2,8,3)),L(any3(-5,-6,6,-2)));
}
"#;
    let want = "0 | 17 23 480 0 | 14 210000 1311768467463790319 | 14 13 8 3 3 | 18 13 5 | 10 20 20\n\
                -1 0 0 9 -1 0 | 4 7 6 8 0 0 9 9 0 | 7 209 215\n\
                1101 10 10 20 20 11100\n";
    common::run_opts("switches_branches", &ir, c, &[O0, O1, O2, O3], want);
    let dis = common::disasm_ir(&ir);
    if !dis.is_empty() {
        let fb = |n: &str| common::func_body(&dis, n).unwrap();
        assert!(fb("jt_byte").contains("ldrb\tw17, [x16") && fb("jt_half").contains("ldrsh\tx17, [x16") && fb("jt_word").contains("ldrsw\tx17, [x16"));
        assert!(fb("tree").contains("cbz\tx0") && !fb("tree").contains("#0x0"));
        assert_eq!(fb("xjump").matches("str\tx0, [sp").count(), 1);
        assert_eq!(fb("sib").matches("#0x48]").count(), 1);
        assert_eq!(fb("calltail").matches("\tbl\t").count(), 1);
        assert!(fb("inv").matches("brk").count() == 1 && fb("inv").matches("\tb\t").count() <= 1);
        assert!(fb("skip").contains("[x0, #0x20]!") && fb("fill").contains("#0x10]!"));
        assert_eq!(fb("chain").matches("\tb\t").count(), 0);
        let cc = format!("{}{}{}", fb("either"), fb("both"), fb("any3"));
        assert_eq!((cc.matches("ccm").count(), cc.matches("\tb.").count()), (4, 3));
    }

    // Exhaustive jump table with `unreachable_traps` + long branches (48 KiB tbz & 1.2 MiB b.cond).
    let ex_ir = "unreachable_traps\nfunc @dispatch(i64, i64) -> i64 export {\nblock0(tag: i64, p: i64):\n  switch tag, block5 [7: block1, 8: block2, 10: block3, 11: block4]\nblock1: a = load.i64 p\n  return a\nblock2: b = load.i64 p+8\n  return b\nblock3: c = load.i64 p+16\n  return c\nblock4: d = load.i64 p+24\n  return d\nblock5: trap 1\n}\n";
    let ex_c = "#include <stdint.h>\n#include <stdio.h>\nuint64_t dispatch(uint64_t, const uint64_t *);\nint main(void){uint64_t v[]={17,3,91,42},t[]={7,8,10,11};for(int i=0;i<4;i++)if(dispatch(t[i],v)!=v[i])return 1;puts(\"ok\");}\n";
    common::run_opts("exhaustive_dispatch", ex_ir, ex_c, &[O0, O3], "ok\n");

    let mut lb = String::new();
    for (name, n, cond) in [("mid", 12_000, true), ("huge", 300_000, false)] {
        writeln!(lb, "func @{name}(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n{}  brif c, block2, block1\nblock1:\n  x0 = iadd a, b", if cond { "  m = iconst.i64 4\n  t = band a, m\n  z = iconst.i64 0\n  c = icmp ne t, z\n" } else { "  c = icmp slt a, b\n" }).unwrap();
        for k in 1..n { writeln!(lb, "  x{k} = iadd x{}, a", k - 1).unwrap(); }
        writeln!(lb, "  return x{}\nblock2:\n  r = iadd a, b\n  return r\n}}", n - 1).unwrap();
    }
    lb += "func @mix(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  c = icmp slt a, b\n  brif c, block3, block1\nblock1:\n  m = iconst.i64 4\n  t = band a, m\n  z = iconst.i64 0\n  d = icmp ne t, z\n  brif d, block3, block2\nblock2:\n  x0 = iadd a, b\n";
    for k in 1..12_000 { writeln!(lb, "  x{k} = iadd x{}, a", k - 1).unwrap(); }
    lb += "  return x11999\nblock3:\n  r = isub a, b\n  return r\n}\n";
    let lb_c = "#include <stdio.h>\n#include <stdint.h>\nint64_t mid(int64_t,int64_t), huge(int64_t,int64_t), mix(int64_t,int64_t);\nint main(void){printf(\"%lld %lld %lld %lld | %lld %lld %lld\\n\",(long long)mid(4,1),(long long)mid(3,1),(long long)huge(1,2),(long long)huge(2,1),(long long)mix(1,2),(long long)mix(4,1),(long long)mix(3,1));}\n";
    assert_eq!(common::run("longbr", &lb, lb_c), "5 36001 3 600001 | -1 3 36001\n");
}

#[test]
fn mem_narrow_bits_loops_and_boolean_compares() {
    require_cc!();
    let mut ir = String::from(r#"
func @equal_words(i64, i64, i64) -> i8 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  shift = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  next = iadd i, one
  offset = ishl i, shift
  ap = iadd a, offset
  bp = iadd b, offset
  av = load.i64 ap
  bv = load.i64 bp
  same = icmp eq av, bv
  brif same, block1(next), block4
block3: yes = iconst.i8 1
  return yes
block4: no = iconst.i8 0
  return no
}
"#);
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\nuint8_t equal_words(const uint64_t*,const uint64_t*,uint64_t);\n");
    let (mut chk_sh, mut chk_sel, mut chk_lp, mut chk_bc) = (String::new(), String::new(), String::new(), String::new());
    for bits in [8, 16, 32] {
        for signed in [false, true] {
            for shift in [63 - bits, 64 - bits, 63] {
                let ext = if signed { "sext" } else { "uext" };
                let n = format!("sh_{bits}_{ext}_{shift}");
                writeln!(ir, "func @{n}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  l = trunc.i{bits} x\n  w = {ext}.i64 l\n  a = iconst.i64 {shift}\n  m = ishl w, a\n  r = bor m, y\n  return r\n}}").unwrap();
                writeln!(c, "uint64_t {n}(uint64_t, uint64_t);").unwrap();
                let ty = format!("{}int{bits}_t", if signed { "" } else { "u" });
                writeln!(chk_sh, "if({n}(x,y)!=(((uint64_t)({ty})x<<{shift})|y))return 1;").unwrap();
            }
        }
        for loaded in [false, true] {
            let n = format!("lp_{bits}_{loaded}");
            let seed = if loaded { format!("seed = load.i{bits} p") } else { format!("seed = trunc.i{bits} x") };
            writeln!(ir, "func @{n}(i64, i64, i64) -> i64 export {{\nblock0(p: i64, x: i64, cnt: i64):\n  {seed}\n  jump block1(seed, cnt)\nblock1(v: i{bits}, n: i64):\n  brif n, block2, block3\nblock2:\n  one = iconst.i64 1\n  left = isub n, one\n  jump block1(v, left)\nblock3:\n  r = uext.i64 v\n  return r\n}}").unwrap();
            writeln!(c, "uint64_t {n}(void*,uint64_t,uint64_t);").unwrap();
            writeln!(chk_lp, "if({n}(&x,x,n)!=(uint{bits}_t)x)return 2;").unwrap();
        }
    }
    for (n, op, exp) in [
        ("ws_ch", "select f, a, b", "f?(uint32_t)x:(uint32_t)y"), ("ws_smin", "smin a, b", "(int32_t)x<(int32_t)y?(uint32_t)x:(uint32_t)y"),
        ("ws_smax", "smax a, b", "(int32_t)x>(int32_t)y?(uint32_t)x:(uint32_t)y"), ("ws_umin", "umin a, b", "(uint32_t)x<(uint32_t)y?(uint32_t)x:(uint32_t)y"),
        ("ws_umax", "umax a, b", "(uint32_t)x>(uint32_t)y?(uint32_t)x:(uint32_t)y"),
    ] {
        writeln!(ir, "func @{n}(i64, i64, i8) -> i64 export {{\nblock0(x: i64, y: i64, f: i8):\n  a = trunc.i32 x\n  b = trunc.i32 y\n  ch = {op}\n  w = uext.i64 ch\n  return w\n}}").unwrap();
        writeln!(c, "uint64_t {n}(uint64_t,uint64_t,uint8_t);").unwrap();
        writeln!(chk_sel, "if({n}(x,y,f)!=(uint64_t)({exp}))return 3;").unwrap();
    }
    let conds = [("eq","==",false),("ne","!=",false),("slt","<",true),("sle","<=",true),("sgt",">",true),("sge",">=",true),("ult","<",false),("ule","<=",false),("ugt",">",false),("uge",">=",false)];
    for bits in [8, 32, 64] {
        for (i, &(cc, cmp, s1)) in conds.iter().enumerate() {
            let (cc2, cmp2, s2) = conds[(i + 3) % conds.len()];
            for form in 0..6 {
                let n = format!("bc_{bits}_{i}_{form}");
                let op = ["band x, y", "bor x, y", "select x, y, zero", "select x, zero, y", "select x, y, one", "select x, one, y"][form];
                writeln!(ir, "func @{n}(i{bits},i{bits},i{bits},i{bits}) -> i8 export {{\nblock0(a: i{bits},b: i{bits},c: i{bits},d: i{bits}):\n  x = icmp {cc} a, b\n  y = icmp {cc2} c, d\n  zero = iconst.i8 0\n  one = iconst.i8 1\n  z = {op}\n  return z\n}}").unwrap();
                writeln!(c, "uint8_t {n}(uint{bits}_t,uint{bits}_t,uint{bits}_t,uint{bits}_t);").unwrap();
                let (t1, t2) = (format!("{}int{bits}_t", if s1 { "" } else { "u" }), format!("{}int{bits}_t", if s2 { "" } else { "u" }));
                let exp = ["x&&y", "x||y", "x?y:0", "x?0:y", "x?y:1", "x?1:y"][form];
                writeln!(chk_bc, "{{int x=({t1})a {cmp} ({t1})b,y=({t2})c {cmp2} ({t2})d;if({n}(a,b,c,d)!=({exp}))return 4;}}").unwrap();
            }
        }
    }
    write!(
        c,
        "int main(void){{\n  uint64_t vs[]={{0,1,127,128,255,256,0xffff0000ffff0080ull,0x7fffffff,0x80000000,0xffffffff,0x7fffffffffffffffull,0x8000000000000000ull,UINT64_MAX}};\n\
         for(int i=0;i<13;i++){{uint64_t x=vs[i];for(int n=0;n<5;n++){{{chk_lp}}}for(int j=0;j<13;j++){{uint64_t y=vs[j];{chk_sh}for(int f=0;f<2;f++){{{chk_sel}}}}}}}\n\
         for(int i=0;i<13;i++)for(int j=0;j<13;j++)for(int k=0;k<13;k++){{uint64_t a=vs[i],b=vs[j],c=vs[k],d=vs[(i+j+k)%13];{chk_bc}}}\n\
         uint64_t ea[64],eb[64];for(int i=0;i<64;i++)ea[i]=eb[i]=(uint64_t)i*0x123456789abcdefull;\n\
         for(int n=0;n<=64;n++){{if(!equal_words(ea,eb,n))return 5;for(int i=0;i<n;i++){{eb[i]^=1;if(equal_words(ea,eb,n))return 6;eb[i]^=1;}}}}\n\
         puts(\"ok\");}}\n"
    ).unwrap();
    common::run_opts("narrow_bits_loops", &ir, &c, &[O0, O3], "ok\n");
}

#[test]
fn mem_large_frames_pressure_and_trap() {
    require_cc!();
    let mut ir = String::from(r#"
decl @c_fill(i64) -> i64 import
decl @c_sum(i64) -> i64 import
decl @c_mix(i64, f64) -> i64 import
decl @c_check(i64, i64) -> i64 import
decl @c_scribble(i64) -> i64 import
func @bigframe_pairs(i64, i64) -> i64 export {
  ss0 = slot 1024 align 8
  ss1 = slot 528 align 8
  ss2 = slot 8192 align 8
  ss3 = slot 16 align 8
  ss4 = slot 64 align 8
  ss5 = slot 528 align 8
block0(a: i64, b: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  p3 = stack_addr ss3
  p4 = stack_addr ss4
  p5 = stack_addr ss5
  store a, p1
  store b, p1+8
  store b, p3
  store a, p3+8
  store a, p5+64
  store b, p5+72
  r0 = call @c_fill(p0)
  r2 = call @c_fill(p2)
  r4 = call @c_fill(p4)
  x = load.i64 p1
  y = load.i64 p1+8
  z = load.i64 p3
  w = load.i64 p3+8
  k2 = iconst.i64 2
  k4 = iconst.i64 4
  k8 = iconst.i64 8
  y2 = imul y, k2
  z4 = imul z, k4
  w8 = imul w, k8
  s0 = iadd x, y2
  s1 = iadd s0, z4
  s2 = iadd s1, w8
  s3 = iadd s2, r0
  s4 = iadd s3, r2
  s5 = iadd s4, r4
  u = load.i64 p5+64
  t = load.i64 p5+72
  k16 = iconst.i64 16
  k32 = iconst.i64 32
  u16 = imul u, k16
  t32 = imul t, k32
  s6 = iadd s5, u16
  s7 = iadd s6, t32
  return s7
}
func @farpairs(i64, i64) -> i64 export {
  ss0 = slot 4096 align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  store a, p+2048
  store b, p+2056
  store b, p+2064
  store a, p+2072
  store a, p+2080
  store a, p+2088
  r = call @c_fill(p)
  x0 = load.i64 p+2048
  x1 = load.i64 p+2056
  x2 = load.i64 p+2064
  x3 = load.i64 p+2072
  x4 = load.i64 p+2080
  x5 = load.i64 p+2088
  k2 = iconst.i64 2
  k4 = iconst.i64 4
  k8 = iconst.i64 8
  k16 = iconst.i64 16
  k32 = iconst.i64 32
  y1 = imul x1, k2
  y2 = imul x2, k4
  y3 = imul x3, k8
  y4 = imul x4, k16
  y5 = imul x5, k32
  s1 = iadd x0, y1
  s2 = iadd s1, y2
  s3 = iadd s2, y3
  s4 = iadd s3, y4
  s5 = iadd s4, y5
  s6 = iadd s5, r
  return s6
}
func @slotcopy(i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(a: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  r = call @c_fill(p)
  x0 = load.i64 p
  store x0, q
  x1 = load.i64 p+8
  store x1, q+8
  x2 = load.i64 p+16
  store x2, q+16
  x3 = load.i64 p+24
  store x3, q+24
  r2 = call @c_sum(q)
  s = iadd r, r2
  return s
}
func @bigframe_align(i64) -> i64 export {
  ss0 = slot 100000 align 8
  ss1 = slot 64 align 64
  ss2 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0+99992
  store v0, v1
  v2 = stack_addr ss1
  store v0, v2+8
  v3 = stack_addr ss2
  store v0, v3
  v4 = iconst.i64 64
  v5 = call @c_check(v2, v4)
  v6 = load.i64 v1
  v7 = load.i64 v3
  v8 = iadd v6, v7
  v9 = iadd v5, v8
  return v9
}
"#);
    let page_sizes: Vec<u32> = (4032..=4120).step_by(8).collect();
    for &n in &page_sizes {
        writeln!(ir, "func @page{n}(i64) -> i64 export {{\n  ss0 = slot {n} align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  store v0, v1\n  store v0, v1+8\n  store v0, v1+16\n  v2 = stack_addr ss0+{}\n  store v0, v2\n  v3 = call @c_scribble(v1)\n  v4 = load.i64 v1\n  v5 = load.i64 v2\n  v6 = iadd v4, v5\n  v7 = iadd v6, v3\n  return v7\n}}", n - 8).unwrap();
    }
    // 40 int + 20 float live values across calls and a loop.
    let (ni, nf) = (40, 20);
    ir += "func @pressure(i64, f64) -> i64 export {\nblock0(a: i64, fa: f64):\n";
    for k in 0..ni { writeln!(ir, "  k{k} = iconst.i64 {}\n  x{k} = imul a, k{k}", k * 7 + 3).unwrap(); }
    for k in 0..nf { writeln!(ir, "  fk{k} = fconst.f64 {:#x}\n  f{k} = fmul fa, fk{k}", (k as f64 + 1.5).to_bits()).unwrap(); }
    ir += "  z = iconst.i64 0\n  jump block1(z, z)\nblock1(i: i64, acc: i64):\n  r = call @c_mix(i, fa)\n  acc2 = iadd acc, r\n";
    let (mut prev, mut fprev) = ("acc2".to_string(), "fa".to_string());
    for k in 0..ni { writeln!(ir, "  s{k} = bxor {prev}, x{k}\n  t{k} = rotl s{k}, k{k}").unwrap(); prev = format!("t{k}"); }
    for k in 0..nf { writeln!(ir, "  g{k} = fadd {fprev}, f{k}").unwrap(); fprev = format!("g{k}"); }
    writeln!(ir, "  gi = ftos_sat.i64 {fprev}\n  acc3 = iadd {prev}, gi\n  one = iconst.i64 1\n  i2 = iadd i, one\n  lim = iconst.i64 10\n  c = icmp ult i2, lim\n  brif c, block1(i2, acc3), block2\nblock2:").unwrap();
    (prev, fprev) = ("acc3".into(), "fa".into());
    for k in 0..ni { writeln!(ir, "  u{k} = iadd {prev}, x{k}").unwrap(); prev = format!("u{k}"); }
    for k in 0..nf { writeln!(ir, "  h{k} = fsub {fprev}, f{k}").unwrap(); fprev = format!("h{k}"); }
    writeln!(ir, "  hi = ftos_sat.i64 {fprev}\n  res = iadd {prev}, hi\n  return res\n}}").unwrap();
    // 4200 spill slots (>32 KB) permuted around a loop across a call.
    let np = 4200;
    let vals = |p: &str| (0..np).map(|k| format!("{p}{k}")).collect::<Vec<_>>();
    ir += "func @perm(i64) -> i64 export {\n  ss0 = slot 64 align 8\nblock0(cnt: i64):\n  zi = iconst.i64 0\n";
    for k in 0..np { writeln!(ir, "  c{k} = iconst.i64 {}", k + 1).unwrap(); }
    writeln!(ir, "  jump block1(zi, {})\nblock1(i: i64, {}):\n  p = stack_addr ss0+8\n  store i, p\n  r = call @c_fill(p)\n  t = iadd a0, r\n  one = iconst.i64 1\n  i1 = iadd i, one\n  more = icmp slt i1, cnt", vals("c").join(", "), vals("a").iter().map(|a| format!("{a}: i64")).collect::<Vec<_>>().join(", ")).unwrap();
    let mut next = vals("a")[1..].to_vec();
    next.push("t".into());
    writeln!(ir, "  brif more, block2, block3\nblock2:\n  jump block1(i1, {})\nblock3:\n  s0 = iadd a0, i1", next.join(", ")).unwrap();
    for k in 1..np { writeln!(ir, "  m{k} = imul a{k}, c{}\n  s{k} = iadd s{}, m{k}", k % 7, k - 1).unwrap(); }
    writeln!(ir, "  return s{}\n}}", np - 1).unwrap();

    let mut c = String::from(r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t bigframe_pairs(int64_t,int64_t), farpairs(int64_t,int64_t), slotcopy(int64_t), bigframe_align(int64_t), pressure(int64_t,double), perm(int64_t);
static int fill_mode;
int64_t c_fill(int64_t p) {
  if (fill_mode == 1) { for (int i=0;i<4;i++) ((int64_t*)p)[i]=i+1; return 0; }
  if (fill_mode == 2) return *(int64_t*)p * 3 + 1;
  memset((void*)p, 0x55, 64); return ((unsigned char*)p)[63] == 0x55;
}
int64_t c_sum(int64_t p) { int64_t *q=(int64_t*)p; return q[0]+10*q[1]+100*q[2]+1000*q[3]; }
int64_t c_mix(int64_t i, double f) { return i*1000003+(int64_t)(f*3); }
int64_t c_check(int64_t p, int64_t a) { return (p%a==0)?1000:-1000; }
int64_t c_scribble(int64_t *p) { volatile char b[16384]; memset((char*)b,0x5a,sizeof b); return *p+b[100]; }
static uint64_t rotl(uint64_t x, uint64_t k) { k&=63; return k?(x<<k)|(x>>(64-k)):x; }
static int64_t pref(int64_t a, double fa) {
  int64_t x[40]; double f[20];
  for(int k=0;k<40;k++) x[k]=a*(k*7+3); for(int k=0;k<20;k++) f[k]=fa*(k+1.5);
  int64_t acc=0;
  for(int64_t i=0;i<10;i++){uint64_t p=acc+c_mix(i,fa);for(int k=0;k<40;k++)p=rotl(p^x[k],k*7+3);double g=fa;for(int k=0;k<20;k++)g+=f[k];acc=(int64_t)p+(int64_t)g;}
  uint64_t u=acc; for(int k=0;k<40;k++) u+=x[k]; double h=fa; for(int k=0;k<20;k++) h-=f[k];
  return (int64_t)u+(int64_t)h;
}
static int64_t perm_ref(int64_t cnt) {
  int64_t a[4200], c[4200]; for(int k=0;k<4200;k++) c[k]=a[k]=k+1;
  for(int64_t i=0;;){int64_t t=a[0]+i*3+1;if(++i>=cnt){int64_t s=a[0]+i;for(int k=1;k<4200;k++)s+=a[k]*c[k%7];return s;}for(int k=0;k<4199;k++)a[k]=a[k+1];a[4199]=t;}
}
"#);
    for &n in &page_sizes { writeln!(c, "int64_t page{n}(int64_t);").unwrap(); }
    c += "int main(void){\n  int ok=1;\n  fill_mode=0; ok &= bigframe_pairs(3,5)==268 && farpairs(3,5)==202;\n  fill_mode=1; ok &= slotcopy(0)==4321;\n  ok &= bigframe_align(21)==1042 && pressure(12345,2.25)==pref(12345,2.25) && pressure(-7,-0.5)==pref(-7,-0.5);\n  fill_mode=2; ok &= perm(100)==perm_ref(100) && perm(3)==perm_ref(3);\n";
    for &n in &page_sizes { writeln!(c, "  ok &= page{n}(1) == 3 + 0x5a;").unwrap(); }
    c += "  printf(\"%d\\n\", ok);\n}\n";
    common::run_opts("large_frames_pressure", &ir, &c, &[O0, O2], "1\n");
    let dis = common::disasm_ir(&ir);
    if !dis.is_empty() {
        let fb = |n: &str| common::func_body(&dis, n).unwrap();
        let singles = |b: &str| b.lines().filter(|l| (l.contains("str\tx") || l.contains("ldr\tx")) && l.contains("[sp") && !l.contains("xzr")).count();
        let bf = fb("bigframe_pairs");
        assert!(singles(bf) == 0 && bf.contains(", [x29, #-") && bf.contains(", x29, #"));
        let fp = fb("farpairs");
        assert!(singles(fp) == 0 && fp.matches("add\tx16, sp, #").count() == 2 && fp.matches(", [x16").count() == 6);
        let sc = fb("slotcopy");
        assert_eq!(sc.lines().filter(|l| (l.contains("str\tx") || l.contains("ldr\tx")) && (l.contains("[sp") || l.contains("[x29"))).count(), 0);
    }

    // Trap & unreachable signal delivery.
    let trap_ir = "func @maybe_trap(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 0\n  v2 = icmp eq v0, v1\n  brif v2, block1, block2\nblock1: cold\n  trap 0\nblock2:\n  return v0\n}\n";
    let trap_c = "#include <stdio.h>\n#include <stdint.h>\n#include <signal.h>\n#include <unistd.h>\nint64_t maybe_trap(int64_t);\nstatic void on_trap(int s){(void)s;printf(\"trapped\\n\");fflush(stdout);_exit(0);}\nint main(void){\n#ifdef SIGTRAP\nsignal(SIGTRAP,on_trap);\n#endif\nsignal(SIGILL,on_trap);printf(\"%lld\\n\",(long long)maybe_trap(5));fflush(stdout);maybe_trap(0);return 1;}\n";
    assert_eq!(common::run("trap", trap_ir, trap_c), "5\ntrapped\n");
}

#[test]
fn frames_leaf_remat_and_single_step_cfi_unwind() {
    require_cc!();
    let ir = r#"
func @spin(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  z = iconst.i64 0
  jump block1(z, a1, a2, a3, a4, a5, a6, a7, n, a1, a7)
block1(i: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64, s6: i64, s7: i64, s8: i64, s9: i64, s10: i64):
  t1 = iadd s1, s2
  t2 = bxor s2, s3
  t3 = iadd s3, s4
  t4 = bxor s4, s5
  t5 = iadd s5, s6
  t6 = bxor s6, s7
  t7 = iadd s7, s8
  t8 = bxor s8, s9
  t9 = iadd s9, s10
  t10 = bxor s10, s1
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10), block2
block2:
  r1 = iadd s1, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, s6
  r6 = iadd r5, s7
  r7 = iadd r6, s8
  r8 = iadd r7, s9
  r9 = iadd r8, s10
  return r9
}
func @local(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store a6, p
  store a7, q
  x = load.i64 p
  y = load.i64 q
  s = imul x, y
  t = iadd s, a0
  u = bxor t, a5
  return u
}
func @low(i64) -> i64 export {
block0(x: i64):
  m = trunc.i16 x
  z = iconst.i16 0
  c = icmp ne m, z
  brif c, block1, block2
block1: t = ctz.i16 m
  r = uext.i64 t
  return r
block2: k = iconst.i64 99
  return k
}
func @rc_h(i64) -> i64 local noinline { block0(x: i64): k3 = iconst.i64 3
  m = imul x, k3
  one = iconst.i64 1
  r = iadd m, one
  return r
}
func @rc_g(i64) -> i64 local noinline { block0(x: i64): k = iconst.i64 85
  r = bxor x, k
  return r
}
func @rc_h2(i64, i64) -> i64 local noinline { block0(fp: i64, x: i64): me = symbol_addr @rc_h2
  c = icmp eq fp, me
  seven = iconst.i64 7
  add = select c, seven, fp
  k5 = iconst.i64 5
  m = imul x, k5
  r = iadd m, add
  return r
}
func @twice(i64) -> i64 export { sig0 = (i64) -> i64
block0(x: i64): p = symbol_addr @rc_h
  a = call_indirect sig0, p(x)
  b = call_indirect sig0, p(a)
  return b
}
func @around(i64) -> i64 export { sig0 = (i64) -> i64
block0(x: i64): p = symbol_addr @rc_h
  a = call_indirect sig0, p(x)
  b = call @rc_g(a)
  c = call_indirect sig0, p(b)
  return c
}
func @self_arg(i64) -> i64 export { sig0 = (i64, i64) -> i64
block0(x: i64): p = symbol_addr @rc_h2
  a = call_indirect sig0, p(p, x)
  b = call_indirect sig0, p(p, a)
  k = iconst.i64 1000003
  c = call_indirect sig0, p(k, b)
  d = iadd c, k
  return d
}
func @loop_ind(i64, i64) -> i64 export { sig0 = (i64) -> i64
block0(n: i64, x: i64): p = symbol_addr @rc_h
  z = iconst.i64 0
  jump block1(z, x)
block1(i: i64, acc: i64): acc2 = call_indirect sig0, p(acc)
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, acc2), block2
block2: return acc2
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef uint64_t u64;
u64 spin(u64,u64,u64,u64,u64,u64,u64,u64), local(u64,u64,u64,u64,u64,u64,u64,u64), low(u64), twice(u64), around(u64), self_arg(u64), loop_ind(u64,u64);
static u64 h(u64 x){return x*3+1;} static u64 g(u64 x){return x^85;} static u64 h2(u64 f,u64 x){return x*5+f;}
static u64 spin_ref(u64 n,u64 a1,u64 a2,u64 a3,u64 a4,u64 a5,u64 a6,u64 a7){
  u64 i=0,s1=a1,s2=a2,s3=a3,s4=a4,s5=a5,s6=a6,s7=a7,s8=n,s9=a1,s10=a7;
  for(;;){u64 t1=s1+s2,t2=s2^s3,t3=s3+s4,t4=s4^s5,t5=s5+s6,t6=s6^s7,t7=s7+s8,t8=s8^s9,t9=s9+s10,t10=s10^s1;if(i+1>=n)break;i++;s1=t1;s2=t2;s3=t3;s4=t4;s5=t5;s6=t6;s7=t7;s8=t8;s9=t9;s10=t10;}
  return s1+s2+s3+s4+s5+s6+s7+s8+s9+s10;
}
int main(void){
  int bad=0;
  for(u64 k=0;k<40;k++){
    u64 a[8]; for(int j=0;j<8;j++) a[j]=(k+1)*0x9e3779b97f4a7c15ull+(u64)j*0xbf58476d1ce4e5b9ull;
    if(spin(k,a[1],a[2],a[3],a[4],a[5],a[6],a[7])!=spin_ref(k,a[1],a[2],a[3],a[4],a[5],a[6],a[7]))bad++;
    if(local(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7])!=(a[6]*a[7]+a[0]^a[5]))bad++;
    if(k<20){u64 x=a[0],w=x;for(u64 i=0;i<=k;i++)w=h(w);if(twice(x)!=h(h(x))||around(x)!=h(g(h(x)))||self_arg(x)!=h2(1000003,h2(7,h2(7,x)))+1000003||loop_ind(k+1,x)!=w)bad++;}
  }
  u64 xs[]={0,1,0x8000,0x10000,0xffff0000ull,0xffffffffffff0000ull,0xffffffffffff8000ull,0x1234567800000040ull,0xffffffff00010000ull,0xfffffffffffffffeull,0x0000000100000100ull};
  for(unsigned j=0;j<11;j++){unsigned m=(unsigned)(xs[j]&0xffff);if(low(xs[j])!=(m?(u64)__builtin_ctz(m):99))bad++;}
  printf("%d\n",bad);
}
"#;
    common::run_opts("leaf_remat", ir, c, &[O0, O1, O2, O3], "0\n");

    let triple = common::test_triple();
    if !(triple.starts_with("x86_64") && triple.contains("linux") && common::native()) { return; }
    // Single-step both frameless leaf (`st_leaf`, checked for absent `mov rbp, rsp`)
    // and 6 frame-record functions under SIGTRAP, unwinding at every instruction.
    let leaf_ir = r#"
decl @fr_g(i64) -> i64 import
func @st_leaf(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, sel: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  z = iconst.i64 0
  jump block1(z, a2, a3, a4, a5, a6, a7)
block1(i: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64, s6: i64):
  t1 = iadd s1, s2
  t2 = bxor s2, s3
  t3 = iadd s3, s4
  t4 = bxor s4, s5
  t5 = iadd s5, s6
  t6 = bxor s6, s1
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, t1, t2, t3, t4, t5, t6), block2
block2:
  r1 = iadd s1, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, s6
  k1 = iconst.i64 1
  c2 = icmp eq sel, k1
  brif c2, block3, block4
block3: t = call @fr_g(r5)
  return t
block4: k2 = iconst.i64 2
  c3 = icmp eq sel, k2
  brif c3, block5, block6
block5: return r4
block6: return r5
}
"#;
    let rec_ir = r#"
decl @fr_g(i64) -> i64 import
decl @fr_h(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
func @fr_calls(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, sel: i64, a2: i64, a3: i64, a4: i64, a5: i64, s6: i64, s7: i64):
  c1 = call @fr_g(a2)
  t1 = iadd c1, a3
  t2 = bxor t1, s6
  c2 = call @fr_g(t2)
  u = iadd c2, s7
  w = bxor u, a4
  k1 = iconst.i64 1
  e1 = icmp eq sel, k1
  brif e1, block1, block2
block1: t = call @fr_g(w)
  return t
block2: k2 = iconst.i64 2
  e2 = icmp eq sel, k2
  brif e2, block3, block4
block3: r = iadd w, a5
  return r
block4: r2 = bxor w, n
  return r2
}
func @fr_out(i64, i64) -> i64 export {
block0(x: i64, y: i64): one = iconst.i64 1
  a = iadd x, one
  b = iadd y, one
  r = call @fr_h(x, y, a, b, x, y, a, b)
  s = iadd r, x
  return s
}
func @fr_align(i64, i64) -> i64 export {
  ss0 = slot 64 align 64
block0(x: i64, y: i64): p = stack_addr ss0
  store x, p
  c = call @fr_g(y)
  v = load.i64 p
  m = iconst.i64 63
  al = band p, m
  s = iadd c, v
  r = iadd s, al
  return r
}
func @fr_big(i64, i64) -> i64 export {
  ss0 = slot 9000 align 8
  sig0 = (i64) -> i64
block0(f: i64, x: i64): p = stack_addr ss0
  store x, p
  a = call_indirect sig0, f(x)
  v = load.i64 p
  b = iadd a, v
  r = call_indirect sig0, f(b)
  return r
}
func @fr_win(i64, i64) -> i64 win64cc export { block0(a: i64, b: i64): r = call @fr_g(a)
  s = iadd r, b
  return s
}
func @fr_win_al(i64, i64) -> i64 win64cc export {
  ss0 = slot 32 align 32
block0(a: i64, b: i64): p = stack_addr ss0
  store a, p
  r = call @fr_g(b)
  v = load.i64 p
  s = iadd r, v
  return s
}
"#;
    let step_c = r#"
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>
#include <unwind.h>
typedef uint64_t u64; typedef int64_t i64;
u64 st_leaf(u64,u64,u64,u64,u64,u64,u64,u64), fr_calls(u64,u64,u64,u64,u64,u64,u64,u64), fr_out(u64,u64), fr_align(u64,u64), fr_big(u64(*)(u64),u64);
i64 __attribute__((ms_abi)) fr_win(i64,i64), fr_win_al(i64,i64);
__attribute__((noinline)) u64 fr_g(u64 x){return x^0x1234;}
__attribute__((noinline)) u64 fr_h(u64 a,u64 b,u64 c,u64 d,u64 e,u64 f,u64 g,u64 h){return a+2*b+3*c+5*d+7*e+11*f+13*g+17*h;}
static uintptr_t entries[7]; static volatile uintptr_t ra; static volatile int inside=-1, steps, bad, first_fn=-1, armed; static volatile long first_bad=-1; static sigjmp_buf fault;
struct walk { uintptr_t ips[32]; int n; };
static _Unwind_Reason_Code collect(struct _Unwind_Context *ctx, void *arg){struct walk *w=arg;if(w->n==32)return _URC_END_OF_STACK;w->ips[w->n++]=_Unwind_GetIP(ctx);return _URC_NO_REASON;}
static void on_fault(int sig){if(armed){armed=0;siglongjmp(fault,1);}signal(sig,SIG_DFL);raise(sig);}
static void on_trap(int sig, siginfo_t *si, void *ucv){
  (void)sig;(void)si; ucontext_t *uc=ucv; uintptr_t rip=uc->uc_mcontext.gregs[REG_RIP];
  if(inside<0){for(int k=0;k<7;k++)if(rip==entries[k])inside=k;if(inside<0)return;ra=*(uintptr_t*)uc->uc_mcontext.gregs[REG_RSP];}
  else if(rip==ra){inside=-1;return;}
  static struct walk w; volatile int ok=0; w.n=0;
  if(sigsetjmp(fault,1)==0){armed=1;_Unwind_Backtrace(collect,&w);armed=0;for(int i=0;i<w.n;i++){if(w.ips[i]!=rip)continue;for(int j=i+1;j<w.n;j++)ok|=w.ips[j]==ra;break;}}
  steps++; if(!ok){bad++;if(first_bad<0){first_fn=inside;first_bad=(long)(rip-entries[inside]);}}
}
#define STEP(acc, e) do{__asm__ volatile("pushfq;orq $0x100,(%%rsp);popfq":::"memory","cc");acc+=(u64)(e);__asm__ volatile("pushfq;andq $~0x100,(%%rsp);popfq":::"memory","cc");}while(0)
int main(void){
  struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_sigaction=on_trap; sa.sa_flags=SA_SIGINFO; sigaction(SIGTRAP,&sa,0);
  signal(SIGSEGV,on_fault); signal(SIGBUS,on_fault);
  entries[0]=(uintptr_t)&st_leaf; entries[1]=(uintptr_t)&fr_calls; entries[2]=(uintptr_t)&fr_out;
  entries[3]=(uintptr_t)&fr_align; entries[4]=(uintptr_t)&fr_big; entries[5]=(uintptr_t)&fr_win; entries[6]=(uintptr_t)&fr_win_al;
  u64 leaf_sum=0, sum=0, want=0;
  for(u64 sel=0;sel<3;sel++){STEP(leaf_sum,st_leaf(3,sel,11,22,33,44,55,66));STEP(sum,fr_calls(3,sel,11,22,33,44,55,66));u64 w=(fr_g(fr_g(11)+22^55)+66)^33;want+=sel==1?fr_g(w):sel==2?w+44:w^3;}
  STEP(sum,fr_out(5,7)); STEP(sum,fr_align(5,7)); STEP(sum,fr_big(fr_g,9)); STEP(sum,fr_win(5,7)); STEP(sum,fr_win_al(5,7));
  want += fr_h(5,7,6,8,5,7,6,8)+5 + fr_g(7)+5 + fr_g(fr_g(9)+9) + fr_g(5)+7 + fr_g(7)+5;
  printf("%s %d %d %ld\n", (leaf_sum!=0 && sum==want && steps>250) ? "ok" : "bad", bad, first_fn, first_bad);
}
"#;
    for opt in [O0, O1, O2, O3] {
        let leaf_obj = common::compile_ir(leaf_ir, opt);
        if matches!(opt, O0 | O2) {
            assert!(!leaf_obj.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "{opt:?}: st_leaf keeps a frame record");
        }
        let rec_obj = common::compile_ir(rec_ir, opt);
        let out = common::link_objects("cfi_step", vec![leaf_obj, rec_obj], step_c, "c").run(&[]);
        assert_eq!(out.trim(), "ok 0 -1 -1", "{opt:?}: {out}");
    }
}

#[test]
fn stack_probe_encoding_and_execution() {
    const A64_PROBE_SP: u32 = 0xf900_03ff;
    const A64_SUB_PAGE: u32 = 0xd140_07ff;
    const A64_SUB_DARWIN: u32 = 0xd140_13ff;
    const X86_PROBE_RSP: [u8; 3] = [0x85, 0x24, 0x24];
    const A64: [&str; 3] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"];
    const X86: [&str; 2] = ["x86_64-apple-darwin", "x86_64-unknown-linux-gnu"];

    let frame_ir = |size: u32, align: u32| format!("decl @sink(i64) import\nfunc @f(i64) -> i64 export {{\n  ss0 = slot {size} align {align}\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  store v0, v1\n  call @sink(v1)\n  v2 = load.i64 v1\n  return v2\n}}\n");
    let zst_ir = |align: u32, call_sink: bool| {
        if call_sink { format!("decl @sink(i64) import\nfunc @zst() -> i64 export {{\n  ss0 = slot 0 align {align}\nblock0:\n  v0 = stack_addr ss0\n  call @sink(v0)\n  return v0\n}}\n") }
        else { format!("func @zst() -> i64 export {{\n  ss0 = slot 0 align {align}\nblock0:\n  v0 = stack_addr ss0\n  return v0\n}}\n") }
    };
    let compile = |ir: &str, t: &str| {
        let m = forge::ir::parse::parse_module(ir).unwrap();
        let tr = forge::Triple::parse(t).unwrap();
        let isa: Box<dyn forge::TargetIsa> = if t.starts_with("aarch64") { forge_aarch64::isa(tr) } else { forge_x86_64::isa(tr) };
        forge::compile_functions(&*isa, &m, 1).unwrap().0.into_iter().next().unwrap().1.code
    };
    let a64w = |c: &[u8]| c.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect::<Vec<_>>();
    let cnt_b = |c: &[u8], p: &[u8]| c.windows(p.len()).filter(|w| *w == p).count();
    let cnt_w = |w: &[u32], x: u32| w.iter().filter(|&&v| v == x).count();

    for t in A64 {
        assert_eq!(cnt_w(&a64w(&compile(&frame_ir(512, 16), t)), A64_PROBE_SP), 0, "{t}");
        assert_eq!(cnt_w(&a64w(&compile(&frame_ir(2048, 16), t)), A64_PROBE_SP), 1, "{t}");
        let sub = if t.contains("darwin") { A64_SUB_DARWIN } else { A64_SUB_PAGE };
        let w256 = a64w(&compile(&frame_ir(256 << 10, 16), t));
        let at = w256.iter().position(|&w| w == sub).unwrap();
        assert!(w256[at + 1] == A64_PROBE_SP && cnt_w(&w256, A64_PROBE_SP) == 1, "{t}");
        assert!(a64w(&compile(&zst_ir(65536, false), t)).contains(&0x9a91_8210), "{t}");
    }
    let sz_4k = 3 * 4096 + 4000 - 32;
    for t in ["aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let w = a64w(&compile(&frame_ir(sz_4k, 16), t));
        assert_eq!((cnt_w(&w, A64_SUB_PAGE), cnt_w(&w, A64_PROBE_SP)), (3, 4), "{t}");
    }
    let wd_s = a64w(&compile(&frame_ir(sz_4k, 16), "aarch64-apple-darwin"));
    assert_eq!((cnt_w(&wd_s, A64_SUB_DARWIN), cnt_w(&wd_s, A64_PROBE_SP)), (0, 1));
    let wd_l = a64w(&compile(&frame_ir(3 * 16384 + 4000 - 32, 16), "aarch64-apple-darwin"));
    assert_eq!((cnt_w(&wd_l, A64_SUB_DARWIN), cnt_w(&wd_l, A64_PROBE_SP)), (3, 4));
    for t in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let wa = a64w(&compile(&frame_ir(64, 65536), t));
        assert!(wa.contains(&0x9a91_8210) && wa.contains(&0xf940_021f), "{t}");
        let w4k = a64w(&compile(&zst_ir(4096, true), t));
        assert!(w4k.contains(&0xf940_03ff) && !w4k.contains(&A64_PROBE_SP), "{t}");
        let w64k = a64w(&compile(&zst_ir(65536, true), t));
        assert!(w64k.contains(&0xf940_021f) && !w64k.contains(&A64_PROBE_SP), "{t}");
    }
    for t in X86 {
        assert_eq!(cnt_b(&compile(&frame_ir(512, 16), t), &X86_PROBE_RSP), 0, "{t}");
        assert_eq!(cnt_b(&compile(&frame_ir(2048, 16), t), &X86_PROBE_RSP), 1, "{t}");
        assert_eq!(cnt_b(&compile(&frame_ir(sz_4k, 16), t), &X86_PROBE_RSP), 4, "{t}");
        assert_eq!(cnt_b(&compile(&frame_ir(256 << 10, 16), t), &X86_PROBE_RSP), 1, "{t}");
        let ca = compile(&frame_ir(64, 65536), t);
        assert_eq!((cnt_b(&ca, &[0x4d, 0x85, 0x1b]), cnt_b(&ca, &[0x4c, 0x0f, 0x46, 0xdc])), (1, 1), "{t}");
        assert_eq!(cnt_b(&compile(&zst_ir(65536, false), t), &[0x4c, 0x0f, 0x46, 0xdc]), 1, "{t}");
    }

    require_cc!();
    let big_ir = "decl @sink(i64) import\nfunc @frame64k(i64) -> i64 export {\n  ss0 = slot 65536 align 16\nblock0(v0: i64): v1 = stack_addr ss0\n  call @sink(v1)\n  v2 = load.i64 v1+65528\n  return v2\n}\nfunc @frame256k(i64) -> i64 export {\n  ss0 = slot 262144 align 16\nblock0(v0: i64): v1 = stack_addr ss0\n  call @sink(v1)\n  v2 = load.i64 v1+262136\n  return v2\n}\nfunc @aligned64k(i64) -> i64 export {\n  ss0 = slot 4096 align 65536\nblock0(v0: i64): v1 = stack_addr ss0\n  call @sink(v1)\n  return v1\n}\nfunc @residual(i64) -> i64 export {\n  ss0 = slot 16352 align 16\nblock0(v0: i64): v1 = stack_addr ss0\n  call @sink(v1)\n  v2 = load.i64 v1+16344\n  return v2\n}\nfunc @zst() -> i64 export {\n  ss0 = slot 0 align 65536\nblock0: v0 = stack_addr ss0\n  return v0\n}\n";
    let run_c = "#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\nstatic size_t want;\nvoid sink(int64_t p){memset((void*)p,0x5a,want);}\nint64_t frame64k(int64_t),frame256k(int64_t),aligned64k(int64_t),residual(int64_t),zst(void);\nint main(void){want=65536;int64_t a=frame64k(0);want=262144;int64_t b=frame256k(0);want=4096;int64_t c=aligned64k(0);want=16352;int64_t d=residual(0);printf(\"%llx %llx %d %llx %d\\n\",(long long)a,(long long)b,(int)(c&0xffff),(long long)d,(int)(zst()&0xffff));}\n";
    assert_eq!(common::run("stack_probe_run", big_ir, run_c), "5a5a5a5a5a5a5a5a 5a5a5a5a5a5a5a5a 0 5a5a5a5a5a5a5a5a 0\n");

    if !common::test_triple().contains("windows") {
        let guard_c = "#include <pthread.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n#include <sys/mman.h>\n#include <sys/wait.h>\n#include <unistd.h>\nvoid sink(int64_t p){memset((void*)p,0x5a,262144);}\nint64_t frame256k(int64_t);\nstatic void *run(void *a){(void)a;frame256k(0);return 0;}\nint main(void){size_t pg=(size_t)sysconf(_SC_PAGESIZE),vic=1<<20,stk=128<<10;char *b=mmap(0,vic+pg+stk,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANON,-1,0);if(b==MAP_FAILED||mprotect(b+vic,pg,PROT_NONE))return 2;pid_t pid=fork();if(!pid){pthread_attr_t a;pthread_t t;pthread_attr_init(&a);if(pthread_attr_setstack(&a,b+vic+pg,stk)||pthread_create(&t,&a,run,0))_exit(4);pthread_join(t,0);_exit(0);}int st=0;waitpid(pid,&st,0);size_t dirty=0;for(size_t i=0;i<vic;i++)dirty+=b[i]!=0;printf(\"%s dirty=%zu\\n\",WIFSIGNALED(st)?\"faulted\":\"survived\",dirty);}\n";
        assert_eq!(common::run("stack_probe_guard", big_ir, guard_c), "faulted dirty=0\n");
    }
}

#[test]
fn stack_protector_canary_overwrite_calls_stack_chk_fail() {
    require_cc!();
    if common::test_triple().contains("windows") { return; }
    let ir = r#"
func @copy_in(i64, i64) -> i64 export {
  stack_protector strong
  ss0 = slot 16 align 1
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  memcpy v2, v0, v1
  v3 = load.i64 v2
  return v3
}
func @pick(i64) -> i64 export {
  stack_protector all
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp slt v0, v1
  brif v2, block1, block2
block1: v3 = iconst.i64 1
  return v3
block2: return v0
}
func @nested(i64, i64) -> i64 export {
  stack_protector strong
  ss0 = slot 32 align 1
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i8 66
  v4 = iconst.i64 32
  memset v2, v3, v4
  v5 = call @copy_in(v0, v1)
  v6 = load.i64 v2+24
  v7 = iadd v5, v6
  return v7
}
"#;
    let c = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdint.h>\nint64_t copy_in(const char*,int64_t), pick(int64_t), nested(const char*,int64_t);\nint main(int argc,char**argv){long n=argc>1?atol(argv[1]):16;char s[256];memset(s,'A',sizeof s);if(argc>2)printf(\"nested %llx\\n\",(unsigned long long)nested(s,n));else printf(\"ok %llx %lld %lld\\n\",(unsigned long long)copy_in(s,n),(long long)pick(-5),(long long)pick(7));}\n";
    let assert_aborted = |out: &std::process::Output, what: &str| {
        assert!(!out.status.success() && out.stdout.is_empty(), "{what}: {:?} {}", out.status, String::from_utf8_lossy(&out.stdout));
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(out.status.signal(), Some(6), "{what}: {:?}", out.status);
        }
    };
    for (triple, cc_args) in common::run_targets() {
        let refs: Vec<&str> = cc_args.iter().map(String::as_str).collect();
        for opt in [O0, O2] {
            let opts = forge::CompileOptions { opt_level: opt, verify: true, threads: 1, triple: triple.clone(), ..common::options() };
            let drv = common::build_driver_for("stack_prot", ir, c, &opts, &refs);
            assert_eq!(drv.run(&["16"]), "ok 4141414141414141 1 7\n", "{triple} {opt:?}");
            assert_eq!(drv.run(&["16", "nested"]), format!("nested {:x}\n", 0x4141414141414141u64.wrapping_add(0x4242424242424242)));
            for n in ["24", "64"] {
                assert_aborted(&drv.run_output(&[n], &[]), &format!("{triple} {opt:?} copy_in({n})"));
                assert_aborted(&drv.run_output(&[n, "nested"], &[]), &format!("{triple} {opt:?} nested({n})"));
            }
        }
    }
}
