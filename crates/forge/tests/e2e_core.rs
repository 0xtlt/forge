//! Core scalar/control/misc end-to-end tests: basic arithmetic & codegen
//! patterns, flag-fusion ops vs `forge-interp`, i128, scalar f16,
//! devirtualization, x86-64 regpress CRC, adversarial wire modules, x86-64
//! rodata constants, latch layout, and integer pre-RA scheduling.

mod common;

use forge::OptLevel::{O0, O1, O2, O3};
use forge::ir::*;
use forge_interp::{Val, check_refines, run_outcome};
use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, RelocationTarget, SectionKind, elf, macho, pe};
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;

#[test]
fn basic_control_weak_codegen_patterns_and_narrow_logic() {
    require_cc!();
    let ir = r#"
decl @c_side(i64) -> i64 import
func @add(i64, i64) -> i64 export { block0(a: i64, b: i64): r = iadd a, b
  return r
}
func @max(i64, i64) -> i64 export { block0(a: i64, b: i64): c = icmp sgt a, b
  brif c, block1, block2
block1: return a
block2: return b
}
func @sum(i64) -> i64 export { block0(n: i64): z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, s: i64): c = icmp slt i, n
  brif c, block2, block3
block2: s2 = iadd s, i
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, s2)
block3: return s
}
func @nest(i64) -> i64 export {
block0(v0: i64): v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64): v4 = icmp ult v2, v0
  brif v4, block2, block5
block2: v5 = iconst.i64 1
  v6 = iadd v2, v5
  jump block3(v1, v3)
block3(v7: i64, v8: i64): v9 = icmp ult v7, v0
  brif v9, block4, block1(v6, v8)
block4: v10 = imul v7, v2
  v11 = bxor v8, v10
  v12 = iadd v7, v5
  jump block3(v12, v11)
block5: return v3
}
func @iter_sum(i64, i64) -> i64 export {
block0(v0: i64, v1: i64): v2 = iconst.i64 0
  jump block1(v0, v2)
block1(v3: i64, v4: i64): v5 = icmp eq v3, v1
  brif v5, block3, block2
block2: v6 = iconst.i64 16
  v7 = iadd v3, v6
  v8 = load.i64 v3
  v9 = load.i64 v3+8
  v10 = iadd v4, v8
  v11 = bxor v10, v9
  jump block1(v7, v11)
block3: return v4
}
func @crc8(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3 = iconst.i32 -306674912
  v4 = bxor v0, v1
  v5 = band v4, v2
  v6 = ineg.i32 v5
  v7 = ushr v4, v2
  v8 = band v6, v3
  v9 = bxor v7, v8
  v10 = band v7, v2
  v11 = ineg.i32 v10
  v12 = ushr v9, v2
  v13 = band v11, v3
  v14 = bxor v12, v13
  return v14
}
func @bits(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = iconst.i64 63
  v4 = sshr v0, v3
  v5 = band v4, v2
  v6 = ineg.i64 v5
  v7 = iconst.i64 17
  v8 = ushr v1, v7
  v9 = band v2, v8
  v10 = ineg.i64 v9
  v11 = iadd v8, v10
  v12 = bxor v6, v11
  return v12
}
func @sip_round(i64, i64, i32, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32):
  v4 = iconst.i64 13
  v5 = iconst.i64 32
  v6 = iadd v0, v1
  v7 = rotl v1, v4
  v8 = bxor v7, v6
  v9 = rotl v6, v5
  v10 = iadd v9, v8
  v11 = iconst.i32 7
  v12 = rotr v2, v11
  v13 = bor v3, v12
  v14 = iconst.i32 21
  v15 = rotl v3, v14
  v16 = band v15, v13
  v17 = uext.i64 v16
  v18 = bxor v10, v17
  return v18
}
func @bucket(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 20
  v4 = ineg.i64 v1
  v5 = imul v4, v3
  v6 = iadd v0, v5
  v7 = ineg.i64 v2
  v8 = imul v1, v7
  v9 = isub v6, v8
  return v9
}
func @swap32(i64, i64) export { block0(v0: i64, v1: i64): v2 = load.i32 v0
  v3 = load.i32 v0+4
  store v3, v1
  store v2, v1+4
  return
}
func @far32(i64, i64) export { block0(v0: i64, v1: i64): v2 = load.i32 v0+1024
  v3 = load.i32 v0+1028
  store v2, v1+2000
  store v3, v1+2004
  return
}
func @flags(i64, i64) -> i64 export {
block0(a: i64, n: i64): z = iconst.i64 0
  c = icmp eq a, z
  brif c, block1, block2
block1: k1 = iconst.i8 0
  jump block3(k1)
block2: k2 = iconst.i8 -1
  jump block3(k2)
block3(f: i8): r = call @c_side(n)
  brif f, block4, block5
block4: h = iconst.i64 100
  s = iadd r, h
  return s
block5: return r
}
func @mul24(i64) -> i64 export { block0(n: i64): k = iconst.i64 24
  p, o = umul_overflow n, k
  brif o, block1, block2
block1: m = iconst.i64 -1
  return m
block2: return p
}
func @fits(i64, i64) -> i64 export { block0(a: i64, b: i64): p, o = umul_overflow a, b
  brif o, block1, block2
block1: z = iconst.i64 0
  return z
block2: one = iconst.i64 1
  return one
}
func @add7(i64) -> i64 export { block0(n: i64): k = iconst.i64 7
  p, o = uadd_overflow n, k
  brif o, block1, block2
block1: m = iconst.i64 123
  return m
block2: return p
}
func @dec32(i32) -> i32 export { block0(n: i32): k = iconst.i32 1
  p, o = usub_overflow n, k
  brif o, block1, block2
block1: m = iconst.i32 77
  return m
block2: return p
}
func @sadd4k(i64) -> i64 export { block0(n: i64): k = iconst.i64 4096
  p, o = sadd_overflow n, k
  brif o, block1, block2
block1: m = iconst.i64 5
  return m
block2: return p
}
func @add9(i64) -> i64 export { block0(n: i64): k = iconst.i64 9
  p, o = uadd_overflow k, n
  brif o, block1, block2
block1: m = iconst.i64 321
  return m
block2: return p
}
func @part(i64, i64, i64, i64) -> i64 export { block0(a: i64, b: i64, x: i64, n: i64): c = icmp slt a, b
  s = select c, x, b
  e = uext.i64 c
  m = iadd n, e
  r = bxor s, m
  return r
}
func @selbr(i64, i64, i64) -> i64 export { block0(a: i64, b: i64, x: i64): c = icmp ult a, b
  s = select c, x, b
  brif c, block1, block2
block1: return s
block2: k = iconst.i64 7
  t = iadd s, k
  return t
}
func @satsub(i64, i64) -> i64 export { block0(a: i64, b: i64): v, f = usub_overflow a, b
  z = iconst.i64 0
  r = select f, z, v
  return r
}
func @satadd(i32, i32) -> i32 export { block0(a: i32, b: i32): v, f = uadd_overflow a, b
  m = iconst.i32 -1
  r = select f, m, v
  return r
}
func @satsub3(i64) -> i64 export { block0(a: i64): k = iconst.i64 3
  v, f = usub_overflow a, k
  z = iconst.i64 0
  r = select f, z, v
  return r
}
func @carry_hi(i64, i64, i64, i64) -> i64 export { block0(alo: i64, ahi: i64, blo: i64, bhi: i64): lo, c = uadd_overflow alo, blo
  cx = uext.i64 c
  t = iadd ahi, bhi
  hi = iadd t, cx
  r = bxor hi, lo
  return r
}
func @between(i32, i32) -> i32 export { block0(a: i32, n: i32): one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  d = isub n, v
  jump block1(s)
block1(x: i32): r = bxor x, d
  return r
}
func @sibling(i32, i32) -> i32 export { block0(a: i32, n: i32): one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  d = isub n, v
  jump block1(d, s)
block1(x: i32, y: i32): k = iconst.i32 3
  y3 = imul y, k
  r = bxor x, y3
  return r
}
func @onlyjump_sat(i32, i32) -> i32 export { block0(a: i32, n: i32): one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  jump block1(s, v)
block1(x: i32, y: i32): k = iconst.i32 3
  y3 = imul y, k
  r = bxor x, y3
  r2 = iadd r, n
  return r2
}
func @range_sat(i32, i32) -> i32 export { block0(a: i32, n: i32): one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  d = isub n, v
  z = iconst.i32 0
  jump block1(s, z)
block1(i: i32, acc: i32): c = icmp ult i, n
  brif c, block2, block3
block2: t = iadd acc, d
  u = bxor t, i
  i2 = iadd i, one
  jump block1(i2, u)
block3: return acc
}
func @hifirst(i64, i64) -> i64 export { block0(a: i64, b: i64): hi = umulhi a, b
  one = iconst.i64 1
  s = iadd hi, one
  lo = imul a, b
  jump block1(s, lo)
block1(x: i64, y: i64): r = bxor x, y
  return r
}
func @lofirst(i64, i64) -> i64 export { block0(a: i64, b: i64): lo = imul a, b
  one = iconst.i64 1
  s = iadd lo, one
  hi = umulhi a, b
  jump block1(s, hi)
block1(x: i64, y: i64): r = bxor x, y
  return r
}
func @shifirst(i64, i64) -> i64 export { block0(a: i64, b: i64): hi = smulhi a, b
  one = iconst.i64 1
  s = iadd hi, one
  lo = imul a, b
  jump block1(s, lo)
block1(x: i64, y: i64): r = bxor x, y
  return r
}
func @slofirst(i64, i64) -> i64 export { block0(a: i64, b: i64): lo = imul a, b
  one = iconst.i64 1
  s = iadd lo, one
  hi = smulhi a, b
  jump block1(s, hi)
block1(x: i64, y: i64): r = bxor x, y
  return r
}
func @onlyjump_mul(i64, i64) -> i64 export { block0(a: i64, b: i64): hi = umulhi a, b
  lo = imul a, b
  jump block1(lo, hi)
block1(x: i64, y: i64): k = iconst.i64 3
  y3 = imul y, k
  r = bxor x, y3
  return r
}
func @tri(i64) -> i64 export { block0(n: i64): z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, s: i64): c = icmp ult i, n
  brif c, block2, block3
block2: t = iadd s, i
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, t)
block3: return s
}
func @cnt(i64) -> i64 export { block0(n: i64): z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, s: i64): c = icmp eq n, i
  brif c, block3, block2
block2: k = iconst.i64 3
  m = imul i, k
  t = bxor s, m
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, t)
block3: return s
}
func @dec64(i64) -> i64 export { block0(a: i64): m = iconst.i64 -1
  v, o = sadd_overflow a, m
  e = uext.i64 o
  r = bxor v, e
  return r
}
func @niche(i64) -> i64 export { block0(a: i64): k = iconst.i64 0x8000000000000000
  r = isub a, k
  return r
}
func @atleast1(i64) -> i64 export { block0(a: i64): k = iconst.i64 1
  r = umax a, k
  return r
}
func @bitv(i64) -> i64 export { block0(a: i64): k = iconst.i64 62
  s = ushr a, k
  one = iconst.i64 1
  t = band s, one
  z = iconst.i64 0
  c = icmp ne t, z
  r = uext.i64 c
  return r
}
func @sbit(i64, i64, i64) -> i64 export { block0(a: i64, b: i64, d: i64): k = iconst.i64 62
  s = sshr a, k
  four = iconst.i64 4
  t = band s, four
  z = iconst.i64 0
  c = icmp ne t, z
  brif c, block1, block2
block1: return b
block2: return d
}
func @sbit60(i64, i64, i64) -> i64 export { block0(a: i64, b: i64, d: i64): k = iconst.i64 60
  s = sshr a, k
  four = iconst.i64 4
  t = band s, four
  z = iconst.i64 0
  c = icmp ne t, z
  brif c, block1, block2
block1: return b
block2: return d
}
func @tst(i64, i64, i64) -> i64 export { block0(a: i64, b: i64, d: i64): m = iconst.i64 0xff0
  t = band a, m
  z = iconst.i64 0
  c = icmp eq t, z
  r = select c, b, d
  return r
}
func @tsttop(i64, i64, i64) -> i64 export { block0(a: i64, b: i64, d: i64): m = iconst.i64 0x8000000000000000
  t = band a, m
  r = select t, b, d
  return r
}
func @tst32(i32, i64, i64) -> i64 export { block0(a: i32, b: i64, d: i64): m = iconst.i32 0x30
  t = band a, m
  z = iconst.i32 0
  c = icmp ne t, z
  r = select c, b, d
  return r
}
func @shl3(i64, i64, i64) -> i64 export { block0(a: i64, b: i64, d: i64): k = iconst.i64 3
  t = ishl a, k
  x = iadd b, t
  y = isub d, t
  r = bxor x, y
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef unsigned long long u64;
int64_t add(int64_t,int64_t), max(int64_t,int64_t), sum(int64_t), nest(int64_t), iter_sum(int64_t*,int64_t*), bits(int64_t,int64_t), flags(int64_t,int64_t), mul24(uint64_t), fits(uint64_t,uint64_t), add7(uint64_t), sadd4k(int64_t), add9(uint64_t);
uint32_t crc8(uint32_t,uint32_t), satadd(uint32_t,uint32_t), between(uint32_t,uint32_t), sibling(uint32_t,uint32_t), onlyjump_sat(uint32_t,uint32_t), range_sat(uint32_t,uint32_t);
int32_t dec32(uint32_t);
uint64_t sip_round(uint64_t,uint64_t,uint32_t,uint32_t), bucket(uint64_t,uint64_t,uint64_t), part(int64_t,int64_t,uint64_t,uint64_t), selbr(uint64_t,uint64_t,uint64_t), satsub(uint64_t,uint64_t), satsub3(uint64_t), carry_hi(uint64_t,uint64_t,uint64_t,uint64_t);
uint64_t hifirst(uint64_t,uint64_t), lofirst(uint64_t,uint64_t), shifirst(uint64_t,uint64_t), slofirst(uint64_t,uint64_t), onlyjump_mul(uint64_t,uint64_t);
uint64_t tri(uint64_t), cnt(uint64_t), dec64(uint64_t), niche(uint64_t), atleast1(uint64_t), bitv(uint64_t), sbit(uint64_t,uint64_t,uint64_t), sbit60(uint64_t,uint64_t,uint64_t), tst(uint64_t,uint64_t,uint64_t), tsttop(uint64_t,uint64_t,uint64_t), tst32(uint32_t,uint64_t,uint64_t), shl3(uint64_t,uint64_t,uint64_t);
void swap32(uint32_t*,uint32_t*), far32(uint32_t*,uint32_t*);
int64_t c_side(int64_t x){return x*3;}
static uint64_t rl64(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint32_t rl32(uint32_t x,int k){return (x<<k)|(x>>(32-k));}
static uint32_t sat1(uint32_t a){return a==0xffffffffu?a:a+1;}
static uint64_t uhi(uint64_t a,uint64_t b){return (uint64_t)(((unsigned __int128)a*b)>>64);}
static uint64_t shi(uint64_t a,uint64_t b){return (uint64_t)(((__int128)(int64_t)a*(int64_t)b)>>64);}
int main(void) {
  int bad = 0;
  int64_t ia[8]={1,2,3,4,5,6,7,9};
  bad |= add(40,2)!=42 || max(-3,7)!=7 || max(9,2)!=9 || sum(100)!=4950 || nest(0)!=0 || nest(5)!=28 || nest(100)!=13452 || iter_sum(ia,ia)!=0 || iter_sum(ia,ia+2)!=3 || iter_sum(ia,ia+8)!=1;
  uint32_t xs[5]={0,1,0xffffffffu,0x12345678u,0x80000003u}; int64_t ys[5]={0,-1,0x20000,0x7fffffffffffffffLL,(int64_t)0x8000000000060000ULL};
  for(int i=0;i<5;i++) for(int j=0;j<5;j++){
    uint32_t cr=xs[i]^xs[j]; for(int t=0;t<2;t++) cr=(cr>>1)^(0xedb88320u&-(cr&1));
    int64_t s=(int64_t)((uint64_t)ys[j]>>17);
    bad |= crc8(xs[i],xs[j])!=cr || bits(ys[i],ys[j])!=((-((ys[i]>>63)&1))^(s+-(s&1)));
  }
  uint64_t rx[4]={0,1,0x0123456789abcdefULL,0xffffffff80000001ULL}; uint32_t ry[3]={0,0x80000001u,0xdeadbeefu};
  for(int i=0;i<4;i++) for(int j=0;j<4;j++) for(int k=0;k<3;k++) for(int l=0;l<3;l++){
    uint64_t s=rx[i]+rx[j], x=rl64(rx[j],13)^s, y=rl64(s,32)+x; uint32_t o=ry[l]|rl32(ry[k],25), n=rl32(ry[l],21)&o;
    bad |= sip_round(rx[i],rx[j],ry[k],ry[l])!=(y^n);
  }
  uint64_t bx[4]={0,7,0x123456789abcULL,0xfffffffffffffff0ULL};
  for(int i=0;i<4;i++) for(int j=0;j<4;j++) for(int k=0;k<4;k++) bad |= bucket(bx[i],bx[j],bx[k])!=(bx[i]-bx[j]*20+bx[j]*bx[k]);
  uint32_t p0[2]={0x80000001u,7}, p1[2]={0,0}; static uint32_t big[600], out[600]; swap32(p0,p1); big[256]=11; big[257]=0xfffffff0u; far32(big,out);
  bad |= p1[0]!=7||p1[1]!=2147483649u||out[500]!=11||out[501]!=4294967280u||flags(0,5)!=15||flags(7,5)!=115;
  bad |= mul24(0)!=0||mul24(7)!=168||mul24(0x0aaaaaaaaaaaaaaaull)!=-16||mul24(0x0aaaaaaaaaaaaaabull)!=-1||mul24(~0ull)!=-1;
  bad |= fits(1ull<<32,1ull<<31)!=1||fits(1ull<<32,1ull<<32)!=0||fits(~0ull,1)!=1||fits(~0ull,2)!=0;
  bad |= add7(0)!=7||add7(~0ull-7)!=-1||add7(~0ull-6)!=123||add7(~0ull)!=123||dec32(0)!=77||dec32(1)!=0||dec32(0x80000000u)!=2147483647;
  bad |= sadd4k(-4096)!=0||sadd4k(INT64_MAX-4096)!=INT64_MAX||sadd4k(INT64_MAX-4095)!=5||add9(1)!=10||add9(~0ull-9)!=-1||add9(~0ull-8)!=321;
  bad |= part(1,2,10,5)!=0xc||part(3,2,10,5)!=7||part(-1,0,10,5)!=0xc||selbr(1,2,10)!=0xa||selbr(3,2,10)!=9||selbr(~0ull,2,10)!=9;
  bad |= satsub(5,3)!=2||satsub(3,5)!=0||satsub(0,0)!=0||satsub(~0ull,1)!=~1ull||satadd(1,2)!=3||satadd(~0u,1)!=~0u||satadd(0x80000000u,0x7fffffffu)!=~0u||satadd(0x80000000u,0x80000000u)!=~0u;
  bad |= satsub3(10)!=7||satsub3(3)!=0||satsub3(2)!=0||satsub3(0)!=0||carry_hi(1,2,3,4)!=2||carry_hi(~0ull,2,1,4)!=7||carry_hi(~0ull,~0ull,~0ull,0)!=~1ull;
  uint32_t si[][2]={{1,10},{~0u,5},{~1u,0},{7,40},{0,0},{0x7fffffffu,3},{~1u,~0u}};
  for(unsigned k=0;k<7;k++){uint32_t a=si[k][0],n=si[k][1],d=n-(a+1),acc=0;for(uint32_t i=sat1(a);i<n;i++)acc=(acc+d)^i;bad|=between(a,n)!=(sat1(a)^d)||sibling(a,n)!=(d^(sat1(a)*3))||onlyjump_sat(a,n)!=((sat1(a)^((a+1)*3))+n)||range_sat(a,n)!=acc;}
  uint64_t mi[][2]={{3,5},{~0ull,~0ull},{1ull<<63,2},{0x123456789abcdef0ull,0xfedcba9876543210ull},{0,7},{~0ull,3},{INT64_MAX,INT64_MAX},{1ull<<63,1ull<<63}};
  for(unsigned k=0;k<8;k++){uint64_t a=mi[k][0],b=mi[k][1],lo=a*b;bad|=hifirst(a,b)!=((uhi(a,b)+1)^lo)||lofirst(a,b)!=((lo+1)^uhi(a,b))||shifirst(a,b)!=((shi(a,b)+1)^lo)||slofirst(a,b)!=((lo+1)^shi(a,b))||onlyjump_mul(a,b)!=(lo^(uhi(a,b)*3));}
  bad |= tri(0)!=0||tri(1)!=0||tri(10)!=45||cnt(0)!=0||cnt(4)!=0xc||cnt(6)!=0xf||dec64(0)!=~0ull||dec64(5)!=4||dec64(1ull<<63)!=0x7ffffffffffffffeull;
  bad |= niche(0)!=(1ull<<63)||niche((1ull<<63)+2)!=2||niche(~0ull)!=0x7fffffffffffffffull||atleast1(0)!=1||atleast1(1)!=1||atleast1(7)!=7;
  bad |= bitv(1ull<<62)!=1||bitv(~(1ull<<62))!=0||bitv(~0ull)!=1||sbit(~0ull,1,2)!=1||sbit(1ull<<62,1,2)!=2||sbit(1ull<<63,1,2)!=1;
  bad |= sbit60(1ull<<62,1,2)!=1||sbit60(~(1ull<<62),1,2)!=2||sbit60(0x7000000000000000ull,1,2)!=1||tst(0x100f,1,2)!=1||tst(0x10,1,2)!=2||tsttop(~0ull,1,2)!=1||tsttop(5,1,2)!=2||tst32(0x10,1,2)!=1||tst32(0x40,1,2)!=2||tst32(0xffffffcfu,1,2)!=2;
  bad |= shl3(1,10,100)!=0x4e||shl3(0x2000000000000001ull,0,0)!=0xfffffffffffffff0ull;
  printf("%d\n", bad);
}
"#;
    common::run_opts("basic_core", ir, c, &[O0, O2, O3], "0\n");
    let dis0 = common::disasm_ir(ir);
    let dis2 = common::disasm_opt(ir, O2);
    if !dis0.is_empty() {
        let fb0 = |n: &str| common::func_body(&dis0, n).unwrap();
        let fb2 = |n: &str| common::func_body(&dis2, n).unwrap();
        fn lines(s: &str) -> Vec<&str> { s.lines().filter(|l| l.contains('\t')).collect() }
        let nl = lines(fb2("nest"));
        let test = nl.iter().rposition(|l| l.contains("\tb.")).unwrap();
        assert!(nl[test + 1].contains("\tmov\t") && nl[test + 2].contains("\tb\t") && fb2("nest").matches("\tb\t").count() <= 2);
        let sl = lines(fb2("iter_sum"));
        let (first, back) = (sl.iter().position(|l| l.contains("\tb.")).unwrap() + 1, sl.iter().rposition(|l| l.contains("\tb.")).unwrap());
        let body = sl[first..back].join("\n");
        assert!(body.contains("], #0x10") && !body.contains("\tmov\t") && body.matches("\tadd\t").count() == 1);
        assert!(fb2("crc8").matches("\tsbfx\t").count() == 2 && fb2("crc8").contains("lsr #1") && !fb2("crc8").contains("\tneg\t"));
        assert!(fb2("sip_round").matches("ror #").count() == 3 && fb2("sip_round").matches("\tror\t").count() == 1);
        assert!(fb2("bucket").contains("\tmsub\t") && fb2("bucket").contains("\tmadd\t") && !fb2("bucket").contains("\tneg\t"));
        assert!(fb0("swap32").contains("ldp\tw") && fb0("swap32").contains("stp\tw"));
        assert!(!fb0("flags").contains("tst\t") && (fb0("flags").contains("cbz\tw") || fb0("flags").contains("cbnz\tw")));
        assert!(fb0("mul24").contains("umulh") && !fb0("fits").contains("\tmul\t") && !fb0("fits").contains("\tmadd\t"));
        assert!(fb0("add7").contains("adds\tx0, x0, #") && fb0("add9").contains("adds\tx0, x0, #") && fb0("dec32").contains("subs\tw0, w0, #") && fb0("sadd4k").contains("lsl #12"));
        let fsel: String = ["part", "selbr", "satsub", "satadd", "satsub3", "carry_hi"].into_iter().map(fb0).collect();
        assert!(!fsel.contains("cset\t") && !fsel.contains("tst\t") && fsel.matches("cinc\t").count() + fsel.matches("csinc\t").count() == 1 && fsel.matches("adc\t").count() == 1 && fsel.matches("cmp\t").count() == 2 && fsel.matches("subs\t").count() == 2 && fsel.matches("adds\t").count() == 2);
        for n in ["tri", "cnt"] { let f = fb0(n); assert!(f.matches("cmp\t").count() == 1 && f.matches("cbz\t").count() + f.matches("cbnz\t").count() == 1); }
        assert!(fb0("dec64").contains("subs\t") && !fb0("dec64").contains("adds\t"));
        assert!(fb0("niche").lines().any(|l| l.contains("eor\t") && l.contains("#0x8000000000000000")));
        assert!(fb0("atleast1").lines().any(|l| l.contains("csinc\t") && l.contains("xzr")));
    }

    // Weak unresolved symbol addresses (Linux ELF).
    if common::test_triple().contains("linux") {
        let wir = "decl @forge_missing_fn() weak_import\ndata @forge_missing_data weak_import data align 1 = \"\"\nfunc @weak_fn_is_null() -> i8 export {\nblock0: a = symbol_addr @forge_missing_fn\n  z = iconst.i64 0\n  r = icmp eq a, z\n  return r\n}\nfunc @weak_data_addr() -> i64 export {\nblock0: a = symbol_addr @forge_missing_data\n  return a\n}\n";
        let wc = "#include <stdint.h>\nuint8_t weak_fn_is_null(void); uintptr_t weak_data_addr(void);\nint main(void){return !weak_fn_is_null() || weak_data_addr() != 0;}\n";
        common::run_opts("weak_address", wir, wc, &[O0, O3], "");
    }

    // Long bit-test branch (`farnear`, 12k adds) + narrow dirty-bit logic (O0..O3).
    let mut nl_ir = String::from("func @farnear(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  m4 = iconst.i64 4\n  t4 = band a, m4\n  z4 = iconst.i64 0\n  c4 = icmp ne t4, z4\n  brif c4, block5, block1\nblock1: m8 = iconst.i64 8\n  t8 = band a, m8\n  z8 = iconst.i64 0\n  c8 = icmp ne t8, z8\n  brif c8, block2, block3\nblock2: r2 = isub a, b\n  return r2\nblock3: mt = iconst.i64 0x1000000\n  tt = band a, mt\n  zt = iconst.i64 0\n  ct = icmp ne tt, zt\n  brif ct, block6, block4\nblock4: x0 = iadd a, b\n");
    for k in 1..12_000 { writeln!(nl_ir, "  x{k} = iadd x{}, a", k - 1).unwrap(); }
    nl_ir += "  return x11999\nblock5: r5 = iadd a, a\n  return r5\nblock6: trap 1\n}\n";
    let mut nl_c = String::from("#include <stdint.h>\n#include <assert.h>\nint64_t farnear(int64_t,int64_t);\n");
    let mut nl_body = String::from("  assert(farnear(4,1)==8 && farnear(8,3)==5 && farnear(1,2)==12002 && farnear(3,1)==36001);\n  uint64_t ins[]={0xfffff,0x1234567887654321ULL,0xffffffff00000000ULL,UINT64_MAX};\n  for(unsigned i=0;i<4;i++){uint64_t a=ins[i];\n");
    for bits in [8, 16, 32] {
        let shifted = format!("(uint{bits}_t)a >> 1");
        for (name, expr, want) in [
            ("mask", "band s, ones", "a"), ("swapped", "band ones, t", "a"), ("nested", "band deep, ones", "a"),
            ("clear", "band s, zero", "0"), ("shift", "ushr x, zero", "a"), ("right", "ushr x, one", shifted.as_str()),
            ("or", "bor s, zero", "a"), ("xor", "bxor s, zero", "a"), ("set", "bor s, ones", "UINT64_MAX"), ("invert", "bxor s, ones", "~a"),
        ] {
            let f = format!("{name}{bits}");
            writeln!(nl_ir, "func @{f}(i64) -> i64 export {{\nblock0(a: i64):\n  x = trunc.i{bits} a\n  zero = iconst.i{bits} 0\n  one = iconst.i{bits} 1\n  ones = iconst.i{bits} -1\n  width = iconst.i{bits} {bits}\n  s = ushr x, zero\n  t = ushr s, width\n  s2 = ushr t, zero\n  deep = ushr s2, zero\n  w = {expr}\n  u = uext.i64 w\n  return u\n}}").unwrap();
            writeln!(nl_c, "uint64_t {f}(uint64_t);").unwrap();
            writeln!(nl_body, "    assert({f}(a) == (uint{bits}_t)({want}));").unwrap();
        }
    }
    writeln!(nl_c, "int main(void){{\n{nl_body}  }}\n}}").unwrap();
    common::run_opts("narrow_logic", &nl_ir, &nl_c, &[O0, O1, O2, O3], "");
}

/// Unique flag-fusion patterns (`IcmpBr`, `IcmpSel`, `FcmpBr`, `OverflowBr`,
/// `OverflowSel`, `OverflowInc`, `*SelInc`, `*SelBr`) checked against
/// `forge_interp` with garbage upper bits on narrow integer operands.
#[test]
fn flag_fusion_ops_match_interpreter() {
    require_cc!();
    #[derive(Clone, Copy)]
    enum Case {
        IcmpBr(IntCC, Type, Option<u64>), IcmpSel(IntCC, Type), IcmpSelInc(IntCC, Type), IcmpSelBr(IntCC, Type),
        FcmpBr(FloatCC, Type), FcmpSelInc(FloatCC, Type), FcmpSelBr(FloatCC, Type),
        OverflowBr(OverflowOp, Type), OverflowSel(OverflowOp, Type, u64, bool), OverflowInc(OverflowOp, Type, bool),
    }
    let unpack = |src: &str, dst: &str, ty: Type| match ty {
        Type::I64 => format!("  {dst} = band {src}, {src}\n"),
        Type::I8 | Type::I16 | Type::I32 => format!("  {dst} = trunc.{ty} {src}\n"),
        Type::F64 => format!("  {dst} = bitcast.f64 {src}\n"),
        Type::F32 => format!("  {dst}t = trunc.i32 {src}\n  {dst} = bitcast.f32 {dst}t\n"),
        _ => unreachable!(),
    };
    let pack = |src: &str, ty: Type, tag: &str| match ty {
        Type::I64 => format!("  return {src}\n"),
        Type::I8 | Type::I16 | Type::I32 => format!("  {tag}z = uext.i64 {src}\n  return {tag}z\n"),
        Type::F64 => format!("  {tag}b = bitcast.i64 {src}\n  return {tag}b\n"),
        Type::F32 => format!("  {tag}b = bitcast.i32 {src}\n  {tag}z = uext.i64 {tag}b\n  return {tag}z\n"),
        _ => unreachable!(),
    };
    let konst = |ty: Type, name: &str, c: u64| {
        let bits = ty.bits();
        let v = (((c & ty.mask()) << (64 - bits)) as i64) >> (64 - bits);
        format!("  {name} = iconst.{ty} {v}\n")
    };
    let mut cases = Vec::new();
    for t in [Type::I8, Type::I16, Type::I32, Type::I64] {
        for &cc in IntCC::ALL {
            cases.extend([Case::IcmpBr(cc, t, None), Case::IcmpSel(cc, t), Case::IcmpSelInc(cc, t), Case::IcmpSelBr(cc, t)]);
            for c in [0u64, 1, 100, 4095, 4096, u64::MAX, 0x8000_0000, (-5i64) as u64] {
                cases.push(Case::IcmpBr(cc, t, Some(c)));
            }
        }
        for &op in OverflowOp::ALL {
            cases.push(Case::OverflowBr(op, t));
            for k in [0, u64::MAX] { cases.extend([Case::OverflowSel(op, t, k, false), Case::OverflowSel(op, t, k, true)]); }
            cases.extend([Case::OverflowInc(op, t, false), Case::OverflowInc(op, t, true)]);
        }
    }
    for t in [Type::F32, Type::F64] {
        for &cc in FloatCC::ALL {
            cases.extend([Case::FcmpBr(cc, t), Case::FcmpSelInc(cc, t), Case::FcmpSelBr(cc, t)]);
        }
    }
    let mut ir = String::new();
    let mut ret_tys = Vec::with_capacity(cases.len());
    for (n, &case) in cases.iter().enumerate() {
        let mut b = format!("func @c{n}(i64, i64) -> i64 export {{\nblock0(p0: i64, p1: i64):\n");
        let rty = match case {
            Case::IcmpBr(cc, t, k) => {
                b += &unpack("p0", "a", t);
                b += &match k { Some(c) => konst(t, "b", c), None => unpack("p1", "b", t) };
                writeln!(b, "  r = icmp {} a, b\n  brif r, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  zero = iconst.i64 0\n  return zero", cc.name()).unwrap();
                Type::I8
            }
            Case::IcmpSel(cc, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  c = icmp {} a, b\n  r = select c, a, b", cc.name()).unwrap();
                b += &pack("r", t, "r"); t
            }
            Case::FcmpBr(cc, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  r = fcmp {} a, b\n  brif r, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  zero = iconst.i64 0\n  return zero", cc.name()).unwrap();
                Type::I8
            }
            Case::OverflowBr(op, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  v, f = {} a, b\n  brif f, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  zero = iconst.i64 0\n  return zero", op.name()).unwrap();
                Type::I8
            }
            Case::OverflowSel(op, t, k, sec) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  v, f = {} a, b", op.name()).unwrap();
                b += &konst(t, "k", k);
                b += if sec { "  r = select f, v, k\n" } else { "  r = select f, k, v\n" };
                b += &pack("r", t, "r"); t
            }
            Case::OverflowInc(op, t, to_b) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  v, f = {} a, b", op.name()).unwrap();
                let e = if t == Type::I8 { "f" } else { writeln!(b, "  e = uext.{t} f").unwrap(); "e" };
                writeln!(b, "  r = iadd {}", if to_b { format!("{e}, b") } else { format!("v, {e}") }).unwrap();
                b += &pack("r", t, "r"); t
            }
            Case::IcmpSelInc(cc, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  c = icmp {} a, b\n  s = select c, a, b", cc.name()).unwrap();
                let e = if t == Type::I8 { "c" } else { writeln!(b, "  e = uext.{t} c").unwrap(); "e" };
                writeln!(b, "  r = iadd s, {e}").unwrap();
                b += &pack("r", t, "r"); t
            }
            Case::IcmpSelBr(cc, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  c = icmp {} a, b\n  s = select c, a, b\n  brif c, block1, block2\nblock1:", cc.name()).unwrap();
                b += &pack("s", t, "t");
                writeln!(b, "block2:\n  n = bnot.{t} s").unwrap();
                b += &pack("n", t, "u"); t
            }
            Case::FcmpSelInc(cc, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  c = fcmp {} a, b\n  s = select c, p0, p1\n  e = uext.i64 c\n  r = iadd s, e", cc.name()).unwrap();
                b += &pack("r", Type::I64, "r"); Type::I64
            }
            Case::FcmpSelBr(cc, t) => {
                b += &unpack("p0", "a", t); b += &unpack("p1", "b", t);
                writeln!(b, "  c = fcmp {} a, b\n  s = select c, a, b\n  brif c, block1, block2\nblock1:", cc.name()).unwrap();
                b += &pack("s", t, "t");
                writeln!(b, "block2:\n  n = fneg.{t} s").unwrap();
                b += &pack("n", t, "u"); t
            }
        };
        b += "}\n";
        ir += &b;
        ret_tys.push(rty);
    }
    let m = parse::parse_module(&ir).unwrap();
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let mut ivs = vec![0u64, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 100, 127, 128, 255, 256, 0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, i64::MAX as u64, i64::MIN as u64, u64::MAX, 0x0123_4567_89ab_cdef, 0x5555_5555_5555_5555];
    for x in ivs.clone() { ivs.push(x.wrapping_neg()); }
    ivs.sort(); ivs.dedup();
    let fvals = |ty: Type| -> Vec<u64> {
        [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 100.25, 1e300, -1e-300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MAX, f64::MIN_POSITIVE]
            .into_iter().map(|x| if ty == Type::F32 { (x as f32).to_bits() as u64 } else { x.to_bits() }).collect()
    };
    let mut rng = 0x1234_5678_9abc_def1u64;
    let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let mut calls = Vec::new();
    for (k, &case) in cases.iter().enumerate() {
        let ty = match case {
            Case::IcmpBr(_, t, _) | Case::IcmpSel(_, t) | Case::IcmpSelInc(_, t) | Case::IcmpSelBr(_, t)
            | Case::FcmpBr(_, t) | Case::FcmpSelInc(_, t) | Case::FcmpSelBr(_, t)
            | Case::OverflowBr(_, t) | Case::OverflowSel(_, t, _, _) | Case::OverflowInc(_, t, _) => t,
        };
        let pool = if ty.is_float() { fvals(ty) } else { ivs.clone() };
        let fid = m.decls.func_by_name(&format!("c{k}")).unwrap();
        let garb = |v: u64, r: u64| if ty.is_int() && ty.bits() < 64 { (v & ty.mask()) | (r & !ty.mask()) } else { v };
        for i in 0..32 {
            let a = garb(pool[(next() as usize) % pool.len()], next());
            let b = garb(if i < 4 { a } else { pool[(next() as usize) % pool.len()] }, next());
            let want = run_outcome(&m, fid, &[Val::u64(a), Val::u64(b)], 10_000).result.unwrap()[0].as_u64();
            calls.push((k, a, b, ret_tys[k], want));
        }
    }
    let mut csrc = String::from("#include <stdio.h>\n#include <stdint.h>\ntypedef uint64_t (*fn)(uint64_t, uint64_t);\n");
    for k in 0..cases.len() { writeln!(csrc, "uint64_t c{k}(uint64_t,uint64_t);").unwrap(); }
    write!(csrc, "static const fn fns[]={{{}}};\nstatic const struct{{unsigned f;uint64_t a,b;}}calls[]={{\n", (0..cases.len()).map(|k| format!("c{k}")).collect::<Vec<_>>().join(",")).unwrap();
    for &(k, a, b, _, _) in &calls { writeln!(csrc, "{{{k},{a:#x}ull,{b:#x}ull}},").unwrap(); }
    csrc += "};\nint main(void){for(unsigned i=0;i<sizeof calls/sizeof calls[0];i++)printf(\"%llx\\n\",(unsigned long long)fns[calls[i].f](calls[i].a,calls[i].b));}\n";
    let out = common::run("flag_fusion", &ir, &csrc);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), calls.len());
    for (i, &(k, a, b, ty, want)) in calls.iter().enumerate() {
        let got = u64::from_str_radix(lines[i], 16).unwrap();
        let ok = match ty {
            Type::F32 => got == want || (f32::from_bits(got as u32).is_nan() && f32::from_bits(want as u32).is_nan()),
            Type::F64 => got == want || (f64::from_bits(got).is_nan() && f64::from_bits(want).is_nan()),
            _ => got == want && (got & !ty.mask() == 0),
        };
        assert!(ok, "case c{k} ({ty}) a={a:#x} b={b:#x}: got {got:#x} want {want:#x}");
    }
}

#[test]
fn i128_ops_conversions_overflow_and_widening() {
    require_cc!();
    let bins = [
        ("add", "iadd", "(U)a+(U)b"), ("sub", "isub", "(U)a-(U)b"), ("mul", "imul", "(U)a*(U)b"),
        ("and", "band", "a&b"), ("or", "bor", "a|b"), ("xor", "bxor", "a^b"),
        ("shl", "ishl", "(U)a<<(b&127)"), ("ushr", "ushr", "(U)a>>(b&127)"), ("sshr", "sshr", "a>>(b&127)"),
        ("rotl", "rotl", "((b&127)?(((U)a<<(b&127))|((U)a>>(128-(b&127)))):(U)a)"),
        ("rotr", "rotr", "((b&127)?(((U)a>>(b&127))|((U)a<<(128-(b&127)))):(U)a)"),
        ("smin", "smin", "(a<b?a:b)"), ("umax", "umax", "((U)a>(U)b?a:b)"),
        ("udiv", "udiv", "(U)a/(U)(b?b:1)"), ("urem", "urem", "(U)a%(U)(b?b:1)"),
        ("sdiv", "sdiv", "a/((b&&!(b==-1))?b:7)"), ("srem", "srem", "a%((b&&!(b==-1))?b:7)"),
    ];
    let ccs = [("eq","=="),("ne","!="),("slt","<"),("sle","<="),("sgt",">"),("sge",">="),("ult","<"),("ule","<="),("ugt",">"),("uge",">=")];
    let mut ir = String::new();
    for (n, op, _) in bins {
        let fix = match n {
            "udiv" | "urem" => "  z = iconst.i128 0\n  one = iconst.i128 1\n  c = icmp eq b0, z\n  b = select c, one, b0\n",
            "sdiv" | "srem" => "  z = iconst.i128 0\n  m1 = iconst.i128 -1\n  s = iconst.i128 7\n  c1 = icmp eq b0, z\n  c2 = icmp eq b0, m1\n  c = bor c1, c2\n  b = select c, s, b0\n",
            _ => "  b = bor b0, b0\n",
        };
        writeln!(ir, "func @{n}(i128, i128) -> i128 export {{\nblock0(a: i128, b0: i128):\n{fix}  r = {op} a, b\n  return r\n}}").unwrap();
    }
    for (cc, _) in ccs {
        writeln!(ir, "func @cmp_{cc}(i128, i128) -> i32 export {{\nblock0(a: i128, b: i128):\n  c = icmp {cc} a, b\n  r = uext.i32 c\n  return r\n}}\nfunc @br_{cc}(i128, i128) -> i32 export {{\nblock0(a: i128, b: i128):\n  c = icmp {cc} a, b\n  brif c, block1, block2\nblock1: one = iconst.i32 1\n  return one\nblock2: z = iconst.i32 0\n  return z\n}}").unwrap();
    }
    ir += r#"
func @unops(i128, i64) -> i128 export {
block0(a: i128, sel: i64):
  c = clz.i128 a
  t = ctz.i128 a
  p = popcnt.i128 a
  s = bswap.i128 a
  v = bitrev.i128 a
  n = ineg.i128 a
  x = bnot.i128 a
  switch sel, block9 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7]
block1: return c
block2: return t
block3: return p
block4: return s
block5: return v
block6: return n
block7: return x
block9: return a
}
func @exts_a(i64) -> i128 export { block0(a: i64): x = sext.i128 a
  return x
}
func @exts_b(i32, i8) -> i128 export { block0(b: i32, c: i8): y = uext.i128 b
  z = sext.i128 c
  w = iadd y, z
  return w
}
func @truncs(i128) -> i64, i32 export { block0(a: i128): x = trunc.i64 a
  y = trunc.i8 a
  z = sext.i32 y
  return x, z
}
func @memrt(i64, i128) -> i128 export { block0(p: i64, a: i128): store a, p+16
  b = load.i128 p+16
  one = iconst.i128 1
  c = iadd b, one
  store c, p
  return c
}
func @stackargs(i64, i128, i64, i128, i128, i128, i128) -> i128 export {
block0(a: i64, b: i128, c: i64, d: i128, e: i128, f: i128, g: i128):
  x = sext.i128 a
  y = sext.i128 c
  s1 = iadd x, b
  s2 = iadd s1, y
  s3 = iadd s2, d
  s4 = bxor s3, e
  s5 = iadd s4, f
  s6 = isub s5, g
  return s6
}
func @caller(i128) -> i128 export { block0(a: i128): one = iconst.i64 1
  two = iconst.i128 2
  r = call @stackargs(one, a, one, a, two, a, two)
  l = iconst.i128 1000
  q = call @udiv(r, l)
  return q
}
func @loop_sum(i64) -> i128 export { block0(n: i64): z = iconst.i128 0
  zi = iconst.i64 0
  jump block1(zi, z)
block1(i: i64, acc: i128): c = icmp ult i, n
  brif c, block2, block3
block2: big = iconst.i128 -1
  sh = iconst.i128 65
  b = ushr big, sh
  ii = uext.i128 i
  m = imul ii, b
  acc2 = iadd acc, m
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3: return acc
}
func @s2d(i128) -> f64 export { block0(a: i128): f = stof.f64 a
  return f
}
func @u2f(i128) -> f32 export { block0(a: i128): f = utof.f32 a
  return f
}
func @d2s(f64) -> i128 export { block0(d: f64): i = ftos_sat.i128 d
  return i
}
func @f2u(f32) -> i128 export { block0(d: f32): i = ftou_sat.i128 d
  return i
}
func @ovf(i128, i128, i32) -> i32 export { block0(a: i128, b: i128, k: i32): switch k, block4 [0: block1, 1: block2, 2: block3]
block1: r1, f1 = uadd_overflow a, b
  x1 = uext.i32 f1
  return x1
block2: r2, f2 = sadd_overflow a, b
  x2 = uext.i32 f2
  return x2
block3: r3, f3 = usub_overflow a, b
  x3 = uext.i32 f3
  return x3
block4: r4, f4 = ssub_overflow a, b
  x4 = uext.i32 f4
  return x4
}
func @wmul_u(i64, i64) -> i128 export { block0(a: i64, b: i64): x = uext.i128 a
  y = uext.i128 b
  r = imul x, y
  return r
}
func @wmul_s(i64, i64) -> i128 export { block0(a: i64, b: i64): x = sext.i128 a
  y = sext.i128 b
  r = imul y, x
  return r
}
func @wmul_s32(i32, i32) -> i128 export { block0(a: i32, b: i32): x = sext.i128 a
  y = sext.i128 b
  r = imul x, y
  return r
}
func @wmul_sk(i64) -> i128 export { block0(a: i64): x = sext.i128 a
  k = iconst.i128 -1000003
  r = imul x, k
  return r
}
func @wmul_mixed(i64, i64) -> i128 export { block0(a: i64, b: i64): x = sext.i128 a
  y = uext.i128 b
  r = imul x, y
  return r
}
func @fold_u(i64, i64) -> i64 export { block0(a: i64, b: i64): lo = imul a, b
  hi = umulhi b, a
  r = bxor lo, hi
  return r
}
func @fold_s(i64, i64) -> i64 export { block0(a: i64, b: i64): hi = smulhi a, b
  lo = imul b, a
  r = isub lo, hi
  return r
}
func @fold_u32(i32, i32) -> i32 export { block0(a: i32, b: i32): hi = umulhi a, b
  lo = imul a, b
  r = bxor lo, hi
  return r
}
func @two(i64, i64, i64, i64) -> i64 export { block0(a: i64, b: i64, c: i64, d: i64):
  l1 = imul a, b
  h1 = umulhi a, b
  l2 = imul c, d
  h2 = smulhi c, d
  x = bxor l1, h2
  y = isub h1, l2
  z = iadd x, y
  w = iadd z, c
  r = bxor w, d
  return r
}
func @hi_then_lo(i64, i64) -> i64 export { block0(a: i64, b: i64): hi = umulhi a, b
  t = iadd hi, a
  lo = imul a, t
  hi2 = umulhi a, b
  r = bxor lo, hi2
  return r
}
func @chain(i64, i64, i64) -> i64 export { block0(s: i64, k: i64, n: i64): z = iconst.i64 0
  jump block1(z, s)
block1(i: i64, acc: i64): c = icmp ult i, n
  brif c, block2, block3
block2: t = bxor acc, i
  lo = imul t, k
  hi = umulhi t, k
  acc2 = bxor lo, hi
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3: return acc
}
"#;
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\ntypedef __int128 I; typedef unsigned __int128 U;\nstatic int fails;\nstatic void chk(const char *w,U g,U e){if(g!=e&&++fails<40)printf(\"FAIL %s\\n\",w);}\n");
    for (n, _, _) in bins { writeln!(c, "I {n}(I,I);").unwrap(); }
    for (cc, _) in ccs { writeln!(c, "int cmp_{cc}(I,I), br_{cc}(I,I);").unwrap(); }
    c += "typedef struct{int64_t a;int32_t b;}T2;\nI unops(I,int64_t),exts_a(int64_t),exts_b(int32_t,int8_t),memrt(I*,I),stackargs(int64_t,I,int64_t,I,I,I,I),caller(I),loop_sum(int64_t),d2s(double),wmul_s(int64_t,int64_t),wmul_s32(int32_t,int32_t),wmul_sk(int64_t),wmul_mixed(int64_t,uint64_t);\nU f2u(float),wmul_u(uint64_t,uint64_t); T2 truncs(I); double s2d(I); float u2f(U); int ovf(I,I,int);\nuint64_t fold_u(uint64_t,uint64_t),fold_s(int64_t,int64_t),two(uint64_t,uint64_t,int64_t,int64_t),hi_then_lo(uint64_t,uint64_t),chain(uint64_t,uint64_t,uint64_t); uint32_t fold_u32(uint32_t,uint32_t);\nint main(void){\n  I v[]={0,1,(I)-1,2,(I)-2,63,64,65,127,128,200,((I)1<<64),(((I)1<<64)-1),((I)0x0123456789abcdefLL<<64|(U)0xfedcba9876543210ULL),((I)-1<<100),(I)(((U)1<<127)-1),(I)((U)1<<127),((I)12345<<70),(I)0x8000000000000000ULL,(I)-7};\n  int n=sizeof v/sizeof v[0];\n  for(int i=0;i<n;i++)for(int j=0;j<n;j++){I a=v[i],b=v[j];\n";
    for (n, _, expr) in bins { writeln!(c, "    chk(\"{n}\",(U){n}(a,b),(U)(I)({expr}));").unwrap(); }
    for (cc, op) in ccs {
        let (ca, cb) = if cc.starts_with('u') { ("(U)a", "(U)b") } else { ("a", "b") };
        writeln!(c, "    chk(\"c_{cc}\",cmp_{cc}(a,b),{ca}{op}{cb});chk(\"b_{cc}\",br_{cc}(a,b),{ca}{op}{cb});").unwrap();
    }
    c += r#"  }
  for(int i=0;i<n;i++){
    U a=(U)v[i],bs=0,br=0; int clz=0,ctz=0,pop=0;
    while(clz<128&&!((a<<clz)>>127))clz++; while(ctz<128&&!((a>>ctz)&1))ctz++;
    for(int k=0;k<128;k++){pop+=(a>>k)&1;br|=((a>>k)&1)<<(127-k);} for(int k=0;k<16;k++)bs|=((a>>(8*k))&0xff)<<(8*(15-k));
    chk("clz",unops(a,0),clz);chk("ctz",unops(a,1),ctz);chk("pop",unops(a,2),pop);chk("bsw",unops(a,3),bs);chk("brv",unops(a,4),br);chk("neg",unops(a,5),-a);chk("not",unops(a,6),~a);chk("id",unops(a,9),a);
    T2 t=truncs(a); chk("t64",(uint64_t)t.a,(uint64_t)a); chk("t8",(U)(I)t.b,(U)(I)(int8_t)a);
  }
  chk("ea",exts_a(-5),(U)(I)-5); chk("eb",exts_b(-1,-3),(U)0xffffffffu-3);
  I buf[3]={0}, x=v[13]; chk("mr",memrt(buf,x),(U)x+1); chk("m0",buf[0],(U)x+1); chk("m1",buf[1],(U)x);
  chk("sa",stackargs(-1,x,3,x,(I)5<<80,x,9),(U)((((I)-1+x+3+x)^((I)5<<80))+x-9));
  chk("cl",caller(x),(U)(((((I)1+x+1+x)^2)+x-2))/1000); chk("lp",loop_sum(10),(U)45*(((U)1<<63)-1));
  I cv[]={0,1,-1,(I)1<<64,((I)1<<100)+12345,-((I)3<<90),(I)(((U)1<<127)-1),(I)((U)1<<127)};
  for(int i=0;i<8;i++){
    if(s2d(cv[i])!=(double)cv[i]||u2f((U)cv[i])!=(float)(U)cv[i])fails++;
    for(int j=0;j<8;j++){I a=cv[i],b=cv[j],r;if(ovf(a,b,0)!=__builtin_add_overflow((U)a,(U)b,(U*)&r)||ovf(a,b,1)!=__builtin_add_overflow(a,b,&r)||ovf(a,b,2)!=__builtin_sub_overflow((U)a,(U)b,(U*)&r)||ovf(a,b,3)!=__builtin_sub_overflow(a,b,&r))fails++;}
  }
  double ds[]={0.0,-0.0,1.5,-1.5,1e20,-1e20,1e38,-1e38,1e40,-1e40,NAN,INFINITY,-INFINITY};
  for(int i=0;i<13;i++){double d=ds[i];float f=(float)d;I ws=isnan(d)?0:d>=0x1p127?(I)(((U)1<<127)-1):d<-0x1p127?(I)((U)1<<127):(I)d;U wu=isnan(f)||f<=0?0:f>=0x1p128f?~(U)0:(U)f;chk("d2s",d2s(d),ws);chk("f2u",f2u(f),wu);}
  uint64_t wv[]={0,1,2,3,~0ull,~1ull,~2ull,INT64_MAX,1ull<<63,(1ull<<63)+1,0xffffffffULL,1ull<<32,0x80000000ULL,0xffffffff80000000ULL,0x0123456789abcdefULL,0xfedcba9876543210ULL,0x9e3779b97f4a7c15ULL};
  for(int i=0;i<17;i++){
    uint64_t a=wv[i]; chk("wsk",(U)wmul_sk((int64_t)a),(U)((I)(int64_t)a*-1000003));
    for(int j=0;j<17;j++){
      uint64_t b=wv[j], p32=(uint64_t)(uint32_t)a*(uint32_t)b, acc=a; U up=(U)a*b; I sp=(I)(int64_t)a*(int64_t)b;
      chk("wu",wmul_u(a,b),up); chk("ws",(U)wmul_s((int64_t)a,(int64_t)b),(U)sp); chk("ws32",(U)wmul_s32((int32_t)a,(int32_t)b),(U)((I)(int32_t)a*(int32_t)b));
      chk("wmx",(U)wmul_mixed((int64_t)a,b),(U)((I)(int64_t)a*(I)(U)b)); chk("fu",fold_u(a,b),(uint64_t)up^(uint64_t)(up>>64));
      chk("fs",fold_s((int64_t)a,(int64_t)b),(uint64_t)sp-(uint64_t)((U)sp>>64)); chk("fu32",fold_u32((uint32_t)a,(uint32_t)b),(uint32_t)p32^(uint32_t)(p32>>32));
      chk("hl",hi_then_lo(a,b),(a*((uint64_t)(up>>64)+a))^(uint64_t)(up>>64));
      for(int k=0;k<17;k+=3){uint64_t cc=wv[k],dd=wv[(k+j)%17];I cd=(I)(int64_t)cc*(int64_t)dd;chk("two",two(a,b,(int64_t)cc,(int64_t)dd),(((uint64_t)up^(uint64_t)((U)cd>>64))+((uint64_t)(up>>64)-(uint64_t)cd)+cc)^dd);}
      for(uint64_t k=0;k<5;k++){U m=(U)(acc^k)*b;acc=(uint64_t)m^(uint64_t)(m>>64);} chk("ch",chain(a,b,5),acc);
    }
  }
  printf("%d\n", fails);
}
"#;
    common::run_opts("i128_all", &common::win64::c_fixture(&ir), &c, &[O0, O3], "0\n");
}

#[test]
fn scalar_f16_end_to_end_and_object_emission() {
    let mut ir = String::from("decl @c_bump_f16(f16) -> f16 import\nfunc @h_load_store(ptr, ptr) export {\nblock0(s: ptr, d: ptr):\n  v = load.f16 s\n  store.f16 v, d\n  return\n}\nfunc @h_const_one() -> f16 export {\nblock0: k = fconst.f16 0x3c00\n  return k\n}\nfunc @h_const_zero() -> f16 export {\nblock0: k = fconst.f16 0x0\n  return k\n}\n");
    for (n, a, r, op) in [
        ("from_bits","i16","f16","bitcast.f16"), ("to_bits","f16","i16","bitcast.i16"),
        ("neg","f16","f16","fneg.f16"), ("abs","f16","f16","fabs.f16"), ("to_f32","f16","f32","fpromote.f32"),
        ("from_f32","f32","f16","fdemote.f16"), ("to_f64","f16","f64","fpromote.f64"), ("from_f64","f64","f16","fdemote.f16"),
        ("sqrt","f16","f16","sqrt.f16"), ("floor","f16","f16","floor.f16"), ("ceil","f16","f16","ceil.f16"),
        ("trunc","f16","f16","ftrunc.f16"), ("round","f16","f16","round.f16"), ("nearest","f16","f16","nearest.f16"),
        ("to_i8","f16","i8","ftos_sat.i8"), ("to_u8","f16","i8","ftou_sat.i8"), ("to_i32","f16","i32","ftos_sat.i32"),
        ("to_u32","f16","i32","ftou_sat.i32"), ("to_i64","f16","i64","ftos_sat.i64"), ("to_u64","f16","i64","ftou_sat.i64"),
        ("from_i16","i16","f16","stof.f16"), ("from_u16","i16","f16","utof.f16"), ("from_i32","i32","f16","stof.f16"),
        ("from_u32","i32","f16","utof.f16"), ("from_i64","i64","f16","stof.f16"), ("from_u64","i64","f16","utof.f16"),
    ] {
        writeln!(ir, "func @h_{n}({a}) -> {r} export {{\nblock0(x: {a}): r = {op} x\n  return r\n}}").unwrap();
    }
    for (n, op) in [("copysign","fcopysign"),("add","fadd"),("sub","fsub"),("mul","fmul"),("div","fdiv"),("min","fmin"),("max","fmax")] {
        writeln!(ir, "func @h_{n}(f16, f16) -> f16 export {{\nblock0(a: f16, b: f16): r = {op} a, b\n  return r\n}}").unwrap();
    }
    ir += r#"
func @h_cmps(f16, f16) -> i32 export {
block0(a: f16, b: f16):
  c0 = fcmp eq a, b
  c1 = fcmp ne a, b
  c2 = fcmp lt a, b
  c3 = fcmp le a, b
  c4 = fcmp gt a, b
  c5 = fcmp ge a, b
  c6 = fcmp ord a, b
  c7 = fcmp uno a, b
  m0 = uext.i32 c0
  b1 = uext.i32 c1
  s1 = iconst.i32 1
  b1s = ishl b1, s1
  m1 = bor m0, b1s
  b2 = uext.i32 c2
  s2 = iconst.i32 2
  b2s = ishl b2, s2
  m2 = bor m1, b2s
  b3 = uext.i32 c3
  s3 = iconst.i32 3
  b3s = ishl b3, s3
  m3 = bor m2, b3s
  b4 = uext.i32 c4
  s4 = iconst.i32 4
  b4s = ishl b4, s4
  m4 = bor m3, b4s
  b5 = uext.i32 c5
  s5 = iconst.i32 5
  b5s = ishl b5, s5
  m5 = bor m4, b5s
  b6 = uext.i32 c6
  s6 = iconst.i32 6
  b6s = ishl b6, s6
  m6 = bor m5, b6s
  b7 = uext.i32 c7
  s7 = iconst.i32 7
  b7s = ishl b7, s7
  m7 = bor m6, b7s
  return m7
}
func @h_select_brif(f16, f16, f16, f16) -> f16 export {
block0(a: f16, b: f16, x: f16, y: f16):
  lt = fcmp lt a, b
  sel = select lt, x, y
  gt = fcmp gt a, b
  brif gt, block1, block2
block1: r1 = fadd sel, a
  return r1
block2: return sel
}
func @h_many_args(f16,f16,f16,f16,f16,f16,f16,f16,f16,f16,f16,f16) -> f16 export {
block0(a0: f16,a1: f16,a2: f16,a3: f16,a4: f16,a5: f16,a6: f16,a7: f16,a8: f16,a9: f16,a10: f16,a11: f16):
  s0 = fadd a0, a1
  s1 = fadd s0, a2
  s2 = fadd s1, a3
  s3 = fadd s2, a4
  s4 = fadd s3, a5
  s5 = fadd s4, a6
  s6 = fadd s5, a7
  s7 = fadd s6, a8
  s8 = fadd s7, a9
  s9 = fadd s8, a10
  s10 = fadd s9, a11
  return s10
}
func @h_spill_across_call(f16,f16,f16,f16,f16,f16,f16,f16) -> f16 export {
block0(a0: f16,a1: f16,a2: f16,a3: f16,a4: f16,a5: f16,a6: f16,a7: f16):
  b0 = fadd a0, a1
  b1 = fadd a2, a3
  b2 = fadd a4, a5
  b3 = fadd a6, a7
  k = call @c_bump_f16(b0)
  s0 = fadd k, a0
  s1 = fadd s0, a1
  s2 = fadd s1, a2
  s3 = fadd s2, a3
  s4 = fadd s3, a4
  s5 = fadd s4, a5
  s6 = fadd s5, a6
  s7 = fadd s6, a7
  s8 = fadd s7, b1
  s9 = fadd s8, b2
  s10 = fadd s9, b3
  return s10
}
func @h_sum_loop(ptr, i64) -> f16 export {
block0(p: ptr, n: i64): z = fconst.f16 0x0
  i0 = iconst.i64 0
  jump block1(i0, z)
block1(i: i64, acc: f16): done = icmp sge i, n
  brif done, block3, block2
block2: two = iconst.i64 2
  off = imul i, two
  addr = iadd p, off
  v = load.f16 addr
  acc1 = fadd acc, v
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, acc1)
block3: return acc
}
"#;
    // x86-64 ELF & Mach-O object emission check (runs on any host).
    for (triple, magic) in [("x86_64-unknown-linux-gnu", &b"\x7fELF"[..]), ("x86_64-apple-darwin", &[0xcf, 0xfa, 0xed, 0xfe][..])] {
        for opt in [O0, O2] {
            let opts = forge::CompileOptions { triple: triple.into(), opt_level: opt, verify: true, threads: 1, ..Default::default() };
            assert_eq!(&common::compile_ir_with(&ir, &opts)[..magic.len()], magic, "{triple} {opt:?}");
        }
    }
    require_cc!();
    let c = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef _Float16 F;
extern F h_from_bits(uint16_t), h_const_one(void), h_const_zero(void), h_neg(F), h_abs(F), h_copysign(F,F), h_from_f32(float), h_from_f64(double), h_add(F,F), h_sub(F,F), h_mul(F,F), h_div(F,F), h_min(F,F), h_max(F,F), h_sqrt(F), h_floor(F), h_ceil(F), h_trunc(F), h_round(F), h_nearest(F), h_select_brif(F,F,F,F), h_from_i16(int16_t), h_from_u16(uint16_t), h_from_i32(int32_t), h_from_u32(uint32_t), h_from_i64(int64_t), h_from_u64(uint64_t), h_many_args(F,F,F,F,F,F,F,F,F,F,F,F), h_spill_across_call(F,F,F,F,F,F,F,F), h_sum_loop(const F*,int64_t);
extern uint16_t h_to_bits(F); extern void h_load_store(const F*,F*); extern float h_to_f32(F); extern double h_to_f64(F);
extern int32_t h_cmps(F,F), h_to_i32(F); extern int8_t h_to_i8(F); extern uint8_t h_to_u8(F); extern uint32_t h_to_u32(F); extern int64_t h_to_i64(F); extern uint64_t h_to_u64(F);
F c_bump_f16(F x) { return x + (F)0.5f; }
static uint16_t hb(F v){uint16_t b;memcpy(&b,&v,2);return b;} static F bf(uint16_t b){F v;memcpy(&v,&b,2);return v;}
static uint32_t fb(float v){uint32_t b;memcpy(&b,&v,4);return b;} static float f32(uint32_t b){float v;memcpy(&v,&b,4);return v;}
static double f64(uint64_t b){double v;memcpy(&v,&b,8);return v;} static int nan16(uint16_t b){return (b&0x7fff)>0x7c00;}
#define CHK(c) do{if(!(c)){fprintf(stderr,"FAIL line %d\n",__LINE__);exit(1);}}while(0)
int main(void) {
  CHK(hb(h_const_one())==0x3c00 && hb(h_const_zero())==0);
  for (uint32_t raw=0; raw<=0xffff; raw++) {
    uint16_t b=(uint16_t)raw; F h=h_from_bits(b);
    CHK(hb(h)==b && h_to_bits(h)==b && hb(h_neg(h))==(uint16_t)(b^0x8000) && hb(h_abs(h))==(uint16_t)(b&0x7fff));
    CHK(hb(h_copysign(h,bf(0xbc00)))==(uint16_t)(b|0x8000) && hb(h_copysign(h,bf(0x3c00)))==(uint16_t)(b&0x7fff));
    uint8_t buf[6]={0xa5,0xa5,0,0,0xa5,0xa5}; F src=bf(b); h_load_store(&src,(F*)(buf+2));
    CHK(buf[0]==0xa5&&buf[1]==0xa5&&buf[4]==0xa5&&buf[5]==0xa5&&((uint16_t)buf[2]|((uint16_t)buf[3]<<8))==b);
    float f=h_to_f32(h), rf=(float)h; double d=h_to_f64(h);
    if(!nan16(b)) CHK(fb(f)==fb(rf) && hb(h_from_f32(f))==b && hb(h_from_f64(d))==b);
    else CHK(isnan(f)&&isnan(d)&&nan16(hb(h_from_f32(f)))&&nan16(hb(h_from_f64(d))));
  }
  struct{uint32_t i;uint16_t w;} s2h[]={{0,0},{0x80000000u,0x8000},{0x32ffffffu,0},{0x33000000u,0},{0x33000001u,1},{0x33800000u,1},{0xb3000001u,0x8001},{0x387fdfffu,0x3ff},{0x387fe000u,0x400},{0x38800000u,0x400},{0x3f800fffu,0x3c00},{0x3f801000u,0x3c00},{0x3f801001u,0x3c01},{0x3f802fffu,0x3c01},{0x3f803000u,0x3c02},{0x3f803001u,0x3c02},{0x477fefffu,0x7bff},{0x477ff000u,0x7c00},{0x477ff001u,0x7c00},{0xc77fefffu,0xfbff},{0xc77ff000u,0xfc00},{0x47800000u,0x7c00},{0x7f7fffffu,0x7c00},{0x7f800000u,0x7c00},{0xff800000u,0xfc00},{0x7f800001u,0x7e00},{0x7f802000u,0x7e01},{0x7fc00000u,0x7e00},{0x7fffffffu,0x7fff}};
  for(size_t i=0;i<sizeof s2h/sizeof*s2h;i++) CHK(hb(h_from_f32(f32(s2h[i].i)))==s2h[i].w);
  struct{uint64_t i;uint16_t w;} d2h[]={{0,0},{0x8000000000000000ull,0x8000},{0x3e5fffffffffffffull,0},{0x3e60000000000000ull,0},{0x3e60000000000001ull,1},{0x3e70000000000000ull,1},{0xbe60000000000001ull,0x8001},{0x3f0ffbffffffffffull,0x3ff},{0x3f0ffc0000000000ull,0x400},{0x3f10000000000000ull,0x400},{0x3ff001ffffffffffull,0x3c00},{0x3ff0020000000000ull,0x3c00},{0x3ff0020000000001ull,0x3c01},{0x3ff005ffffffffffull,0x3c01},{0x3ff0060000000000ull,0x3c02},{0x3ff0060000000001ull,0x3c02},{0x40effdffffffffffull,0x7bff},{0x40effe0000000000ull,0x7c00},{0x40effe0000000001ull,0x7c00},{0xc0effdffffffffffull,0xfbff},{0xc0effe0000000000ull,0xfc00},{0x40f0000000000000ull,0x7c00},{0x7ff0000000000000ull,0x7c00},{0xfff0000000000000ull,0xfc00},{0x7ff0000000000001ull,0x7e00},{0x7ff8040000000000ull,0x7e01}};
  for(size_t i=0;i<sizeof d2h/sizeof*d2h;i++) CHK(hb(h_from_f64(f64(d2h[i].i)))==d2h[i].w);
  uint16_t vs[]={0,0x8000,1,0x3ff,0x400,0x3555,0x3c00,0xbc00,0x4400,0x7bff,0x7c00,0xfc00,0x7e00,0x7c01};
  for(size_t i=0;i<14;i++){
    F a=bf(vs[i]); float af=(float)a;
    CHK(nan16(vs[i])||vs[i]>=0x8000||hb(h_sqrt(a))==hb((F)sqrtf(af)));
    if(!nan16(vs[i])) CHK(hb(h_floor(a))==hb((F)floorf(af))&&hb(h_ceil(a))==hb((F)ceilf(af))&&hb(h_trunc(a))==hb((F)truncf(af))&&hb(h_round(a))==hb((F)roundf(af))&&hb(h_nearest(a))==hb((F)nearbyintf(af)));
    for(size_t j=0;j<14;j++){
      F b=bf(vs[j]); float bf2=(float)b;
      F ra=(F)(af+bf2),rs=(F)(af-bf2),rm=(F)(af*bf2),rd=(F)(af/bf2);
      CHK(nan16(hb(ra))?nan16(hb(h_add(a,b))):hb(h_add(a,b))==hb(ra));
      CHK(nan16(hb(rs))?nan16(hb(h_sub(a,b))):hb(h_sub(a,b))==hb(rs));
      CHK(nan16(hb(rm))?nan16(hb(h_mul(a,b))):hb(h_mul(a,b))==hb(rm));
      CHK(nan16(hb(rd))?nan16(hb(h_div(a,b))):hb(h_div(a,b))==hb(rd));
      int u=isnan(af)||isnan(bf2);
      CHK(h_cmps(a,b)==(((af==bf2)<<0)|((af!=bf2)<<1)|((af<bf2)<<2)|((af<=bf2)<<3)|((af>bf2)<<4)|((af>=bf2)<<5)|((!u)<<6)|(u<<7)));
      F sb=h_select_brif(a,b,bf(0x3c00),bf(0x4000)), ws=(af<bf2)?bf(0x3c00):bf(0x4000);
      if(af>bf2) ws=(F)((float)ws+af);
      CHK(nan16(hb(ws))?nan16(hb(sb)):hb(sb)==hb(ws));
    }
  }
  CHK(hb(h_min(bf(0),bf(0x8000)))==0x8000 && hb(h_max(bf(0),bf(0x8000)))==0 && hb(h_min(bf(0x7e00),bf(0x3c00)))==0x3c00 && hb(h_max(bf(0x3c00),bf(0x7e00)))==0x3c00);
  CHK(h_to_i8(bf(0x7bff))==127&&h_to_i8(bf(0xfc00))==-128&&h_to_i8(bf(0x7e00))==0&&h_to_u8(bf(0x7bff))==255&&h_to_u8(bf(0xbc00))==0&&h_to_u8(bf(0x7e00))==0);
  CHK(h_to_i32(bf(0x7bff))==65504&&h_to_i32(bf(0x7c00))==INT32_MAX&&h_to_i32(bf(0xfc00))==INT32_MIN&&h_to_i32(bf(0x7e00))==0&&h_to_u32(bf(0x7bff))==65504u&&h_to_u32(bf(0x7c00))==UINT32_MAX&&h_to_u32(bf(0xbc00))==0u);
  CHK(h_to_i64(bf(0x7bff))==65504&&h_to_i64(bf(0x7c00))==INT64_MAX&&h_to_i64(bf(0xfc00))==INT64_MIN&&h_to_u64(bf(0x7bff))==65504ull&&h_to_u64(bf(0x7c00))==UINT64_MAX&&h_to_u64(bf(0xbc00))==0ull);
  CHK(hb(h_from_i16(-123))==hb((F)-123)&&hb(h_from_u16(65504))==0x7bff&&hb(h_from_u16(65520))==0x7c00&&hb(h_from_i32(2049))==0x6800&&hb(h_from_i32(2050))==0x6801&&hb(h_from_i32(-65520))==0xfc00&&hb(h_from_u32(65519))==0x7bff&&hb(h_from_u32(65520))==0x7c00&&hb(h_from_i64(INT64_MAX))==0x7c00&&hb(h_from_i64(INT64_MIN))==0xfc00&&hb(h_from_u64(UINT64_MAX))==0x7c00&&hb(h_from_u64(65504))==0x7bff);
  F arr[8]={1,2,3,4,5,6,7,8};
  CHK((float)h_many_args(1,2,3,4,5,6,7,8,9,10,11,12)==78.0f && (float)h_spill_across_call(1,2,3,4,5,6,7,8)==72.5f && (float)h_sum_loop(arr,8)==36.0f);
  puts("ok");
}
"#;
    let adapted = common::win64::c_fixture(&ir);
    for (triple, cc_args) in common::run_targets() {
        let refs: Vec<&str> = cc_args.iter().map(String::as_str).collect();
        let src = if triple == common::test_triple() { adapted.as_ref() } else { ir.as_str() };
        for opt in [O0, O2] {
            let opts = forge::CompileOptions { triple: triple.clone(), opt_level: opt, verify: true, threads: 1, ..common::options() };
            assert_eq!(common::build_driver_for("scalar_f16", src, c, &opts, &refs).run(&[]).trim(), "ok", "{triple} {opt:?}");
        }
    }
}

#[test]
fn devirtualized_calls_codegen_and_unwind() {
    require_cc!();
    let vt = "\\00\\00\\00\\00\\00\\00\\00\\00\\08\\00\\00\\00\\00\\00\\00\\00\\08\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00";
    let join = |name: &str, v1: &str, v2: &str, ro: &str, off: u32| format!("func @{name}(i64, i64) -> i64 export {{\n  sig0 = (i64) -> i64\nblock0(v0: i64, v1: i64): brif v0, block1, block2\nblock1: a = symbol_addr @{v1}\n  jump block3(a)\nblock2: b = symbol_addr @{v2}\n  jump block3(b)\nblock3(p: i64): f = load.i64 notrap aligned {ro}p+{off}\n  r = call_indirect sig0, f(v1)\n  return r\n}}\n");
    let help = |name: &str, ro: &str| format!("func @{name}(i64, i64, i64) -> i64 local noinline {{\n  sig0 = (i64) -> i64\nblock0(v0: i64, v1: i64, v2: i64): z = iconst.i64 0\n  jump block1(z, z)\nblock1(i: i64, s: i64): c = icmp ult i, v2\n  brif c, block2, block3\nblock2: f = load.i64 notrap aligned {ro}v1+24\n  r = call_indirect sig0, f(v0)\n  s2 = iadd s, r\n  o = iconst.i64 1\n  i2 = iadd i, o\n  jump block1(i2, s2)\nblock3: return s\n}}\n");
    let ir = format!(
        "decl @c_neg(i64) -> i64 import\nfunc @double(i64) -> i64 local noinline {{ block0(v0: i64): v1 = iadd v0, v0\n  return v1\n}}\n\
         func @triple(i64) -> i64 local noinline {{ block0(v0: i64): v1 = iadd v0, v0\n  v2 = iadd v1, v0\n  return v2\n}}\n\
         func @square(i64) -> i64 local noinline {{ block0(v0: i64): v1 = imul v0, v0\n  return v1\n}}\n\
         data @vt_a local rodata align 8 = \"{vt}\" reloc 24 @double reloc 32 @triple\n\
         data @vt_a2 local rodata align 8 = \"{vt}\" reloc 24 @double reloc 32 @square\n\
         data @vt_rw export data align 8 = \"{vt}\" reloc 24 @double reloc 32 @triple\n\
         data @one local data align 8 = \"\\07\\00\\00\\00\\00\\00\\00\\00\"\n{}{}{}{}{}{}func @dynamic(i64, i64) -> i64 export {{\n  sig0 = (i64) -> i64\nblock0(v0: i64, v1: i64): brif v1, block1, block2\nblock1: a = symbol_addr @vt_a\n  jump block3(a)\nblock2: b = symbol_addr @vt_a\n  jump block3(b)\nblock3(p: i64): sh = iconst.i64 3\n  o = ishl v0, sh\n  q = iadd p, o\n  f = load.i64 notrap aligned readonly q+24\n  r = call_indirect sig0, f(v1)\n  return r\n}}\n\
         func @via_helper(i64, i64) -> i64 export {{ block0(v0: i64, v1: i64): p = symbol_addr @vt_a\n  r = call @helper(v0, p, v1)\n  return r\n}}\n\
         func @via_helper_rw(i64, i64) -> i64 export {{ block0(v0: i64, v1: i64): p = symbol_addr @vt_rw\n  r = call @helper_rw(v0, p, v1)\n  return r\n}}\n\
         func @apply(i64, i64) -> i64 local noinline {{ sig0 = (i64) -> i64\nblock0(f: i64, x: i64): a = call_indirect sig0, f(x)\n  b = call_indirect sig0, f(a)\n  return b\n}}\n\
         func @via_apply(i64) -> i64 export {{ block0(x: i64): p = symbol_addr @triple\n  r = call @apply(p, x)\n  return r\n}}\n\
         func @make(i64) -> i64, i64 local noinline {{ block0(c: i64): o = symbol_addr @one\n  brif c, block1, block2\nblock1: a = symbol_addr @vt_a\n  return o, a\nblock2: b = symbol_addr @vt_a\n  return o, b\n}}\n\
         func @returned(i64, i64) -> i64 export {{ sig0 = (i64) -> i64\nblock0(a: i64, b: i64): p, vt = call @make(a)\n  f = load.i64 notrap aligned readonly vt+32\n  v = load.i64 p\n  s = iadd v, b\n  r = call_indirect sig0, f(s)\n  return r\n}}\n",
        join("same_join","vt_a","vt_a","readonly ",24), join("agree_join","vt_a","vt_a2","readonly ",24),
        join("differ_join","vt_a","vt_a2","readonly ",32), join("rw_join","vt_rw","vt_rw","",24),
        help("helper","readonly "), help("helper_rw",""),
    );
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef int64_t (*method)(int64_t); extern method vt_rw[5];
int64_t same_join(int64_t,int64_t),agree_join(int64_t,int64_t),differ_join(int64_t,int64_t),rw_join(int64_t,int64_t),dynamic(int64_t,int64_t),via_helper(int64_t,int64_t),via_helper_rw(int64_t,int64_t),via_apply(int64_t),returned(int64_t,int64_t);
int64_t c_neg(int64_t x){return -x;}
#define L(x) (long long)(x)
int main(void){
  printf("%lld %lld %lld %lld %lld %lld %lld %lld ",L(same_join(0,5)),L(same_join(1,6)),L(agree_join(0,5)),L(agree_join(1,6)),L(differ_join(0,5)),L(differ_join(1,5)),L(rw_join(0,5)),L(via_helper_rw(5,3)));
  vt_rw[3]=c_neg;
  printf("%lld %lld %lld %lld %lld %lld %lld %lld %lld\n",L(rw_join(1,5)),L(via_helper_rw(5,3)),L(dynamic(0,5)),L(dynamic(1,5)),L(via_helper(5,4)),L(via_helper(5,0)),L(via_apply(2)),L(returned(0,1)),L(returned(1,2)));
}
"#;
    common::run_opts("devirt", &ir, c, &[O0, O1, O2, O3], "10 12 10 12 25 15 10 30 -5 -15 10 15 40 0 18 24 27\n");

    let arm = common::aarch64();
    if common::native() && (arm || common::test_triple().starts_with("x86_64")) {
        let ind = |b: &str| if arm { b.matches("\tblr\t").count() + b.matches("\tbr\t").count() } else { b.lines().filter(|l| (l.contains("\tcall") || l.contains("\tjmp")) && l.contains('*')).count() };
        for opt in [O1, O2] {
            let dis = common::disasm_for(&ir, &common::test_triple(), opt);
            if dis.is_empty() { break; }
            let mut seen = 0;
            for f in ["same_join","agree_join","via_helper","via_apply","returned","helper","helper.slow","apply"] {
                if let Some(b) = common::func_body(&dis, f) { seen += 1; assert_eq!(ind(b), 0, "{opt:?} {f}:\n{b}"); }
            }
            assert!(seen >= 4 && ind(&dis) == 4, "{opt:?}");
            for f in ["differ_join","rw_join","dynamic","helper_rw"] { assert_eq!(ind(common::func_body(&dis, f).unwrap()), 1, "{opt:?} {f}"); }
        }
    }

    let uir = format!("unwind\ndecl @thrower(i64) -> i64 import\ndecl @note(i64) import nounwind\ndecl @_Unwind_Resume(ptr) import cold\ndata @vt local rodata align 8 = \"{}\" reloc 24 @thrower\nfunc @joined(i64, i64) -> i64 export noinline {{\n  sig0 = (i64) -> i64\nblock0(v0: i64, v1: i64): v20 = iconst.i64 100\n  v21 = iadd v1, v20\n  brif v0, block1, block2\nblock1: v2 = symbol_addr @vt\n  jump block3(v2)\nblock2: v3 = symbol_addr @vt\n  jump block3(v3)\nblock3(v4: i64): v5 = load.i64 notrap aligned readonly v4+24\n  v6 = call_indirect sig0, v5(v1)\n  invoke block4, unwind block5\nblock4: v7 = iadd v6, v21\n  return v7\nblock5: cold\n  v8 = landingpad\n  call @note(v21)\n  call @_Unwind_Resume(v8)\n  trap 1\n}}\nfunc @helper(i64, i64) -> i64 local noinline {{\n  sig0 = (i64) -> i64\nblock0(v0: i64, v1: i64): v20 = iconst.i64 200\n  v21 = iadd v1, v20\n  v5 = load.i64 notrap aligned readonly v0+24\n  v6 = call_indirect sig0, v5(v1)\n  invoke block4, unwind block5\nblock4: v7 = iadd v6, v21\n  return v7\nblock5: cold\n  v8 = landingpad\n  call @note(v21)\n  call @_Unwind_Resume(v8)\n  trap 1\n}}\nfunc @via_helper(i64) -> i64 export noinline {{ block0(v0: i64): v1 = symbol_addr @vt\n  v2 = call @helper(v1, v0)\n  return v2\n}}\n", &vt[..32 * 3]);
    let ucpp = "#include <cstdio>\n#include <cassert>\n#include <cstdint>\n#include <stdexcept>\n#include \"forge-test-personality.h\"\nextern \"C\" int64_t joined(int64_t,int64_t), via_helper(int64_t);\nextern \"C\" void note(int64_t v){static int n=0;assert(++n<=4);std::printf(\"note %lld\\n\",(long long)v);}\nextern \"C\" int64_t thrower(int64_t a){if(a==13)throw std::runtime_error(\"boom\");return a*2;}\nint main(){std::printf(\"%lld %lld\\n\",(long long)joined(0,5),(long long)joined(1,6));for(int w=0;w<2;w++)try{joined(w,13);}catch(const std::exception&e){std::printf(\"caught %s\\n\",e.what());}std::printf(\"%lld\\n\",(long long)via_helper(5));try{via_helper(13);}catch(const std::exception&e){std::printf(\"caught %s\\n\",e.what());}}\n";
    common::run_opts_lang("devirt_unwind", &uir, ucpp, &[O0, O2, O3], "cpp", "115 118\nnote 113\ncaught boom\nnote 113\ncaught boom\n215\nnote 213\ncaught boom\n");
}

#[test]
fn slicing16_crc_loop_has_zero_spills_and_zero_symbol_remat() {
    use forge_codegen::{Loc, RelocTarget};
    use forge_opt::{InlinePolicy, optimize_module_hooked_for_target};
    use forge_x86_64::{emit::{self, EmitCtx}, inst::MInst, lower::{Lower, LowerCtx}, regs};

    let (mut tbl, mut st) = (String::new(), 0x82f6_3b78u32);
    for _ in 0..(16 * 256) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        for b in st.to_le_bytes() { write!(tbl, "\\{b:02x}").unwrap(); }
    }
    let mut s = format!("data @TABLE local rodata align 4 = \"{tbl}\"\nfunc @crc32c_slice16(i64, i64, i32) -> i32 export {{\nblock0(ptr: i64, len: i64, crc: i32):\n  c16 = iconst.i64 16\n  tbl = symbol_addr @TABLE\n  c2 = iconst.i64 2\n  s8 = iconst.i32 8\n  s16 = iconst.i32 16\n  s24 = iconst.i32 24\n  has16 = icmp uge len, c16\n  brif has16, block1(ptr, len, crc), block2(crc)\nblock1(cur: i64, rem: i64, acc: i32):\n  w0 = load.i32 notrap cur\n  w1 = load.i32 notrap cur+4\n  w2 = load.i32 notrap cur+8\n  w3 = load.i32 notrap cur+12\n  a = bxor w0, acc\n  b0 = bswap.i32 a\n  b1 = bswap.i32 w1\n  b2 = bswap.i32 w2\n  b3 = bswap.i32 w3\n");
    for w in 0..4 { writeln!(s, "  sh{w}_1 = ushr b{w}, s8\n  sh{w}_2 = ushr b{w}, s16\n  sh{w}_3 = ushr b{w}, s24").unwrap(); }
    for w in 0..4 { writeln!(s, "  t{w}_0 = trunc.i8 b{w}\n  t{w}_1 = trunc.i8 sh{w}_1\n  t{w}_2 = trunc.i8 sh{w}_2\n  t{w}_3 = trunc.i8 sh{w}_3").unwrap(); }
    let (mut prev, mut row) = (None::<String>, 0usize);
    for w in (0..4).rev() {
        for k in 0..4 {
            let off = if row == 0 { String::new() } else { format!("+{}", row * 1024) };
            writeln!(s, "  u{row} = uext.i64 t{w}_{k}\n  idx{row} = ishl u{row}, c2\n  addr{row} = iadd tbl, idx{row}\n  v{row} = load.i32 notrap addr{row}{off}").unwrap();
            if let Some(p) = prev { writeln!(s, "  x{row} = bxor {p}, v{row}").unwrap(); prev = Some(format!("x{row}")); } else { prev = Some(format!("v{row}")); }
            row += 1;
        }
    }
    let last = prev.unwrap();
    writeln!(s, "  next_cur = iadd cur, c16\n  next_rem = isub rem, c16\n  more = icmp uge next_rem, c16\n  brif more, block1(next_cur, next_rem, {last}), block2({last})\nblock2(res: i32):\n  b_tail = trunc.i8 res\n  u_tail = uext.i64 b_tail\n  idx_tail = ishl u_tail, c2\n  addr_tail = iadd tbl, idx_tail\n  v_tail = load.i32 notrap addr_tail\n  out = bxor res, v_tail\n  return out\n}}").unwrap();
    let mut driver = String::from("func @driver(i64, i32) -> i32 export {\n  ss0 = slot 64 align 8\nblock0(c0: i64, crc: i32):\n  p = stack_addr ss0\n  k = iconst.i64 -7046029254386353131\n");
    for i in 0..8 { writeln!(driver, "  c{} = iadd c{i}, k\n  store notrap c{}, p+{}", i + 1, i + 1, i * 8).unwrap(); }
    driver += "  l = iconst.i64 64\n  r = call @crc32c_slice16(p, l, crc)\n  return r\n}\n";

    let compile_x64 = |m: &Module, id: FuncId| {
        let f = m.body(id).unwrap();
        let mut lc = LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let mut ec = EmitCtx::default();
        let cf = emit::finish(&mut lc, &mut ec, &regs::reg_env(), f, &m.decls, false).unwrap();
        (lc, ec, cf)
    };
    let mut orig = parse::parse_module(&format!("{s}{driver}")).unwrap();
    orig.decls.x86_64 = true;
    verify::verify_module(&orig).unwrap();
    let (id, did) = (orig.decls.func_by_name("crc32c_slice16").unwrap(), orig.decls.func_by_name("driver").unwrap());
    let (_, ec0, cf0) = compile_x64(&orig, id);
    assert!(ec0.ra_out.num_spill_slots > 0 && cf0.relocs.iter().filter(|r| matches!(r.target, RelocTarget::Data(_))).count() > 1);
    let mut opt = orig.clone();
    optimize_module_hooked_for_target(&mut opt, O3, None, "x86_64-unknown-linux-gnu", InlinePolicy::Default);
    verify::verify_module(&opt).unwrap();
    let (lc, ec, cf) = compile_x64(&opt, id);
    assert_eq!(ec.ra_out.num_spill_slots, 0);
    assert_eq!(ec.ra_out.edits.iter().filter(|e| matches!(e.from, Loc::Stack(_)) || matches!(e.to, Loc::Stack(_))).count(), 0);
    assert_eq!(cf.relocs.iter().filter(|r| matches!(r.target, RelocTarget::Data(_))).count(), 1);
    let f_opt = opt.body(id).unwrap();
    let entry = f_opt.layout[0].index() as u32;
    let mut checked = false;
    for mb in &lc.mblocks {
        if mb.ir_block != u32::MAX && mb.ir_block != entry && f_opt.successors(Block::new(mb.ir_block as usize)).contains(&Block::new(mb.ir_block as usize)) {
            checked = true;
            assert!(!lc.insts[mb.start as usize..mb.end as usize].iter().any(|mi| matches!(mi, MInst::SymbolAddr { .. })));
        }
    }
    assert!(checked);
    for (seed, crc) in [(0x1122_3344_5566_7788u64, 0xffff_ffffu32), (0xdead_beef_cafe_babe, 0x1234_5678)] {
        let args = [Val::new(Type::I64, seed as u128), Val::new(Type::I32, crc as u128)];
        check_refines(&run_outcome(&orig, did, &args, 100_000), &run_outcome(&opt, did, &args, 100_000)).unwrap();
    }
}

#[test]
fn decoded_adversarial_modules_compile_or_fail_cleanly() {
    let sample = "decl @ext(i64) -> i64 import\ndata @tbl local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00abcdefgh\" reloc 0 @ext+4\ndata @buf local data align 16 = \"0123456789abcdef\"\nfunc @sum(i64, i64) -> i64 export {\n  ss0 = slot 4096 align 64\nblock0(v0: i64, v1: i64):\n  v2 = stack_addr ss0\n  store v0, v2+8\n  v3 = symbol_addr @tbl\n  v4 = load.i64 v3+8\n  v5 = call @ext(v4)\n  v6 = iadd v5, v1\n  switch v6, block1 [0: block2, 7: block1]\nblock1: return v6\nblock2: cold\n  trap 3\n}\n";
    let wire = sidecar::encode_wire_module(&parse::parse_module(sample).unwrap()).unwrap();
    let triples = ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-unknown-linux-gnu"];
    let (mut st, mut decoded, mut compiled) = (0x0bad_5eed_u64, 0, 0);
    let mut next = || { st ^= st >> 12; st ^= st << 25; st ^= st >> 27; st.wrapping_mul(0x2545_f491_4f6c_dd1d) };
    let scale: usize = std::env::var("FORGE_FUZZ_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    for _ in 0..3000 * scale {
        let mut input = wire.clone();
        for _ in 0..1 + next() % 3 {
            let (at, byte) = ((next() % input.len() as u64) as usize, next() as u8);
            input[at] = match byte % 4 { 0 => input[at] ^ (1 << (byte >> 5)), 1 => 0xff, 2 => 0, _ => byte };
        }
        let Ok(module) = sidecar::decode_wire_module(&input) else { continue };
        decoded += 1;
        if verify::verify_module(&module).is_err() { continue; }
        for (k, triple) in triples.into_iter().enumerate() {
            let opts = forge::CompileOptions { triple: triple.into(), opt_level: if k % 2 == 0 { O0 } else { O2 }, verify: true, threads: 1, ..Default::default() };
            match catch_unwind(AssertUnwindSafe(|| forge::compile_module(module.clone(), &opts))) {
                Ok(Ok(_)) => compiled += 1,
                Ok(Err(_)) => {}
                Err(_) => panic!("{triple}: panicked on decoded module"),
            }
        }
    }
    assert!(decoded > 0 && compiled > 0);
}

const CONSTANTS_IR: &str = r#"
decl @opaque(f64) -> f64 import
func @poly(f64) -> f64 export { block0(x: f64): a = fconst.f64 0x3fd999999999999a
  b = fconst.f64 0x3ff3333333333333
  c = fconst.f64 0x4008cccccccccccd
  t = fmul x, a
  u = fadd t, b
  v = fmul u, x
  w = fadd v, c
  return w
}
func @single(f32) -> f32 export { block0(x: f32): a = fconst.f32 0x3fb9999a
  b = fconst.f32 0x40533333
  t = fmul x, a
  u = fadd t, b
  return u
}
func @shared(f64) -> f64 export { block0(x: f64): a = fconst.f64 0x3fd999999999999a
  t = fadd x, a
  r = call @opaque(t)
  s = fmul r, a
  return s
}
func @negated(f64) -> f64 export { block0(x: f64): y = fneg.f64 x
  return y
}
func @neg_zero() -> f64 export { block0: z = fconst.f64 0x8000000000000000
  return z
}
func @nan64() -> f64 export { block0: n = fconst.f64 0xfff8000000abcdef
  return n
}
func @nan32() -> f32 export { block0: n = fconst.f32 0x7fc54321
  return n
}
func @lanes128(i64, i64) export { block0(p: i64, r: i64): x = load.v128 p
  k = vconst 0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f
  y = vbxor.i64x2 x, k
  store y, r
  return
}
func @lanes256(i64, i64) export target_features "avx2" { block0(p: i64, r: i64): x = load.v256 p
  lo = vconst 0x165667b19e3779f9, 0x85ebca77c2b2ae63
  hi = vconst 0x27d4eb2f165667c5, 0x7ff8000000000001
  k = vconcat lo, hi
  y = vbxor.i64x4 x, k
  store y, r
  return
}
func @lanes512(i64, i64) export target_features "avx512f,avx512bw,avx512dq,avx512vl" { block0(p: i64, r: i64): x = load.v512 p
  a = vconst 0x243f6a8885a308d3, 0x13198a2e03707344
  b = vconst 0xa4093822299f31d0, 0x082efa98ec4e6c89
  c = vconst 0x452821e638d01377, 0xbe5466cf34e90c6c
  d = vconst 0xc0ac29b7c97c50dd, 0x8000000000000000
  lo = vconcat a, b
  hi = vconcat c, d
  k = vconcat lo, hi
  y = vbxor.i64x8 x, k
  store y, r
  return
}
func @table(i64) -> i64 export {
block0(x: i64): switch x, block9 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8]
block1: k1 = iconst.i64 0x5be0cd19137e2179
  return k1
block2: k2 = iconst.i64 0x1f83d9abfb41bd6b
  return k2
block3: k3 = iconst.i64 0x510e527fade682d1
  return k3
block4: k4 = iconst.i64 0x3c6ef372fe94f82b
  return k4
block5: k5 = iconst.i64 0x6a09e667f3bcc908
  return k5
block6: k6 = iconst.i64 0x428a2f98d728ae22
  return k6
block7: k7 = iconst.i64 0x7137449123ef65cd
  return k7
block8: k8 = iconst.i64 0x59f111f1b605d019
  return k8
block9: k9 = iconst.i64 77
  return k9
}
func @rarely(f64) -> f64 export cold { block0(x: f64): a = fconst.f64 0x3fb1eb851eb851ec
  t = fmul x, a
  return t
}
"#;

fn check_const_objects(triple: &str, mut check: impl FnMut(&object::File, &str)) {
    let words = |w: &[u64]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let mut all: Vec<(Vec<u8>, usize)> = [0x3fd999999999999au64, 0x3ff3333333333333, 0x4008cccccccccccd, 0x3fb1eb851eb851ec].map(|w| (words(&[w]), 8)).into();
    all.extend([0x3fb9999au32, 0x40533333].map(|w| (w.to_le_bytes().to_vec(), 4)));
    all.push((words(&[0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f]), 16));
    all.push((words(&[0x165667b19e3779f9, 0x85ebca77c2b2ae63, 0x27d4eb2f165667c5, 0x7ff8000000000001]), 32));
    all.push((words(&[0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89, 0x452821e638d01377, 0xbe5466cf34e90c6c, 0xc0ac29b7c97c50dd, 0x8000000000000000]), 64));
    all.push((words(&[0x5be0cd19137e2179, 0x1f83d9abfb41bd6b, 0x510e527fade682d1, 0x3c6ef372fe94f82b, 0x6a09e667f3bcc908, 0x428a2f98d728ae22, 0x7137449123ef65cd, 0x59f111f1b605d019]), 8));
    let is_code = |s: &object::Section| s.kind() == SectionKind::Text || s.name().is_ok_and(|n| n.starts_with("__text"));
    for opt_level in [O0, O2, O3] {
        for (function_sections, static_reloc, relocatable_jump_tables) in [(true, false, false), (true, true, true), (false, false, false)] {
            let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, function_sections, static_reloc, relocatable_jump_tables, ..Default::default() };
            let what = format!("{triple} {opt_level:?} fs={function_sections} st={static_reloc}");
            let bytes = common::compile_ir_with(CONSTANTS_IR, &opts);
            let obj = object::File::parse(&*bytes).unwrap();
            for (c, align) in &all {
                let mut found = false;
                for sec in obj.sections() {
                    for (at, _) in sec.data().unwrap().windows(c.len()).enumerate().filter(|w| w.1 == c.as_slice()) {
                        assert!(!is_code(&sec), "{what}: constant in code");
                        found |= sec.kind() == SectionKind::ReadOnlyData && sec.align() >= *align as u64 && at.is_multiple_of(*align);
                    }
                }
                assert!(found, "{what}: constant missing from rodata");
            }
            let mut to_data = 0;
            for sec in obj.sections().filter(is_code) {
                for (_, r) in sec.relocations() {
                    let RelocationTarget::Symbol(s) = r.target() else { panic!("{what}: {r:?}") };
                    let Some(idx) = obj.symbol_by_index(s).unwrap().section_index() else { continue };
                    if obj.section_by_index(idx).unwrap().kind() != SectionKind::ReadOnlyData { continue; }
                    to_data += 1;
                    let ok = match r.flags() {
                        RelocationFlags::Elf { r_type } => r_type == elf::R_X86_64_PC32,
                        RelocationFlags::MachO { r_type, r_pcrel, r_length } => r_type == macho::X86_64_RELOC_SIGNED && r_pcrel && r_length == 2,
                        RelocationFlags::Coff { typ } => typ == pe::IMAGE_REL_AMD64_REL32,
                        _ => false,
                    };
                    assert!(ok, "{what}: {r:?}");
                }
            }
            assert!(to_data >= 10, "{what}");
            check(&obj, &what);
        }
    }
}

#[test]
fn x86_64_rodata_constants_elf_macho_and_link() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl"] {
        check_const_objects(triple, |obj, what| {
            let eh = obj.section_by_name(".eh_frame").unwrap();
            let data = eh.data().unwrap();
            let word = |at: usize| u32::from_le_bytes(data[at..][..4].try_into().unwrap());
            let (mut frames, mut at) = (Vec::new(), 0);
            while at + 8 <= data.len() && word(at) != 0 {
                if word(at + 4) != 0 {
                    let (_, r) = eh.relocations().find(|r| r.0 == at as u64 + 8).unwrap();
                    let RelocationTarget::Symbol(s) = r.target() else { panic!() };
                    let s = obj.symbol_by_index(s).unwrap();
                    frames.push((s.section_index().unwrap(), s.address().wrapping_add_signed(r.addend()), u64::from(word(at + 12))));
                }
                at += 4 + word(at) as usize;
            }
            let mut fns = 0;
            for sym in obj.symbols().filter(|s| s.kind() == object::SymbolKind::Text && s.is_definition()) {
                fns += 1;
                let sec = obj.section_by_index(sym.section_index().unwrap()).unwrap();
                let code = &sec.data().unwrap()[sym.address() as usize..][..sym.size() as usize];
                assert_eq!(code.last(), Some(&0xC3), "{what}");
                assert_eq!(frames.iter().find(|f| (f.0, f.1) == (sec.index(), sym.address())).map(|f| f.2), Some(sym.size()), "{what}");
            }
            assert_eq!((fns, frames.len()), (12, 12), "{what}");
            for sec in obj.sections().filter(|s| s.name().is_ok_and(|n| n.starts_with(".rodata.cst"))) {
                let object::SectionFlags::Elf { sh_flags } = sec.flags() else { panic!() };
                assert_eq!(sh_flags, u64::from(elf::SHF_ALLOC | elf::SHF_MERGE), "{what}");
            }
        });
    }
    check_const_objects("x86_64-apple-darwin", |obj, what| {
        let is_code = |s: &object::Section| s.kind() == SectionKind::Text || s.name().is_ok_and(|n| n.starts_with("__text"));
        let mut starts: Vec<_> = obj.symbols().filter(|s| s.is_definition() && s.is_global() && is_code(&obj.section_by_index(s.section_index().unwrap()).unwrap())).map(|s| (s.section_index().unwrap(), s.address())).collect();
        assert_eq!(starts.len(), 12, "{what}");
        starts.sort_by_key(|s| (s.0.0, s.1));
        for (i, &(idx, start)) in starts.iter().enumerate() {
            let sec = obj.section_by_index(idx).unwrap();
            let end = starts.get(i + 1).filter(|n| n.0 == idx).map_or(sec.address() + sec.size(), |n| n.1);
            let mut code = &sec.data().unwrap()[(start - sec.address()) as usize..(end - sec.address()) as usize];
            while let [rest @ .., 0xCC] = code { code = rest; }
            assert_eq!(code.last(), Some(&0xC3), "{what}");
        }
    });
    if !common::test_triple().starts_with("x86_64") || !common::have_cc() { return; }
    let body = |name: &str| {
        let a = CONSTANTS_IR.find(&format!("func @{name}(")).unwrap();
        let b = a + CONSTANTS_IR[a..].find("\n}\n").unwrap() + 3;
        CONSTANTS_IR[a..b].replace(&format!("@{name}("), &format!("@{name}_2("))
    };
    let second = body("poly") + &body("rarely");
    let drv = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
double poly(double), shared(double), negated(double), neg_zero(void), nan64(void), rarely(double), poly_2(double), rarely_2(double);
float single(float), nan32(void);
void lanes128(const void*,void*), lanes256(const void*,void*), lanes512(const void*,void*);
uint64_t table(uint64_t);
__attribute__((noinline)) double opaque(double x){return x+1.0;}
static uint64_t d(double x){uint64_t b;memcpy(&b,&x,8);return b;} static uint32_t f(float x){uint32_t b;memcpy(&b,&x,4);return b;}
static int bad;
#define EQ(a,b) do{if((a)!=(b))bad=1;}while(0)
static const uint64_t k128[]={0x9e3779b185ebca87,0xc2b2ae3d27d4eb4f}, k256[]={0x165667b19e3779f9,0x85ebca77c2b2ae63,0x27d4eb2f165667c5,0x7ff8000000000001},
  k512[]={0x243f6a8885a308d3,0x13198a2e03707344,0xa4093822299f31d0,0x082efa98ec4e6c89,0x452821e638d01377,0xbe5466cf34e90c6c,0xc0ac29b7c97c50dd,0x8000000000000000},
  ks[]={0x5be0cd19137e2179,0x1f83d9abfb41bd6b,0x510e527fade682d1,0x3c6ef372fe94f82b,0x6a09e667f3bcc908,0x428a2f98d728ae22,0x7137449123ef65cd,0x59f111f1b605d019};
static void lanes(void(*k)(const void*,void*),const uint64_t *c,int n){uint64_t x[8],r[8];for(int i=0;i<8;i++)x[i]=0x0123456789abcdef*(i+1);k(x,r);for(int i=0;i<n;i++)EQ(r[i],x[i]^c[i]);}
int main(void){
  volatile double xs[]={0.0,-0.0,2.5,-1e300,1e-310};
  for(int i=0;i<5;i++){double x=xs[i];volatile double t=x*0.4;t+=1.2;t*=x;t+=3.1;EQ(d(poly(x)),d(t));EQ(d(poly_2(x)),d(t));t=x+0.4;t+=1.0;t*=0.4;EQ(d(shared(x)),d(t));EQ(d(negated(x)),d(x)^0x8000000000000000);t=x*0.07;EQ(d(rarely(x)),d(t));EQ(d(rarely_2(x)),d(t));}
  volatile float s=2.25f*1.45f;s+=3.3f; EQ(f(single(2.25f)),f(s)); EQ(d(neg_zero()),0x8000000000000000); EQ(d(nan64()),0xfff8000000abcdef); EQ(f(nan32()),0x7fc54321);
  lanes(lanes128,k128,2); __builtin_cpu_init();
  if(__builtin_cpu_supports("avx2")) lanes(lanes256,k256,4);
  if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512dq")&&__builtin_cpu_supports("avx512vl")) lanes(lanes512,k512,8);
  for(uint64_t i=0;i<12;i++) EQ(table(i),i<8?ks[i]:77);
  puts(bad?"wrong":"ok");
}
"#;
    for opt_level in [O0, O2, O3] {
        let opts = forge::CompileOptions { opt_level, verify: true, threads: 1, ..common::options() };
        let objs = [CONSTANTS_IR, &second].map(|ir| common::compile_ir_with(ir, &opts)).to_vec();
        assert_eq!(common::link_objects("constants", objs, drv, "c").run(&[]), "ok\n", "{opt_level:?}");
    }
}

#[test]
fn windows_unwind_entries_end_with_the_code() {
    common::with_experimental_windows("windows_unwind_entries_end_with_the_code", || {
        for triple in ["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"] {
            check_const_objects(triple, |obj, what| {
                let mut entries = 0;
                for pdata in obj.sections().filter(|s| s.name() == Ok(".pdata")) {
                    let data = pdata.data().unwrap();
                    for at in (0..data.len() as u64).step_by(12) {
                        let tgt = |o: u64| {
                            let (_, r) = pdata.relocations().find(|r| r.0 == o).unwrap();
                            let RelocationTarget::Symbol(s) = r.target() else { panic!() };
                            let s = obj.symbol_by_index(s).unwrap();
                            (s.section_index().unwrap(), s.address() + u64::from(u32::from_le_bytes(data[o as usize..][..4].try_into().unwrap())))
                        };
                        let ((sec, b), (_, e)) = (tgt(at), tgt(at + 4));
                        assert_eq!(obj.section_by_index(sec).unwrap().data().unwrap()[b as usize..e as usize].last(), Some(&0xC3), "{what}");
                        entries += 1;
                    }
                }
                assert!(entries >= 1, "{what}");
            });
        }
    });
}

fn fnv_hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

#[test]
fn same_results_with_and_without_the_latch_weight() {
    require_cc!();
    let ir = r#"
func @words(i64, i64) -> i64 export {
block0(v0: i64, v1: i64): v2 = iconst.i64 0
  v3 = iconst.i64 1
  jump block1(v2, v2)
block1(v4: i64, v5: i64): v6 = icmp ult v4, v1
  brif v6, block2(v4, v4), block13(v5)
block2(v7: i64, v8: i64): v9 = icmp eq v7, v1
  brif v9, block12(v7, v8), block3
block3: v10 = iadd v0, v7
  v11 = load.i8 notrap v10
  v12 = iconst.i8 128
  v13 = icmp ult v11, v12
  brif v13, block4, block5
block4: v14 = uext.i32 v11
  v15 = iadd v7, v3
  jump block7(v14, v15)
block5: v16 = iconst.i8 31
  v17 = band v11, v16
  v18 = uext.i32 v17
  v19 = iconst.i32 6
  v20 = ishl v18, v19
  v21 = load.i8 notrap v10+1
  v22 = iconst.i8 63
  v23 = band v21, v22
  v24 = uext.i32 v23
  v25 = bor v20, v24
  v26 = iconst.i64 2
  v27 = iadd v7, v26
  v28 = iconst.i8 224
  v29 = icmp uge v11, v28
  brif v29, block6, block7(v25, v27)
block6: v30 = load.i8 notrap v10+2
  v31 = band v30, v22
  v32 = uext.i32 v31
  v33 = ishl v25, v19
  v34 = bor v33, v32
  v35 = iconst.i64 3
  v36 = iadd v7, v35
  jump block7(v34, v36)
block7(v37: i32, v38: i64): v39 = isub v38, v7
  v40 = iadd v8, v39
  v41 = iconst.i32 32
  v42 = icmp ule v37, v41
  brif v42, block8, block9
block8: v43 = uext.i64 v37
  v44 = iconst.i64 4294983168
  v45 = ushr v44, v43
  v46 = band v45, v3
  brif v46, block11(v38, v40), block9
block9: v47 = iconst.i32 132
  v48 = icmp ule v37, v47
  brif v48, block2(v38, v40), block10
block10: v49 = iconst.i32 8
  v50 = ushr v37, v49
  switch v50, block2(v38, v40) [0: block14, 22: block15, 32: block16, 48: block17]
block11(v54: i64, v55: i64): v56 = iconst.i64 31
  v57 = imul v5, v56
  v58 = iadd v57, v55
  jump block1(v54, v58)
block12(v59: i64, v60: i64): v61 = iconst.i64 31
  v62 = imul v5, v61
  v63 = iadd v62, v60
  jump block1(v59, v63)
block13(v64: i64): return v64
block14: v65 = iconst.i32 133
  v66 = icmp eq v37, v65
  v67 = iconst.i32 160
  v68 = icmp eq v37, v67
  v69 = bor v66, v68
  brif v69, block11(v38, v40), block2(v38, v40)
block15: v70 = iconst.i32 5760
  v71 = icmp eq v37, v70
  brif v71, block11(v38, v40), block2(v38, v40)
block16: v72 = iconst.i32 255
  v73 = band v37, v72
  v74 = iconst.i32 10
  v75 = icmp ule v73, v74
  brif v75, block11(v38, v40), block2(v38, v40)
block17: v76 = iconst.i32 12288
  v77 = icmp eq v37, v76
  brif v77, block11(v38, v40), block2(v38, v40)
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t words(const unsigned char *, int64_t);
static uint64_t model(const unsigned char *p, int64_t n) {
  int64_t pos = 0; uint64_t acc = 0;
  while (pos < n) {
    int64_t q = pos, off = pos;
    for (;;) {
      if (q == n) break;
      uint32_t c; int64_t q2; unsigned char b = p[q];
      if (b < 128) { c = b; q2 = q + 1; } else { c = ((uint32_t)(b & 31) << 6) | (p[q + 1] & 63); q2 = q + 2; if (b >= 224) { c = (c << 6) | (p[q + 2] & 63); q2 = q + 3; } }
      off += q2 - q; q = q2;
      if (c <= 32 && ((0x100003e00ull >> c) & 1)) break;
      if (c > 132) { uint32_t hi = c >> 8; if ((hi==0&&(c==133||c==160))||(hi==22&&c==5760)||(hi==32&&(c&255)<=10)||(hi==48&&c==12288)) break; }
    }
    acc = acc * 31u + (uint64_t)off; pos = q;
  }
  return acc;
}
int main(void) {
  static const char *ts[] = {""," ","a","hello world","  lead and trail  ","tab\tnew\nline\r\vff\f","0 \xc3\xa9l\xc3\xa9ment-0 0.00;1 \xc3\xa9l\xc3\xa9ment-1 0.14;","nbsp\xc2\xa0nel\xc2\x85""end","\xe2\x82\xac \xe2\x82\xac\xe2\x82\xac x\xe2\x80\x83y\xe3\x80\x80z\xe1\x9a\x80w\xe2\x80\x8bv","\xc3\xa9","!!! ~~~ \x7f\x7f"};
  static unsigned char big[4096]; int ok = 1; uint64_t sum = 0;
  for (unsigned i = 0; i < 11; i++) { int64_t n = (int64_t)strlen(ts[i]); int64_t g = words((const unsigned char*)ts[i], n); ok &= (uint64_t)g == model((const unsigned char*)ts[i], n); sum = sum*1000003u + (uint64_t)g; }
  int64_t n = 0; for (int i = 0; n + 32 < 4096; i++) n += snprintf((char*)big+n, 4096-n, "%d \xc3\xa9l\xc3\xa9ment-%d %d.%02d;", i, i%97, i/7, i%100);
  int64_t g = words(big, n); ok &= (uint64_t)g == model(big, n); sum = sum*1000003u + (uint64_t)g;
  printf("%llx %d\n", (unsigned long long)sum, ok);
}
"#;
    if std::env::var_os("FORGE_LATCH_WEIGHT_CHILD").is_some() {
        let mut rep = String::new();
        for opt in [O2, O3] {
            let out = common::run_opt("latch_layout", ir, c, opt);
            assert!(out.ends_with(" 1\n"), "{opt:?}: {out}");
            writeln!(rep, "{opt:?} {out}{opt:?} code {:x}", fnv_hash(&common::compile_ir(ir, opt))).unwrap();
        }
        println!("<<{rep}>>");
        return;
    }
    let child = |on: bool| {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "same_results_with_and_without_the_latch_weight", "--nocapture", "--test-threads=1"]).env("FORGE_LATCH_WEIGHT_CHILD", "1");
        if on { cmd.env_remove("FORGE_NO_LATCH_WEIGHT"); } else { cmd.env("FORGE_NO_LATCH_WEIGHT", "1"); }
        let o = cmd.output().unwrap();
        let s = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success(), "{s}\n{}", String::from_utf8_lossy(&o.stderr));
        s.split("<<").nth(1).and_then(|x| x.split(">>").next()).unwrap().to_owned()
    };
    let (on, off) = (child(true), child(false));
    fn res(r: &str) -> Vec<&str> { r.lines().filter(|l| !l.contains(" code ")).collect() }
    assert_eq!(res(&on), res(&off));
    assert_ne!(on, off, "latch weight changed nothing");
}

#[test]
fn same_results_with_and_without_int_sched() {
    require_cc!();
    let ir = r#"
func @mix(i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64): v5 = iconst.i64 0
  jump block1(v5, v5)
block1(v6: i64, v7: i64): v8 = icmp ult v6, v4
  brif v8, block2, block3
block2:
  v9 = iconst.i64 3
  v21 = iconst.i64 255
  v10 = ishl v6, v9
  v11 = iadd v0, v10
  v12 = load.i64 v11
  v40 = band v12, v21
  v41 = ishl v40, v9
  v42 = iadd v2, v41
  v43 = load.i64 v42
  v44 = band v43, v21
  v45 = ishl v44, v9
  v46 = iadd v2, v45
  v26 = load.i64 v46
  v13 = iadd v1, v10
  v14 = load.i64 v13
  v15 = iconst.i64 0x9e3779b97f4a7c15
  v16 = imul v14, v15
  v50 = band v16, v21
  v51 = ishl v50, v9
  v52 = iadd v2, v51
  v53 = load.i64 v52
  v54 = bxor v53, v14
  v55 = band v54, v21
  v56 = ishl v55, v9
  v57 = iadd v2, v56
  v29 = load.i64 v57
  v30 = iadd v26, v29
  v31 = iadd v3, v10
  store v30, v31
  v32 = icmp ult v26, v29
  v33 = select v32, v26, v29
  v34 = iadd v7, v33
  v35 = iconst.i64 1
  v36 = iadd v6, v35
  jump block1(v36, v34)
block3: return v7
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t mix(const uint64_t*,const uint64_t*,const uint64_t*,uint64_t*,int64_t);
static uint64_t a[1000], b[1000], t[256], out[1000], rf[1000];
int main(void) {
  uint64_t s=88172645463325252ull, want=0;
  for(int i=0;i<1000;i++){s^=s<<13;s^=s>>7;s^=s<<17;a[i]=s;s^=s<<13;s^=s>>7;s^=s<<17;b[i]=s;}
  for(int i=0;i<256;i++){s^=s<<13;s^=s>>7;s^=s<<17;t[i]=s;}
  for(int i=0;i<1000;i++){uint64_t h=t[t[a[i]&255]&255],m=b[i]*0x9e3779b97f4a7c15ull,g=t[(t[m&255]^b[i])&255];rf[i]=h+g;want+=h<g?h:g;}
  uint64_t got=(uint64_t)mix(a,b,t,out,1000); int same=1;
  for(int i=0;i<1000;i++) same&=out[i]==rf[i];
  printf("%llx %d\n",(unsigned long long)got, got==want&&same);
}
"#;
    let mut rep = String::new();
    for opt in [O0, O2] {
        let out = common::run_opt("int_sched", ir, c, opt);
        assert!(out.ends_with(" 1\n"), "{opt:?}: {out}");
        writeln!(rep, "{opt:?} {out}{opt:?} code {:x}", fnv_hash(&common::compile_ir(ir, opt))).unwrap();
    }
    if std::env::var_os("FORGE_INT_SCHED_CHILD").is_some() { println!("<<{rep}>>"); return; }
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "same_results_with_and_without_int_sched", "--nocapture", "--test-threads=1"])
        .env("FORGE_INT_SCHED_CHILD", "1").env("FORGE_NO_INT_SCHED", "1").output().unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&child.stderr));
    let off = stdout.split("<<").nth(1).and_then(|s| s.split(">>").next()).unwrap();
    fn res(r: &str) -> Vec<&str> { r.lines().filter(|l| !l.contains(" code ")).collect() }
    assert_eq!(res(&rep), res(off));
    if common::aarch64() && std::env::var("FORGE_NO_INT_SCHED").as_deref() != Ok("1") {
        assert_ne!(rep, off, "scheduling changed nothing");
    }
}
