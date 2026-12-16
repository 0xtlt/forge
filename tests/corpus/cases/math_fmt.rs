//! deps: libm = "0.2"
//! deps: ryu = "1"
//! deps: itoa = "1"
//! deps: rust_decimal = "1"
//! deps: glam = "0.33"
//! deps: ordered-float = "5"
//! deps: half = "2"
//! deps: lexical-core = "1"
//! deps: byteorder = "1"
use byteorder::{BigEndian, ByteOrder, LittleEndian, ReadBytesExt, WriteBytesExt};
use std::str::FromStr;

fn main() {
    let xs = [0.0f64, 1.0, -1.5, 0.1, 2.718281828459045, 1e-310, 123456.789, -7.25e20, f64::MAX, f64::MIN_POSITIVE];
    for &x in &xs {
        let v = [
            libm::sqrt(x.abs()),
            libm::sin(x),
            libm::cos(x),
            libm::exp(x.min(50.0)),
            libm::log(x.abs() + 1.0),
            libm::pow(x.abs(), 0.37),
            libm::atan2(x, 3.0),
            libm::fma(x, 1.5, -0.25),
            libm::rint(x),
            libm::cbrt(x),
            libm::tanh(x),
            libm::fmod(x, 7.5),
        ];
        println!("{x:e}: {:?}", v.map(f64::to_bits).map(|b| format!("{b:016x}")).join(" "));
        let f = x as f32;
        println!("  f32 {:08x} {:08x} {:08x}", libm::sqrtf(f.abs()).to_bits(), libm::rintf(f).to_bits(), libm::expf(f.min(20.0)).to_bits());
        let mut b = ryu::Buffer::new();
        let mut i = itoa::Buffer::new();
        println!("  ryu {} {} itoa {} {}", b.format(x), ryu::Buffer::new().format(f), i.format(x as i64), itoa::Buffer::new().format((x as i64) as u128));
        let h = half::f16::from_f64(x);
        println!("  f16 {:04x} {} {}", h.to_bits(), h.to_f32(), half::f16::from_f32(f).to_f64());
        let mut buf = [0u8; lexical_core::BUFFER_SIZE];
        println!("  lexical {}", std::str::from_utf8(lexical_core::write(x, &mut buf)).unwrap());
    }
    println!("{:?} {:?}", lexical_core::parse::<f64>(b"3.14159e2"), lexical_core::parse::<u32>(b"12x"));
    let hs: Vec<half::f16> = (0..8).map(|i| half::f16::from_f32(i as f32 * 0.37 - 1.0)).collect();
    println!("{:?}", hs.iter().map(|h| h.to_f32()).collect::<Vec<_>>());

    use rust_decimal::Decimal;
    let a = Decimal::from_str("1234.5678").unwrap();
    let b = Decimal::from_str("-0.000321").unwrap();
    println!("{} {} {} {} {}", a + b, a * b, a / b, (a * a).round_dp(3), a.trunc());
    let mut s = Decimal::ZERO;
    for i in 1..=50 {
        s += Decimal::ONE / Decimal::from(i);
    }
    println!("{s} {:?}", Decimal::from_str("1e400"));

    use glam::{Mat4, Quat, Vec3};
    let m = Mat4::from_rotation_y(0.7) * Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)) * Mat4::from_scale(Vec3::splat(1.5));
    let p = m.transform_point3(Vec3::new(0.5, -0.25, 4.0));
    let q = Quat::from_axis_angle(Vec3::new(1.0, 1.0, 0.0).normalize(), 1.1);
    println!("{p:?} {:?} {:.5} {:?}", q * Vec3::Z, m.determinant(), m.inverse().col(3));
    println!("{:?} {:.6}", Vec3::new(1.0, 2.0, 3.0).cross(Vec3::new(-2.0, 0.5, 1.0)), Vec3::new(3.0, 4.0, 12.0).length());

    let mut fs: Vec<ordered_float::OrderedFloat<f64>> = xs.iter().map(|&x| ordered_float::OrderedFloat(x)).collect();
    fs.push(ordered_float::OrderedFloat(f64::NAN));
    fs.sort();
    println!("{:?}", fs.iter().map(|f| f.0).collect::<Vec<_>>());

    let mut w = Vec::new();
    w.write_u16::<BigEndian>(0x1234).unwrap();
    w.write_i32::<LittleEndian>(-77).unwrap();
    w.write_f64::<BigEndian>(2.5).unwrap();
    w.write_u64::<LittleEndian>(0x0102_0304_0506_0708).unwrap();
    println!("{w:?} {} {}", BigEndian::read_u32(&w[2..]), LittleEndian::read_u24(&w));
    let mut r = &w[..];
    println!("{} {} {} {:x}", r.read_u16::<BigEndian>().unwrap(), r.read_i32::<LittleEndian>().unwrap(), r.read_f64::<BigEndian>().unwrap(), r.read_u64::<LittleEndian>().unwrap());
}
