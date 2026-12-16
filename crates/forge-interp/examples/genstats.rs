use forge_interp::{progen, run_outcome, Trap};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        let seed: u64 = args[1].parse().unwrap();
        let p = progen::generate(seed, &progen::GenConfig::default());
        println!("{}", p.module);
        for (f, a) in &p.cases {
            println!("{:?} {:?} -> {:?}", f, a, run_outcome(&p.module, *f, a, 1_000_000).result);
        }
        return;
    }
    let (mut ok, mut ub, mut user, mut other, mut insts) = (0, 0, 0, 0, 0);
    for seed in 0..500 {
        let p = progen::generate(seed, &progen::GenConfig::default());
        insts += p.module.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>();
        for (f, a) in &p.cases {
            match run_outcome(&p.module, *f, a, 1_000_000).result {
                Ok(_) => ok += 1,
                Err(t) if t.is_ub() => ub += 1,
                Err(Trap::User(_)) => user += 1,
                Err(t) => { other += 1; if other < 5 { eprintln!("seed {seed}: {t:?}"); } }
            }
        }
    }
    println!("ok {ok} ub {ub} user {user} other {other} avg insts/module {}", insts / 500);
}
