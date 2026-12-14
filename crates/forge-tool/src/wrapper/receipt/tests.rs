//! Synthetic offline boundary fixtures. The real native test in `native`
//! is separately ignored and requires explicit local tools and pins.

mod native;

use super::*;
use crate::private_tmp::PrivateDir;

const SQL: &[u8] = b"CREATE TABLE events(id INTEGER);";
const SECTION: &str = ".rodata.core_MIGRATION_0";

fn reproducer(files: &[(&str, &[u8])]) -> Vec<u8> {
    fn entry(tar: &mut Vec<u8>, name: &str, data: &[u8]) {
        let name = format!("repro{name}");
        let mut h = [0u8; 512];
        let (prefix, base) = name.rsplit_once('/').unwrap();
        h[..base.len()].copy_from_slice(base.as_bytes());
        h[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
        h[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
        h[156] = b'0';
        h[257..262].copy_from_slice(b"ustar");
        h[148..156].fill(b' ');
        let sum: usize = h.iter().map(|b| usize::from(*b)).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        tar.extend_from_slice(&h);
        tar.extend_from_slice(data);
        tar.resize(tar.len().next_multiple_of(512), 0);
    }
    let mut tar = Vec::new();
    entry(&mut tar, "/response.txt", b"-o app");
    entry(&mut tar, "/version.txt", b"LLD 22");
    for &(name, bytes) in files { entry(&mut tar, name, bytes); }
    tar.resize(tar.len() + 1024, 0);
    tar
}

// ELF64 ET_REL or stripped ET_DYN. Section headers at 512, names at
// 384, read-only data at 256; no symbols to search in the executable.
fn elf(executable: bool, payload: &[u8]) -> Vec<u8> {
    let mut e = vec![0; 704];
    e[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    e[16] = if executable { 3 } else { 1 };
    e[18] = 62;
    e[20] = 1;
    e[52] = 64;
    e[58] = 64;
    e[60] = 3;
    e[62] = 2;
    let names = format!("\0.shstrtab\0{SECTION}\0");
    e[384..384 + names.len()].copy_from_slice(names.as_bytes());
    e[256..256 + payload.len()].copy_from_slice(payload);
    for (at, value) in [(40,512u64),(576,1u64 << 32 | 11),(584,2),(600,256),(608,payload.len() as u64),(624,1),
        (640,3u64 << 32 | 1),(664,384),(672,names.len() as u64),(688,1)] {
        e[at..at+8].copy_from_slice(&value.to_le_bytes());
    }
    if executable {
        e[32] = 64;
        e[54] = 56;
        e[56] = 2;
        for (at,value) in [(64,4u64 << 32 | 1),(72,256),(80,0x4010),(96,128),(104,128),
            (120,4u64 << 32 | 2),(128,320),(136,0x4050),(152,48),(160,48),
            (320,5),(328,0x4080),(336,10),(344,1),(592,0x4010)] {
            e[at..at+8].copy_from_slice(&value.to_le_bytes());
        }
    }
    e
}

fn executable() -> Vec<u8> { elf(true, SQL) }

fn archive(objects: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    for &(name, data) in objects {
        let header = format!("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", format!("{name}/"), 0, 0, 0, 100644, data.len());
        assert_eq!(header.len(), 60);
        ar.extend_from_slice(header.as_bytes());
        ar.extend_from_slice(data);
        if data.len() % 2 != 0 { ar.push(b'\n'); }
    }
    ar
}

fn library() -> Vec<u8> { archive(&[("core.o", &elf(false, SQL))]) }

fn fixture() -> (PrivateDir, Build) {
    build_fixture(false)
}

fn build_fixture(with_macro: bool) -> (PrivateDir, Build) {
    let tmp = PrivateDir::new("receipt").unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let dir = root.join("units");
    let directory = root.join("migrations");
    fs::create_dir_all(directory.join("sub")).unwrap();
    let sql = directory.join("sub/001.sql");
    let lib = root.join("libcore-1.rlib");
    let object = root.join("app.o");
    let exe = root.join("app");
    fs::write(&sql, SQL).unwrap();
    fs::write(&exe, executable()).unwrap();
    fs::write(&lib, library()).unwrap();
    let rustc = root.join("rustc");
    let plugin = root.join("plugin");
    fs::write(&rustc, b"compiler").unwrap();
    fs::write(&plugin, b"plugin").unwrap();
    let driver = root.join("driver");
    let lld = root.join("rust-lld");
    fs::write(&driver,b"driver").unwrap();
    fs::write(&lld,b"lld").unwrap();
    let mut system = BTreeMap::new();
    let host = root.join("libderive.so");
    if with_macro {
        fs::create_dir(root.join("sysroot")).unwrap();
        for name in ["libproc_macro-1.rlib", "libstd-1.rlib"] {
            let path = root.join("sysroot").join(name);
            fs::write(&path, name).unwrap();
            system.insert(path.clone(), sha(&path).unwrap());
        }
    }
    let request = json!({"executable":exe, "linker":"rust-lld-gnu", "build_id":sha256::hex_of(b"fixture build"),
        "pins":{"forge":sha256::hex_of(b"forge"),"rustc":sha(&rustc).unwrap(),"plugin":sha(&plugin).unwrap(),"driver":sha(&driver).unwrap(),"lld":sha(&lld).unwrap(),"system":system},
        "inventories":[{"crate":"core","mode":"direct-static","directory":directory,"files":{"sub/001.sql":sha256::hex_of(SQL)}}]});
    let build = Build {
        file: tmp.create_file("result").unwrap(), dir: dir.clone(), forge_sha256: sha256::hex_of(b"forge"),
        tools: json!({"rustc":rustc,"plugin":plugin,"lld":lld,"driver":driver}),
        rustc_sha256: sha(&rustc).unwrap(), plugin_sha256: sha(&plugin).unwrap(), sysroot_lib: root.join("sysroot"),
        request_sha256: sha256::hex_of(request.to_string().as_bytes()), request,
    };
    if with_macro { host_macro(&build, &root, &host); }
    for (name, kind, output, dependency) in [("core", "rlib", &lib, &sql), ("app", "bin", &exe, &lib)] {
        let unit_dir = dir.join(name);
        fs::create_dir_all(&unit_dir).unwrap();
        let src = root.join(if kind == "bin" { "app.rs" } else { "lib.rs" });
        let source = if kind == "bin" { "fn main() { std::hint::black_box(&migrations::core_MIGRATION_0); }\n".to_owned() } else {
            format!("#[unsafe(no_mangle)]\npub static core_MIGRATION_0: [u8; {}] = *include_bytes!(\"migrations/sub/001.sql\");\n", SQL.len())
        };
        fs::write(&src, source).unwrap();
        let mut flags = if kind == "bin" { format!("-Cstrip=symbols --extern migrations={}", lib.display()) } else { "-Cextra-filename=-1".to_owned() };
        let mut paths = vec![&src, dependency];
        if with_macro && kind == "bin" {
            flags.push_str(&format!(" --extern derive={}", host.display()));
            paths.push(&host);
        }
        let args = format!("--edition=2024 --crate-name {name} --out-dir {} --crate-type {kind} --emit=dep-info,link --target {TARGET} {flags} -Zbinary-dep-depinfo -Zcodegen-backend={} --cfg=private_fixture_value {}", root.display(), plugin.display(), src.display());
        let mut cmd = Command::new(&rustc);
        cmd.args(args.split_ascii_whitespace());
        let mut spawn = observe::invocation(&cmd).unwrap();
        spawn["request_sha256"] = json!(build.request_sha256);
        fs::write(unit_dir.join("spawn"),spawn.to_string()).unwrap();
        let inv = Invocation::parse(args.split_ascii_whitespace()).unwrap();
        let dep = root.join(format!("{}.d",inv.output_stem()));
        fs::write(&dep, depinfo(output, &paths)).unwrap();
        let mut rows = format!("forge-direct-v3\t{name}\nrequest\t{}\ndepinfo\t{}\nargv\t{}\nstrict-native-no-pgo\tlocal\nno-external-assembler\n",
            build.request_sha256, hash::hex_of(&fs::read(&dep).unwrap()), string(&spawn["argv_blake3"]).unwrap());
        if kind == "bin" {
            let obj = elf(false, b"app");
            let alloc = elf(false, b"allocator");
            let alloc_path = root.join("alloc.o");
            rows.push_str(&format!("object\t{}\t{}\nallocator\t{}\t{}\nstatic\t{}\t{}\n", hash::hex_of(&obj), object.display(), hash::hex_of(&alloc), alloc_path.display(), hash::hex_of(&library()), lib.display()));
            let tar = reproducer(&[(object.to_str().unwrap(), &obj), (alloc_path.to_str().unwrap(), &alloc), (lib.to_str().unwrap(), &library())]);
            let map = format!("4010 4010 {:x} 1 {}(core.o):({SECTION})\n", SQL.len(), lib.display());
            let linked = json!({"request_sha256":build.request_sha256,"output_sha256":sha(output).unwrap(),"map_sha256":sha256::hex_of(map.as_bytes()),"repro_sha256":sha256::hex_of(&tar),
                "lld_sha256":sha256::hex_of(b"lld"),"argv_blake3":hash::hex_of(b"-o\0app\0")});
            fs::write(unit_dir.join("linked"),linked.to_string()).unwrap();
            fs::write(unit_dir.join("repro.tar"), tar).unwrap();
            fs::write(unit_dir.join("link.map"), map).unwrap();
        } else {
            rows.push_str(&format!("object\t{}\t{}\n", hash::hex_of(&elf(false, SQL)), root.join("core.o").display()));
        }
        rows.push_str(&format!("output\t{}\t{}\n", hash::hex_of(&fs::read(output).unwrap()), output.display()));
        fs::write(unit_dir.join("backend"), rows).unwrap();
        let mut capture = Capture {
            dir: unit_dir, output: output.clone(), dep, rustc: rustc.clone(), plugin: Some(plugin.clone()),
            started: std::time::SystemTime::now() + std::time::Duration::from_secs(3),
            unit: json!({"output":output,"crate":name,"target":TARGET,"kind":kind,"strict":true,
                "rustc_sha256":build.rustc_sha256,"plugin_sha256":build.plugin_sha256}),
        };
        let artifact = format!(r#"{{"$message_type":"artifact","artifact":"{}","emit":"link"}}"#, output.display());
        capture.record(&inv, artifact.as_bytes()).unwrap();
    }
    (tmp, build)
}

#[test]
fn direct_link_joins_compiler_inputs_to_live_stripped_bytes() {
    let (tmp, build) = fixture();
    build.finish(true);
    let receipt: Value = serde_json::from_slice(&fs::read(tmp.path().join("result")).unwrap()).unwrap();
    assert_eq!(receipt["status"], "evidence", "{receipt}");
    assert_eq!(receipt["sha256"], sha256::hex_of(&executable()));
    assert_eq!(receipt["embedded"][0]["offset"], 256);
    assert_eq!(receipt["embedded"][0]["rlib_sha256"], sha256::hex_of(&library()));
    assert_eq!(receipt["embedded"][0]["member_sha256"], sha256::hex_of(&elf(false, SQL)));
    assert_eq!(receipt["embedded"][0]["input"]["relative"], "sub/001.sql");
    assert!(!receipt.to_string().contains("private_fixture_value"));
    assert!(!receipt.to_string().contains("RUSTC_BOOTSTRAP"));
}

#[test]
fn stale_inputs_replaced_output_or_missing_cache_producer_cannot_qualify() {
    let (tmp, build) = fixture();
    let root = tmp.path();
    fs::write(root.join("migrations/sub/001.sql"), b"CREATE TABLE events(id NUMERIC);").unwrap();
    assert!(build.collect().is_err());
    fs::write(root.join("migrations/sub/001.sql"), SQL).unwrap();
    fs::write(root.join("app"), b"externally stripped").unwrap();
    assert!(build.collect().is_err());
    fs::write(root.join("app"), executable()).unwrap();
    fs::write(root.join("libcore-1.rlib"), b"different archive").unwrap();
    assert!(build.collect().is_err());
    fs::write(root.join("libcore-1.rlib"), library()).unwrap();
    assert!(build.collect().is_ok());
    fs::remove_dir_all(build.dir.join("core")).unwrap();
    build.finish(true);
    let result: Value = serde_json::from_slice(&fs::read(root.join("result")).unwrap()).unwrap();
    assert_eq!(result["status"], "unavailable");
    assert!(result.get("sha256").is_none());
}

#[test]
fn flags_or_a_crate_name_cannot_substitute_for_producer_evidence() {
    let (_tmp, mut build) = fixture();
    build.request["inventories"][0]["crate"] = json!("app");
    assert!(build.collect().is_err());
    build.request["inventories"][0]["crate"] = json!("core");
    let unit = build.dir.join("core/unit.json");
    let original: Value = serde_json::from_slice(&fs::read(&unit).unwrap()).unwrap();
    for (key, wrong) in [("backend", json!("llvm")), ("strict", json!(false)), ("plugin_sha256", json!("old")), ("inputs", json!({}))] {
        let mut bad = original.clone();
        bad[key] = wrong;
        fs::write(&unit, bad.to_string()).unwrap();
        assert!(build.collect().is_err(), "{key}");
    }
    fs::write(&unit, original.to_string()).unwrap();
    let deps = build.dir.join("core/depinfo");
    let contents = fs::read(&deps).unwrap();
    fs::write(&deps, b"unrelated: other.sql\nother.sql:\n").unwrap();
    assert!(build.collect().is_err());
    fs::write(&deps, contents).unwrap();
    fs::remove_file(build.dir.join("core/backend")).unwrap();
    assert!(build.collect().is_err());
}

fn depinfo(output: &Path, files: &[&PathBuf]) -> String {
    let paths: Vec<_> = files.iter().map(|p| p.to_str().unwrap()).collect();
    format!("{}: {}\n\n{}:\n\n{BOOTSTRAP}", output.display(), paths.join(" "), paths.join(":\n"))
}

fn host_macro(build: &Build, root: &Path, output: &Path) {
    let dir = build.dir.join("derive");
    fs::create_dir_all(&dir).unwrap();
    let src = root.join("derive.rs");
    let api = build.sysroot_lib.join("libproc_macro-1.rlib");
    let stdlib = build.sysroot_lib.join("libstd-1.rlib");
    fs::write(output, b"host code").unwrap();
    fs::write(&src, b"extern crate proc_macro;").unwrap();
    let mut cmd = Command::new(root.join("rustc"));
    cmd.args(["--crate-name", "derive", "--crate-type", "proc-macro", "--emit=dep-info,link", "--out-dir"]).arg(root)
        .args(["--extern", "proc_macro", "--extern"]).arg(format!("std={}", stdlib.display())).arg(&src);
    assert!(observe::invocation(&cmd).is_err());
    let mut spawn = observe::invocation(cmd.arg("-Zbinary-dep-depinfo")).unwrap();
    assert_eq!(spawn["externs"], json!([stdlib]));
    assert!(observe::invocation(cmd.arg("-Zbinary_dep_depinfo=no")).is_err());
    spawn["request_sha256"] = json!(build.request_sha256);
    fs::write(dir.join("spawn"),spawn.to_string()).unwrap();
    let deps = depinfo(output, &[&src, &api, &stdlib]);
    fs::write(dir.join("depinfo"), &deps).unwrap();
    let digest = sha(output).unwrap();
    let inputs: BTreeMap<_,_> = [&src, &api, &stdlib].into_iter().map(|p| (p, sha(p).unwrap())).collect();
    let host = json!({"crate":"derive","kind":"proc-macro", "output":output, "products":{(output.to_str().unwrap()):digest},
        "cwd":root,"inputs":inputs, "depinfo_sha256":sha256::hex_of(deps.as_bytes()),
        "rustc_sha256":build.rustc_sha256, "sha256":digest, "invocation":spawn});
    fs::write(dir.join("unit.json"), host.to_string()).unwrap();
}

#[test]
fn host_macro_requires_observed_externs_and_fresh_binary_producers() {
    let (tmp, build) = build_fixture(true);
    let root = tmp.path().canonicalize().unwrap();
    let dir = build.dir.join("derive");
    let path = dir.join("unit.json");
    let mut unit: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let src = root.join("derive.rs");
    let api = build.sysroot_lib.join("libproc_macro-1.rlib");
    let stdlib = build.sysroot_lib.join("libstd-1.rlib");
    let cached = root.join("libhelper.rlib");
    fs::write(&cached, b"no producer").unwrap();
    build.collect().unwrap();
    // Keep the dep-info hash and file digests internally consistent.
    for files in [vec![&src, &api], vec![&src, &stdlib], vec![&src, &api, &stdlib, &cached]] {
        let deps = depinfo(&root.join("libderive.so"), &files);
        fs::write(dir.join("depinfo"), &deps).unwrap();
        unit["depinfo_sha256"] = json!(sha256::hex_of(deps.as_bytes()));
        unit["inputs"] = json!(files.into_iter().map(|p| (p, sha(p).unwrap())).collect::<BTreeMap<_,_>>());
        fs::write(&path, unit.to_string()).unwrap();
        assert!(build.collect().is_err());
    }
}

#[test]
fn proc_macro_exception_cannot_cover_a_target_library() {
    let (_tmp, build) = build_fixture(true);
    build.collect().unwrap();
    let path = build.dir.join("core/unit.json");
    let mut library: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    library["kind"] = json!("proc-macro");
    library["backend"] = json!("llvm");
    fs::write(path, library.to_string()).unwrap();
    assert!(build.collect().is_err());
}

#[test]
fn reject_wrong_archive_or_unmapped_literal_even_when_executable_contains_it() {
    let (tmp,build) = fixture();
    let file = tmp.path().canonicalize().unwrap().join("libcore-1.rlib");
    let path = file.to_str().unwrap();
    let map = fs::read_to_string(build.dir.join("app/link.map")).unwrap();
    let files = BTreeMap::from([(path.to_owned(),json!({"origin":"forge-rlib","members":{"core.o":"digest"}}))]);
    assert!(link::rows(&map.replace("core.o", "other.o"), &files).is_err());
    for bad in [map.repeat(2), map.replace("4010","8000"), map.replace(SECTION,".debug"), map.replace(&format!(" {:x} ",SQL.len())," 21 ")] {
        let rows = link::rows(&bad,&files).unwrap();
        assert!(link::embedded(&executable(),&rows,path,SECTION,SQL).is_err());
    }
    let rows = link::rows(&map,&files).unwrap();
    let mut unallocated = elf(false,SQL);
    unallocated[584] = 0;
    for bad in [unallocated,elf(false,&[SQL,b"trailer"].concat()),elf(false,b"different")] {
        fs::write(&file,archive(&[("core.o",&bad)])).unwrap();
        assert!(link::embedded(&executable(),&rows,path,SECTION,SQL).is_err());
    }
    assert!(link::reproduce(&[0u8;511][..],|_,_| Ok(())).is_err());
}

#[test]
fn reject_unsupported_producers_and_incomplete_inventories() {
    let (tmp, build) = fixture();
    let mut req = build.request.clone();
    assert!(required(&req).is_ok());
    for mode in ["generated", "include_dir"] {
        req["inventories"][0]["mode"] = json!(mode);
        assert!(required(&req).is_err());
    }
    req = build.request.clone();
    req["linker"] = json!("cargo-zigbuild");
    assert!(required(&req).is_err());
    req = build.request.clone();
    let dir = tmp.path().join("migrations");
    fs::write(dir.join("002.sql"),SQL).unwrap();
    assert!(required(&req).is_err());
    req["inventories"][0]["files"]["002.sql"] = json!(sha256::hex_of(SQL));
    assert!(required(&req).is_err());
    fs::remove_file(dir.join("002.sql")).unwrap();
    fs::remove_file(dir.join("sub/001.sql")).unwrap();
    assert!(required(&build.request).is_err());
}

#[test]
fn deny_unaccounted_members_native_shared_and_missing_allocator() {
    let obj = elf(false,SQL);
    let bin = json!({"link_inputs":{"/alloc.o":{"role":"allocator","blake3":hash::hex_of(&obj)}}});
    let collect = |tar: Vec<u8>, needed: &[&str]| contributions::collect(&tar[..],&bin,&BTreeMap::new(),&json!({"system":{}}),Path::new("/sysroot"),needed);
    assert!(collect(reproducer(&[("/alloc.o",&obj)]),&[]).is_ok());
    assert!(collect(reproducer(&[]),&[]).is_err());
    assert!(collect(reproducer(&[("/alloc.o",&obj)]),&["libbad.so"]).is_err());
    for extra in ["/other.o","/usr/lib/libbad.so","/usr/lib/libbad.a","/liban.rlib"] {
        assert!(collect(reproducer(&[("/alloc.o",&obj),(extra,&obj)]),&[]).is_err());
    }
    let owner = json!({"link_inputs":{"/core.o":{"role":"object","blake3":hash::hex_of(&obj)}}});
    assert!(contributions::archive(&library(),Some(&owner)).is_ok());
    for bad in [archive(&[("core.o",&obj),("other.o",&obj)]),archive(&[("core.o",&obj),("core.o",&obj)]),archive(&[("core.o",&elf(false,b"replaced"))])] {
        assert!(contributions::archive(&bad,Some(&owner)).is_err());
    }
}

#[test]
fn external_assembly_or_missing_assembler_observation_declines_evidence() {
    let (_tmp, build) = fixture();
    for name in ["core", "app"] {
        let dir = build.dir.join(name);
        let unit: Value = serde_json::from_slice(&fs::read(dir.join("unit.json")).unwrap()).unwrap();
        let output = Path::new(string(&unit["output"]).unwrap());
        let bytes = fs::read(output).unwrap();
        let deps = hash::hex_of(&fs::read(dir.join("depinfo")).unwrap());
        let rows = fs::read_to_string(dir.join("backend")).unwrap();
        // Exercise the witness parser before the recorded policy hash can
        // independently reject any edit to the witness.
        let parse = |text: &str| backend(text, &unit["invocation"], output, &bytes, name == "app", &deps);
        let (_, policy) = parse(&rows).unwrap();
        assert_eq!(policy["external_assembler"], false);
        assert!(parse(&rows.replace("no-external-assembler\n", "")).is_err());
        let assembly = format!("no-external-assembler\nassembly\t{}\t/asm.o\n", hash::hex_of(b"asm"));
        assert!(parse(&rows.replace("no-external-assembler\n", &assembly)).is_err());
    }
}

#[test]
fn mismatched_invocation_policy_or_linker_is_not_evidence() {
    let (_tmp,mut build) = fixture();
    let backend = build.dir.join("core/backend");
    let original = fs::read_to_string(&backend).unwrap();
    let argv = original.lines().find_map(|l| l.strip_prefix("argv\t")).unwrap();
    for bad in [original.replace(argv,&hash::hex_of(b"different")),original.replace("strict-native","fallback")] {
        fs::write(&backend,bad).unwrap();
        assert!(build.collect().is_err());
    }
    fs::write(&backend,original).unwrap();
    build.request["pins"]["lld"] = json!(sha256::hex_of(b"another linker"));
    assert!(build.collect().is_err());
}

#[test]
fn verifier_replays_only_pinned_complete_current_evidence() {
    let (tmp, build) = build_fixture(true);
    let root = tmp.path().canonicalize().unwrap();
    let request = root.join("request");
    let result = root.join("request.receipt.json");
    fs::write(&request, build.request.to_string()).unwrap();
    let forge = build.forge_sha256.clone();
    let receipt = build.collect().unwrap();
    let original = receipt.to_string();
    let args = ["--original-build-only".to_owned(), path_str(&request).unwrap().to_owned(), sha(&request).unwrap(),
        sha256::hex_of(original.as_bytes()), sha(&root.join("app")).unwrap()];
    assert!(validate::pinned(&args,&forge).is_err());
    fs::write(&result,&original).unwrap();
    assert_eq!(receipt["scope"], "original-build-only");
    assert_eq!(validate::pinned(&args,&forge).unwrap(), args[4]);
    assert!(validate::pinned(&args[1..],&forge).is_err());
    for option in ["--equivalent-build", "--features=other", "--config=other", "FORGE_OPT=0"] {
        let mut changed = args.clone();
        changed[0] = option.to_owned();
        assert!(validate::pinned(&changed,&forge).is_err());
        let mut extra = args.to_vec();
        extra.push(option.to_owned());
        assert!(validate::pinned(&extra,&forge).is_err());
    }
    for i in 2..=4 {
        let mut wrong = args.clone();
        wrong[i] = sha256::hex_of(b"unrelated build");
        assert!(validate::pinned(&wrong,&forge).is_err());
    }
    assert!(validate::pinned(&args,&sha256::hex_of(b"other verifier")).is_err());
    let output = string(&receipt["linked_output"]).unwrap();
    let reject = |bytes: &str| {
        fs::write(&result,bytes).unwrap();
        let mut pins = args.clone();
        pins[3] = sha(&result).unwrap();
        assert!(validate::pinned(&pins,&forge).is_err());
    };
    reject("{");
    for (key, value) in [("status",json!("unavailable")),("scope",json!("configuration-equivalence")),("build_id",json!("old")),("embedded",json!([])),
        ("units",json!({})),("lld_inputs",json!({})),("linker",Value::Null),("map_rows",json!("bad"))] {
        let mut bad = receipt.clone();
        bad[key] = value;
        reject(&bad.to_string());
    }
    let mut bad = receipt.clone();
    bad["linker"]["request_sha256"] = json!(sha256::hex_of(b"other request"));
    reject(&bad.to_string());
    let mut bad = receipt.clone();
    bad["units"][output]["invocation"]["externs"] = json!([]);
    reject(&bad.to_string());
    let mut bad = receipt.clone();
    bad["units"][output]["policy"]["pgo"] = json!(true);
    reject(&bad.to_string());
    let mut bad = receipt.clone();
    bad["units"][output]["depinfo"] = json!("out: other.rs\nother.rs:\n");
    reject(&bad.to_string());
    let mut bad = receipt.clone();
    bad["embedded"][0]["offset"] = json!(0);
    reject(&bad.to_string());
    fs::write(&result,&original).unwrap();
    for path in ["app", "driver", "rust-lld", "plugin", "rustc", "app.rs", "libcore-1.rlib", "migrations/sub/001.sql",
        "derive.rs", "libderive.so", "sysroot/libstd-1.rlib", "sysroot/libproc_macro-1.rlib"] {
        let path = root.join(path);
        let before = fs::read(&path).unwrap();
        fs::write(&path,b"changed or externally stripped").unwrap();
        assert!(validate::pinned(&args,&forge).is_err(),"{}",path.display());
        fs::write(&path,before).unwrap();
    }
    let extra = root.join("migrations/extra.sql");
    fs::write(&extra,b"additional migration").unwrap();
    assert!(validate::pinned(&args,&forge).is_err());
    fs::remove_file(extra).unwrap();
    validate::pinned(&args,&forge).unwrap();
    let src = root.join("app.rs");
    fs::rename(&src, root.join("same.rs")).unwrap();
    std::os::unix::fs::symlink("same.rs", &src).unwrap();
    assert!(validate::pinned(&args,&forge).is_err());
}

#[test]
fn reject_symlinked_sources_environment_and_profile_flags_without_disclosure() {
    let (tmp, _) = fixture();
    let root = tmp.path().canonicalize().unwrap();
    std::os::unix::fs::symlink("app.rs",root.join("alias.rs")).unwrap();
    assert!(input_paths("out: alias.rs\nalias.rs:\n",Path::new("out"),&root).is_err());
    for env in ["UNSET", "RUSTC_BOOTSTRAP=private_fixture_value", "TRACKED=private_fixture_value"] {
        let text = format!("out: app.rs\napp.rs:\n# env-dep:{env}\n");
        let err = dependencies(&text,Path::new("out")).unwrap_err();
        assert!(!err.to_string().contains("private_fixture_value"));
    }
    for pgo in ["-Cprofile-use=private_fixture_value", "-Cprofile_generate", "-Zsample-profile-use=private_fixture_value"] {
        let mut cmd = Command::new(root.join("rustc"));
        cmd.args(["--crate-name","app","--crate-type","bin","--target",TARGET,"--emit=dep-info,link","--out-dir"]).arg(&root)
            .arg("-Zbinary-dep-depinfo").arg(format!("-Zcodegen-backend={}",root.join("plugin").display())).arg(root.join("app.rs"));
        observe::invocation(&cmd).unwrap();
        let err = observe::invocation(cmd.arg(pgo)).unwrap_err();
        assert!(!err.to_string().contains("private_fixture_value"));
    }
}

#[test]
fn passthrough_does_not_delegate_evidence_capture() {
    let tmp = PrivateDir::new("zig").unwrap();
    let request = tmp.path().canonicalize().unwrap().join("request");
    fs::write(&request,b"{}").unwrap();
    let mut cmd = Command::new("cargo");
    cmd.arg("zigbuild");
    let keys = ["FORGE_RECEIPT_REQUEST", "__FORGE_RECEIPT_DIR", "__FORGE_RECEIPT_UNIT"];
    for key in keys { cmd.env(key,&request); }
    decline_passthrough(&mut cmd,Some(&request)).unwrap();
    for key in keys { assert!(cmd.get_envs().any(|(k,v)| k == key && v.is_none())); }
    let receipt: Value = serde_json::from_slice(&fs::read(tmp.path().join("request.receipt.json")).unwrap()).unwrap();
    assert_eq!(receipt["status"],"unavailable");
    assert!(string(&receipt["reason"]).unwrap().contains("zigbuild"));
    assert!(decline_passthrough(&mut cmd,Some(&request)).is_err());
}

#[test]
fn wrong_output_or_unattached_depinfo_rule_is_not_an_input() {
    for text in ["other: lib.rs 001.sql\nlib.rs:\n001.sql:\n", "out: lib.rs\nlib.rs:\n001.sql:\n", "out: lib.rs 001.sql\nlib.rs:\n"] {
        assert!(dependencies(text, Path::new("out")).is_err());
    }
}
