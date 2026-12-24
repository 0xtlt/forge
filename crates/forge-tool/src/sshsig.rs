//! OpenSSH Ed25519 `SSHSIG` (v1, `sha512`/`sha256`) verification against `allowed_signers`.
//! Lines with unchecked restrictions (`cert-authority`, `valid-after`, etc.) are ignored.

use aws_lc_rs::{digest, signature};
use base64::Engine as _;

const MAGIC: &[u8] = b"SSHSIG";
const KEY_TYPE: &str = "ssh-ed25519";
const BEGIN: &str = "-----BEGIN SSH SIGNATURE-----";
const END: &str = "-----END SSH SIGNATURE-----";
const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

#[derive(Debug, Clone, PartialEq)]
pub struct Signer {
    principals: Vec<String>,
    namespaces: Option<Vec<String>>,
    key: [u8; 32],
}

impl Signer {
    fn allows(&self, identity: &str, namespace: &str) -> bool {
        self.principals.iter().any(|p| p == identity)
            && self.namespaces.as_ref().is_none_or(|ns| ns.iter().any(|n| n == namespace))
    }
}

/// Parses Ed25519 keys from `allowed_signers` (`principals [options] ssh-ed25519 <base64> [comment]`).
pub fn parse_allowed_signers(text: &str) -> Vec<Signer> {
    text.lines().filter_map(|line| parse_signer(line.trim())).collect()
}

fn parse_signer(line: &str) -> Option<Signer> {
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let mut words = line.split_ascii_whitespace();
    let principals: Vec<String> = words.next()?.split(',').filter(|p| !p.is_empty()).map(String::from).collect();
    let mut word = words.next()?;
    let mut namespaces = None;
    if word != KEY_TYPE {
        for option in split_options(word) {
            match option.split_once('=') {
                Some((name, value)) if name.eq_ignore_ascii_case("namespaces") => {
                    namespaces = Some(value.trim_matches('"').split(',').map(String::from).collect());
                }
                // Reject any unchecked restriction so untrusted constraints are never silently bypassed.
                _ => return None,
            }
        }
        word = words.next()?;
    }
    if word != KEY_TYPE || principals.is_empty() {
        return None;
    }
    let key = ed25519_blob(&BASE64.decode(words.next()?).ok()?)?;
    Some(Signer { principals, namespaces, key })
}

fn split_options(word: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut quoted) = (0, false);
    for (i, c) in word.char_indices() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => { out.push(&word[start..i]); start = i + 1; }
            _ => {}
        }
    }
    out.push(&word[start..]);
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn u32(&mut self) -> Option<u32> { self.bytes(4).map(|b| u32::from_be_bytes(b.try_into().unwrap())) }
    fn string(&mut self) -> Option<&'a [u8]> { let n = usize::try_from(self.u32()?).ok()?; self.bytes(n) }
}

fn put_string(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&u32::try_from(s.len()).expect("short SSH string").to_be_bytes());
    out.extend_from_slice(s);
}

fn ed25519_blob<const N: usize>(blob: &[u8]) -> Option<[u8; N]> {
    let mut r = Reader(blob);
    if r.string()? != KEY_TYPE.as_bytes() {
        return None;
    }
    let bytes = r.string()?.try_into().ok()?;
    r.0.is_empty().then_some(bytes)
}

fn unarmor(armored: &str) -> Result<Vec<u8>, String> {
    let bad = || "not an SSH signature (-----BEGIN SSH SIGNATURE-----)".to_string();
    let body = armored.trim().strip_prefix(BEGIN).and_then(|rest| rest.trim_end().strip_suffix(END)).ok_or_else(bad)?;
    let text: String = body.split_ascii_whitespace().collect();
    BASE64.decode(text).map_err(|_| bad())
}

/// Verifies an armored `ssh-keygen -Y sign` signature of `message` in `namespace` for `identity`.
pub fn verify(armored: &str, message: &[u8], signers: &[Signer], identity: &str, namespace: &str) -> Result<(), String> {
    let blob = unarmor(armored)?;
    let malformed = || "malformed SSH signature".to_string();
    let mut r = Reader(&blob);
    if r.bytes(MAGIC.len()) != Some(MAGIC) {
        return Err(malformed());
    }
    if r.u32() != Some(1) {
        return Err("unsupported SSH signature version".into());
    }
    let (Some(key), Some(ns), Some(reserved), Some(hash), Some(sig)) = (r.string(), r.string(), r.string(), r.string(), r.string()) else {
        return Err(malformed());
    };
    if !r.0.is_empty() {
        return Err(malformed());
    }
    if ns != namespace.as_bytes() {
        return Err(format!("the signature is for the namespace {:?}, not {namespace:?}", String::from_utf8_lossy(ns)));
    }
    let key = ed25519_blob::<32>(key).ok_or("the signature is not made with an Ed25519 key")?;
    if !signers.iter().any(|s| s.key == key && s.allows(identity, namespace)) {
        return Err(format!("the signature is not made with the key of {identity}"));
    }
    let algorithm = match hash {
        b"sha512" => &digest::SHA512,
        b"sha256" => &digest::SHA256,
        other => return Err(format!("unsupported signature hash {:?}", String::from_utf8_lossy(other))),
    };
    let sig = ed25519_blob::<64>(sig).ok_or_else(malformed)?;
    let mut signed = MAGIC.to_vec();
    for field in [ns, reserved, hash, digest::digest(algorithm, message).as_ref()] {
        put_string(&mut signed, field);
    }
    signature::UnparsedPublicKey::new(&signature::ED25519, key)
        .verify(&signed, &sig)
        .map_err(|_| "BAD signature: the file is not the one that was signed".to_string())
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair as _};

    pub fn key_pair(seed: u8) -> Ed25519KeyPair { Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap() }

    fn key_blob(key: &Ed25519KeyPair) -> Vec<u8> {
        let mut b = Vec::new();
        for f in [KEY_TYPE.as_bytes(), key.public_key().as_ref()] { put_string(&mut b, f); }
        b
    }

    pub fn allowed(key: &Ed25519KeyPair, principals: &str, options: &str) -> String {
        format!("{principals} {}{KEY_TYPE} {}", if options.is_empty() { String::new() } else { format!("{options} ") }, BASE64.encode(key_blob(key)))
    }

    pub fn sign(key: &Ed25519KeyPair, message: &[u8], namespace: &str, hash: &str) -> String {
        let alg = if hash == "sha256" { &digest::SHA256 } else { &digest::SHA512 };
        let (mut signed, mut sig, mut blob) = (MAGIC.to_vec(), Vec::new(), MAGIC.to_vec());
        for f in [namespace.as_bytes(), b"", hash.as_bytes(), digest::digest(alg, message).as_ref()] { put_string(&mut signed, f); }
        for f in [KEY_TYPE.as_bytes(), key.sign(&signed).as_ref()] { put_string(&mut sig, f); }
        blob.extend_from_slice(&1u32.to_be_bytes());
        for f in [&key_blob(key)[..], namespace.as_bytes(), b"", hash.as_bytes(), &sig] { put_string(&mut blob, f); }
        let text = BASE64.encode(blob);
        let lines: Vec<&str> = text.as_bytes().chunks(70).map(|c| std::str::from_utf8(c).unwrap()).collect();
        format!("{BEGIN}\n{}\n{END}\n", lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    const RELEASE_SUMS: &str = "\
fbf9df2e8b109f3241b2130adabb8c2313338194b38fccd4c4a3cb4fab2fefa0  forge-v0.2.0-aarch64-apple-darwin.tar.gz\n\
f70bd7211f37cbd4bb38960b0fa789ee45fe9c6cf03247ea7138eb18e6de3fee  forge-v0.2.0-aarch64-unknown-linux-gnu.tar.gz\n\
862892ffd862edc5d5d81eb24db211d0ed3e0c2a3624c73011212e1c8d59151c  forge-v0.2.0-x86_64-pc-windows-msvc.tar.gz\n\
d7393143ce863f1f8987c6c6735146918d42846a2f5b22df7fa3643b02dabcd1  forge-v0.2.0-x86_64-unknown-linux-gnu.tar.gz\n";
    const RELEASE_SIG: &str = "-----BEGIN SSH SIGNATURE-----\n\
U1NIU0lHAAAAAQAAADMAAAALc3NoLWVkMjU1MTkAAAAg/EpwvFPIRIHTfDkFG98yHBzLRuYNXKBI+jogf9SW7Z8AAAAEZmlsZQAAAAAAAAAGc2hhNTEyAAAAUwAAAAtzc2gtZWQyNTUxOQAAAEClGIvjJSkuc0FbXvwxUE36LyRQarXExsu02MD/PkivkWQ2MiTPELSCExauDFyq/yV53cUfQz38sR8S2rs7bLoB\n\
-----END SSH SIGNATURE-----\n";

    #[test]
    fn release_signature_verification_and_allowed_signers_restrictions() {
        let id = "releases@forge.prismsdk.dev";
        let rel_signers = parse_allowed_signers(include_str!("../../../keys/allowed_signers"));
        assert_eq!(rel_signers.len(), 1);
        verify(RELEASE_SIG, RELEASE_SUMS.as_bytes(), &rel_signers, id, "file").unwrap();
        verify(&RELEASE_SIG.replace('\n', "\r\n"), RELEASE_SUMS.as_bytes(), &rel_signers, id, "file").unwrap();
        let tampered = RELEASE_SUMS.replacen("fbf9", "fbf8", 1);
        for (msg, who, ns, want) in [
            (tampered.as_bytes(), id, "file", "BAD signature"),
            (RELEASE_SUMS.as_bytes(), id, "git", "namespace \"file\", not \"git\""),
            (RELEASE_SUMS.as_bytes(), "someone@else", "file", "not made with the key of someone@else"),
        ] { assert!(verify(RELEASE_SIG, msg, &rel_signers, who, ns).unwrap_err().contains(want)); }
        assert!(verify(RELEASE_SIG, RELEASE_SUMS.as_bytes(), &parse_allowed_signers(&allowed(&key_pair(7), id, "")), id, "file").is_err());

        let key = key_pair(1);
        let signers = parse_allowed_signers(&format!("# release key\n\n{}\n", allowed(&key, "a@x,b@x", "namespaces=\"file,other\"")));
        assert_eq!(signers.len(), 1);
        for hash in ["sha512", "sha256"] {
            let sig = sign(&key, b"payload", "file", hash);
            verify(&sig, b"payload", &signers, "b@x", "file").unwrap();
            assert!(verify(&sig, b"payload!", &signers, "a@x", "file").unwrap_err().contains("BAD signature"));
        }
        let blob = unarmor(&sign(&key, b"payload", "file", "sha512")).unwrap();
        let rearmor = |b: &[u8]| format!("{BEGIN}\n{}\n{END}\n", BASE64.encode(b));
        let (mut longer, mut v2) = (blob.clone(), blob.clone());
        longer.push(0);
        v2[9] = 2;
        for (sig, ns, want) in [
            (sign(&key_pair(2), b"payload", "file", "sha512"), "file", "not made with the key"),
            (sign(&key, b"payload", "git", "sha512"), "git", "not made with the key"),
            (String::new(), "file", "not an SSH signature"),
            (format!("{BEGIN}\nAAAA\n{END}\n"), "file", "malformed"),
            (rearmor(&blob[..blob.len() - 1]), "file", "malformed"),
            (rearmor(&longer), "file", "malformed"),
            (rearmor(&v2), "file", "version"),
        ] { assert!(verify(&sig, b"payload", &signers, "a@x", ns).unwrap_err().contains(want), "{want}"); }

        let k3 = key_pair(3);
        for opts in ["cert-authority", "valid-after=\"20260101\"", "namespaces=\"file\",valid-before=\"20270101\""] {
            assert!(parse_allowed_signers(&allowed(&k3, "a@x", opts)).is_empty(), "{opts}");
        }
        let line = allowed(&k3, "a@x", "");
        assert!(parse_allowed_signers(&format!("{line} a comment")).len() == 1
            && parse_allowed_signers(&line.replace("ssh-ed25519", "ssh-rsa")).is_empty()
            && parse_allowed_signers("a@x ssh-ed25519 !!!").is_empty());
        assert_eq!(split_options("namespaces=\"a,b\",x"), ["namespaces=\"a,b\"", "x"]);
    }
}
