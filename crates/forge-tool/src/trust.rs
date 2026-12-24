//! Trusted Unix file owners and writable groups: root, self, root's group, and (on Linux in the
//! initial user namespace with strictly local NSS/userdb/unused-SSSD) this user's private group.
//! Inside a Linux user namespace no group is trusted, and `overflowuid` is allowed only on dirs above home.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Writers {
    pub(crate) euid: u32,
    pub(crate) groups: Vec<u32>,
    pub(crate) unmapped: Option<Unmapped>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Unmapped {
    pub(crate) uid: u32,
    pub(crate) above_home: Vec<PathBuf>,
}

impl Writers {
    pub(crate) fn strict(euid: u32) -> Writers {
        Writers { euid, groups: vec![0], unmapped: None }
    }

    pub(crate) fn current() -> &'static Writers {
        static CURRENT: OnceLock<Writers> = OnceLock::new();
        CURRENT.get_or_init(|| {
            // SAFETY: `geteuid` has no preconditions and cannot fail.
            let euid = unsafe { libc::geteuid() };
            #[cfg(target_os = "linux")]
            return linux::writers(euid);
            #[cfg(not(target_os = "linux"))]
            Writers::strict(euid)
        })
    }

    pub(crate) fn owner(&self, path: &Path, uid: u32) -> bool {
        uid == self.euid
            || uid == 0
            || self.unmapped.as_ref().is_some_and(|u| uid == u.uid && u.above_home.iter().any(|dir| dir == path))
    }

    pub(crate) fn group(&self, gid: u32) -> bool {
        self.groups.contains(&gid)
    }

    pub(crate) fn others_can_write(&self, mode: u32, gid: u32) -> bool {
        mode & 0o002 != 0 || (mode & 0o020 != 0 && !self.group(gid))
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::{Unmapped, Writers};

    const USERDB_DIRS: &[&str] = &["/etc/userdb", "/run/userdb", "/run/host/userdb", "/usr/local/lib/userdb", "/usr/lib/userdb"];
    const USERDB_SERVICES: &str = "/run/systemd/userdb";
    const KNOWN_SERVICES: &[&str] =
        &["io.systemd.Multiplexer", "io.systemd.NameServiceSwitch", "io.systemd.DropIn", "io.systemd.DynamicUser", "io.systemd.Machine"];
    const DYNAMIC_IDS: std::ops::RangeInclusive<u32> = 61184..=65519;
    const MACHINE_IDS: std::ops::RangeInclusive<u32> = 0x10000..=0xffff_fffe;

    #[derive(Debug, Default)]
    pub(super) struct Userdb {
        pub(super) records: Vec<(String, String)>,
        pub(super) services: Vec<String>,
    }

    fn under(root: &Path, path: impl AsRef<Path>) -> PathBuf {
        let path = path.as_ref();
        root.join(path.strip_prefix("/").unwrap_or(path))
    }

    fn absent(path: &Path) -> bool {
        fs::symlink_metadata(path).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    }

    fn list(dir: &Path) -> Option<Vec<String>> {
        match fs::read_dir(dir) {
            Ok(entries) => entries.map(|e| e.ok()?.file_name().into_string().ok()).collect(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && absent(dir) => Some(Vec::new()),
            Err(_) => None,
        }
    }

    /// True only when SSSD has no config, socket, or cache and none of its dirs are symlinks.
    pub(super) fn sssd_unused(root: &Path) -> bool {
        let absent = |p: &str| absent(&under(root, p));
        let empty = |p: &str| list(&under(root, p)).is_some_and(|names| names.is_empty());
        let is_dir = |p: &str| fs::symlink_metadata(under(root, p)).is_ok_and(|md| md.is_dir());
        ["/etc/sssd", "/etc/sssd/conf.d"].iter().all(|d| is_dir(d) || absent(d))
            && absent("/etc/sssd/sssd.conf")
            && empty("/etc/sssd/conf.d")
            && ["/var/lib/sss", "/var/lib/sss/pipes", "/var/lib/sss/mc"].iter().all(|d| is_dir(d))
            && absent("/var/lib/sss/pipes/nss")
            && empty("/var/lib/sss/mc")
    }

    fn read_userdb(root: &Path) -> Option<Userdb> {
        let mut db = Userdb { records: Vec::new(), services: list(&under(root, USERDB_SERVICES))? };
        for dir in USERDB_DIRS.iter().map(|d| under(root, d)) {
            for name in list(&dir)? {
                let text = if name.ends_with(".user") || name.ends_with(".group") {
                    fs::read_to_string(dir.join(&name)).ok()?
                } else {
                    String::new()
                };
                db.records.push((name, text));
            }
        }
        Some(db)
    }

    pub(super) fn writers(euid: u32) -> Writers {
        writers_in(Path::new("/"), euid)
    }

    pub(super) fn writers_in(root: &Path, euid: u32) -> Writers {
        let read = |p: &str| fs::read_to_string(under(root, p));
        // Check gid_map first so every early return trusts no group outside the initial userns.
        let gid_map = read("/proc/self/gid_map").ok();
        let mut writers = strict_in(euid, gid_map.as_deref());
        let nsswitch = match read("/etc/nsswitch.conf") {
            Ok(text) => Some(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => return writers,
        };
        let sssd = sssd_unused(root);
        let (Some((passwd_files, passwd_userdb)), Some((group_files, group_userdb))) =
            (sources(nsswitch.as_deref(), "passwd", sssd), group_sources(nsswitch.as_deref(), sssd))
        else {
            return writers;
        };
        let read_all = |files: &[PathBuf]| files.iter().map(|f| fs::read_to_string(under(root, f))).collect::<Result<Vec<_>, _>>().ok();
        let (Some(passwd), Some(group)) = (read_all(&passwd_files), read_all(&group_files)) else { return writers };
        let (Some(accounts), Some(groups)) = (
            passwd.iter().map(|t| accounts(t)).collect::<Option<Vec<_>>>().map(|v| v.into_iter().flatten().collect::<Vec<_>>()),
            group.iter().map(|t| groups(t)).collect::<Option<Vec<_>>>().map(|v| v.into_iter().flatten().collect::<Vec<_>>()),
        ) else {
            return writers;
        };
        let uid_map = read("/proc/self/uid_map").ok();
        if identity(uid_map.as_deref()) && identity(gid_map.as_deref()) {
            let userdb = if passwd_userdb || group_userdb {
                let Some(db) = read_userdb(root) else { return writers };
                db
            } else {
                Userdb::default()
            };
            writers.groups.extend(private_group(euid, &accounts, &groups, &userdb));
        } else if let Some(home) = accounts.iter().find(|a| a.uid == euid).map(|a| PathBuf::from(a.home)) {
            let mut homes = vec![home.clone()];
            homes.extend(home.canonicalize().ok());
            let overflow = read("/proc/sys/kernel/overflowuid").ok();
            writers.unmapped = unmapped(uid_map.as_deref(), overflow.as_deref(), &homes);
        }
        writers
    }

    pub(super) fn group_sources(nsswitch: Option<&str>, sssd_unused: bool) -> Option<(Vec<PathBuf>, bool)> {
        let (mut files, userdb) = sources(nsswitch, "group", sssd_unused)?;
        let (init_files, init_userdb) = sources(nsswitch, "initgroups", sssd_unused)?;
        for file in init_files {
            if !files.contains(&file) {
                files.push(file);
            }
        }
        Some((files, userdb || init_userdb))
    }

    /// Returns `(local_files, uses_systemd_userdb)` for `db`, or `None` if remote/unrecognized sources exist.
    pub(super) fn sources(nsswitch: Option<&str>, db: &str, sssd_unused: bool) -> Option<(Vec<PathBuf>, bool)> {
        let file = if db == "initgroups" { "group" } else { db };
        let line = match nsswitch {
            Some(text) => nsswitch_line(text, db)?,
            None => None,
        };
        let Some(services) = line else {
            return Some((if db == "initgroups" { Vec::new() } else { vec![Path::new("/etc").join(file)] }, false));
        };
        let (mut stripped, mut in_action) = (String::new(), false);
        for c in services.chars() {
            match (c, in_action) {
                ('[', false) => in_action = true,
                (']', true) => {
                    in_action = false;
                    stripped.push(' ');
                }
                ('[' | ']', _) => return None,
                (_, true) => {}
                (c, false) => stripped.push(c),
            }
        }
        if in_action {
            return None;
        }
        let (mut files, mut userdb) = (Vec::new(), false);
        for word in stripped.split_whitespace() {
            match word {
                "files" | "compat" => files.push(Path::new("/etc").join(file)),
                "altfiles" => files.push(Path::new("/usr/lib").join(file)),
                "systemd" => userdb = true,
                "sss" if sssd_unused => {}
                _ => return None,
            }
        }
        Some((files, userdb))
    }

    /// Extracts `db: ...` from `nsswitch.conf` without treating `#` as a comment (matching glibc).
    fn nsswitch_line<'a>(nsswitch: &'a str, db: &str) -> Option<Option<&'a str>> {
        let space = |c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r');
        let mut found = None;
        for line in nsswitch.lines() {
            let line = line.trim_start_matches(space);
            let name = &line[..line.find(|c| space(c) || c == ':').unwrap_or(line.len())];
            if !name.eq_ignore_ascii_case(db) {
                continue;
            }
            let services = line[name.len()..].trim_start_matches(space).strip_prefix(':')?;
            if found.replace(services).is_some() {
                return None;
            }
        }
        Some(found)
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct Account<'a> {
        pub(super) name: &'a str,
        pub(super) uid: u32,
        pub(super) gid: u32,
        pub(super) home: &'a str,
    }

    pub(super) fn accounts(text: &str) -> Option<Vec<Account<'_>>> {
        let mut out = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split(':').collect();
            if f.len() != 7 || line.starts_with(['+', '-']) {
                return None;
            }
            out.push(Account { name: f[0], uid: f[2].parse().ok()?, gid: f[3].parse().ok()?, home: f[5] });
        }
        Some(out)
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct Group<'a> {
        pub(super) name: &'a str,
        pub(super) password: &'a str,
        pub(super) gid: u32,
        pub(super) members: Vec<&'a str>,
    }

    pub(super) fn groups(text: &str) -> Option<Vec<Group<'_>>> {
        let mut out = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split(':').collect();
            if f.len() != 4 || line.starts_with(['+', '-']) {
                return None;
            }
            let members = f[3].split(',').map(str::trim).filter(|m| !m.is_empty()).collect();
            out.push(Group { name: f[0], password: f[1], gid: f[2].parse().ok()?, members });
        }
        Some(out)
    }

    /// Primary group of `euid` if unshared across local files and systemd-userdb, with no usable group password.
    pub(super) fn private_group(euid: u32, accounts: &[Account], groups: &[Group], userdb: &Userdb) -> Option<u32> {
        let mine: Vec<&Account> = accounts.iter().filter(|a| a.uid == euid).collect();
        let gid = mine.first()?.gid;
        if gid == 0 || mine.iter().any(|a| a.gid != gid) || accounts.iter().any(|a| a.gid == gid && a.uid != euid) {
            return None;
        }
        let names: Vec<&str> = mine.iter().map(|a| a.name).collect();
        let entries: Vec<&Group> = groups.iter().filter(|g| g.gid == gid).collect();
        let password_ok = |p: &str| matches!(p, "" | "x" | "*") || p.starts_with('!');
        if entries.is_empty() || entries.iter().any(|g| !password_ok(g.password) || g.members.iter().any(|m| !names.contains(m))) {
            return None;
        }
        let group_names: Vec<&str> = entries.iter().map(|g| g.name).collect();
        let named = |f: Option<&serde_json::Value>, ns: &[&str]| f.and_then(|n| n.as_str()).is_some_and(|n| ns.contains(&n));
        let other_record = |(file, text): &(String, String)| {
            let by_name = group_names.iter().any(|g| {
                *file == format!("{g}.group") || file.strip_suffix(&format!(":{g}.membership")).is_some_and(|u| !names.contains(&u))
            }) || *file == format!("{gid}.group");
            let (group, user) = (file.ends_with(".group"), file.ends_with(".user"));
            if by_name || !(group || user) {
                return by_name;
            }
            let Ok(record) = serde_json::from_str::<serde_json::Value>(text) else { return true };
            let Some(views) = record_views(&record) else { return true };
            let ids = |key: &str| views.iter().filter_map(|v| v.get(key)).map(serde_json::Value::as_u64).collect::<Vec<_>>();
            let mut gids = ids("gid");
            if user && record.get("gid").is_none() {
                gids.extend(ids("uid"));
            }
            let this_gid = gids.iter().any(|g| g.is_none_or(|g| g == u64::from(gid)));
            if group {
                return this_gid || !record.get("groupName").is_some_and(serde_json::Value::is_string) || named(record.get("groupName"), &group_names);
            }
            let other_gid = gids.iter().any(|&g| g != Some(u64::from(gid)));
            let member = views.iter().filter_map(|v| v.get("memberOf")).any(|m| {
                m.as_array().is_none_or(|m| m.iter().any(|g| g.as_str().is_none_or(|g| group_names.contains(&g))))
            });
            let uids = ids("uid");
            let me = named(record.get("userName"), &names) || uids.contains(&Some(u64::from(euid)));
            let other = uids.iter().any(|&u| u != Some(u64::from(euid))) || (uids.is_empty() && !named(record.get("userName"), &names));
            (me && other_gid) || (other && (this_gid || member))
        };
        if userdb.records.iter().any(other_record) {
            return None;
        }
        let unknown = |s: &String| !KNOWN_SERVICES.contains(&s.as_str());
        let serves = |name: &str, ids: &std::ops::RangeInclusive<u32>| userdb.services.iter().any(|s| s == name) && ids.contains(&gid);
        if userdb.services.iter().any(unknown) || serves("io.systemd.DynamicUser", &DYNAMIC_IDS) || serves("io.systemd.Machine", &MACHINE_IDS) {
            return None;
        }
        Some(gid)
    }

    fn record_views(record: &serde_json::Value) -> Option<Vec<&serde_json::Value>> {
        let mut views = vec![record.is_object().then_some(record)?];
        match record.get("perMachine") {
            None => {}
            Some(serde_json::Value::Array(entries)) => views.extend(entries.iter().map(|e| e.is_object().then_some(e)).collect::<Option<Vec<_>>>()?),
            Some(_) => return None,
        }
        match record.get("binding") {
            None => {}
            Some(serde_json::Value::Object(machines)) => views.extend(machines.values().map(|b| b.is_object().then_some(b)).collect::<Option<Vec<_>>>()?),
            Some(_) => return None,
        }
        Some(views)
    }

    fn id_ranges(map: &str) -> Option<Vec<[u64; 3]>> {
        map.lines().map(|line| line.split_whitespace().map(|f| f.parse().ok()).collect::<Option<Vec<u64>>>()?.try_into().ok()).collect()
    }

    pub(super) fn identity(map: Option<&str>) -> bool {
        map.and_then(id_ranges).is_some_and(|ranges| ranges == [[0, 0, u64::from(u32::MAX)]])
    }

    /// Root's group is trusted only in the initial user namespace (identity `gid_map`).
    pub(super) fn strict_in(euid: u32, gid_map: Option<&str>) -> Writers {
        let mut writers = Writers::strict(euid);
        if !identity(gid_map) {
            writers.groups.clear();
        }
        writers
    }

    pub(super) fn unmapped(uid_map: Option<&str>, overflow: Option<&str>, homes: &[PathBuf]) -> Option<Unmapped> {
        let ranges = id_ranges(uid_map?)?;
        if ranges.is_empty() || identity(uid_map) {
            return None;
        }
        let uid: u32 = overflow?.trim().parse().ok()?;
        if ranges.iter().any(|&[inside, _, count]| (inside..inside.saturating_add(count)).contains(&u64::from(uid))) {
            return None;
        }
        let mut above_home: Vec<PathBuf> = Vec::new();
        for home in homes.iter().filter(|h| h.is_absolute()) {
            for dir in home.ancestors().skip(1) {
                if !above_home.iter().any(|d| d == dir) {
                    above_home.push(dir.to_path_buf());
                }
            }
        }
        (!above_home.is_empty()).then_some(Unmapped { uid, above_home })
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::path::{Path, PathBuf};

    use super::linux::*;
    use super::*;

    const PASSWD: &str = "root:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin\n\
        alice:x:1000:1000:Alice:/home/alice:/bin/bash\nbob:x:1001:1001:Bob:/home/bob:/bin/bash\n";
    const GROUP: &str = "root:x:0:\nadm:x:4:syslog,alice\nalice:x:1000:\nbob:x:1001:\nstaff:x:50:alice,bob\n";

    fn private_with(passwd: &str, group: &str, userdb: &[(&str, &str)], services: &[&str]) -> Option<u32> {
        let db = Userdb {
            records: userdb.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect(),
            services: services.iter().map(|s| s.to_string()).collect(),
        };
        private_group(1000, &accounts(passwd).unwrap(), &groups(group).unwrap(), &db)
    }

    fn private(passwd: &str, group: &str, userdb: &[&str]) -> Option<u32> {
        let recs: Vec<_> = userdb.iter().map(|n| (*n, "")).collect();
        private_with(passwd, group, &recs, &[])
    }

    #[test]
    fn private_group_membership_and_passwords() {
        assert_eq!(private(PASSWD, GROUP, &[]), Some(1000));
        assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", "alice:x:1000:alice"), &[]), Some(1000));
        for pw in ["!", "!!", "*", ""] {
            assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", &format!("alice:{pw}:1000:")), &[]), Some(1000));
        }
        let ok_recs = [("bob.group", r#"{"groupName":"bob","gid":1001}"#), ("alice:alice.membership", ""), ("bob:staff.membership", "")];
        assert_eq!(private_with(PASSWD, GROUP, &ok_recs, &[]), Some(1000));

        let rejected: [(String, String, &[&str]); 11] = [
            (PASSWD.into(), GROUP.replace("alice:x:1000:", "alice:x:1000:bob"), &[]),
            (PASSWD.into(), GROUP.replace("alice:x:1000:", "alice:x:1000:alice,bob"), &[]),
            (format!("{PASSWD}carol:x:1002:1000::/home/carol:/bin/sh\n"), GROUP.into(), &[]),
            (PASSWD.into(), format!("{GROUP}shared:x:1000:bob\n"), &[]),
            (PASSWD.into(), GROUP.replace("alice:x:1000:", "alice:$6$salt$hash:1000:"), &[]),
            (PASSWD.into(), "root:x:0:\n".into(), &[]),
            ("root:x:0:0:root:/root:/bin/bash\n".into(), GROUP.into(), &[]),
            (PASSWD.replace(":1000:1000:", ":1000:50:"), GROUP.into(), &[]),
            (PASSWD.into(), GROUP.into(), &["alice.group"]),
            (PASSWD.into(), GROUP.into(), &["1000.group"]),
            (PASSWD.into(), GROUP.into(), &["bob:alice.membership"]),
        ];
        for (p, g, recs) in rejected {
            assert_eq!(private(&p, &g, recs), None);
        }
        assert_eq!(private_group(0, &accounts(PASSWD).unwrap(), &groups(GROUP).unwrap(), &Userdb::default()), None);
    }

    #[test]
    fn userdb_records_and_services_can_make_the_group_shared() {
        let check = |recs: &[(&str, &str)], svcs: &[&str]| private_with(PASSWD, GROUP, recs, svcs);
        let fine = [
            ("carol.user", r#"{"userName":"carol","uid":1002,"gid":1002,"memberOf":["staff"]}"#),
            ("1002.user", r#"{"userName":"carol","uid":1002}"#),
            ("alice.user", r#"{"userName":"alice","uid":1000,"gid":1000,"memberOf":["alice"]}"#),
            ("carol.group", r#"{"groupName":"carol","gid":1002}"#),
            ("1000.user", r#"{"userName":"alias","uid":1000}"#),
            ("carol.user", r#"{"userName":"carol","gid":1002,"perMachine":[{"matchHostname":"x","memberOf":["staff"]}],"binding":{"m":{"gid":1002}}}"#),
            ("alice.user", r#"{"userName":"alice","binding":{"m":{"gid":1000}}}"#),
            ("carol.group", r#"{"groupName":"carol","perMachine":[{"matchHostname":"x","gid":1002}]}"#),
        ];
        let known = ["io.systemd.Multiplexer", "io.systemd.NameServiceSwitch", "io.systemd.DropIn", "io.systemd.DynamicUser", "io.systemd.Machine"];
        assert_eq!(check(&fine, &known), Some(1000));
        for rec in [
            ("carol.user", r#"{"userName":"carol","uid":1002,"gid":1000}"#),
            ("carol.user", r#"{"userName":"carol","uid":1002,"memberOf":["staff","alice"]}"#),
            ("carol.user", r#"{"userName":"carol","memberOf":"alice"}"#),
            ("1002.user", r#"{"uid":1002,"gid":1000}"#),
            ("alice.user", r#"{"userName":"alice","gid":50}"#),
            ("1000.user", r#"{"userName":"alias","uid":1000,"gid":50}"#),
            ("alice.user", r#"{"userName":"alice","uid":1001}"#),
            ("shared.group", r#"{"groupName":"shared","gid":1000}"#),
            ("other.group", r#"{"gid":1003}"#),
            ("carol.user", "not json"),
            ("carol.user", r#"{"userName":"carol","perMachine":[{"matchHostname":"x","gid":1000}]}"#),
            ("carol.user", r#"{"userName":"carol","perMachine":[{"matchHostname":"x","memberOf":["alice"]}]}"#),
            ("carol.user", r#"{"userName":"carol","binding":{"m":{"gid":1000}}}"#),
            ("carol.user", r#"{"userName":"carol","uid":1002,"perMachine":[{"matchHostname":"x","uid":1000}]}"#),
            ("alice.user", r#"{"userName":"alice","gid":1000,"binding":{"m":{"gid":50}}}"#),
            ("other.group", r#"{"groupName":"other","gid":1003,"perMachine":[{"matchHostname":"x","gid":1000}]}"#),
            ("other.group", r#"{"groupName":"other","binding":{"m":{"gid":1000}}}"#),
            ("carol.user", r#"{"userName":"carol","gid":"1000"}"#),
            ("carol.user", r#"{"userName":"carol","perMachine":{"gid":1000}}"#),
            ("carol.user", r#"{"userName":"carol","binding":[{"gid":1000}]}"#),
            ("carol.user", r#"[{"userName":"carol","gid":1000}]"#),
        ] {
            assert_eq!(check(&[rec], &[]), None, "{rec:?}");
        }
        let (p, g) = (PASSWD.replace("alice:x:1000:1000:", "alice:x:1000:1005:"), GROUP.replace("alice:x:1000:", "alice:x:1005:"));
        assert_eq!(private_with(&p, &g, &[("erin.user", r#"{"userName":"erin","uid":1006}"#)], &[]), Some(1005));
        assert_eq!(private_with(&p, &g, &[("erin.user", r#"{"userName":"erin","uid":1005}"#)], &[]), None);
        assert_eq!(private_with(&p, &g, &[("erin.user", r#"{"userName":"erin","uid":1005,"gid":1006}"#)], &[]), Some(1005));
        assert_eq!(check(&[], &["io.systemd.Home"]), None);
        let with_gid = |gid: u32, svc: &str| {
            let p = PASSWD.replace("alice:x:1000:1000:", &format!("alice:x:1000:{gid}:"));
            let g = GROUP.replace("alice:x:1000:", &format!("alice:x:{gid}:"));
            private_with(&p, &g, &[], &[svc])
        };
        assert_eq!((with_gid(61183, "io.systemd.DynamicUser"), with_gid(61184, "io.systemd.DynamicUser"), with_gid(65519, "io.systemd.DynamicUser")), (Some(61183), None, None));
        assert_eq!((with_gid(65535, "io.systemd.Machine"), with_gid(65536, "io.systemd.Machine"), with_gid(1 << 30, "io.systemd.Machine")), (Some(65535), None, None));
    }

    #[test]
    fn nsswitch_and_account_parsing() {
        assert_eq!(accounts(&format!("{PASSWD}+::::::\n")), None);
        assert_eq!(groups(&format!("{GROUP}+:::\n")), None);
        assert_eq!(accounts("alice:x:1000\n"), None);
        assert_eq!(groups("alice:x:nan:\n"), None);
        let etc = |db: &str| PathBuf::from("/etc").join(db);
        let src = |text: Option<&str>, db: &str| sources(text, db, false);
        for (text, db, expect) in [
            (Some("passwd: files systemd\ngroup: files systemd\n"), "group", Some((vec![etc("group")], true))),
            (Some("# local\npasswd:\tcompat\n"), "passwd", Some((vec![etc("passwd")], false))),
            (Some("group: files [SUCCESS=merge] altfiles systemd\n"), "group", Some((vec![etc("group"), PathBuf::from("/usr/lib/group")], true))),
            (Some("group: files[NOTFOUND=return]systemd\n"), "group", Some((vec![etc("group")], true))),
            (None, "passwd", Some((vec![etc("passwd")], false))),
            (Some("hosts: files dns\n"), "passwd", Some((vec![etc("passwd")], false))),
            (Some("groups files sss\nhosts files\n\tgroup :files\n"), "group", Some((vec![etc("group")], false))),
        ] {
            assert_eq!(src(text, db), expect, "{text:?}");
        }
        for bad in [
            "group: files # systemd\n", "group: files [NOTFOUND=return]sss\n", "group: files [NOTFOUND=return\n",
            "group: files ] systemd\n", "group: files [[x]] systemd\n", "group: sss files systemd\n", "group: files ldap\n",
            "group: files\ngroup: sss\n", "group: files\ngroup: files\n", "group: files\nGroup: sss\n",
            "group files\n", "group:: files\n", "group: files:sss\n",
        ] {
            assert_eq!(src(Some(bad), "group"), None, "{bad:?}");
        }
        assert_eq!(group_sources(Some("group: files\ninitgroups: files systemd\n"), false), Some((vec![etc("group")], true)));
        assert_eq!(group_sources(Some("group: files\ninitgroups: altfiles\n"), false), Some((vec![etc("group"), PathBuf::from("/usr/lib/group")], false)));
        assert_eq!(group_sources(None, false), Some((vec![etc("group")], false)));
        for bad in ["files sss", "ldap", "files [NOTFOUND=return] winbind", "files\ninitgroups: files"] {
            assert_eq!(group_sources(Some(&format!("group: files\ninitgroups: {bad}\n")), false), None, "{bad}");
        }
        assert_eq!(group_sources(Some("group: files\ninitgroups files\n"), false), None);
    }

    struct Ubuntu(crate::private_tmp::PrivateDir);

    impl Ubuntu {
        fn new() -> Ubuntu {
            let u = Ubuntu(crate::private_tmp::PrivateDir::new("trust-ubuntu").unwrap());
            for dir in ["etc/sssd/conf.d", "var/lib/sss/mc", "var/lib/sss/pipes/private"] {
                std::fs::create_dir_all(u.path(dir)).unwrap();
            }
            u.write("proc/self/uid_map", "         0          0 4294967295\n");
            u.write("proc/self/gid_map", "         0          0 4294967295\n");
            u.write("run/systemd/userdb/io.systemd.DynamicUser", "");
            u.nsswitch("files systemd sss");
            u.write("etc/passwd", "root:x:0:0:root:/root:/bin/bash\nalice:x:1000:1000:Alice,,,:/home/alice:/bin/bash\n");
            u.write("etc/group", "root:x:0:\nadm:x:4:syslog,alice\nusers:x:100:alice\nalice:x:1000:\n");
            u
        }
        fn path(&self, p: &str) -> PathBuf { self.0.path().join(p) }
        fn write(&self, p: &str, text: &str) {
            let path = self.path(p);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        fn append(&self, p: &str, text: &str) { self.write(p, &(std::fs::read_to_string(self.path(p)).unwrap() + text)); }
        fn nsswitch(&self, s: &str) { self.write("etc/nsswitch.conf", &format!("passwd: {s}\ngroup: {s}\nshadow: {s}\nhosts: files dns\n")); }
        fn others_can_write(&self, mode: u32, gid: u32) -> bool { writers_in(self.0.path(), 1000).others_can_write(mode, gid) }
    }

    #[test]
    fn ubuntu_desktop_and_untrusted_overrides() {
        let u = Ubuntu::new();
        assert_eq!(writers_in(u.0.path(), 1000), Writers { euid: 1000, groups: vec![0, 1000], unmapped: None });
        assert!(!u.others_can_write(0o775, 1000) && u.others_can_write(0o777, 1000) && u.others_can_write(0o775, 100));
        u.nsswitch("files systemd");
        for d in ["etc/sssd", "var/lib/sss"] { std::fs::remove_dir_all(u.path(d)).unwrap(); }
        assert!(!u.others_can_write(0o775, 1000));

        let refused = |what: &str, change: &dyn Fn(&Ubuntu)| {
            let u = Ubuntu::new();
            change(&u);
            assert!(u.others_can_write(0o775, 1000) && !u.others_can_write(0o755, 1000), "{what}");
        };
        refused("member", &|u| u.write("etc/group", "root:x:0:\nalice:x:1000:alice,other\n"));
        refused("shared primary", &|u| u.append("etc/passwd", "bob:x:1001:1000::/home/bob:/bin/sh\n"));
        refused("missing group", &|u| std::fs::remove_file(u.path("etc/group")).unwrap());
        refused("nis+", &|u| u.append("etc/passwd", "+::::::\n"));
        refused("non-utf8", &|u| std::fs::write(u.path("etc/group"), b"alice:x:1000:\n\xff").unwrap());
        refused("unreadable nsswitch", &|u| { std::fs::remove_file(u.path("etc/nsswitch.conf")).unwrap(); std::fs::create_dir(u.path("etc/nsswitch.conf")).unwrap(); });
        refused("ldap", &|u| u.nsswitch("files systemd sss ldap"));
        refused("userns", &|u| u.write("proc/self/gid_map", "0 1000 1\n"));
        refused("homed", &|u| u.write("run/systemd/userdb/io.systemd.Home", ""));
        for dir in ["etc/userdb", "run/systemd/userdb"] {
            refused(dir, &|u| { let _ = std::fs::remove_dir_all(u.path(dir)); std::os::unix::fs::symlink("gone", u.path(dir)).unwrap(); });
        }
    }

    #[test]
    fn sssd_detection_and_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let u = Ubuntu::new();
        assert!(sssd_unused(u.0.path()));
        std::fs::remove_dir(u.path("etc/sssd/conf.d")).unwrap();
        std::fs::remove_dir(u.path("etc/sssd")).unwrap();
        assert!(sssd_unused(u.0.path()));

        let in_use = |what: &str, change: &dyn Fn(&Ubuntu)| {
            let u = Ubuntu::new();
            change(&u);
            assert!(!sssd_unused(u.0.path()) && u.others_can_write(0o775, 1000), "{what}");
            u.nsswitch("files systemd");
            assert!(!u.others_can_write(0o775, 1000), "{what}");
        };
        in_use("conf", &|u| u.write("etc/sssd/sssd.conf", "[sssd]\n"));
        in_use("broken link conf", &|u| std::os::unix::fs::symlink("gone", u.path("etc/sssd/sssd.conf")).unwrap());
        in_use("drop-in", &|u| u.write("etc/sssd/conf.d/a.conf", "[domain/a]\n"));
        in_use("socket", &|u| u.write("var/lib/sss/pipes/nss", ""));
        in_use("cache", &|u| u.write("var/lib/sss/mc/initgroups", ""));
        in_use("no pipes dir", &|u| std::fs::remove_dir_all(u.path("var/lib/sss/pipes")).unwrap());
        in_use("mc file", &|u| { std::fs::remove_dir_all(u.path("var/lib/sss/mc")).unwrap(); u.write("var/lib/sss/mc", ""); });
        for dir in ["etc/sssd", "var/lib/sss/mc"] {
            in_use(dir, &|u| { std::fs::remove_dir_all(u.path(dir)).unwrap(); std::os::unix::fs::symlink("gone", u.path(dir)).unwrap(); });
            in_use(dir, &|u| { std::fs::rename(u.path(dir), u.path("moved")).unwrap(); std::os::unix::fs::symlink(u.path("moved"), u.path(dir)).unwrap(); });
        }
        u.write("etc/nsswitch.conf", "passwd: files\ngroup: files\ninitgroups: files sss\n");
        assert!(!u.others_can_write(0o775, 1000));
        u.write("etc/sssd/sssd.conf", "[sssd]\n");
        assert!(u.others_can_write(0o775, 1000));

        // SAFETY: `geteuid` has no preconditions and cannot fail.
        if unsafe { libc::geteuid() } != 0 {
            for dir in ["etc/sssd", "etc/sssd/conf.d", "var/lib/sss", "var/lib/sss/pipes", "var/lib/sss/mc"] {
                let u = Ubuntu::new();
                let chmod = |m| std::fs::set_permissions(u.path(dir), std::fs::Permissions::from_mode(m)).unwrap();
                chmod(0o000);
                let ok = std::fs::read_dir(u.path(dir)).is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied)
                    && !sssd_unused(u.0.path()) && u.others_can_write(0o775, 1000);
                chmod(0o755);
                assert!(ok && sssd_unused(u.0.path()), "{dir}");
            }
        }
    }

    #[test]
    fn user_namespace_maps_and_unmapped_owners() {
        let init = Some("         0          0 4294967295\n");
        assert!(identity(init) && strict_in(1000, init).groups == [0]);
        for map in [Some("0 1000 1\n"), Some("0 0 1\n"), Some("1001 0 1\n"), Some("0 0 65536\n"), Some("0 0 4294967294\n"), Some("0 0\n"), Some(""), None] {
            let w = strict_in(1000, map);
            assert!(!identity(map) && w.groups.is_empty() && w.others_can_write(0o775, 0), "{map:?}");
        }
        let homes = [PathBuf::from("/home/alice"), PathBuf::from("/var/home/alice")];
        let sandbox = unmapped(Some("1000 1000 1\n"), Some("65534\n"), &homes).unwrap();
        assert_eq!(sandbox, Unmapped { uid: 65534, above_home: ["/home", "/", "/var/home", "/var"].into_iter().map(PathBuf::from).collect() });
        let rel = [PathBuf::from("rel")];
        let bad_unmapped: [(Option<&str>, Option<&str>, &[PathBuf]); 5] = [
            (init, Some("65534"), &homes),
            (Some("0 1000 1\n1 100000 65536\n"), Some("65534"), &homes),
            (None, Some("65534"), &homes),
            (Some("1000 1000 1\n"), None, &homes),
            (Some("1000 1000 1\n"), Some("65534"), &rel),
        ];
        for (m, ov, h) in bad_unmapped {
            assert_eq!(unmapped(m, ov, h), None);
        }
        let w = Writers { euid: 1000, groups: vec![0, 1000], unmapped: Some(sandbox) };
        for d in ["/", "/home", "/var", "/var/home"] { assert!(w.owner(Path::new(d), 65534)); }
        for p in ["/home/alice", "/home/alice/.forge", "/home/bob", "/tmp"] { assert!(!w.owner(Path::new(p), 65534)); }
        assert!(!w.owner(Path::new("/home"), 1001) && w.owner(Path::new("/anywhere"), 0) && w.owner(Path::new("/anywhere"), 1000));
    }

    const NSSWITCH: &str = "FORGE_TRUST_TEST_NSSWITCH";
    const GID_MAP: &str = "FORGE_TRUST_TEST_GID_MAP";

    #[test]
    fn a_user_namespace_trusts_no_group_not_even_the_one_numbered_zero() {
        use std::process::{Command, Stdio};
        const NAME: &str = "trust::tests::a_user_namespace_trusts_no_group_not_even_the_one_numbered_zero";
        if let Ok(expected) = std::env::var(GID_MAP) {
            let gid_map = std::fs::read_to_string("/proc/self/gid_map").unwrap();
            assert_eq!(gid_map.split_whitespace().collect::<Vec<_>>().join(" "), expected, "{gid_map:?}");
            if let Some(fake) = std::env::var_os(NSSWITCH) {
                let source = std::ffi::CString::new(fake.into_encoded_bytes()).unwrap();
                let target = c"/etc/nsswitch.conf";
                // SAFETY: both are NUL-terminated paths that outlive the call; a
                // bind mount takes no file system type or data.
                if unsafe { libc::mount(source.as_ptr(), target.as_ptr(), std::ptr::null(), libc::MS_BIND, std::ptr::null()) } == 0 {
                    assert_eq!(sources(Some(&std::fs::read_to_string("/etc/nsswitch.conf").unwrap()), "group", false), None);
                }
            }
            let w = Writers::current();
            assert!(w.groups.is_empty() && !w.group(0), "{gid_map:?}: {w:?}");
            return;
        }
        // SAFETY: `getegid` has no preconditions and cannot fail.
        let first = format!("0 {} 1", unsafe { libc::getegid() });
        let sss = Some("passwd: files sss\ngroup: files sss\n");
        for (unshare, gid_map, nsswitch) in [
            (&["unshare", "-Ur", "--"][..], first.as_str(), None),
            (&["unshare", "-Ur", "--", "unshare", "-Ur", "--"][..], "0 0 1", None),
            (&["unshare", "-Ur", "-m", "--"][..], first.as_str(), sss),
            (&["unshare", "-Ur", "--", "unshare", "-Ur", "-m", "--"][..], "0 0 1", sss),
        ] {
            if !Command::new(unshare[0]).args(&unshare[1..]).arg("true").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success()) {
                continue;
            }
            let dir = crate::private_tmp::PrivateDir::new("trust-nsswitch").unwrap();
            let mut child = Command::new(unshare[0]);
            child.args(&unshare[1..]).arg(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture", "--test-threads=1"]).env(GID_MAP, gid_map).env_remove(NSSWITCH);
            if let Some(text) = nsswitch {
                let fake = dir.path().join("nsswitch.conf");
                std::fs::write(&fake, text).unwrap();
                child.env(NSSWITCH, &fake);
            }
            let out = child.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
        }
    }
}

#[cfg(test)]
mod writers_tests {
    use super::*;

    #[test]
    fn only_trusted_groups_may_write() {
        let w = Writers { euid: 1000, groups: vec![0, 1000], unmapped: None };
        assert!(!w.others_can_write(0o755, 50) && !w.others_can_write(0o2775, 1000) && !w.others_can_write(0o664, 0));
        assert!(w.others_can_write(0o775, 50) && w.others_can_write(0o620, 4) && w.others_can_write(0o777, 1000) && w.others_can_write(0o702, 0));
        let s = Writers::strict(1000);
        assert!(!s.others_can_write(0o775, 0) && !s.others_can_write(0o664, 0) && s.others_can_write(0o775, 1000) && s.others_can_write(0o775, 20));
    }
}
