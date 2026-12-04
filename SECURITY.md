# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub's
[private vulnerability reporting](https://github.com/0xtlt/forge/security/advisories/new)
("Report a vulnerability" on the repository's **Security** tab). Include:

- the affected component (`forge` CLI, `rustc_codegen_forge` plugin, a backend crate),
- the Forge commit or version and the host / target triple,
- steps or a minimal input that reproduces it, and the impact you expect.

You should get an acknowledgement within 7 days. Fixes are released on
`main` and credited in the advisory unless you prefer to stay anonymous.

## Supported versions

Forge has no stable release line yet: only the latest `main` receives
security fixes.

## Scope

In scope: miscompilations that break memory safety of safe Rust, the
`forge` tool's handling of untrusted inputs (crate sources, `Cargo.toml`,
registry and git data, advisory databases, archives), its local cache
(`~/.forge`, the build store) and temporary files, and the loading of the
codegen plugin.

Out of scope: code you explicitly ask Forge to run (build scripts,
proc-macros, `forge watch -s` commands, tests), and anything requiring an
already compromised user account.
