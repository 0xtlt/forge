use super::*;

#[test]
fn zig_allocator_profiles() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &manifest.replace("[modules.dsp]", "[modules.dsp]\nzig_allocator=true"),
    );
    p.put("api.forge", "fn exercise()->u32");
    p.put("lib.zig", include_str!("allocator.zig"));
    p.put(
        "forge_alloc.h",
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/", env!("FORGE_SOURCE_ROOT"), "/crates/forge-allocator-abi/include/forge_alloc.h")),
    );
    p.put(
        "app.c",
        r#"
#include "forge_alloc.h"
#include <pthread.h>
#include <stdio.h>
int check_domain(void *d) { return d == fa_v1_default_domain(); }
struct block { fa_domain *domain; unsigned char *p; size_t len, align; };
static void *release(void *arg) {
    struct block *b = arg;
    fa_v1_free_sized(b->domain, b->p, b->len, b->align);
    fa_v1_collect_thread(b->domain, 1);
    return NULL;
}
int release_on_thread(void *d, unsigned char *p, size_t len, size_t align) {
    struct block b = {d, p, len, align};
    pthread_t thread;
    return p[len-1] == 42 && fa_v1_entropy_quality(d) != FA_ENTROPY_UNINITIALIZED
        && !pthread_create(&thread, NULL, release, &b) && !pthread_join(thread, NULL);
}
int main(void) {
    printf("%llu\n", (unsigned long long)fa_v1_layout_id());
    return dsp_exercise();
}
"#,
    );
    p.fail(&["build"], "zig_allocator requires --allocator");
    for (profile, layout) in [
        ("forge", forge_allocator_core::LAYOUT_ID_FAST),
        ("forge-hardened", forge_allocator_core::LAYOUT_ID_HARDENED),
    ] {
        for args in [
            &["run", "--allocator", profile][..],
            &["run", "--release", "--allocator", profile],
        ] {
            let run = p.ok(args);
            assert_eq!(text(&run.stdout).trim(), layout.to_string());
        }
    }
}
