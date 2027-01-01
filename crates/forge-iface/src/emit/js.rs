//! Synchronous Node-API clients. Both JavaScript and TypeScript load the
//! same addon. The C import facade owns physical lowering and validation.
use super::*;

// The common identifier grammar already rejects most language keywords.
fn reserved(name: &str) -> bool {
    matches!(
        name,
        "arguments"
            | "debugger"
            | "eval"
            | "extends"
            | "finally"
            | "function"
            | "implements"
            | "import"
            | "instanceof"
            | "interface"
            | "package"
            | "with"
    )
}

pub fn validate_js_bindings(imports: &[&Interface]) -> Result<(), String> {
    for i in imports {
        i.validate_script_contract()?;
        for name in i.contract.types.keys().chain(i.contract.functions.keys()) {
            if reserved(name)
                || name == "globalThis"
                || (i.contract.types.contains_key(name)
                    && matches!(
                        name.as_str(),
                        "bigint" | "boolean" | "number" | "string" | "symbol" | "object" | "never" | "unknown" | "any"
                    ))
            {
                return Err(format!(
                    "{}: reserved JavaScript or TypeScript binding {name}",
                    i.module()
                ));
            }
        }
    }
    Ok(())
}

fn array(i: &Interface, t: &str) -> (&'static str, &'static str) {
    match t {
        "bool" | "u8" => ("Uint8Array", "napi_uint8_array"),
        "i8" => ("Int8Array", "napi_int8_array"),
        "u16" => ("Uint16Array", "napi_uint16_array"),
        "i16" => ("Int16Array", "napi_int16_array"),
        "u32" => ("Uint32Array", "napi_uint32_array"),
        "i32" => ("Int32Array", "napi_int32_array"),
        "u64" => ("BigUint64Array", "napi_biguint64_array"),
        "i64" => ("BigInt64Array", "napi_bigint64_array"),
        "usize" => array(i, if i.target.pointer_bits == 64 { "u64" } else { "u32" }),
        "isize" => array(i, if i.target.pointer_bits == 64 { "i64" } else { "i32" }),
        "f32" => ("Float32Array", "napi_float32_array"),
        "f64" => ("Float64Array", "napi_float64_array"),
        _ if i.cases(t).is_some() => array(i, "u32"),
        _ => unreachable!("aggregate slices use arrays of objects"),
    }
}

fn ts(t: &str) -> String {
    match t {
        "unit" => "void".into(),
        "bool" => "boolean".into(),
        "i64" | "u64" | "isize" | "usize" => "bigint".into(),
        _ if scalar(t) => "number".into(),
        _ => local(t),
    }
}

fn parameter(i: &Interface, t: &Type) -> String {
    match t {
        Type::StrView => "string".into(),
        Type::Value(n) => ts(n),
        _ => {
            let elt = t.view().unwrap();
            if i.contract.record(elt) {
                format!("readonly {}[]", ts(elt))
            } else {
                let name = array(i, elt).0;
                if i.contract.types.contains_key(name) {
                    format!("globalThis.{name}")
                } else {
                    name.into()
                }
            }
        }
    }
}

fn constants(name: &str, cases: &[(u32, &str)], js: &mut String, d: &mut String) {
    writeln!(js, "export const {name} = globalThis.Object.freeze({{").unwrap();
    writeln!(d, "export declare const {name}: {{").unwrap();
    for (tag, case) in cases {
        writeln!(js, "  {case}: {tag},").unwrap();
        writeln!(d, "  readonly {case}: {tag};").unwrap();
    }
    js.push_str("});\n");
    d.push_str("};\n");
}

fn facade(i: &Interface, image: &str) -> (String, String) {
    let mut js = format!(
        "import * as _module from 'node:module';\n\
         const _native = _module.createRequire(import.meta.url)('../{image}').{};\n",
        i.module()
    );
    let mut d = String::new();
    for (n, def) in &i.contract.types {
        let name = local(n);
        match def {
            Definition::Enum(cases) => {
                constants(
                    &name,
                    &cases.iter().map(|(v, k)| (*v, k.as_str())).collect::<Vec<_>>(),
                    &mut js,
                    &mut d,
                );
                writeln!(d, "export type {name} = typeof {name}[keyof typeof {name}];").unwrap();
                if i.lowered.values().any(|l| l.error.as_ref() == Some(n)) {
                    writeln!(
                        js,
                        "export class {name}Error extends globalThis.Error {{
  constructor(code) {{
    super('{name} error ' + code);
    this.name = '{name}Error';
    this.code = code;
  }}
}}"
                    )
                    .unwrap();
                    writeln!(
                        d,
                        "export declare class {name}Error extends globalThis.Error {{
  constructor(code: {name});
  readonly code: {name};
}}"
                    )
                    .unwrap();
                }
            }
            Definition::Variant(cases) => {
                constants(
                    &name,
                    &cases.iter().map(|(v, k)| (*v, k.name.as_str())).collect::<Vec<_>>(),
                    &mut js,
                    &mut d,
                );
                let choices = cases
                    .iter()
                    .map(|(tag, case)| {
                        let field = case
                            .payload
                            .as_ref()
                            .map(|p| format!("; payload: {}", ts(p.pod().unwrap())))
                            .unwrap_or_default();
                        format!("{{ tag: {tag}{field} }}")
                    })
                    .collect::<Vec<_>>()
                    .join(" | ");
                writeln!(d, "export type {name} = {choices};").unwrap();
            }
            Definition::Record(fields) => {
                writeln!(d, "export interface {name} {{").unwrap();
                for f in fields {
                    writeln!(d, "  {}: {};", f.name, ts(f.ty.pod().unwrap())).unwrap();
                }
                d.push_str("}\n");
            }
            Definition::Resource => unreachable!(),
        }
    }
    for (name, f) in &i.contract.functions {
        let l = &i.lowered[name];
        let args = join(f.params.iter().map(|p| {
            let prefix = if reserved(&p.name) { "_" } else { "" };
            format!("{prefix}{}: {}", p.name, parameter(i, &p.ty))
        }));
        let nullable = if l.optional { " | null" } else { "" };
        if let Some(err) = &l.error {
            writeln!(
                js,
                "export function {name}(...args) {{
  const value = _native.{name}(...args);
  if (globalThis.Array.isArray(value)) throw new {err}Error(value[0]);
  return value;
}}"
            )
            .unwrap();
            writeln!(d, "/** @throws {{{err}Error}} */").unwrap();
        } else {
            writeln!(js, "export const {name} = _native.{name};").unwrap();
        }
        writeln!(d, "export declare function {name}({args}): {}{nullable};", ts(&l.value)).unwrap();
    }
    (js, d)
}

/// Emit both declaration extensions so explicit .mjs imports also resolve
/// in TypeScript's NodeNext mode, without package installation.
pub fn js_bindings(imports: &[&Interface], image: &str) -> Result<BTreeMap<String, String>, String> {
    if !image.strip_suffix(".node").is_some_and(module_name) {
        return Err("invalid Hub addon name".into());
    }
    validate_js_bindings(imports)?;
    let mut files = BTreeMap::new();
    for i in imports {
        let (js, d) = facade(i, image);
        let module = i.module();
        files.insert(format!("{module}.mjs"), js);
        files.insert(format!("{module}.d.ts"), d.clone());
        files.insert(format!("{module}.d.mts"), d);
    }
    Ok(files)
}

// Imported nominal types can appear in more than one facade. Give each
// converter a module-qualified identity independent of its C typedef.
fn suffix(i: &Interface, t: &str) -> String {
    if scalar(t) {
        t.into()
    } else {
        format!("{}_{}_{}", i.module().len(), i.module(), local(t))
    }
}

fn converters(i: &Interface, s: &mut String) {
    for n in i.contract.types.keys() {
        let ty = c::ty(i, n);
        let id = suffix(i, n);
        writeln!(
            s,
            "static bool fh1_js_read_{id}(napi_env, napi_value, {ty} *);
static bool fh1_js_write_{id}(napi_env, {ty}, napi_value *);"
        )
        .unwrap();
    }
    for (n, def) in &i.contract.types {
        let ty = c::ty(i, n);
        let id = suffix(i, n);
        let mut read = format!("static bool fh1_js_read_{id}(napi_env env, napi_value v, {ty} *out) {{\n");
        let mut write = format!("static bool fh1_js_write_{id}(napi_env env, {ty} v, napi_value *out) {{\n");
        if let Definition::Enum(cases) = def {
            writeln!(s, "static bool fh1_js_valid_{id}(uint32_t v) {{\n    switch (v) {{").unwrap();
            for tag in cases.keys() {
                writeln!(s, "    case {tag}: return true;").unwrap();
            }
            s.push_str("    default: return false;\n    }\n}\n");
            writeln!(
                read,
                "    return fh1_js_read_u32(env, v, out) && fh1_js_valid_{id}(*out);"
            )
            .unwrap();
            write.push_str("    return fh1_js_write_u32(env, v, out);\n");
        } else {
            read.push_str("    napi_value field;\n    if (!fh1_js_object(env, v)) return false;\n");
            write.push_str("    napi_value field;\n    if (napi_create_object(env, out)) return false;\n");
            let mut field = |key: &str, t: &str, path: &str| {
                let x = suffix(i, t);
                writeln!(
                    read,
                    "    if (napi_get_named_property(env, v, \"{key}\", &field) ||
        !fh1_js_read_{x}(env, field, &out->{path})) return false;"
                )
                .unwrap();
                writeln!(
                    write,
                    "    if (!fh1_js_write_{x}(env, v.{path}, &field) ||
        napi_set_named_property(env, *out, \"{key}\", field)) return false;"
                )
                .unwrap();
            };
            match def {
                Definition::Record(fields) => {
                    for f in fields {
                        field(&f.name, f.ty.pod().unwrap(), &f.name);
                    }
                }
                Definition::Variant(cases) => {
                    field("tag", "u32", "tag");
                    read.push_str("    switch (out->tag) {\n");
                    write.push_str("    switch (v.tag) {\n");
                    for (tag, case) in cases {
                        writeln!(read, "    case {tag}:").unwrap();
                        writeln!(write, "    case {tag}:").unwrap();
                        if let Some(t) = &case.payload {
                            let path = &case.name;
                            let x = suffix(i, t.pod().unwrap());
                            writeln!(
                                read,
                                "        return !napi_get_named_property(env, v, \"payload\", &field) &&
               fh1_js_read_{x}(env, field, &out->payload.{path});"
                            )
                            .unwrap();
                            writeln!(
                                write,
                                "        return fh1_js_write_{x}(env, v.payload.{path}, &field) &&
               !napi_set_named_property(env, *out, \"payload\", field);"
                            )
                            .unwrap();
                        } else {
                            read.push_str("        return true;\n");
                            write.push_str("        return true;\n");
                        }
                    }
                    read.push_str("    default: return false;\n    }\n");
                    write.push_str("    default: return false;\n    }\n");
                }
                _ => unreachable!(),
            }
            if matches!(def, Definition::Record(_)) {
                read.push_str("    return true;\n");
                write.push_str("    return true;\n");
            }
        }
        writeln!(s, "{read}}}\n{write}}}").unwrap();
    }
}

fn view(i: &Interface, t: &Type, j: usize, s: &mut String) {
    let elt = t.view().unwrap();
    let ty = c::ty(i, elt);
    let id = suffix(i, elt);
    if *t == Type::StrView {
        writeln!(s, "    if (!fh1_js_str(env, args[{j}], &a{j}, &n{j})) goto done;").unwrap();
    } else if i.contract.record(elt) {
        // Release each element's handles so they do not grow with the array.
        // Close the scope before leaving the loop on a failure too.
        writeln!(
            s,
            "    {{
        bool array;
        uint32_t count;
        if (napi_is_array(env, args[{j}], &array) || !array ||
            napi_get_array_length(env, args[{j}], &count) || count > PTRDIFF_MAX / sizeof({ty})) goto done;
        n{j} = count;
        if (count && !(a{j} = calloc(count, sizeof({ty})))) goto done;
        for (uint32_t k = 0; k < count; ++k) {{
            napi_handle_scope scope;
            napi_value item;
            if (napi_open_handle_scope(env, &scope)) goto done;
            bool valid = !napi_get_element(env, args[{j}], k, &item) &&
                         fh1_js_read_{id}(env, item, &(({ty} *)a{j})[k]);
            if (napi_close_handle_scope(env, scope) || !valid) goto done;
        }}
    }}"
        )
        .unwrap();
    } else {
        let kind = array(i, elt).1;
        writeln!(
            s,
            "    if (!fh1_js_slice(env, args[{j}], {kind}, sizeof({ty}), &a{j}, &n{j})) goto done;"
        )
        .unwrap();
        if elt == "bool" {
            writeln!(
                s,
                "    for (size_t k = 0; k < n{j}; ++k) if (((uint8_t *)a{j})[k] > 1) goto done;"
            )
            .unwrap();
        } else if matches!(elt, "f32" | "f64") {
            writeln!(
                s,
                "    for (size_t k = 0; k < n{j}; ++k) if (!isfinite((({ty} *)a{j})[k])) goto done;"
            )
            .unwrap();
        } else if i.cases(elt).is_some() {
            writeln!(
                s,
                "    for (size_t k = 0; k < n{j}; ++k) if (!fh1_js_valid_{id}((({ty} *)a{j})[k])) goto done;"
            )
            .unwrap();
        }
    }
}

fn callback(i: &Interface, name: &str, f: &Function, s: &mut String) {
    let id = suffix(i, name);
    let module = i.module();
    let mut call = vec![];
    let mut read = String::new();
    let mut cleanup = String::new();
    let argc = f.params.len();
    writeln!(
        s,
        "static napi_value fh1_js_call_{id}(napi_env env, napi_callback_info info) {{
    napi_value args[{argc} + 1], result;
    size_t count = {argc} + 1;
    const char *why = \"{module}.{name}: expected {argc} arguments\";
    bool ok = false;"
    )
    .unwrap();
    for (j, p) in f.params.iter().enumerate() {
        writeln!(
            read,
            "    why = \"{module}.{name}: expected {} for {}\";",
            parameter(i, &p.ty),
            p.name
        )
        .unwrap();
        call.push(format!("a{j}"));
        if let Type::Value(ty) = &p.ty {
            writeln!(s, "    {} a{j} = {{0}};", c::ty(i, ty)).unwrap();
            writeln!(
                read,
                "    if (!fh1_js_read_{}(env, args[{j}], &a{j})) goto done;",
                suffix(i, ty)
            )
            .unwrap();
        } else {
            writeln!(s, "    void *a{j} = NULL;\n    size_t n{j} = 0;").unwrap();
            writeln!(cleanup, "    free(a{j});").unwrap();
            call.push(format!("n{j}"));
            view(i, &p.ty, j, &mut read);
        }
    }
    writeln!(
        s,
        "    if (napi_get_cb_info(env, info, &count, args, NULL, NULL) || count != {argc}) goto done;
{read}    why = \"{module}.{name}: cannot encode result\";"
    )
    .unwrap();
    let l = &i.lowered[name];
    let ty = c::ty(i, &l.value);
    if l.presence() {
        s.push_str("    uint8_t present;\n");
        call.push("&present".into());
    }
    if l.status() && l.out {
        writeln!(s, "    {ty} value;").unwrap();
        call.push("&value".into());
    }
    let func = c::business_name(name, l);
    let call = format!("{module}_{func}({})", call.join(", "));
    if l.status() {
        writeln!(s, "    uint32_t status = {call};").unwrap();
        if l.error.is_some() {
            s.push_str("    if (status) { ok = fh1_js_error(env, status, &result); goto done; }\n");
        }
        if l.optional {
            let has = if l.presence() { "present" } else { "status" };
            writeln!(s, "    if (!{has}) {{ ok = !napi_get_null(env, &result); goto done; }}").unwrap();
        }
    } else if l.value == "unit" {
        writeln!(s, "    {call};").unwrap();
    } else {
        writeln!(s, "    {ty} value = {call};").unwrap();
    }
    if l.value == "unit" {
        s.push_str("    ok = !napi_get_undefined(env, &result);\n");
    } else {
        writeln!(s, "    ok = fh1_js_write_{}(env, value, &result);", suffix(i, &l.value)).unwrap();
    }
    writeln!(s, "done:\n{cleanup}    return ok ? result : fh1_js_fail(env, why);\n}}").unwrap();
}

/// One self-contained translation unit, including the C import facades.
/// Only the two Node-API registration functions cross the image boundary.
pub fn node_addon(imports: &[&Interface]) -> Result<String, String> {
    validate_js_bindings(imports)?;
    let mut s = include_str!("node_api.h").to_owned();
    let mut init = String::from(
        "napi_value napi_register_module_v1(napi_env env, napi_value exports) {\n    napi_value module;\n",
    );
    for i in imports {
        s.push_str(
            i.generate(Language::C, Side::Import)
                .trim_start_matches("#pragma once\n"),
        );
        converters(i, &mut s);
        let module = i.module();
        init.push_str("    if (napi_create_object(env, &module)) goto fail;\n");
        for (name, f) in &i.contract.functions {
            callback(i, name, f, &mut s);
            let id = suffix(i, name);
            writeln!(
                init,
                "    if (!fh1_js_bind(env, module, \"{name}\", fh1_js_call_{id})) goto fail;"
            )
            .unwrap();
        }
        writeln!(
            init,
            "    if (napi_set_named_property(env, exports, \"{module}\", module)) goto fail;"
        )
        .unwrap();
    }
    init.push_str("    return exports;\nfail:\n    return fh1_js_fail(env, \"cannot initialize Hub addon\");\n}\n");
    s.push_str(&init);
    Ok(s)
}
