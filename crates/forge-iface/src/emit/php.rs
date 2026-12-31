//! PHP 8.1 clients. Each dependency gets a lazy FFI scope. All public PHP
//! types use their defining namespace, even through a transitive import.
use super::*;

pub fn validate_php_bindings(imports: &[&Interface]) -> Result<(), String> {
    let mut classes = BTreeMap::new();
    for i in imports {
        i.validate_script_contract()?;
        validate(i)?;
        // Two direct dependencies can refer to distinct, differently
        // cased types in the same private provider's namespace.
        for n in i.contract.types.keys() {
            let (module, name) = owner(i, n);
            if let Some(other) = classes.insert((module, name.to_ascii_lowercase()), name)
                && other != name
            {
                return Err(format!("colliding PHP types {module}.{other} and {module}.{name}"));
            }
        }
    }
    Ok(())
}

/// Record fields and variant payloads that FFI::cdef cannot declare. It parses
/// complex as a keyword, and the name of a known C type as that type.
fn ffi_reserved(i: &Interface, member: &str) -> bool {
    "complex int8_t int16_t int32_t int64_t intptr_t off_t ptrdiff_t size_t ssize_t uint8_t
        uint16_t uint32_t uint64_t uintptr_t va_list"
        .split_whitespace()
        .any(|k| k == member)
        || i.contract.types.keys().any(|n| c::ty(i, n) == member)
}

fn validate(i: &Interface) -> Result<(), String> {
    if i.module() == "autoload" {
        return Err("PHP dependency autoload collides with forge/autoload.php".into());
    }
    // Function and class declarations are case insensitive in PHP.
    let keywords = "abstract and array as break callable case catch class clone const continue
        declare default die do echo elseif else empty enddeclare endfor endforeach endif endswitch
        endwhile eval exit extends final finally fn for foreach function global goto if implements
        include include_once instanceof insteadof interface isset list match namespace new or print
        private protected public readonly require require_once return static switch throw trait try
        unset use var while xor yield";
    let mut names = BTreeSet::new();
    for (name, f) in &i.contract.functions {
        let lower = name.to_ascii_lowercase();
        // PHP forbids declaring assert() in any namespace. Types can use it.
        if lower == "assert" || keywords.split_whitespace().any(|k| k == lower) || !names.insert(lower) {
            return Err(format!("{}: reserved or colliding PHP function {name}", i.module()));
        }
        if f.params.iter().any(|p| p.name == "GLOBALS") {
            return Err(format!("{}: reserved PHP parameter GLOBALS in {name}", i.module()));
        }
    }
    names.clear();
    for (name, def) in &i.contract.types {
        let short = name.rsplit('.').next().unwrap().to_ascii_lowercase();
        let lower = local(name).to_ascii_lowercase();
        if keywords.split_whitespace().any(|k| k == short)
            || "bool false float int iterable mixed never null object parent self string true void"
                .split_whitespace()
                .any(|k| k == short)
            || !names.insert(lower.clone())
            || i.lowered.values().any(|l| l.error.as_ref() == Some(name)) && !names.insert(format!("{lower}error"))
        {
            return Err(format!("{}: reserved or colliding PHP type {name}", i.module()));
        }
        match def {
            Definition::Enum(cases) if cases.values().any(|case| case.eq_ignore_ascii_case("class")) => {
                return Err(format!("{}: reserved PHP enum case class in {name}", i.module()));
            }
            Definition::Record(fields) => {
                if let Some(f) = fields.iter().find(|f| f.name == "GLOBALS" || ffi_reserved(i, &f.name)) {
                    return Err(format!("{}: reserved PHP field {} in {name}", i.module(), f.name));
                }
            }
            Definition::Variant(cases) => {
                // A case without a payload has no C member.
                if let Some(c) = cases.values().find(|c| c.payload.is_some() && ffi_reserved(i, &c.name)) {
                    return Err(format!("{}: reserved PHP payload {} in {name}", i.module(), c.name));
                }
                let mut methods = BTreeSet::new();
                if cases.values().any(|c| !methods.insert(c.name.to_ascii_lowercase())) {
                    return Err(format!("{}: colliding PHP variant constructors in {name}", i.module()));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn owner<'a>(i: &'a Interface, n: &'a str) -> (&'a str, &'a str) {
    n.split_once('.').unwrap_or((i.module(), n))
}

fn ty(i: &Interface, t: &str) -> String {
    match t {
        "unit" => "void".into(),
        "bool" => "bool".into(),
        "f32" | "f64" => "float".into(),
        "u64" | "usize" => "int|string".into(),
        _ if scalar(t) => "int".into(),
        _ => {
            let (module, n) = owner(i, t);
            format!("\\Forge\\{module}\\{n}")
        }
    }
}

fn definition(i: &Interface, n: &str, def: &Definition, s: &mut String) {
    let (module, name) = owner(i, n);
    writeln!(s, "\nnamespace Forge\\{module};").unwrap();
    match def {
        Definition::Enum(cases) => {
            writeln!(s, "enum {name}: int {{").unwrap();
            for (tag, case) in cases {
                writeln!(s, "    case {case} = {tag};").unwrap();
            }
        }
        Definition::Record(fields) => {
            writeln!(s, "final class {name} {{\n    public function __construct(").unwrap();
            for f in fields {
                writeln!(s, "        public readonly {} ${},", ty(i, f.ty.pod().unwrap()), f.name).unwrap();
            }
            s.push_str("    ) {}\n");
        }
        Definition::Variant(cases) => {
            writeln!(
                s,
                "final class {name} {{
    private function __construct(public readonly int $tag, public readonly mixed $payload) {{}}"
            )
            .unwrap();
            for (tag, case) in cases {
                let (arg, value) = match &case.payload {
                    Some(t) => (format!("{} $value", ty(i, t.pod().unwrap())), "$value"),
                    None => (String::new(), "null"),
                };
                writeln!(
                    s,
                    "    public static function {}({arg}): self {{ return new self({tag}, {value}); }}",
                    case.name
                )
                .unwrap();
            }
        }
        Definition::Resource => unreachable!(),
    }
    s.push_str("}\n");
}

// The helpers in autoload.php run in strict mode, including when validating
// individual elements of an otherwise untyped PHP list.
fn pack(t: &str, v: &str) -> String {
    let bounds = match t {
        "bool" => return format!("\\Forge\\_boolean({v})"),
        "u8" => "0, 255",
        "i8" => "-128, 127",
        "u16" => "0, 65535",
        "i16" => "-32768, 32767",
        "u32" => "0, 4294967295",
        "i32" => "-2147483648, 2147483647",
        "i64" | "isize" => "PHP_INT_MIN, PHP_INT_MAX",
        "u64" | "usize" => return format!("\\Forge\\_u64({v})"),
        "f32" => return format!("\\Forge\\_float({v}, 3.4028234663852886e38)"),
        "f64" => return format!("\\Forge\\_float({v}, PHP_FLOAT_MAX)"),
        _ => return format!("_pack_{}($_ffi, {v})", local(t)),
    };
    format!("\\Forge\\_integer({v}, {bounds})")
}

fn unpack(i: &Interface, t: &str, v: &str) -> String {
    match t {
        "bool" => format!("(bool){v}"),
        "u64" | "usize" => format!("\\Forge\\_unsigned({v})"),
        _ if scalar(t) => v.into(),
        _ if i.cases(t).is_some() => format!("{}::from({v})", ty(i, t)),
        _ => format!("_unpack_{}({v})", local(t)),
    }
}

fn converters(i: &Interface, n: &str, def: &Definition, s: &mut String) {
    let id = local(n);
    let name = ty(i, n);
    let raw = c::ty(i, n);
    if matches!(def, Definition::Enum(_)) {
        writeln!(
            s,
            "function _pack_{id}(\\FFI $_ffi, {name} $v): int {{ return $v->value; }}"
        )
        .unwrap();
        return;
    }
    writeln!(
        s,
        "function _pack_{id}(\\FFI $_ffi, {name} $v): \\FFI\\CData {{
    $out = $_ffi->new('{raw}');"
    )
    .unwrap();
    let mut from = format!("function _unpack_{id}(\\FFI\\CData $v): {name} {{\n");
    match def {
        Definition::Record(fields) => {
            let mut members = vec![];
            for f in fields {
                let path = format!("$v->{}", f.name);
                let t = f.ty.pod().unwrap();
                writeln!(s, "    $out->{} = {};", f.name, pack(t, &path)).unwrap();
                members.push(unpack(i, t, &path));
            }
            writeln!(from, "    return new {name}({});", members.join(", ")).unwrap();
        }
        Definition::Variant(cases) => {
            s.push_str("    $out->tag = $v->tag;\n    switch ($v->tag) {\n");
            from.push_str("    return match ($v->tag) {\n");
            for (tag, case) in cases {
                let k = &case.name;
                writeln!(s, "        case {tag}:").unwrap();
                let mut value = String::new();
                if let Some(t) = &case.payload {
                    let t = t.pod().unwrap();
                    writeln!(s, "            $out->payload->{k} = {};", pack(t, "$v->payload")).unwrap();
                    value = unpack(i, t, &format!("$v->payload->{k}"));
                }
                s.push_str("            break;\n");
                writeln!(from, "        {tag} => {name}::{k}({value}),").unwrap();
            }
            s.push_str("        default: throw new \\ValueError('Invalid variant tag');\n    }\n");
            from.push_str("    };\n");
        }
        _ => unreachable!(),
    }
    writeln!(s, "    return $out;\n}}\n{from}}}").unwrap();
}

fn parameter(i: &Interface, j: usize, p: &Field, s: &mut String, call: &mut Vec<String>) -> String {
    let var = format!("${}", p.name);
    let hint = match &p.ty {
        Type::Value(n) => {
            writeln!(s, "    $_a{j} = {};", pack(n, &var)).unwrap();
            if i.contract.record(n) {
                call.push(format!("\\FFI::addr($_a{j})"));
            } else {
                call.push(format!("$_a{j}"));
            }
            ty(i, n)
        }
        Type::StrView | Type::BytesView => {
            let text = p.ty == Type::StrView;
            writeln!(s, "    $_a{j} = \\Forge\\_bytes($_ffi, {var}, {text});").unwrap();
            call.extend([format!("$_a{j}"), format!("\\strlen({var})")]);
            "string".into()
        }
        Type::Slice(t) => {
            let elt = t.pod().unwrap();
            let raw = c::ty(i, elt);
            let size = i.layouts[elt].size;
            let convert = pack(elt, "$_item");
            writeln!(
                s,
                "    $_n{j} = \\count({var});
    if (!\\array_is_list({var}) || $_n{j} > \\intdiv(PHP_INT_MAX, {size})) {{
        throw new \\ValueError('Expected a list of {}');
    }}
    $_a{j} = $_n{j} ? $_ffi->new(\"{raw}[$_n{j}]\") : null;
    foreach ({var} as $_index => $_item) {{
        $_a{j}[$_index] = {convert};
    }}",
                local(elt)
            )
            .unwrap();
            call.extend([format!("$_a{j}"), format!("$_n{j}")]);
            "array".into()
        }
        _ => unreachable!(),
    };
    format!("{hint} {var}")
}

fn function(i: &Interface, name: &str, f: &Function, s: &mut String) {
    let l = &i.lowered[name];
    let mut call = vec![];
    let mut body = String::from("    $_ffi = _ffi();\n");
    let args = join(
        f.params
            .iter()
            .enumerate()
            .map(|(j, p)| parameter(i, j, p, &mut body, &mut call)),
    );
    let nullable = if l.optional { "|null" } else { "" };
    let result = ty(i, &l.value);
    let mut doc = String::new();
    for p in &f.params {
        if let Type::Slice(t) = &p.ty {
            writeln!(doc, " * @param list<{}> ${}", ty(i, t.pod().unwrap()), p.name).unwrap();
        }
    }
    if let Some(e) = &l.error {
        writeln!(doc, " * @throws {e}Error").unwrap();
    }
    s.push('\n');
    if !doc.is_empty() {
        writeln!(s, "/**\n{doc} */").unwrap();
    }
    writeln!(s, "function {name}({args}): {result}{nullable} {{").unwrap();
    s.push_str(&body);
    if l.presence() {
        s.push_str("    $_present = $_ffi->new('uint8_t');\n");
        call.push("\\FFI::addr($_present)".into());
    }
    if l.out {
        writeln!(s, "    $_out = $_ffi->new('{}');", c::ty(i, &l.value)).unwrap();
        call.push("\\FFI::addr($_out)".into());
    }
    let invoke = format!("$_ffi->{}({})", l.symbol, call.join(", "));
    if l.status() {
        writeln!(s, "    $_status = {invoke};").unwrap();
        if let Some(e) = &l.error {
            writeln!(s, "    if ($_status !== 0) throw new {e}Error({e}::from($_status));").unwrap();
        }
        if l.optional {
            let present = if l.presence() { "$_present->cdata" } else { "$_status" };
            writeln!(
                s,
                "    if ({present} === 0) return null;
    if ({present} !== 1) throw new \\UnexpectedValueException('Invalid optional status');"
            )
            .unwrap();
        }
    } else if l.returns == "unit" {
        writeln!(s, "    {invoke};").unwrap();
    } else {
        writeln!(s, "    $_result = {invoke};").unwrap();
    }
    if l.value != "unit" {
        let value = if l.out {
            writeln!(s, "    $_ffi->{}(\\FFI::addr($_out), 1);", i.output_check(name)).unwrap();
            if i.contract.record(&l.value) {
                "$_out"
            } else {
                "$_out->cdata"
            }
        } else {
            "$_result"
        };
        writeln!(s, "    return {};", unpack(i, &l.value, value)).unwrap();
    }
    s.push_str("}\n");
}

/// Generate relocatable, dependency-free PHP sources next to the library.
pub fn php_bindings(imports: &[&Interface], image: &str) -> Result<BTreeMap<String, String>, String> {
    if !image
        .strip_prefix("lib")
        .and_then(|n| n.strip_suffix(".so").or_else(|| n.strip_suffix(".dylib")))
        .is_some_and(module_name)
    {
        return Err("invalid Hub shared library name".into());
    }
    validate_php_bindings(imports)?;
    let mut files = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut init = include_str!("autoload.php").to_owned();
    for i in imports {
        let module = i.module();
        let mut s = format!(
            "<?php\ndeclare(strict_types=1);\nnamespace Forge\\{module};

function _ffi(): \\FFI {{
    static $ffi;
    return $ffi ??= \\FFI::cdef(<<<'C'
{}C, __DIR__ . '/../{image}');
}}\n\n",
            c::cdef(i)
        );
        for (n, def) in &i.contract.types {
            if seen.insert(owner(i, n)) {
                definition(i, n, def, &mut init);
            }
            if i.lowered.values().any(|l| l.error.as_ref() == Some(n)) {
                writeln!(
                    s,
                    "final class {n}Error extends \\RuntimeException {{
    public function __construct(public readonly {n} $error) {{
        parent::__construct($error->name, $error->value);
    }}
}}"
                )
                .unwrap();
            }
            converters(i, n, def, &mut s);
        }
        for (n, f) in &i.contract.functions {
            function(i, n, f, &mut s);
        }
        files.insert(format!("{module}.php"), s);
    }
    for file in files.keys() {
        writeln!(init, "require_once __DIR__ . '/{file}';").unwrap();
    }
    files.insert("autoload.php".into(), init);
    Ok(files)
}
