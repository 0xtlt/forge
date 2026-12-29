# forge-cc-native

An experimental LP64 C frontend. It preprocesses and parses a translation unit
in process, constructs a Forge module, verifies it, and calls
`forge::compile_module_with_functions`. A compile-only invocation needs no external programs.
An executable build writes temporary objects in a private directory and
invokes the platform linker. No source translation or fallback compiler runs.

## Build and run

From the repository root, use the workspace Rust version.

```sh
cargo build --locked --release -p forge-cc-native --target-dir target
target/release/forge-cc-native -O2 crates/forge-cc-native/bench/kernels.c -o target/kernels
target/kernels matrix 123
cargo test --locked --release -p forge-cc-native --target-dir target
cargo clippy --locked --workspace --all-targets --target-dir target -- -D warnings
```

The supported object targets are `aarch64-apple-darwin`,
`aarch64-unknown-linux-gnu` and `x86_64-unknown-linux-gnu`. Use
`--target=… -c` for cross compilation. Native links use Apple ld and the
macOS SDK, or GNU ld and glibc startup files. Set `SDKROOT` or `-isysroot`
for a nonstandard SDK. On Linux an explicit cross sysroot selects the
target-prefixed GNU linker.

```sh
target/release/forge-cc-native --target=x86_64-unknown-linux-gnu \
  --sysroot=/usr/x86_64-linux-gnu -O2 crates/forge-cc-native/tests/c/control.c -o target/x64
qemu-x86_64 -L /usr/x86_64-linux-gnu target/x64
```

## Frontend boundaries

- Token spellings are interned once per translation unit. Types, expressions,
  statements, initializers and locals use integer handles. A definition is
  type-checked and lowered before the next definition. The expression and
  statement arenas and SSA state are reused. Address-taken, volatile and
  aggregate locals use memory. Ordinary scalars use SSA variables.
- Signed and unsigned `__int128` use the target's 16-byte integer ABI,
  including variadic calls, constants and static storage. Literal suffixes
  still select the standard integer types. Use a cast before shifting beyond
  63 bits. Wide bit-fields, atomics and switch selectors are unsupported.
- Preprocessing allows 32 million units per translation unit and 262,144
  per invocation. Each token or expansion costs at least one unit, including
  empty replacements. Substitution, argument scans and long spellings also
  consume the budget. Includes charge both bytes before lexing and tokens
  before conditional filtering, even for an inactive branch or a header
  made entirely of comments. Recursive descent allows 512 parser frames, with
  separate bounds of 128 by-value type layers and 256 expression levels.
  Sequential labels, `else if` arms and same-type arithmetic runs use loops
  and allow up to 32,768 entries each. The arithmetic fold keeps source
  order, including intermediate conversions and rounding. Binary precedence
  uses a bounded operator stack independent of parenthesis depth.
- C11 `_Generic` checks all associations and evaluates only the selected
  expression. That expression retains its value category. Selection applies
  lvalue, function and array conversions to the controlling type. Function
  designators support repeated dereference, including `(**f)(x)`. A type
  comparison visits each pair once, including recursive prototypes. SysV
  aggregate classification is cached on the record for each translation unit.
- Definitions accept unnamed parameters as an extension. Each parameter
  still occupies its ABI position. A member such as `int (T)` declares a
  field named `T` even if an outer scope contains a typedef of that name.
  In a parameter list, `double(double)` denotes a callback. Parenthesized
  parameters accept GNU attributes before or after a pointer star.
- Hexadecimal floating constants round directly to the target precision.
  GNU extensions include zero-length arrays, empty records, typedefs of
  forward enum tags and scalar range designators. A prototype may name an
  incomplete record by value. Calls and definitions need the completed type.
  GNU `sizeof(int[0])` is zero. An omitted bound stays incomplete until
  inferred from an initializer. Empty records can be members, but passing
  or returning them directly by value is unsupported.
  A range initializer evaluates its expression once. Ranges can add up to
  1,048,576 extra elements per translation unit.
- The built-in `stdatomic.h` accepts both `_Atomic(T)` and the qualifier
  spelling. It includes the standard atomic integer names, `atomic_flag`,
  signal and thread fences, and lock-free queries for 1, 2, 4 and 8 byte
  objects. Integer, Boolean and pointer objects support load, store,
  exchange and compare-exchange. Integer objects other than `_Bool` also
  support add, subtract and bitwise fetch operations. Integer and pointer
  objects support increment and decrement. C11 pointer fetch operations
  count elements, GNU operations count bytes. Integer compound assignments
  evaluate both operands once, even when a compare-exchange retries.
  Constant memory orders are checked at compile time. Runtime orders are
  evaluated once and conservatively use sequential consistency. Consume
  uses acquire. A signal fence is a compiler barrier. Weak compare-exchange
  uses strong CAS, with success ordering also covering failure. Generic
  GNU load, store, exchange and compare-exchange operate on the bits of
  naturally aligned 1, 2, 4 and 8 byte objects, including records.
- Thread-local data uses `_Thread_local` or `__thread`. A block-scope
  declaration also needs `static` or `extern`. A static initializer cannot
  contain the address of a thread-local object. A non-static C inline
  definition needs a separate external definition unless a file-scope
  declaration uses `extern` or omits `inline`.
- The native driver limits the cost of dataflow analysis on very large
  functions. Above 8,192 basic blocks it uses compaction and fast register
  allocation. The other functions in that unit are optimized as usual, but
  nothing is inlined into or out of the large one. This trades optimization
  opportunities for bounded compiler work.
  Inlining also charges instructions and blocks copied by `always_inline`.
  Once the budget is spent, remaining calls can run out of line.
- With optimization, the frontend recognizes direct calls to matching external
  `memcpy`, `memmove` and `memset` declarations after resolving definitions and
  aliases. Small constant sizes then need no call. Use `-fno-builtin` to keep
  these calls. Explicit builtins remain available.
- `__builtin_prefetch` emits `prefetcht0`, `prefetcht1`, `prefetcht2` or
  `prefetchnta` on x86-64, by locality. A prefetch for writing uses the same
  instructions, as GCC does without `-mprfchw`. On arm64 only the side effects
  of the address remain.
- With optimization, `__builtin_unreachable()` is a promise: code that only
  leads there is removed. `__builtin_trap()` always stops the program.
- Internal functions and objects that nothing refers to are left out at every
  level, as with Clang, unless they have the `used` attribute.
  So is the code that a constant condition never reaches. It may call a function
  that is defined nowhere, as in `__builtin_constant_p(x) ? x : missing()`.
- A call to a function declared `noreturn` or `_Noreturn` ends its path. The
  code after it is left out, and with optimization so are the paths that would
  come back from it. A call through a pointer makes no such promise. Neither
  does an attribute inside the declarator, as in
  `void (__attribute__((noreturn)) *f(int))(int)`: there it is about the
  function that the result points to.
- On ELF, functions that a link with `--gc-sections` keeps or drops together
  share one `.text`: those that the same externally visible functions reach.
  Code of up to 64 bytes, the size of a section header, stays in the common
  `.text` when it refers to nothing outside the common sections. Apart from
  that code, such a link drops as much as with `-ffunction-sections`, from
  smaller objects. Objects share one section per kind, except that those with
  relocations to code follow the functions that use them.
  A `used` function always stays. `-ffunction-sections` or `-fdata-sections`
  gives each function and object its own section, and `-fno-function-sections`
  or `-fno-data-sections` puts all the functions in one, as GCC and Clang do by
  default. Either flag of a pair sets both. Optimized x86-64
  Linux code keeps no frame pointer unless `-fno-omit-frame-pointer` is given.
  `-O0`, arm64 and Darwin keep a frame record in functions that call others.
- Objects defined `const` go to read-only sections, with relocations in
  `.data.rel.ro` on ELF. Writing to one through a cast faults at run time.
  `const volatile` objects stay writable. Equal string literals share storage
  and have no symbol of their own on ELF.
- With optimization, an automatic object without an initializer has an
  indeterminate value each time its declaration is reached. It never keeps
  the value of an earlier loop iteration. `-O0` does not use this rule.
- Use `-fsystem-headers` for programs that need the platform SDK or glibc.
  This selects the target feature macros and those of a version of GCC.
  Explicit `-I` and `-isystem` directories have priority. The compiler provides
  stddef, stdbool, stdarg, stdatomic, float and limits. Limits also includes the
  platform header with `#include_next`. The default mode keeps the small libc declarations
  in `headers.rs`. `-nostdinc` removes both implicit search paths and headers.
- GNU syntax includes statement expressions, `typeof`, label addresses,
  computed gotos, named variadic macros and comma elision. Label values are
  opaque tokens dispatched within one function. This supports indirect
  jumps through a table. A block-scope label table that the function only
  uses in `goto *table[i]` is immutable, with or without `const`: its jumps
  use the index directly. Label arithmetic is unsupported. GNU line
  markers accept line zero. Empty GNU assembly accepts register operands
  and `m`, `=m` and `+m` memory operands. A memory operand evaluates the
  address once and emits a compiler barrier without a synthetic access.
  On x86-64, selected forms of `cpuid`, `xgetbv`, `rdtsc`, `bswap`,
  comparisons, conditional moves, alignment, `nop`, `pause` and
  segment-relative `movq` are available. The empty statement also accepts vector registers there.
  Arm64 accepts `nop`, `yield`, `wfe` and selected thread pointer reads
  with optional low-bit clearing. Other instructions and constraints are errors.
  Assembly labels on declarations can redirect library calls. Selected
  attributes affect linkage, aliases, layout and inlining. A constructor
  can have a priority. On ELF the linker sorts the priorities of all objects.
  On Darwin they only order the constructors of one translation unit, as in
  Clang. An attribute that has no effect where it is, such as `noinline` on
  an object, is ignored with a warning, as in GCC and Clang. This leaves out
  the places where one of them gives it an effect or refuses it: `aligned`
  on a parameter or an enumerator is an error.
  `struct __attribute__((packed)) X;` has no effect on a definition that
  follows on Linux, as in GCC. On Darwin a definition in the same scope is
  packed, as in Clang, and so for `aligned`. Two such definitions are errors
  there: that of an enum, and that of a record in the body of a function with
  the tag in its parameters. So are unknown attributes and
  unsupported code-generation attributes such as `destructor` and `cleanup`.
  The accepted diagnostic and
  optimization hints are listed in the attribute parser. They can also form
  a statement, such as `__attribute__((fallthrough));`, or follow a label.
  Integer members
  support the modes `QI`, `HI`, `SI`, `DI` and `word`. Packed enums use the
  smallest signed or unsigned integer type that holds their values. Use
  explicit visibility attributes on symbols. Darwin has no `protected`
  visibility: a warning says that the default one is used, as in Clang.
  `#pragma GCC visibility` is unsupported and produces a diagnostic.
- On x86-64, `vector_size` makes vectors of 16 and 32 bytes. They have the
  operators of GNU C, subscripts, casts and constant initializers, and are
  passed like those of GCC. Vectors of another size, in the variable arguments
  of a call or on arm64 are errors. So is a record of one 32-byte vector by
  value.
- `__attribute__((target("avx2,bmi2")))`, `#pragma GCC target` with
  `push_options`, `pop_options` and `reset_options`, and `-mavx2` on the command
  line let functions use more than SSE2: SSE3 to SSE4.2, AVX, AVX2, FMA, F16C,
  BMI1, BMI2, LZCNT, POPCNT, AES, PCLMUL, VPCLMULQDQ and SHA. The options and the
  pragma also define the macros, such as `__AVX2__`. An extension is there only
  if the code generator emits its instructions. Any other one, like
  `avx512f`, is an error, and its macro stays undefined. A 32-byte vector needs
  AVX in the function that has it.
- `<immintrin.h>` and the headers next to it provide the intrinsics up to AVX2
  and those of the other extensions above, about 1,000. A program that names one
  gets it from `src/x86/table.rs`, unless it has its own function of that name,
  so the header only costs its types and macros. As with GCC, the function has to
  have the extension, and an operand that is part of the instruction has to be
  a constant, here before any inlining. Missing are MMX (`__m64`), the string
  comparisons of SSE4.2, and what reads the clock or changes the rounding mode
  or the caches. `tests/x86.rs` compares every row of the table with GCC, for 200
  inputs at each level. `<cpuid.h>` and `<mm_malloc.h>` are built in too.
- Direct calls to `setjmp`, `_setjmp`, `sigsetjmp`, their libc spellings and
  functions declared `returns_twice` mark the containing frame in the IR.
  These frames retain their spill slots and local storage, disable tail
  calls and keep volatile accesses in memory. Nothing is inlined into or out
  of them. Other functions in the same translation unit are optimized as
  usual. Ordinary function pointers cannot express this contract. Taking a known such address is an error.
  A pointer supplied by another translation unit carries no identity.
- `__builtin_frame_address(0)` returns a stable stack address for the current
  activation. Frame-chain traversal is unsupported. `__builtin_alloca` uses
  16-byte aligned storage with function lifetime. At `-O3` the first request
  can use a 256-byte stack slot if it fits. Other requests use `malloc` and
  are freed on normal return. A nonlocal exit can leak these allocations.
  Size overflow and allocation failure trap.
- The `section` attribute accepts ELF names and Mach-O `segment,section`
  specifications on functions and objects with static storage duration.
  A conflicting redeclaration warns and uses the first name on ELF or the
  last on Darwin. Functions with explicit placement keep distinct bodies.
  Placing code and data in the same section is an error.
- `transparent_union` goes before the tag, after the members or on a typedef.
  An argument is passed as the first member, which can be a scalar or a
  record, but no floating value. As in GCC and Clang, the attribute is ignored
  with a warning if this member is smaller than the union. Clang does so if
  any member has another size, and takes the first member that the argument
  can be assigned to. GCC takes the one of its type, or a pointer. Forge
  follows Clang on Darwin and GCC on Linux. GCC does not change the union
  behind a typedef: on Linux such a typedef of a union with a tag is an error
  if the attribute would change the registers.
- An alias can precede its target, which can be static, weak or an alias
  itself. Clang has no aliases on Darwin, but Forge does. Both names can be
  used to change an object. If another file replaces a weak target, the
  aliases still name the definition next to them, and a constructor starts the
  other one. On ELF the same holds for a program that replaces what a shared
  library exports. Apple's linker replaces all the weak names of a definition
  along with one of them. If a constant object holds the address of an alias
  whose target is used too, and one of them can be replaced, it goes to
  writable data, where the optimizer cannot read it. Calling a static alias
  with other parameters than those of its target is an error. On Darwin, so is
  using a thread-local object along with its alias if one of them is weak.
- A plain redeclaration preserves alias linkage. Following GCC, the first
  explicit visibility wins, with a warning on a conflicting redeclaration.
  Clang rejects some of those conflicts.
- Anonymous records, nested designators, flexible array members and ordinary
  signed and unsigned bit-fields use little-endian LP64 layout. Unnamed
  fields contribute to alignment on Linux arm64. Layout includes packed
  records, packed members, aligned typedefs and packing pragmas. Bit-field
  accesses cover only their occupied bytes. Volatile bit-fields remain
  unsupported. An uninitialized automatic array may have a dynamic outer
  bound. The bound is evaluated once per declaration and saved for `sizeof`.
  It uses the same storage as `__builtin_alloca`, retained until function
  return even inside loops. General variably modified types are unsupported.
- Member attributes follow Clang placement rules. In
  `int *__attribute__((aligned(16))) *p`, the member `p` has 16-byte
  alignment. In `int (__attribute__((packed)) x)`, the member `x` has
  one-byte alignment. GCC 14 uses natural member alignment in both cases.
  For shared headers, put the attribute after the member name.
- Small aggregates, homogeneous floating aggregates, indirect returns,
  by-value arguments and promoted scalar varargs use the target calling
  convention. Variadic records may occupy one or two full integer words
  or use the large-record convention above 16 bytes. These forms require
  at most 8-byte alignment. Floating-register classes are unsupported in
  variadic records. Linux links use the target PIE startup pair when
  available, including for `atexit`.
  On SysV AMD64, a packed parent that misaligns a nested record selects
  the MEMORY class even for a nested record containing only bit-fields.
  This matches Clang 19. GCC 14 can instead use registers for such records.
  See `tests/packed-sysv.c` for the two-way interoperability check.
- On Linux x86-64, Forge classifies the fixed prefix of a flexible record.
  GCC 14 agrees for the flexible examples in `tests/hfa-aarch64.c`.
  Clang 19 passes and returns those records in memory. An explicit zero
  bound can also split the conventions. For `struct { float a; int z[0]; }`,
  Forge and Clang 19 use an SSE register while GCC 14 uses an integer
  register. Use pointers across compilers for these extensions, including
  nested combinations with zero-length arrays or zero-width bit-fields.
- On arm64, zero-length and flexible array members disqualify an otherwise
  homogeneous floating aggregate. A flexible `[]` disqualifies it even
  inside nested zero-size records. Empty structs and unions are ignored.
  For a nested zero-size record containing a zero-length array, such as
  `struct { double a; union { long q[0]; } u; }`, Apple Clang skips the
  record and uses a floating-point register. Linux arm64 follows GCC 14
  and uses a general-purpose register. Clang 19 on Linux follows Apple
  Clang for this case. Avoid passing such records by value across that
  compiler boundary. See `tests/hfa-aarch64.c`.
- On Apple arm64, `long double` has the same representation as `double`.
  On Linux its 16-byte layout is available for declarations and `sizeof`.
  Native extended-precision arithmetic and calls are unsupported. The
  explicit `-mlong-double-64` option uses binary64 precision internally.
  Compile every translation unit sharing such values in the same mode.
  On Linux with `-fsystem-headers` and builtins enabled, the compiler
  redirects typed imports of `strtold`, `strtold_l` and selected libm
  functions to their double counterparts. These include `floorl`, `frexpl`,
  `modfl`, `logbl`, `ilogbl`, `scalblnl`, `nanl`, `isnanl`, `isinfl`, `finitel`
  and `exp10l`. This applies to block declarations, calls and function
  addresses. Definitions and aliases in the translation unit keep their
  own implementations. A used import with an incompatible prototype
  or a conflicting double symbol
  (for example, an imported `floorl` alongside a definition of `floor`)
  is an error. A file-local object without an explicit assembly label can
  be renamed to make room for the import. Weak imports use weak double
  symbols, so availability follows the double symbol. A conflicting strong
  reference to that symbol is diagnosed.
- In this mode, an unadapted import declared under the target's standard
  system include directories is diagnosed on use if its prototype takes
  or returns a long double or a pointer to one. This includes glibc
  `_Float64x` when the headers typedef it to long double. For hand-written
  declarations the compiler recognizes selected platform interfaces,
  including `remquol`, `nexttowardl`, `roundevenl`, `llogbl`, `j0l`, `dreml`,
  `scalbl`, `significandl`, `gammal`, `fmaximuml`, `fminimuml`, `floorf64x`,
  `canonicalizel`, `fromfpl`, `strtof64x`, `strfromf64x`, `qecvt`, `qfcvt`
  and `qgcvt`. The narrowing functions are matched by prototype. For example,
  glibc's `float faddl(long double, long double)` is diagnosed, while a
  function returning long double with the same name can be supplied by
  another binary64 translation unit. Identical external prototypes cannot
  distinguish a platform function from a project implementation.
- Direct calls to `printf`, `fprintf`, `sprintf`, `snprintf`, `dprintf` and
  `asprintf` require literal formats for long double values. Floating
  conversions such as `%Lf` become `%f`. Direct `strfmon` and `strfmon_l`
  calls with long double arguments are diagnosed.
- For direct `scanf`, `fscanf` and `sscanf` calls, `%Lf` becomes `%lf` so
  libc writes eight bytes even if the destination was converted to `void *`.
  The compiler recognizes literals and initialized `static const char`
  arrays with internal linkage, including pointer casts, constant offsets,
  `&fmt[i]` with a constant index, comma expressions and conditional choices
  between known strings. Shared arrays keep their original bytes. Legacy
  GNU `%a[...]` allocates a string. With glibc's ISO C99 and C23 redirects,
  `%a` reads a float and the following `[` is ordinary text.
  A dynamic format with a long double pointer or a `void *` destination
  is diagnosed, including casts from those types. Mutable arrays, automatic
  arrays, volatile objects, external arrays and loads from pointer variables
  are treated as dynamic. The check can also reject a `void *` used for an
  ordinary integer, an extra `NULL` argument or an unused inline wrapper.
  Conversely, the check can miss a long double destination behind a saved
  `char *` or integer, a pointer to an array or structure, pointer arithmetic
  such as `(char *)&x + 0`, or a statement expression such as
  `({ (char *)&x; })`. With a dynamic format, libc can then overwrite
  adjacent storage. Use a known format for these destinations.
- Indirect formatted calls, `va_list` forwarding, wide formats and
  arbitrary external APIs are outside this adaptation. Do not pass binary64
  long doubles across an unrecognized platform ABI boundary. Neither
  `-fno-builtin` nor builds without `-fsystem-headers` perform these Linux
  adaptations.
- `__has_builtin` and `__has_attribute` return one for what works in function
  bodies and on declarations as in GNU C, and for hints that may be ignored.
  Known gaps are `__builtin_bswap32`, `__builtin_clz` and such in constant
  expressions and static initializers, floating comparisons there, as in
  `__builtin_fabs(-2.0) > 1`, and `__builtin_va_arg` of the records described
  above. The payload of `__builtin_nan` is a constant if it is a number in a
  literal. Any other one is left to `nan` in the math library, as in GCC and
  Clang. Builtins with another
  restriction return zero although they can be used: the overflow builtins
  (operand types), `__builtin_frame_address` (level zero only) and the
  `long double` variants. So do the attributes `mode` and `availability`.
  As in GCC, the operand is macro-expanded. `__has_c_attribute`,
  `__has_feature` and `__has_extension` return zero. In C11 mode
  `__STDC_NO_VLA__` is defined.
- `__builtin_constant_p` returns one for constants and for the address of the
  first byte of a string literal, as GCC and Clang do at `-O0`. It returns
  zero for any other address, including `"ab" + 1` and `__func__`. No level
  returns one for a variable whose value the optimizer finds. The answer is
  also zero for a literal behind a statement expression or integer arithmetic,
  as in `({ "a"; })` and `(long)"a" + 0`.
- Constant expressions can read a literal, as in `"ab"[1]`, compare its
  address with null, and use `strlen` and `memcmp` of literals. Plain calls
  count unless `-fno-builtin` is given or the program defines the function.
  A static initializer of a pointer or a 64-bit integer accepts a constant
  address. The value of another object is not constant, even through a cast.
- With `-fsystem-headers` the compiler says that it is GCC 5.5 on x86-64 Linux,
  and GCC 4.2 elsewhere, like Clang. Programs choose their code by this version:
  unaligned words, checked arithmetic, the intrinsics above, or portable C. The
  version stays below 7, from which the C library expects `_Float128` and the
  types like it, and below 8.1, from which programs use AVX-512 where the
  processor has it. `__float128`, `_Float16`, `_Complex` types and, without
  `-mlong-double-64`, `long double` are known for declarations only. Code that
  uses one is an error, except in the arm of `?:` that a constant condition
  never chooses.
- `__builtin_isnan`, `isinf`, `isinf_sign`, `isfinite`, `isnormal`,
  `fpclassify` and the six comparisons such as `isgreater` take any floating
  type and need no library. The comparisons raise no exception for a quiet NaN.
  `__builtin_saddl_overflow` and the other names with a type convert their
  operands to it, while `__builtin_add_overflow` still refuses operands wider
  than its result. `__builtin_va_arg_pack()` and `__builtin_va_arg_pack_len()`
  work in `extern inline` functions with `gnu_inline`, as in `<error.h>`: each
  list of types of arguments has its copy of the function. A call of a function
  with the attribute `error` is left to the linker, and `warning` is ignored.
  With `_FORTIFY_SOURCE` and optimization, headers such as `<stdio.h>` are
  errors: they need `__builtin_object_size`. `optimize("...")` is accepted for the options that choose
  what to spend time on, such as `O3` and `no-tree-vectorize`, and ignored.
  `optimize("O0")` is an error, also in `#pragma GCC optimize`: a program that
  asks for it relies on code that the optimizer removes.
- At runtime `__builtin_expect(x, expected)` evaluates both arguments
  once and returns `x` converted to `long`. This includes the effects of
  `expected` even when `x` is constant. With `volatile int v = 2`,
  `__builtin_expect(1, (v = 9))` leaves `v` at 9 here. GCC 14 and Clang
  19 can fold that call and leave `v` at 2. Keep side effects outside
  predictions for portable behavior. Unevaluated operands such as the
  argument of `sizeof` still have no runtime effects.
- In an enum, case label, array bound, bit-field width, static assertion
  or static initializer, a constant first argument can also work with
  a nonconstant integer hint, as in `int y; enum { A = __builtin_expect(1, y) };`.
  This extension accepts ordinary integer variables and direct fields,
  integer casts, unary operators, comparisons, logical and bitwise
  operations, `+`, `-`, `*`, conditionals and nested predictions. All
  operands of a nonconstant hint must pass this check. Calls, writes,
  volatile or atomic reads, pointer accesses, floating hints, division,
  remainder and shifts fall outside this subset. The first argument must
  still yield a numeric constant convertible to `long`. The extension
  covers integer offsets in static addresses, leaving the rules for
  address constants and null pointer conversions unchanged. It does
  not supply a runtime prediction or change `__builtin_constant_p`.
- At `-O3` a constant prediction on an `if` or conditional expression can
  bias the emission order of a private arm. In small functions the inliner
  can also limit expansion of shared helpers on that arm outside loops.
  Predictions leave the optimizer's cold flag unchanged.
- At `-O3` on arm64, the frontend can widen adjacent columns of independent
  32-bit unsigned product reductions over private arrays. The store must
  target a different array from either input. Bounds are constant, columns
  are divisible by four and the order of terms in each column is preserved.
  Use `--dump-ir` to print the module before optimization to stderr.
- Language modes select the advertised standard version. GNU extensions
  are available in both dialects. Warning flags are accepted for driver
  compatibility. The subset checker is incomplete. Check new programs
  against an independent compiler before trusting the result.

## Verification and paired measurements

To include the SQLite smoke test, set `SQLITE_AMALGAMATION` to the extracted
`sqlite-amalgamation-3460100` directory and run
`cargo test --locked --release -p forge-cc-native -- --include-ignored`.

The differential tests compare stdout and exit status under per-pass
verification at O0, O2 and O3. They use Apple Clang on macOS and GNU GCC on
Linux. They also mix callers and callees from the two compilers. Linux arm64
with Debian cross GCC, the amd64 glibc sysroot and qemu-user can additionally
run `python3 -B crates/forge-cc-native/tests/cross.py`. Add `--clang clang-19`
to repeat both targets with Clang as the reference compiler. The cross tests
run at all four levels and check the x86-64 vector register count on calls
without prototypes, including calls to a variadic callee. Set `X86_SYSROOT` if
the Debian cross sysroot is outside `/usr/x86_64-linux-gnu`. The memory test
places a one-byte record at a guard page and checks a volatile array polling
loop against a second process.

Build both binaries together when measuring the current driver. A Python 3
runner uses fresh processes, output directories and object stores. The
rotation changes the first lane and periodically reverses direction. Every
object is linked outside its measurement with the host compiler. Every
executable is run and checked against the host reference. A warmup in each
cell enables per-pass verification and driver explanations. The timed
invocations use normal release settings. Warm filesystem pages are allowed.

```sh
cargo build --locked --release -p forge-tool -p forge-cc-native --target-dir target
bench=crates/forge-cc-native/bench
python3 -B "$bench/paired.py" target/results.jsonl
curl -fsSL https://raw.githubusercontent.com/zserge/jsmn/fdcef3ebf886fa210d14956d3c068a653e76a24e/jsmn.h -o target/jsmn.h
python3 -B "$bench/paired.py" target/json.jsonl --cases jsmn --jsmn target/jsmn.h
python3 -B "$bench/summary.py" target/results.jsonl target/json.jsonl > target/results.csv
```

For the complete upstream test suite, extract the pinned archive and run
the default, strict, parent-link and combined configurations. The same check
runs both upstream examples. Add `--x86` on Debian arm64 with the cross
packages above to check the SysV ABI.

```sh
mkdir -p target/jsmn
curl -fsSL https://codeload.github.com/zserge/jsmn/tar.gz/fdcef3ebf886fa210d14956d3c068a653e76a24e -o target/jsmn.tar.gz
tar -xzf target/jsmn.tar.gz --strip-components=1 -C target/jsmn
python3 -B crates/forge-cc-native/tests/jsmn.py target/jsmn
```

The optional JSON test checks the upstream header digest before compiling
it unchanged. The summary rejects incomplete pairs, duplicate observations,
fewer than 15 measured rounds, and inconsistent output or exit status. A
paired ratio above one means the reference took longer. RSS is the high-water
mark reported by wait4, in bytes after platform normalization. Linux uses
a small timing parent built with GCC before the measurements so the child
does not inherit the Python interpreter's resident set at spawn. Keep any
results you want to retain before running `cargo clean --target-dir target`.

## Upstream application checks

Use Python 3.11 or later with a working C development environment. The
commands below assume the release build and the pinned jsmn directory above.
The hashes pin Lua and its tests. The extracted sources stay unmodified.

```sh
curl -fsSL https://www.lua.org/ftp/lua-5.4.7.tar.gz -o target/lua.tar.gz
curl -fsSL https://www.lua.org/tests/lua-5.4.7-tests.tar.gz -o target/tests.tar.gz
curl -fsSL https://www.sqlite.org/2024/sqlite-amalgamation-3460100.zip -o target/sqlite.zip
(cd target && shasum -a 256 -c ../crates/forge-cc-native/bench/sources.sha256)
tar -xzf target/lua.tar.gz -C target
tar -xzf target/tests.tar.gz -C target
unzip -q target/sqlite.zip -d target
bench=crates/forge-cc-native/bench
python3 -B "$bench/upstream.py" target target/check.jsonl --rounds 0 --cases lua sqlite
```

Each verification build sets `FORGE_VERIFY_EACH_PASS=1`. The Lua builds
compile all 34 sources with `LUA_USE_MACOSX` or `LUA_USE_LINUX`, link
`lua` and `luac`, run the VM workload as source and bytecode, and compare
15 upstream scripts with the host compiler. The scripts use the upstream
portable and reduced-memory switches (`_port`, `_soft`) and a fixed seed.
The database check executes 10,000 prepared inserts, a rollback, joins,
grouping, JSON expressions, FTS5 and an integrity check. Every compiler
uses `-DSQLITE_ENABLE_FTS5 -DLONGDOUBLE_TYPE=double`. On Linux the native
build also selects `-mlong-double-64` for extended literals in the source.

To build the upstream command-line shell separately, run the following
from the repository root.

```sh
db=target/sqlite-amalgamation-3460100
set --
if [ "$(uname -s)" = Linux ]; then set -- -mlong-double-64; fi
FORGE_VERIFY_EACH_PASS=1 target/release/forge-cc-native -O3 -fsystem-headers "$@" \
  -DSQLITE_ENABLE_FTS5 "$db/sqlite3.c" "$db/shell.c" -lm -o target/sqlite3
target/sqlite3 -batch -init /dev/null :memory: < crates/forge-cc-native/bench/cli-check.sql
```

For paired measurements use fresh output paths. Add `--before /path/to/old-binary`
to the runtime command to measure a previous native build on the matrix loop.
The object-only test times one driver invocation per workload.
SQLite object timing covers only `sqlite3.c`.
The full build compiles both the amalgamation and the query program, then
links them. Every timed result is executed and checked. Process startup is
included. Each group has one untimed verification round.

```sh
python3 -B "$bench/upstream.py" target target/builds.jsonl --rounds 10
python3 -B "$bench/upstream.py" target target/runs.jsonl --runtime --rounds 15
python3 -B "$bench/upstream_summary.py" target/builds.jsonl target/runs.jsonl > target/upstream.csv
```

The summary can read both systems together. It checks levels, lanes, round
positions, stdout hashes, exit status and pair completeness. Use
`--without-lua` for historical results that exclude Lua.
It reports inclusive quartiles in milliseconds, median peak RSS in bytes,
the median of within-round reference/native time ratios and the number of
rounds in which the native build was faster. A ratio above one favors native.
Save any results you need before `cargo clean --target-dir target`.
