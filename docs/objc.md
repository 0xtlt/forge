# Objective-C and Objective-C++

On macOS, `forge cc` and `forge c++` compile Objective-C and Objective-C++ as they compile C and C++:

```sh
forge cc -O2 -fobjc-arc main.m cart.m -framework Foundation -o app
forge c++ -std=c++20 -O2 -fobjc-arc -c view.mm -o view.o
forge c++ -O2 -flto app.mm cart.m core.cpp -framework Foundation -o app
make CC="forge cc" CXX="forge c++" OBJC="forge cc" OBJCXX="forge c++"
FORGE_CC=forge FORGE_CXX=forge forge build --release      # the .m and .mm of build scripts
```

Forge 0.3.0 was tested on Apple Silicon with **Apple Clang 21.0.0** from
Xcode 27.3. Both drivers select Forge by default for supported builds.
See [FMDB and simdjson with Foundation](benchmarks.md#objective-c-and-objective-c)
for build and runtime results. For a mixed project, see the [Forge Hub macOS example](hub.md#run-the-macos-example).
Use `forge help cc` or `forge help c++` to see the driver options.

Clang (Apple's, or the one `--forge-frontend` names) writes the LLVM IR of the source before optimization. Forge optimizes it, writes the object and keeps it in its store. The [CLI reference](cli.md#forge-cc-and-forge-c) describes driver options, caching and commands with several sources.

## What is Objective-C

A `.m` file is Objective-C for `forge cc` and for `forge c++`, and a `.mm` or `.M` file Objective-C++, as for Clang. `-x objective-c` and `-x objective-c++` say it for a file with another name.

`FORGE_CC` is the setting of Objective-C, and `FORGE_CXX` that of Objective-C++. A command line has one mode: `forge c++ app.mm cart.m` compiles both files with Forge, unless `FORGE_CC` is set to something else.

## What Forge compiles

| | |
|---|---|
| Classes | Interfaces, categories, extensions, protocols, properties, instance variables, class properties, `+load` and `+initialize`, literals (`@"..."`, `@[]`, `@{}`, `@42`), `@selector`, `@encode`, fast enumeration, direct methods |
| Memory | ARC (`-fobjc-arc`), `__weak`, `__autoreleasing`, `@autoreleasepool`, and manual `retain` and `release` (`-fno-objc-arc`) |
| Blocks | On the stack, in the heap and global; `__block` variables; blocks that capture objects, C++ values and other blocks |
| Exceptions | `@try`, `@catch`, `@finally`, `@throw` and `@synchronized`; in Objective-C++, C++ exceptions next to those of Objective-C, with `catch (NSException *)` and `catch (...)` |

`-O1`, `-O2`, `-O3`, `-Os` and `-Oz` are Forge's, for arm64 and x86-64. Options such as `-fobjc-arc-exceptions`, `-fobjc-weak`, `-fobjc-abi-version=2`, `-fobjc-runtime=macosx-14.0`, `-mmacosx-version-min=`, `-isysroot`, `-F` and `-iframework` go to Clang, and into the key of the object. `-framework` and `-lobjc` are the linker's.

With explicit `-O0` and no debug information or LTO, Forge can compile
an ordinary object without embedding IR. Use `--forge-explain` to see
which compiler handled a source.

Clang handles the following cases with the original arguments.

- `-fmodules` and `@import`: Clang would read modules of its own cache, which the key does not name. `#import <Foundation/Foundation.h>` without `-fmodules` is Forge's;
- another runtime than Apple's (GNUstep, ObjFW), the old one of 32-bit macOS, and targets other than macOS;
- garbage collection, and any flag of the module about Objective-C that Forge does not know;
- inline assembly, `long double` on x86-64, and what else Forge does not compile in C and C++.


## The runtime's contracts

The Objective-C runtime reads the object file and the machine code around some calls, so Forge keeps both as Clang writes them:

- Classes, methods, protocols, categories, selectors, literals and the references to them are in the sections where Clang puts them (`__DATA,__objc_*`, `__TEXT,__objc_*`, `__DATA,__cfstring`, ...), with the same types and flags. The linker joins equal selectors and class references, and `-dead_strip` keeps what the runtime needs. `__objc_imageinfo` has the flags of the module. When Forge links several modules into one, it joins them as the linker does.
- A method that returns an object calls `objc_autoreleaseReturnValue`, and its caller `objc_claimAutoreleasedReturnValue` or `objc_retainAutoreleasedReturnValue`. The runtime gives the object from one to the other without the autorelease pool, when the second call is the first thing that runs after the method returns. Forge puts nothing between the two: no move of a register, no reload, and no arithmetic that the optimizer would like there. (A load or a store stays where it is, because `-dealloc` can run in the second call.) The first one stays a tail call, except in two kinds of functions, whose objects go through the pool: those with a stack canary (`-fstack-protector`), because the check of the canary comes after the call, and on x86-64 those with a struct of more than 16 bytes for a parameter. On arm64, `objc_retainAutoreleasedReturnValue` has the marker (`mov x29, x29`) that older systems look for.

Without the second contract, a program stays correct, but objects live until the pool is drained, which is later than `-dealloc` runs with Clang.

## Link-time optimization

With `-flto`, Objective-C is part of the program Forge optimizes as one, next to C, C++ and Rust:

- C functions that a `.m` file defines are inlined in the callers of other files and languages, and C, C++ and Rust functions are inlined in methods. A message send is always the runtime's to resolve.
- Methods, classes and the rest of the metadata are kept, also when nothing in the program names them.
- Each file that names a protocol, or catches the objects of a class, has a copy of its description. The program has one.
- `-ObjC`, `-all_load` and `-force_load` load members of archives that nothing needs. Forge leaves a link with one of them without this step: the program has the objects as they are.

In a build with Cargo, `FORGE_CC=forge`, `FORGE_CXX=forge` and `lto = "fat"` merge the Objective-C of a `-sys` crate with the Rust code.

## The store

The key of an object has what the key of C has: the options, the compiler, the working directory and every file that Clang reads, by content. `#import` is the same as `#include` there, also for the headers of frameworks. The `SDKSettings.json` of the directory of `-isysroot` is in the key too, because Clang writes the version of the SDK in the object.

`Foundation.h` reads 800 headers. The direct mode of the store checks them without running the preprocessor, except with `-F` and `-iframework`, where Clang preprocesses the source for each key.
