//! Recursive-descent parser for LLVM text IR (`.ll`).
//!
//! Version-tolerance rules:
//! 1. Rejects typed pointers (`<ty>*`) with `UnsupportedKind::TypedPointers`.
//! 2. Accepts and preserves/ignores unknown function, parameter, return, and call attributes.
//! 3. Accepts instruction flags (`nuw`, `nsw`, `exact`, `disjoint`, `nneg`, `samesign`,
//!    `inbounds`, `nusw`, fast-math flags).
//! 4. Skips LLVM 19+ `#dbg_*` debug records cleanly; extracts `!DILocation`, `!DISubprogram`,
//!    `!DIFile`, `!DICompileUnit`, `!DILexicalBlock`, and `!DILexicalBlockFile` for line tables,
//!    and `!llvm.module.flags`, while skipping other metadata.
//! 5. Never panics on truncated, malformed, or deeply nested input.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ast::*;
use crate::lex::{Lexer, Token, TokenKind};
use crate::unsupported::{ParseError, UnsupportedKind};

const MAX_NESTING_DEPTH: usize = 128;

/// Parse an LLVM text IR module.
pub fn parse(src: &str) -> Result<Module<'_>, ParseError> {
    let mut parser = Parser::new(src);
    parser.parse_module()
}

/// Byte ranges of the function bodies, indexed like `Module::functions`.
/// Declarations occupy an empty range. Keep the original buffer so offsets
/// of instructions and debug records stay relative to the whole module.
pub(crate) struct Bodies<'a> {
    src: &'a str,
    ranges: Vec<std::ops::Range<usize>>,
}

pub(crate) fn headers(src: &str) -> Result<(Module<'_>, Bodies<'_>), ParseError> {
    let mut parser = Parser::new(src);
    parser.ranges = Some(Vec::new());
    let module = parser.parse_module()?;
    let ranges = parser.ranges.unwrap();
    debug_assert_eq!(ranges.len(), module.functions.len());
    Ok((module, Bodies { src, ranges }))
}

impl<'a> Bodies<'a> {
    pub(crate) fn read(&self, index: usize, header: &Function<'a>) -> Option<Function<'a>> {
        let range = self.ranges.get(index)?;
        let mut parser = Parser::at(self.src, range.start);
        let mut f = header.clone();
        f.blocks = parser.parse_function_body(&f.params).ok()?;
        // A body must consume exactly the tokens skipped by the header scan.
        (parser.cur.offset == range.end).then_some(f)
    }
}

struct CallCommon<'a> {
    fast_math: FastMathFlags,
    cconv: CallConv,
    ret_attrs: Vec<Attr<'a>>,
    ret_ty: Type<'a>,
    fn_ty: Option<Type<'a>>,
    callee: Callee<'a>,
    args: Vec<CallArg<'a>>,
    forwards_varargs: bool,
    fn_attrs: Vec<Attr<'a>>,
    attr_groups: Vec<u32>,
    operand_bundles: Vec<&'a str>,
    attached_call: Option<GlobalRef<'a>>,
}

struct Parser<'a> {
    src: &'a str,
    lexer: Lexer<'a>,
    ranges: Option<Vec<std::ops::Range<usize>>>,
    cur: Token<'a>,
    peek: Option<Token<'a>>,
    cur_func: Option<String>,
    depth: usize,
    /// Metadata tuples shaped like a module flag (`!{iN <int>, !"key", <value>}`), by node id.
    flag_tuples: FxHashMap<u32, ModuleFlag<'a>>,
    /// Node ids listed by `!llvm.module.flags`, with the source offset of the list.
    module_flag_refs: Vec<(u32, usize)>,
    /// Tuples of strings alone (`!{!"-lfoo"}`), for `!llvm.linker.options`.
    string_tuples: FxHashMap<u32, Vec<&'a str>>,
    /// Operands of `!llvm.linker.options`, with the offset of the list.
    linker_option_refs: Vec<(u32, usize)>,
    /// Range metadata can follow the instruction that references it.
    range_refs: Vec<(usize, u32)>,
    nonnegative_i64: FxHashSet<u32>,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self::at(src, 0)
    }

    fn at(src: &'a str, pos: usize) -> Self {
        let mut lexer = Lexer::at(src, pos);
        let cur = lexer.next_token();
        Self {
            src,
            lexer,
            ranges: None,
            cur,
            peek: None,
            cur_func: None,
            depth: 0,
            flag_tuples: FxHashMap::default(),
            module_flag_refs: Vec::new(),
            string_tuples: FxHashMap::default(),
            linker_option_refs: Vec::new(),
            range_refs: Vec::new(),
            nonnegative_i64: FxHashSet::default(),
        }
    }

    #[inline]
    fn bump(&mut self) -> Token<'a> {
        let prev = self.cur;
        self.cur = match self.peek.take() {
            Some(tok) => tok,
            None => self.lexer.next_token(),
        };
        prev
    }

    #[inline]
    fn peek_next(&mut self) -> Token<'a> {
        if let Some(tok) = self.peek {
            return tok;
        }
        let next = self.lexer.next_token();
        self.peek = Some(next);
        next
    }

    #[inline]
    fn enter_nested(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(self.unsupported(self.cur.offset, UnsupportedKind::NestingLimit, ""));
        }
        Ok(())
    }

    #[inline]
    fn leave_nested(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    #[inline]
    fn err(&self, offset: usize, msg: impl Into<String>) -> ParseError {
        ParseError::syntax(self.src, offset, msg)
    }

    #[inline]
    fn unsupported(
        &self,
        offset: usize,
        kind: UnsupportedKind,
        detail: impl Into<String>,
    ) -> ParseError {
        ParseError::unsupported(self.src, offset, kind, detail, self.cur_func.clone())
    }

    /// `expected` is punctuation (see [`TokenKind::is`]), like that of [`Self::eat`].
    #[inline]
    fn expect(&mut self, expected: TokenKind<'_>) -> Result<(), ParseError> {
        if self.eat(expected) { Ok(()) } else { Err(self.expected(expected)) }
    }

    #[cold]
    #[inline(never)]
    fn expected(&self, expected: TokenKind<'_>) -> ParseError {
        self.err(self.cur.offset, format!("expected {expected:?}, found {:?}", self.cur.kind))
    }

    #[inline]
    fn eat(&mut self, expected: TokenKind<'_>) -> bool {
        if self.cur.kind.is(expected) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_word(&mut self, word: &str) -> bool {
        if matches!(self.cur.kind, TokenKind::Word(w) if w == word) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_word(&mut self, word: &str) -> Result<(), ParseError> {
        if self.eat_word(word) {
            Ok(())
        } else {
            Err(self.err(
                self.cur.offset,
                format!("expected `{word}`, found {:?}", self.cur.kind),
            ))
        }
    }

    fn expect_string(&mut self) -> Result<&'a str, ParseError> {
        match self.cur.kind {
            TokenKind::StringLit(s) => {
                self.bump();
                Ok(s)
            }
            _ => Err(self.err(
                self.cur.offset,
                format!("expected string literal, found {:?}", self.cur.kind),
            )),
        }
    }

    /// What follows `module asm`: a line, or since LLVM 23 what the assembler is told about
    /// the target and any number of lines.
    fn parse_module_asm(&mut self, lines: &mut Vec<&'a str>) -> Result<(), ParseError> {
        if self.cur.kind.is(TokenKind::LParen) {
            loop {
                self.bump();
                if !matches!(self.cur.kind, TokenKind::Word("target_features" | "target_cpu")) {
                    return Err(self.err(self.cur.offset, format!("unknown property of module assembly {:?}", self.cur.kind)));
                }
                self.bump();
                self.expect(TokenKind::Colon)?;
                self.expect_string()?;
                if !self.cur.kind.is(TokenKind::Comma) {
                    break;
                }
            }
            self.expect(TokenKind::RParen)?;
        }
        lines.push(self.expect_string()?);
        while let TokenKind::StringLit(line) = self.cur.kind {
            self.bump();
            lines.push(line);
        }
        Ok(())
    }

    /// An alignment in bytes: a power of two up to 2^32, like in LLVM.
    fn expect_align(&mut self) -> Result<u64, ParseError> {
        let off = self.cur.offset;
        let n = self.expect_u64()?;
        if !n.is_power_of_two() || n > 1 << 32 {
            return Err(self.err(off, format!("alignment {n} is not a power of two up to 2^32")));
        }
        Ok(n)
    }

    fn expect_u64(&mut self) -> Result<u64, ParseError> {
        match self.cur.kind {
            TokenKind::Int(s) => {
                let off = self.cur.offset;
                self.bump();
                s.parse::<u64>()
                    .map_err(|_| self.err(off, format!("invalid unsigned integer `{s}`")))
            }
            _ => Err(self.err(
                self.cur.offset,
                format!("expected integer, found {:?}", self.cur.kind),
            )),
        }
    }

    fn expect_u32(&mut self) -> Result<u32, ParseError> {
        match self.cur.kind {
            TokenKind::Int(s) => {
                let off = self.cur.offset;
                self.bump();
                s.parse::<u32>()
                    .map_err(|_| self.err(off, format!("invalid u32 integer `{s}`")))
            }
            _ => Err(self.err(
                self.cur.offset,
                format!("expected integer, found {:?}", self.cur.kind),
            )),
        }
    }

    fn parse_local_ref(&mut self) -> Result<LocalRef<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::LocalId(id) => {
                self.bump();
                Ok(LocalRef::Numbered(id))
            }
            TokenKind::LocalName(s) | TokenKind::LocalQuoted(s) => {
                self.bump();
                Ok(LocalRef::Named(s))
            }
            _ => Err(self.err(
                self.cur.offset,
                format!("expected local identifier, found {:?}", self.cur.kind),
            )),
        }
    }

    fn parse_global_ref(&mut self) -> Result<GlobalRef<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::GlobalId(id) => {
                self.bump();
                Ok(GlobalRef::Numbered(id))
            }
            TokenKind::GlobalName(s) | TokenKind::GlobalQuoted(s) => {
                self.bump();
                Ok(GlobalRef::Named(s))
            }
            _ => Err(self.err(
                self.cur.offset,
                format!("expected global identifier, found {:?}", self.cur.kind),
            )),
        }
    }

    /// Skip a balanced `(...)`, `[...]`, or `{...}` group starting at the opening delimiter.
    fn skip_balanced(&mut self, open: TokenKind<'_>, close: TokenKind<'_>) -> Result<(), ParseError> {
        self.expect(open)?;
        self.skip_balanced_rest(open, close)
    }

    /// Skip to just past the `close` that matches an `open` the caller already consumed.
    fn skip_balanced_rest(&mut self, open: TokenKind<'_>, close: TokenKind<'_>) -> Result<(), ParseError> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.cur.kind {
                TokenKind::Eof => {
                    return Err(self.err(self.cur.offset, format!("unclosed {open:?} at EOF")));
                }
                TokenKind::Error(e) => {
                    return Err(self.err(self.cur.offset, e));
                }
                k if k.is(open) => {
                    depth += 1;
                    if depth > MAX_NESTING_DEPTH {
                        return Err(self.unsupported(
                            self.cur.offset,
                            UnsupportedKind::NestingLimit,
                            "",
                        ));
                    }
                    self.bump();
                }
                k if k.is(close) => {
                    depth -= 1;
                    self.bump();
                }
                _ => {
                    self.bump();
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Top-level module parsing
    // -------------------------------------------------------------------------

    fn parse_module(&mut self) -> Result<Module<'a>, ParseError> {
        let mut module = Module::default();

        while !self.cur.kind.is(TokenKind::Eof) {
            match self.cur.kind {
                TokenKind::Error(msg) => return Err(self.err(self.cur.offset, msg)),
                TokenKind::Word("source_filename") => {
                    self.bump();
                    self.expect(TokenKind::Equals)?;
                    module.source_filename = Some(self.expect_string()?);
                }
                TokenKind::Word("target") => {
                    self.bump();
                    match self.cur.kind {
                        TokenKind::Word("datalayout") => {
                            self.bump();
                            self.expect(TokenKind::Equals)?;
                            module.target_datalayout = Some(self.expect_string()?);
                        }
                        TokenKind::Word("triple") => {
                            self.bump();
                            self.expect(TokenKind::Equals)?;
                            module.target_triple = Some(self.expect_string()?);
                        }
                        _ => {
                            return Err(self.err(
                                self.cur.offset,
                                format!("expected `datalayout` or `triple`, found {:?}", self.cur.kind),
                            ));
                        }
                    }
                }
                TokenKind::Word("module") => {
                    self.bump();
                    self.expect_word("asm")?;
                    self.parse_module_asm(&mut module.module_asm)?;
                }
                TokenKind::LocalName(name) | TokenKind::LocalQuoted(name) => {
                    self.bump();
                    self.expect(TokenKind::Equals)?;
                    self.expect_word("type")?;
                    let def = self.parse_struct_def()?;
                    module.named_types.insert(name, def);
                }
                TokenKind::LocalId(_) => {
                    // Numbered unnamed type definitions `%0 = type { ... }`.
                    let key = self.numbered_local_name(self.cur.offset);
                    self.bump();
                    self.expect(TokenKind::Equals)?;
                    self.expect_word("type")?;
                    let def = self.parse_struct_def()?;
                    module.named_types.insert(key, def);
                }
                TokenKind::ComdatIdent(name) => {
                    self.bump();
                    self.expect(TokenKind::Equals)?;
                    self.expect_word("comdat")?;
                    let kind = match self.cur.kind {
                        TokenKind::Word(w) => {
                            self.bump();
                            w
                        }
                        _ => {
                            return Err(self.err(
                                self.cur.offset,
                                format!("expected comdat selection kind, found {:?}", self.cur.kind),
                            ));
                        }
                    };
                    module.comdats.push(Comdat { name, kind });
                }
                TokenKind::GlobalName(_) | TokenKind::GlobalQuoted(_) | TokenKind::GlobalId(_) => {
                    self.parse_global_item(&mut module)?;
                }
                TokenKind::Word("declare") => {
                    let func = self.parse_function(true)?;
                    module.functions.push(func);
                }
                TokenKind::Word("define") => {
                    let func = self.parse_function(false)?;
                    module.functions.push(func);
                }
                TokenKind::Word("attributes") => {
                    self.bump();
                    let id = match self.cur.kind {
                        TokenKind::AttrGroupId(id) => {
                            self.bump();
                            id
                        }
                        _ => {
                            return Err(self.err(
                                self.cur.offset,
                                format!("expected `#N`, found {:?}", self.cur.kind),
                            ));
                        }
                    };
                    self.expect(TokenKind::Equals)?;
                    self.expect(TokenKind::LBrace)?;
                    let mut attrs = Vec::new();
                    while !self.cur.kind.is(TokenKind::RBrace) && !self.cur.kind.is(TokenKind::Eof) {
                        attrs.push(self.parse_attr()?);
                    }
                    self.expect(TokenKind::RBrace)?;
                    module.attr_groups.insert(id, attrs);
                }
                TokenKind::MetadataId(id) => {
                    self.bump();
                    self.expect(TokenKind::Equals)?;
                    self.parse_metadata_def(id, &mut module.debug)?;
                }
                TokenKind::MetadataName(name) => {
                    self.bump();
                    self.expect(TokenKind::Equals)?;
                    if name == "llvm.module.flags" {
                        self.module_flag_refs = self.parse_md_ref_list(name)?;
                    } else if name == "llvm.linker.options" {
                        self.linker_option_refs = self.parse_md_ref_list(name)?;
                    } else {
                        self.skip_metadata_value()?;
                    }
                }
                TokenKind::Word("uselistorder") | TokenKind::Word("uselistorder_bb") => {
                    self.skip_uselistorder()?;
                }
                TokenKind::Word(other) => {
                    let off = self.cur.offset;
                    return Err(self.unsupported(
                        off,
                        UnsupportedKind::UnknownTopLevel(other.to_string()),
                        "",
                    ));
                }
                _ => {
                    return Err(self.err(
                        self.cur.offset,
                        format!("unexpected token at top level: {:?}", self.cur.kind),
                    ));
                }
            }
        }

        module.module_flags = self.resolve_module_flags()?;
        module.linker_options = self.resolve_linker_options()?;
        module.nonnegative_i64 = self.range_refs.iter().filter_map(|&(at, id)| self.nonnegative_i64.contains(&id).then_some(at)).collect();
        Ok(module)
    }

    /// Slice of the digits after `%` for a numbered local at `offset` (zero-copy type key).
    fn numbered_local_name(&self, offset: usize) -> &'a str {
        let bytes = self.src.as_bytes();
        let start = (offset + 1).min(bytes.len());
        let mut end = start;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        &self.src[start..end]
    }

    /// Parse the `!{!0, !1, ...}` operand list of the named metadata `name`:
    /// each reference with the place of the list.
    fn parse_md_ref_list(&mut self, name: &str) -> Result<Vec<(u32, usize)>, ParseError> {
        let list_off = self.cur.offset;
        let mut refs = Vec::new();
        self.expect(TokenKind::Bang)?;
        self.expect(TokenKind::LBrace)?;
        while !self.cur.kind.is(TokenKind::RBrace) {
            match self.cur.kind {
                TokenKind::MetadataId(id) => {
                    self.bump();
                    refs.push((id, list_off));
                }
                _ => {
                    return Err(self.err(
                        self.cur.offset,
                        format!("expected `!N` in `!{name}`, found {:?}", self.cur.kind),
                    ));
                }
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBrace)?;
        Ok(refs)
    }

    /// Resolve the `!llvm.linker.options` references against the tuples of strings seen.
    fn resolve_linker_options(&mut self) -> Result<Vec<Vec<&'a str>>, ParseError> {
        let mut tuples = std::mem::take(&mut self.string_tuples);
        let refs = std::mem::take(&mut self.linker_option_refs);
        refs.into_iter()
            .map(|(id, off)| match tuples.get_mut(&id) {
                Some(args) => Ok(args.clone()),
                None => Err(self.err(off, format!("`!llvm.linker.options` entry !{id} is not a tuple of strings"))),
            })
            .collect()
    }

    /// Resolve the `!llvm.module.flags` references against the flag-shaped tuples seen.
    /// A reference to anything else is malformed IR and is reported, never dropped.
    fn resolve_module_flags(&mut self) -> Result<Vec<ModuleFlag<'a>>, ParseError> {
        let refs = std::mem::take(&mut self.module_flag_refs);
        let mut flags = Vec::with_capacity(refs.len());
        for (id, off) in refs {
            match self.flag_tuples.get(&id) {
                Some(flag) => flags.push(*flag),
                None => {
                    return Err(self.err(
                        off,
                        format!("`!llvm.module.flags` entry !{id} is not a `!{{iN <behavior>, !\"key\", <value>}}` tuple"),
                    ));
                }
            }
        }
        self.flag_tuples = FxHashMap::default();
        Ok(flags)
    }

    fn skip_uselistorder(&mut self) -> Result<(), ParseError> {
        self.bump();
        while !self.cur.kind.is(TokenKind::LBrace) && !self.cur.kind.is(TokenKind::Eof) {
            self.bump();
        }
        if self.cur.kind.is(TokenKind::LBrace) {
            self.skip_balanced(TokenKind::LBrace, TokenKind::RBrace)?;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Types
    // -------------------------------------------------------------------------

    fn parse_struct_def(&mut self) -> Result<StructDef<'a>, ParseError> {
        if self.eat_word("opaque") {
            return Ok(StructDef::Opaque);
        }
        let ty = self.parse_type()?;
        match ty {
            Type::Struct { packed, fields } => Ok(StructDef::Body { packed, fields }),
            other => Err(self.err(
                self.cur.offset,
                format!("expected struct type in named type definition, found {other:?}"),
            )),
        }
    }

    fn parse_type(&mut self) -> Result<Type<'a>, ParseError> {
        self.enter_nested()?;
        let result = self.parse_type_inner();
        self.leave_nested();
        result
    }

    fn parse_type_inner(&mut self) -> Result<Type<'a>, ParseError> {
        let off = self.cur.offset;
        let base = match self.cur.kind {
            // Nearly every integer type of C code.
            TokenKind::Word("i8") => {
                self.bump();
                Type::Int(8)
            }
            TokenKind::Word("i16") => {
                self.bump();
                Type::Int(16)
            }
            TokenKind::Word("i32") => {
                self.bump();
                Type::Int(32)
            }
            TokenKind::Word("i64") => {
                self.bump();
                Type::Int(64)
            }
            TokenKind::Word("void") => {
                self.bump();
                Type::Void
            }
            TokenKind::Word("half") => {
                self.bump();
                Type::Half
            }
            TokenKind::Word("bfloat") => {
                self.bump();
                Type::BFloat
            }
            TokenKind::Word("float") => {
                self.bump();
                Type::Float
            }
            TokenKind::Word("double") => {
                self.bump();
                Type::Double
            }
            TokenKind::Word("x86_fp80") => {
                self.bump();
                Type::X86Fp80
            }
            TokenKind::Word("fp128") => {
                self.bump();
                Type::Fp128
            }
            TokenKind::Word("ppc_fp128") => {
                self.bump();
                Type::PpcFp128
            }
            TokenKind::Word("label") => {
                self.bump();
                Type::Label
            }
            TokenKind::Word("token") => {
                self.bump();
                Type::Token
            }
            TokenKind::Word("metadata") => {
                self.bump();
                Type::Metadata
            }
            TokenKind::Word("ptr") => {
                self.bump();
                let addrspace = if self.eat_word("addrspace") {
                    self.expect(TokenKind::LParen)?;
                    let n = self.expect_u32()?;
                    self.expect(TokenKind::RParen)?;
                    n
                } else {
                    0
                };
                Type::Ptr(addrspace)
            }
            TokenKind::Word(w) if w.starts_with('i') && w.len() > 1 && w[1..].bytes().all(|b| b.is_ascii_digit()) => {
                self.bump();
                let bits = w[1..]
                    .parse::<u32>()
                    .map_err(|_| self.err(off, format!("invalid integer type width `{w}`")))?;
                if bits == 0 || bits > (1 << 23) {
                    return Err(self.err(off, format!("integer bit width out of range: `{w}`")));
                }
                Type::Int(bits)
            }
            TokenKind::LBracket => {
                self.bump();
                let len = self.expect_u64()?;
                self.expect_word("x")?;
                let elem = self.parse_type()?;
                self.expect(TokenKind::RBracket)?;
                Type::Array(len, Box::new(elem))
            }
            TokenKind::LBrace => {
                self.bump();
                let fields = self.parse_type_list(TokenKind::RBrace)?;
                self.expect(TokenKind::RBrace)?;
                Type::Struct {
                    packed: false,
                    fields,
                }
            }
            TokenKind::LAngle => {
                self.bump();
                if self.eat(TokenKind::LBrace) {
                    let fields = self.parse_type_list(TokenKind::RBrace)?;
                    self.expect(TokenKind::RBrace)?;
                    self.expect(TokenKind::RAngle)?;
                    Type::Struct {
                        packed: true,
                        fields,
                    }
                } else {
                    let scalable = if self.eat_word("vscale") {
                        self.expect_word("x")?;
                        true
                    } else {
                        false
                    };
                    let count = self.expect_u32()?;
                    self.expect_word("x")?;
                    let elem = self.parse_type()?;
                    self.expect(TokenKind::RAngle)?;
                    Type::Vector {
                        count,
                        scalable,
                        elem: Box::new(elem),
                    }
                }
            }
            TokenKind::LocalName(name) | TokenKind::LocalQuoted(name) => {
                self.bump();
                Type::NamedStruct(name)
            }
            TokenKind::LocalId(_) => {
                let name = self.numbered_local_name(off);
                self.bump();
                Type::NamedStruct(name)
            }
            TokenKind::Word(w) => {
                return Err(self.unsupported(
                    off,
                    UnsupportedKind::UnknownType(w.to_string()),
                    "",
                ));
            }
            _ => {
                return Err(self.err(off, format!("expected type, found {:?}", self.cur.kind)));
            }
        };

        // Check for typed pointer syntax immediately after base type (`i8*`, `%T*`, etc.).
        if self.cur.kind.is(TokenKind::Star) {
            return Err(self.unsupported(
                self.cur.offset,
                UnsupportedKind::TypedPointers,
                format!("pointer suffix `*` on {base:?}"),
            ));
        }
        // `i8 addrspace(1)*`: only a typed pointer puts `addrspace` after a non-`ptr` type.
        if !base.is_ptr() && self.cur.kind == TokenKind::Word("addrspace") {
            return Err(self.unsupported(
                self.cur.offset,
                UnsupportedKind::TypedPointers,
                format!("`addrspace(N)*` pointer suffix on {base:?}"),
            ));
        }

        // Function type suffix: `ret_ty (param_ty, ...)`.
        if self.cur.kind.is(TokenKind::LParen) {
            self.bump();
            let mut params = Vec::new();
            let mut varargs = false;
            if !self.cur.kind.is(TokenKind::RParen) {
                loop {
                    if self.eat(TokenKind::Ellipsis) {
                        varargs = true;
                        break;
                    }
                    params.push(self.parse_type()?);
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
            }
            self.expect(TokenKind::RParen)?;
            let fn_ty = Type::Func {
                ret: Box::new(base),
                params,
                varargs,
            };
            // Reject legacy function pointers `void (i32)*` and `void (i32) addrspace(1)*`.
            if matches!(self.cur.kind, TokenKind::Star | TokenKind::Word("addrspace")) {
                return Err(self.unsupported(
                    self.cur.offset,
                    UnsupportedKind::TypedPointers,
                    "typed function pointer `*`",
                ));
            }
            return Ok(fn_ty);
        }

        Ok(base)
    }

    fn parse_type_list(&mut self, close: TokenKind<'_>) -> Result<Vec<Type<'a>>, ParseError> {
        let mut list = Vec::new();
        if self.cur.kind.is(close) {
            return Ok(list);
        }
        loop {
            list.push(self.parse_type()?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        Ok(list)
    }

    // -------------------------------------------------------------------------
    // Globals, aliases, ifuncs
    // -------------------------------------------------------------------------

    fn parse_global_item(&mut self, module: &mut Module<'a>) -> Result<(), ParseError> {
        let name = self.parse_global_ref()?;
        self.expect(TokenKind::Equals)?;

        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;
        let mut dso_local = false;
        let mut thread_local = None;
        let mut unnamed_addr = UnnamedAddr::None;
        let mut addrspace = 0u32;
        let mut externally_initialized = false;

        // Prefix modifiers can appear in flexible order in LLVM IR.
        loop {
            if let Some(l) = self.try_parse_linkage() {
                linkage = l;
            } else if let Some(v) = self.try_parse_visibility() {
                visibility = v;
            } else if self.eat_word("dso_local") {
                dso_local = true;
            } else if self.eat_word("dso_preemptable") {
                dso_local = false;
            } else if self.eat_word("dllimport") || self.eat_word("dllexport") {
                // Accepted and ignored in AST for now.
            } else if self.eat_word("thread_local") {
                let model = if self.eat(TokenKind::LParen) {
                    let m = match self.cur.kind {
                        TokenKind::Word("localdynamic") => ThreadLocalModel::LocalDynamic,
                        TokenKind::Word("initialexec") => ThreadLocalModel::InitialExec,
                        TokenKind::Word("localexec") => ThreadLocalModel::LocalExec,
                        TokenKind::Word("generaldynamic") => ThreadLocalModel::GeneralDynamic,
                        _ => {
                            return Err(self.err(
                                self.cur.offset,
                                format!("unknown thread_local model {:?}", self.cur.kind),
                            ));
                        }
                    };
                    self.bump();
                    self.expect(TokenKind::RParen)?;
                    m
                } else {
                    ThreadLocalModel::GeneralDynamic
                };
                thread_local = Some(model);
            } else if self.eat_word("unnamed_addr") {
                unnamed_addr = UnnamedAddr::UnnamedAddr;
            } else if self.eat_word("local_unnamed_addr") {
                unnamed_addr = UnnamedAddr::LocalUnnamedAddr;
            } else if self.eat_word("addrspace") {
                self.expect(TokenKind::LParen)?;
                addrspace = self.expect_u32()?;
                self.expect(TokenKind::RParen)?;
            } else if self.eat_word("externally_initialized") {
                externally_initialized = true;
            } else {
                break;
            }
        }

        if self.eat_word("alias") {
            let ty = self.parse_type()?;
            self.expect(TokenKind::Comma)?;
            // LLVM writes no type before a constant expression here.
            let expr = matches!(self.cur.kind, TokenKind::Word("getelementptr" | "bitcast" | "addrspacecast" | "inttoptr"));
            let aliasee_ty = if expr { Type::Ptr(0) } else { self.parse_type()? };
            let aliasee = self.parse_constant()?;
            // Optional trailing partition/metadata.
            self.skip_global_trailing_clauses(&mut None, &mut None, &mut None, &mut Vec::new(), &mut Vec::new())?;
            module.aliases.push(GlobalAlias {
                name,
                linkage,
                visibility,
                dso_local,
                thread_local,
                unnamed_addr,
                ty,
                aliasee_ty,
                aliasee,
            });
            return Ok(());
        }

        if self.eat_word("ifunc") {
            let ty = self.parse_type()?;
            self.expect(TokenKind::Comma)?;
            let resolver_ty = self.parse_type()?;
            let resolver = self.parse_constant()?;
            self.skip_global_trailing_clauses(&mut None, &mut None, &mut None, &mut Vec::new(), &mut Vec::new())?;
            module.ifuncs.push(GlobalIfunc {
                name,
                linkage,
                visibility,
                dso_local,
                ty,
                resolver_ty,
                resolver,
            });
            return Ok(());
        }

        let is_constant = if self.eat_word("constant") {
            true
        } else if self.eat_word("global") {
            false
        } else {
            return Err(self.err(
                self.cur.offset,
                format!("expected `global`, `constant`, `alias`, or `ifunc`, found {:?}", self.cur.kind),
            ));
        };

        let ty = self.parse_type()?;

        // Initializer is omitted for external declarations (`@x = external global i32, align 4`).
        let initializer = if !self.is_global_clause_or_toplevel_start() {
            Some(self.parse_constant()?)
        } else {
            None
        };

        let mut section = None;
        let mut comdat = None;
        let mut align = None;
        let mut attrs = Vec::new();
        let mut attr_groups = Vec::new();
        self.skip_global_trailing_clauses(&mut section, &mut comdat, &mut align, &mut attrs, &mut attr_groups)?;

        module.globals.push(GlobalVar {
            name,
            linkage,
            visibility,
            dso_local,
            thread_local,
            unnamed_addr,
            addrspace,
            externally_initialized,
            is_constant,
            ty,
            initializer,
            section,
            comdat,
            align,
            attrs,
            attr_groups,
        });
        Ok(())
    }

    fn is_global_clause_or_toplevel_start(&mut self) -> bool {
        match self.cur.kind {
            TokenKind::Eof
            | TokenKind::Comma
            | TokenKind::AttrGroupId(_)
            | TokenKind::LocalName(_)
            | TokenKind::LocalQuoted(_)
            | TokenKind::LocalId(_)
            | TokenKind::ComdatIdent(_)
            | TokenKind::MetadataId(_)
            | TokenKind::MetadataName(_)
            | TokenKind::Word(
                "define"
                    | "declare"
                    | "attributes"
                    | "target"
                    | "source_filename"
                    | "module"
                    | "uselistorder"
                    | "uselistorder_bb"
                    | "section"
                    | "partition"
                    | "comdat"
                    | "align"
                    | "code_model"
                    | "sanitize_address"
                    | "no_sanitize_address"
                    | "sanitize_hwaddress"
                    | "no_sanitize_hwaddress"
                    | "sanitize_memtag"
                    | "sanitize_thread"
                    | "no_sanitize_coverage",
            ) => true,
            // Distinguish `@init_sym` (global initializer) from `@next_global = ...` (next top-level item).
            TokenKind::GlobalName(_) | TokenKind::GlobalQuoted(_) | TokenKind::GlobalId(_) => {
                self.peek_next().kind.is(TokenKind::Equals)
            }
            _ => false,
        }
    }

    fn skip_global_trailing_clauses(
        &mut self,
        section: &mut Option<&'a str>,
        comdat: &mut Option<&'a str>,
        align: &mut Option<u64>,
        attrs: &mut Vec<Attr<'a>>,
        attr_groups: &mut Vec<u32>,
    ) -> Result<(), ParseError> {
        loop {
            if self.eat(TokenKind::Comma) {
                if self.eat_word("section") {
                    *section = Some(self.expect_string()?);
                } else if self.eat_word("partition") {
                    let _ = self.expect_string()?;
                } else if self.eat_word("comdat") {
                    if self.eat(TokenKind::LParen) {
                        if let TokenKind::ComdatIdent(c) = self.cur.kind {
                            self.bump();
                            *comdat = Some(c);
                        }
                        self.expect(TokenKind::RParen)?;
                    } else {
                        *comdat = Some("");
                    }
                } else if self.eat_word("align") {
                    *align = Some(self.expect_align()?);
                } else if self.eat_word("code_model") {
                    let _ = self.expect_string()?;
                } else if matches!(self.cur.kind, TokenKind::MetadataName(_)) {
                    self.bump();
                    self.skip_metadata_value()?;
                } else if matches!(self.cur.kind, TokenKind::Word(_)) {
                    attrs.push(self.parse_attr()?);
                } else {
                    return Err(self.err(
                        self.cur.offset,
                        format!("unexpected token in global trailing clause: {:?}", self.cur.kind),
                    ));
                }
            } else if let TokenKind::AttrGroupId(id) = self.cur.kind {
                self.bump();
                attr_groups.push(id);
            } else if matches!(self.cur.kind, TokenKind::Word("sanitize_address" | "no_sanitize_address" | "sanitize_hwaddress" | "no_sanitize_hwaddress" | "sanitize_memtag" | "sanitize_thread" | "no_sanitize_coverage" | "no_sanitize_bounds")) {
                attrs.push(self.parse_attr()?);
            } else {
                break;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Functions
    // -------------------------------------------------------------------------

    fn parse_function(&mut self, is_declaration: bool) -> Result<Function<'a>, ParseError> {
        self.bump(); // consume `define` or `declare`

        let mut dbg = None;
        let mut metadata_attachments = Vec::new();
        // Declarations print their metadata attachments right after `declare`
        // (`declare !kcfi_type !3 void @f()`).
        while let TokenKind::MetadataName(name) = self.cur.kind {
            self.bump();
            let id = self.parse_metadata_attachment_value()?;
            if name == "dbg" {
                dbg = id;
            } else {
                metadata_attachments.push(name);
            }
        }

        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;
        let mut dso_local = false;
        let mut unnamed_addr = UnnamedAddr::None;
        let mut cconv = CallConv::C;

        loop {
            if let Some(l) = self.try_parse_linkage() {
                linkage = l;
            } else if let Some(v) = self.try_parse_visibility() {
                visibility = v;
            } else if self.eat_word("dso_local") {
                dso_local = true;
            } else if self.eat_word("dso_preemptable") {
                dso_local = false;
            } else if self.eat_word("dllimport") || self.eat_word("dllexport") {
                // ignore
            } else if let Some(cc) = self.try_parse_cconv()? {
                cconv = cc;
            } else {
                break;
            }
        }

        // Return attributes precede the return type.
        let mut ret_attrs = Vec::new();
        while self.is_return_attr_start() {
            ret_attrs.push(self.parse_attr()?);
        }

        let ret_ty = self.parse_type()?;
        let name = self.parse_global_ref()?;
        self.cur_func = match name {
            GlobalRef::Named(s) => Some(s.to_string()),
            GlobalRef::Numbered(id) => Some(id.to_string()),
        };

        // Parameters.
        self.expect(TokenKind::LParen)?;
        let mut params = Vec::new();
        let mut varargs = false;
        if !self.cur.kind.is(TokenKind::RParen) {
            loop {
                if self.eat(TokenKind::Ellipsis) {
                    varargs = true;
                    break;
                }
                let ty = self.parse_type()?;
                let mut attrs = Vec::new();
                while matches!(self.cur.kind, TokenKind::Word(_) | TokenKind::StringLit(_)) {
                    attrs.push(self.parse_attr()?);
                }
                let param_name = match self.cur.kind {
                    TokenKind::LocalId(_) | TokenKind::LocalName(_) | TokenKind::LocalQuoted(_) => {
                        Some(self.parse_local_ref()?)
                    }
                    _ => None,
                };
                params.push(Param {
                    ty,
                    attrs,
                    name: param_name,
                });
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen)?;

        // Post-parameter clauses (unnamed_addr, addrspace, attrs, #N, section, comdat, align, gc, prefix, prologue, personality, !dbg).
        let mut fn_attrs = Vec::new();
        let mut attr_groups = Vec::new();
        let mut section = None;
        let mut comdat = None;
        let mut align = None;
        let mut gc = None;
        let mut personality = None;
        let mut prefix = None;
        let mut prologue = None;

        loop {
            match self.cur.kind {
                TokenKind::LBrace | TokenKind::Eof => break,
                TokenKind::AttrGroupId(id) => {
                    self.bump();
                    attr_groups.push(id);
                }
                TokenKind::Word("unnamed_addr") => {
                    self.bump();
                    unnamed_addr = UnnamedAddr::UnnamedAddr;
                }
                TokenKind::Word("local_unnamed_addr") => {
                    self.bump();
                    unnamed_addr = UnnamedAddr::LocalUnnamedAddr;
                }
                TokenKind::Word("addrspace") => {
                    self.bump();
                    self.expect(TokenKind::LParen)?;
                    let _ = self.expect_u32()?;
                    self.expect(TokenKind::RParen)?;
                }
                TokenKind::Word("section") => {
                    self.bump();
                    section = Some(self.expect_string()?);
                }
                TokenKind::Word("partition") => {
                    self.bump();
                    let _ = self.expect_string()?;
                }
                TokenKind::Word("comdat") => {
                    self.bump();
                    if self.eat(TokenKind::LParen) {
                        if let TokenKind::ComdatIdent(c) = self.cur.kind {
                            self.bump();
                            comdat = Some(c);
                        }
                        self.expect(TokenKind::RParen)?;
                    } else {
                        comdat = Some("");
                    }
                }
                TokenKind::Word("align") => {
                    self.bump();
                    align = Some(self.expect_align()?);
                }
                TokenKind::Word("gc") => {
                    self.bump();
                    gc = Some(self.expect_string()?);
                }
                TokenKind::Word(kw @ ("prefix" | "prologue")) => {
                    self.bump();
                    let ty = self.parse_type()?;
                    let val = self.parse_constant()?;
                    if kw == "prefix" {
                        prefix = Some((ty, val));
                    } else {
                        prologue = Some((ty, val));
                    }
                }
                TokenKind::Word("personality") => {
                    self.bump();
                    let pty = self.parse_type()?;
                    let pval = self.parse_constant()?;
                    personality = Some((pty, pval));
                }
                TokenKind::MetadataName(mname) => {
                    // Distinguish `!dbg !10` (attachment) from `!llvm.ident = !{...}` (next top-level item).
                    if self.peek_next().kind.is(TokenKind::Equals) {
                        break;
                    }
                    self.bump();
                    let id = self.parse_metadata_attachment_value()?;
                    if mname == "dbg" {
                        dbg = id;
                    } else {
                        metadata_attachments.push(mname);
                    }
                }
                TokenKind::StringLit(_) => {
                    fn_attrs.push(self.parse_attr()?);
                }
                TokenKind::Word(w) => {
                    if is_declaration && is_toplevel_keyword(w) {
                        break;
                    }
                    fn_attrs.push(self.parse_attr()?);
                }
                _ => {
                    if is_declaration {
                        break;
                    }
                    return Err(self.err(
                        self.cur.offset,
                        format!("unexpected token in function header: {:?}", self.cur.kind),
                    ));
                }
            }
        }

        let blocks = if self.ranges.is_some() {
            let start = self.cur.offset;
            if !is_declaration {
                self.skip_balanced(TokenKind::LBrace, TokenKind::RBrace)?;
            }
            self.ranges.as_mut().unwrap().push(start..self.cur.offset);
            Vec::new()
        } else if is_declaration {
            Vec::new()
        } else {
            self.parse_function_body(&params)?
        };

        self.cur_func = None;

        Ok(Function {
            name,
            is_declaration,
            linkage,
            visibility,
            dso_local,
            unnamed_addr,
            cconv,
            ret_attrs,
            ret_ty,
            params,
            varargs,
            fn_attrs,
            attr_groups,
            section,
            comdat,
            align,
            gc,
            personality,
            prefix,
            prologue,
            dbg,
            metadata_attachments,
            blocks,
        })
    }

    // Parameters, blocks and non-void results share one LLVM slot counter.
    // Explicit numbers may skip slots. Named locals don't consume any.
    fn local_slot(
        &self,
        next: &mut u32,
        name: Option<LocalRef<'a>>,
        offset: usize,
    ) -> Result<LocalRef<'a>, ParseError> {
        let id = name.unwrap_or(LocalRef::Numbered(*next));
        if let LocalRef::Numbered(n) = id {
            if n < *next {
                return Err(self.err(offset, format!("expected local number >= {next}, got {n}")));
            }
            *next = n
                .checked_add(1)
                .ok_or_else(|| self.err(offset, "local number overflow"))?;
        }
        Ok(id)
    }

    fn parse_function_body(
        &mut self,
        params: &[Param<'a>],
    ) -> Result<Vec<BasicBlock<'a>>, ParseError> {
        self.expect(TokenKind::LBrace)?;
        let mut blocks: Vec<BasicBlock<'a>> = Vec::new();
        let mut next = 0;
        for param in params {
            self.local_slot(&mut next, param.name, self.cur.offset)?;
        }

        while !self.cur.kind.is(TokenKind::RBrace) && !self.cur.kind.is(TokenKind::Eof) {
            // Skip LLVM 19+ debug records (`#dbg_value(...)`, `#dbg_declare(...)`, etc.) anywhere in body.
            if matches!(self.cur.kind, TokenKind::DebugRecord(_)) {
                self.bump();
                if self.cur.kind.is(TokenKind::LParen) {
                    self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?;
                }
                continue;
            }

            // An instruction after a terminator starts a new block even
            // without a label. It can be referenced by branches and PHIs.
            let explicit = self.is_block_label();
            if explicit
                || blocks
                    .last()
                    .is_none_or(|b| b.insts.last().is_some_and(|i| i.kind.is_terminator()))
            {
                let offset = self.cur.offset;
                let label = if explicit {
                    Some(self.parse_block_label()?)
                } else {
                    None
                };
                blocks.push(BasicBlock {
                    label: Some(self.local_slot(&mut next, label, offset)?),
                    insts: Vec::new(),
                });
                if explicit {
                    continue;
                }
            }

            let mut inst = self.parse_inst()?;
            let produces_value = match &inst.kind {
                InstKind::Call { ret_ty, .. }
                | InstKind::Invoke { ret_ty, .. }
                | InstKind::CallBr { ret_ty, .. } => !ret_ty.is_void(),
                InstKind::Store { .. } | InstKind::Fence { .. } => false,
                kind => !kind.is_terminator(),
            };
            if produces_value {
                inst.dest = Some(self.local_slot(&mut next, inst.dest, inst.offset)?);
            } else if inst.dest.is_some() {
                return Err(self.err(inst.offset, "void instruction has a result"));
            }
            if let Some(bb) = blocks.last_mut() {
                bb.insts.push(inst);
            }
        }

        self.expect(TokenKind::RBrace)?;
        // A spare instruction slot holds the largest instruction variant.
        // Compact each completed block once, before retaining the whole module.
        for block in &mut blocks {
            block.insts.shrink_to_fit();
        }
        Ok(blocks)
    }

    fn is_block_label(&mut self) -> bool {
        matches!(
            self.cur.kind,
            TokenKind::Word(_) | TokenKind::Int(_) | TokenKind::StringLit(_)
        ) && self.peek_next().kind.is(TokenKind::Colon)
    }

    fn parse_block_label(&mut self) -> Result<LocalRef<'a>, ParseError> {
        let label = match self.cur.kind {
            TokenKind::Int(s) => {
                self.bump();
                match s.parse::<u32>() {
                    Ok(n) => LocalRef::Numbered(n),
                    Err(_) => LocalRef::Named(s),
                }
            }
            TokenKind::Word(s) | TokenKind::StringLit(s) => {
                self.bump();
                LocalRef::Named(s)
            }
            _ => {
                return Err(self.err(self.cur.offset, "expected basic block label"));
            }
        };
        self.expect(TokenKind::Colon)?;
        Ok(label)
    }

    // -------------------------------------------------------------------------
    // Instructions
    // -------------------------------------------------------------------------

    fn parse_inst(&mut self) -> Result<Inst<'a>, ParseError> {
        let offset = self.cur.offset;
        let dest = match self.cur.kind {
            TokenKind::LocalId(_) | TokenKind::LocalName(_) | TokenKind::LocalQuoted(_) => {
                let id = self.parse_local_ref()?;
                self.expect(TokenKind::Equals)?;
                Some(id)
            }
            _ => None,
        };

        let mut kind = match self.cur.kind {
            TokenKind::Word("alloca") => self.parse_alloca()?,
            TokenKind::Word("load") => self.parse_load()?,
            TokenKind::Word("store") => self.parse_store()?,
            TokenKind::Word("getelementptr") => self.parse_gep_inst()?,
            TokenKind::Word("fence") => self.parse_fence()?,
            TokenKind::Word("cmpxchg") => self.parse_cmpxchg()?,
            TokenKind::Word("atomicrmw") => self.parse_atomicrmw()?,
            TokenKind::Word("fneg") => self.parse_fneg()?,
            TokenKind::Word("icmp") => self.parse_icmp()?,
            TokenKind::Word("fcmp") => self.parse_fcmp()?,
            TokenKind::Word("select") => self.parse_select()?,
            TokenKind::Word("phi") => self.parse_phi()?,
            TokenKind::Word("br") => self.parse_br()?,
            TokenKind::Word("switch") => self.parse_switch()?,
            TokenKind::Word("ret") => self.parse_ret()?,
            TokenKind::Word("unreachable") => {
                self.bump();
                InstKind::Unreachable
            }
            TokenKind::Word("indirectbr") => self.parse_indirectbr()?,
            TokenKind::Word("tail" | "musttail" | "notail" | "call") => self.parse_call()?,
            TokenKind::Word("invoke") => self.parse_invoke()?,
            TokenKind::Word("callbr") => self.parse_callbr()?,
            TokenKind::Word("resume") => {
                self.bump();
                let ty = self.parse_type()?;
                let val = self.parse_operand()?;
                InstKind::Resume { ty, val }
            }
            TokenKind::Word("landingpad") => self.parse_landingpad()?,
            TokenKind::Word("extractvalue") => self.parse_extractvalue()?,
            TokenKind::Word("insertvalue") => self.parse_insertvalue()?,
            TokenKind::Word("extractelement") => self.parse_extractelement()?,
            TokenKind::Word("insertelement") => self.parse_insertelement()?,
            TokenKind::Word("shufflevector") => self.parse_shufflevector()?,
            TokenKind::Word("va_arg") => self.parse_va_arg()?,
            TokenKind::Word("freeze") => {
                self.bump();
                let ty = self.parse_type()?;
                let val = self.parse_operand()?;
                InstKind::Freeze { ty, val }
            }
            TokenKind::Word(w) => {
                if let Some(op) = parse_binary_op(w) {
                    self.parse_binary_inst(op)?
                } else if let Some(op) = parse_cast_op(w) {
                    self.parse_cast_inst(op)?
                } else {
                    return Err(self.unsupported(
                        self.cur.offset,
                        UnsupportedKind::UnknownInstruction(w.to_string()),
                        "",
                    ));
                }
            }
            _ => {
                return Err(self.err(
                    self.cur.offset,
                    format!("expected instruction opcode, found {:?}", self.cur.kind),
                ));
            }
        };

        let dbg = self.parse_trailing_inst_metadata(offset, &mut kind)?;
        Ok(Inst {
            dest,
            kind,
            dbg,
            offset,
        })
    }

    fn parse_trailing_inst_metadata(&mut self, offset: usize, kind: &mut InstKind<'a>) -> Result<Option<u32>, ParseError> {
        let mut dbg = None;
        // Zig's IR printer (`--verbose-llvm-ir`) writes `!unpredictable !{}`
        // after a `br` or a `switch` without the comma.
        let mut first = matches!(self.cur.kind, TokenKind::MetadataName(_));
        while first || self.cur.kind.is(TokenKind::Comma) && matches!(self.peek_next().kind, TokenKind::MetadataName(_)) {
            if !std::mem::take(&mut first) {
                self.bump(); // comma
            }
            let name = match self.bump().kind {
                TokenKind::MetadataName(s) => s,
                _ => unreachable!(),
            };
            let id = self.parse_metadata_attachment_value()?;
            if name == "dbg" {
                dbg = id;
            } else if name == "range"
                && let Some(id) = id
            {
                self.range_refs.push((offset, id));
            } else if let InstKind::Call { imprecise_release, no_arc_exceptions, .. } = kind {
                match name {
                    "clang.imprecise_release" => *imprecise_release = true,
                    "clang.arc.no_objc_arc_exceptions" => *no_arc_exceptions = true,
                    _ => {}
                }
            }
        }
        Ok(dbg)
    }

    fn parse_metadata_attachment_value(&mut self) -> Result<Option<u32>, ParseError> {
        match self.cur.kind {
            TokenKind::MetadataId(id) => {
                self.bump();
                Ok(Some(id))
            }
            _ => {
                self.skip_metadata_value()?;
                Ok(None)
            }
        }
    }

    fn parse_alloca(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `alloca`
        let inalloca = self.eat_word("inalloca");
        let swifterror = self.eat_word("swifterror");
        let ty = self.parse_type()?;
        let mut num_elements = None;
        let mut align = None;
        let mut addrspace = None;

        while self.cur.kind.is(TokenKind::Comma)
            && !matches!(self.peek_next().kind, TokenKind::MetadataName(_))
        {
            self.bump();
            if self.eat_word("align") {
                align = Some(self.expect_align()?);
            } else if self.eat_word("addrspace") {
                self.expect(TokenKind::LParen)?;
                addrspace = Some(self.expect_u32()?);
                self.expect(TokenKind::RParen)?;
            } else {
                let count_ty = self.parse_type()?;
                let count_val = self.parse_operand()?;
                num_elements = Some((count_ty, count_val));
            }
        }

        Ok(InstKind::Alloca {
            ty,
            num_elements,
            align,
            addrspace,
            inalloca,
            swifterror,
        })
    }

    fn parse_load(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `load`
        let mut is_atomic = false;
        let mut volatile = false;
        loop {
            if self.eat_word("atomic") {
                is_atomic = true;
            } else if self.eat_word("volatile") {
                volatile = true;
            } else {
                break;
            }
        }
        let ty = self.parse_type()?;
        self.expect(TokenKind::Comma)?;
        let ptr_ty = self.parse_type()?;
        let ptr = self.parse_operand()?;
        let atomic = if is_atomic {
            Some(self.parse_atomic_info()?)
        } else {
            None
        };
        let mut align = None;
        if self.cur.kind.is(TokenKind::Comma) && matches!(self.peek_next().kind, TokenKind::Word("align")) {
            self.bump();
            self.bump();
            align = Some(self.expect_align()?);
        }
        Ok(InstKind::Load {
            ty,
            ptr_ty,
            ptr,
            align,
            volatile,
            atomic,
        })
    }

    fn parse_store(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `store`
        let mut is_atomic = false;
        let mut volatile = false;
        loop {
            if self.eat_word("atomic") {
                is_atomic = true;
            } else if self.eat_word("volatile") {
                volatile = true;
            } else {
                break;
            }
        }
        let val_ty = self.parse_type()?;
        let val = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let ptr_ty = self.parse_type()?;
        let ptr = self.parse_operand()?;
        let atomic = if is_atomic {
            Some(self.parse_atomic_info()?)
        } else {
            None
        };
        let mut align = None;
        if self.cur.kind.is(TokenKind::Comma) && matches!(self.peek_next().kind, TokenKind::Word("align")) {
            self.bump();
            self.bump();
            align = Some(self.expect_align()?);
        }
        Ok(InstKind::Store {
            val_ty,
            val,
            ptr_ty,
            ptr,
            align,
            volatile,
            atomic,
        })
    }

    fn parse_gep_inst(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `getelementptr`
        let mut inbounds = false;
        loop {
            if self.eat_word("inbounds") {
                inbounds = true;
            } else if self.eat_word("nusw") || self.eat_word("nuw") {
                // Accepted and dropped (sound).
            } else if self.eat_word("inrange") {
                if self.cur.kind.is(TokenKind::LParen) {
                    self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?;
                }
            } else {
                break;
            }
        }
        let base_ty = self.parse_type()?;
        self.expect(TokenKind::Comma)?;
        let ptr_ty = self.parse_type()?;
        let ptr = self.parse_operand()?;
        let mut indices = Vec::new();
        while self.cur.kind.is(TokenKind::Comma)
            && !matches!(self.peek_next().kind, TokenKind::MetadataName(_))
        {
            self.bump();
            let _ = self.eat_word("inrange");
            let idx_ty = self.parse_type()?;
            let idx_val = self.parse_operand()?;
            indices.push((idx_ty, idx_val));
        }
        indices.shrink_to_fit();
        Ok(InstKind::GetElementPtr {
            inbounds,
            base_ty,
            ptr_ty,
            ptr,
            indices,
        })
    }

    fn parse_atomic_info(&mut self) -> Result<AtomicInfo<'a>, ParseError> {
        let syncscope = if self.eat_word("syncscope") {
            self.expect(TokenKind::LParen)?;
            let s = self.expect_string()?;
            self.expect(TokenKind::RParen)?;
            Some(s)
        } else {
            None
        };
        let ordering = self.parse_atomic_ordering()?;
        Ok(AtomicInfo {
            syncscope,
            ordering,
        })
    }

    fn parse_atomic_ordering(&mut self) -> Result<AtomicOrdering, ParseError> {
        let ord = match self.cur.kind {
            TokenKind::Word("unordered") => AtomicOrdering::Unordered,
            TokenKind::Word("monotonic") => AtomicOrdering::Monotonic,
            TokenKind::Word("acquire") => AtomicOrdering::Acquire,
            TokenKind::Word("release") => AtomicOrdering::Release,
            TokenKind::Word("acq_rel") => AtomicOrdering::AcqRel,
            TokenKind::Word("seq_cst") => AtomicOrdering::SeqCst,
            _ => {
                return Err(self.err(
                    self.cur.offset,
                    format!("expected atomic ordering, found {:?}", self.cur.kind),
                ));
            }
        };
        self.bump();
        Ok(ord)
    }

    fn parse_fence(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `fence`
        let info = self.parse_atomic_info()?;
        Ok(InstKind::Fence {
            syncscope: info.syncscope,
            ordering: info.ordering,
        })
    }

    fn parse_cmpxchg(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `cmpxchg`
        let mut weak = false;
        let mut volatile = false;
        loop {
            if self.eat_word("weak") {
                weak = true;
            } else if self.eat_word("volatile") {
                volatile = true;
            } else {
                break;
            }
        }
        let ptr_ty = self.parse_type()?;
        let ptr = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let cmp_ty = self.parse_type()?;
        let cmp = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let new_ty = self.parse_type()?;
        let new = self.parse_operand()?;
        let syncscope = if self.eat_word("syncscope") {
            self.expect(TokenKind::LParen)?;
            let s = self.expect_string()?;
            self.expect(TokenKind::RParen)?;
            Some(s)
        } else {
            None
        };
        let success_ordering = self.parse_atomic_ordering()?;
        let failure_ordering = self.parse_atomic_ordering()?;
        let mut align = None;
        if self.cur.kind.is(TokenKind::Comma) && matches!(self.peek_next().kind, TokenKind::Word("align")) {
            self.bump();
            self.bump();
            align = Some(self.expect_align()?);
        }
        Ok(InstKind::CmpXchg {
            weak,
            volatile,
            ptr_ty,
            ptr,
            cmp_ty,
            cmp,
            new_ty,
            new,
            syncscope,
            success_ordering,
            failure_ordering,
            align,
        })
    }

    fn parse_atomicrmw(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `atomicrmw`
        let volatile = self.eat_word("volatile");
        let op = match self.cur.kind {
            TokenKind::Word("xchg") => AtomicRmwOp::Xchg,
            TokenKind::Word("add") => AtomicRmwOp::Add,
            TokenKind::Word("sub") => AtomicRmwOp::Sub,
            TokenKind::Word("and") => AtomicRmwOp::And,
            TokenKind::Word("nand") => AtomicRmwOp::Nand,
            TokenKind::Word("or") => AtomicRmwOp::Or,
            TokenKind::Word("xor") => AtomicRmwOp::Xor,
            TokenKind::Word("max") => AtomicRmwOp::Max,
            TokenKind::Word("min") => AtomicRmwOp::Min,
            TokenKind::Word("umax") => AtomicRmwOp::UMax,
            TokenKind::Word("umin") => AtomicRmwOp::UMin,
            TokenKind::Word("fadd") => AtomicRmwOp::FAdd,
            TokenKind::Word("fsub") => AtomicRmwOp::FSub,
            TokenKind::Word("fmax") => AtomicRmwOp::FMax,
            TokenKind::Word("fmin") => AtomicRmwOp::FMin,
            TokenKind::Word("fmaximum") => AtomicRmwOp::FMaximum,
            TokenKind::Word("fminimum") => AtomicRmwOp::FMinimum,
            TokenKind::Word("fmaximumnum") => AtomicRmwOp::FMaximumNum,
            TokenKind::Word("fminimumnum") => AtomicRmwOp::FMinimumNum,
            TokenKind::Word("uinc_wrap") => AtomicRmwOp::UIncWrap,
            TokenKind::Word("udec_wrap") => AtomicRmwOp::UDecWrap,
            TokenKind::Word("usub_cond") => AtomicRmwOp::USubCond,
            TokenKind::Word("usub_sat") => AtomicRmwOp::USubSat,
            _ => {
                return Err(self.err(
                    self.cur.offset,
                    format!("expected atomicrmw op, found {:?}", self.cur.kind),
                ));
            }
        };
        self.bump();
        let ptr_ty = self.parse_type()?;
        let ptr = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let val_ty = self.parse_type()?;
        let val = self.parse_operand()?;
        let info = self.parse_atomic_info()?;
        let mut align = None;
        if self.cur.kind.is(TokenKind::Comma) && matches!(self.peek_next().kind, TokenKind::Word("align")) {
            self.bump();
            self.bump();
            align = Some(self.expect_align()?);
        }
        Ok(InstKind::AtomicRmw {
            volatile,
            op,
            ptr_ty,
            ptr,
            val_ty,
            val,
            syncscope: info.syncscope,
            ordering: info.ordering,
            align,
        })
    }

    fn parse_fast_math_flags(&mut self) -> FastMathFlags {
        let mut flags = FastMathFlags::default();
        loop {
            match self.cur.kind {
                TokenKind::Word("fast") => {
                    self.bump();
                    flags.fast = true;
                }
                TokenKind::Word("nnan") => {
                    self.bump();
                    flags.nnan = true;
                }
                TokenKind::Word("ninf") => {
                    self.bump();
                    flags.ninf = true;
                }
                TokenKind::Word("nsz") => {
                    self.bump();
                    flags.nsz = true;
                }
                TokenKind::Word("arcp") => {
                    self.bump();
                    flags.arcp = true;
                }
                TokenKind::Word("contract") => {
                    self.bump();
                    flags.contract = true;
                }
                TokenKind::Word("afn") => {
                    self.bump();
                    flags.afn = true;
                }
                TokenKind::Word("reassoc") => {
                    self.bump();
                    flags.reassoc = true;
                }
                _ => break,
            }
        }
        flags
    }

    fn parse_arith_flags(&mut self) -> ArithFlags {
        let mut flags = ArithFlags::default();
        loop {
            match self.cur.kind {
                TokenKind::Word("nuw") => {
                    self.bump();
                    flags.nuw = true;
                }
                TokenKind::Word("nsw") => {
                    self.bump();
                    flags.nsw = true;
                }
                TokenKind::Word("exact") => {
                    self.bump();
                    flags.exact = true;
                }
                TokenKind::Word("disjoint") => {
                    self.bump();
                    flags.disjoint = true;
                }
                TokenKind::Word("fast" | "nnan" | "ninf" | "nsz" | "arcp" | "contract" | "afn" | "reassoc") => {
                    flags.fast_math.merge(self.parse_fast_math_flags());
                }
                _ => break,
            }
        }
        flags
    }

    fn parse_binary_inst(&mut self, op: BinaryOp) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let flags = self.parse_arith_flags();
        let ty = self.parse_type()?;
        let lhs = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let rhs = self.parse_operand()?;
        Ok(InstKind::Binary {
            op,
            flags,
            ty,
            lhs,
            rhs,
        })
    }

    fn parse_fneg(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let flags = self.parse_fast_math_flags();
        let ty = self.parse_type()?;
        let val = self.parse_operand()?;
        Ok(InstKind::FNeg { flags, ty, val })
    }

    /// Cast flags after the opcode: `zext nneg`, `uitofp nneg`, `trunc nuw nsw`, and fast-math
    /// flags on the casts that produce a floating-point value (`fpext fast float %x to double`).
    fn parse_cast_flags(&mut self, op: CastOp) -> FastMathFlags {
        let takes_fmf = matches!(op, CastOp::FPTrunc | CastOp::FPExt | CastOp::SIToFP | CastOp::UIToFP);
        let mut fmf = FastMathFlags::default();
        loop {
            match self.cur.kind {
                TokenKind::Word("nneg" | "nuw" | "nsw") => {
                    self.bump();
                }
                TokenKind::Word("fast" | "nnan" | "ninf" | "nsz" | "arcp" | "contract" | "afn" | "reassoc")
                    if takes_fmf =>
                {
                    fmf.merge(self.parse_fast_math_flags());
                }
                _ => break,
            }
        }
        fmf
    }

    fn parse_cast_inst(&mut self, op: CastOp) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let fast_math = self.parse_cast_flags(op);
        let from_ty = self.parse_type()?;
        let val = self.parse_operand()?;
        self.expect_word("to")?;
        let to_ty = self.parse_type()?;
        Ok(InstKind::Cast {
            op,
            fast_math,
            from_ty,
            val,
            to_ty,
        })
    }

    fn parse_icmp(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let samesign = self.eat_word("samesign");
        let pred = self.parse_icmp_pred()?;
        let ty = self.parse_type()?;
        let lhs = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let rhs = self.parse_operand()?;
        Ok(InstKind::ICmp {
            pred,
            samesign,
            ty,
            lhs,
            rhs,
        })
    }

    fn parse_icmp_pred(&mut self) -> Result<ICmpPred, ParseError> {
        let pred = match self.cur.kind {
            TokenKind::Word("eq") => ICmpPred::Eq,
            TokenKind::Word("ne") => ICmpPred::Ne,
            TokenKind::Word("ugt") => ICmpPred::Ugt,
            TokenKind::Word("uge") => ICmpPred::Uge,
            TokenKind::Word("ult") => ICmpPred::Ult,
            TokenKind::Word("ule") => ICmpPred::Ule,
            TokenKind::Word("sgt") => ICmpPred::Sgt,
            TokenKind::Word("sge") => ICmpPred::Sge,
            TokenKind::Word("slt") => ICmpPred::Slt,
            TokenKind::Word("sle") => ICmpPred::Sle,
            _ => {
                return Err(self.err(
                    self.cur.offset,
                    format!("expected icmp predicate, found {:?}", self.cur.kind),
                ));
            }
        };
        self.bump();
        Ok(pred)
    }

    fn parse_fcmp(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let flags = self.parse_fast_math_flags();
        let pred = self.parse_fcmp_pred()?;
        let ty = self.parse_type()?;
        let lhs = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let rhs = self.parse_operand()?;
        Ok(InstKind::FCmp {
            pred,
            flags,
            ty,
            lhs,
            rhs,
        })
    }

    fn parse_fcmp_pred(&mut self) -> Result<FCmpPred, ParseError> {
        let pred = match self.cur.kind {
            TokenKind::Word("false") => FCmpPred::False,
            TokenKind::Word("oeq") => FCmpPred::Oeq,
            TokenKind::Word("ogt") => FCmpPred::Ogt,
            TokenKind::Word("oge") => FCmpPred::Oge,
            TokenKind::Word("olt") => FCmpPred::Olt,
            TokenKind::Word("ole") => FCmpPred::Ole,
            TokenKind::Word("one") => FCmpPred::One,
            TokenKind::Word("ord") => FCmpPred::Ord,
            TokenKind::Word("ueq") => FCmpPred::Ueq,
            TokenKind::Word("ugt") => FCmpPred::Ugt,
            TokenKind::Word("uge") => FCmpPred::Uge,
            TokenKind::Word("ult") => FCmpPred::Ult,
            TokenKind::Word("ule") => FCmpPred::Ule,
            TokenKind::Word("une") => FCmpPred::Une,
            TokenKind::Word("uno") => FCmpPred::Uno,
            TokenKind::Word("true") => FCmpPred::True,
            _ => {
                return Err(self.err(
                    self.cur.offset,
                    format!("expected fcmp predicate, found {:?}", self.cur.kind),
                ));
            }
        };
        self.bump();
        Ok(pred)
    }

    fn parse_select(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let flags = self.parse_fast_math_flags();
        let cond_ty = self.parse_type()?;
        let cond = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let true_ty = self.parse_type()?;
        let true_val = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let false_ty = self.parse_type()?;
        let false_val = self.parse_operand()?;
        Ok(InstKind::Select {
            flags,
            cond_ty,
            cond,
            true_ty,
            true_val,
            false_ty,
            false_val,
        })
    }

    fn parse_phi(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let _flags = self.parse_fast_math_flags();
        let ty = self.parse_type()?;
        let mut incoming = Vec::new();
        loop {
            self.expect(TokenKind::LBracket)?;
            let val = self.parse_operand()?;
            self.expect(TokenKind::Comma)?;
            let label = self.parse_local_ref()?;
            self.expect(TokenKind::RBracket)?;
            incoming.push((val, label));
            if self.cur.kind.is(TokenKind::Comma) && self.peek_next().kind.is(TokenKind::LBracket) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(InstKind::Phi { ty, incoming })
    }

    fn parse_br(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        if self.eat_word("label") {
            let target = self.parse_local_ref()?;
            Ok(InstKind::Br { target })
        } else {
            let cond_ty = self.parse_type()?;
            let cond = self.parse_operand()?;
            self.expect(TokenKind::Comma)?;
            self.expect_word("label")?;
            let true_target = self.parse_local_ref()?;
            self.expect(TokenKind::Comma)?;
            self.expect_word("label")?;
            let false_target = self.parse_local_ref()?;
            // Zig 0.17.1's --verbose-llvm-ir leaves an empty attachment
            // before branch weights. Consume only that extra separator.
            if self.cur.kind.is(TokenKind::Comma) && self.peek_next().kind.is(TokenKind::Comma) {
                self.bump();
                if !matches!(self.peek_next().kind, TokenKind::MetadataName("prof")) {
                    return Err(self.err(self.cur.offset, "expected !prof after extra branch separator"));
                }
            }
            Ok(InstKind::CondBr {
                cond_ty,
                cond,
                true_target,
                false_target,
            })
        }
    }

    fn parse_switch(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let ty = self.parse_type()?;
        let val = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        self.expect_word("label")?;
        let default_target = self.parse_local_ref()?;
        self.expect(TokenKind::LBracket)?;
        let mut cases = Vec::new();
        while !self.cur.kind.is(TokenKind::RBracket) && !self.cur.kind.is(TokenKind::Eof) {
            let _case_ty = self.parse_type()?;
            let case_val = self.parse_constant()?;
            self.expect(TokenKind::Comma)?;
            self.expect_word("label")?;
            let target = self.parse_local_ref()?;
            cases.push((case_val, target));
        }
        self.expect(TokenKind::RBracket)?;
        Ok(InstKind::Switch {
            ty,
            val,
            default_target,
            cases,
        })
    }

    fn parse_ret(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        if self.eat_word("void") {
            Ok(InstKind::Ret { value: None })
        } else {
            let ty = self.parse_type()?;
            let val = self.parse_operand()?;
            Ok(InstKind::Ret {
                value: Some((ty, val)),
            })
        }
    }

    fn parse_indirectbr(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let addr_ty = self.parse_type()?;
        let addr = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        self.expect(TokenKind::LBracket)?;
        let mut targets = Vec::new();
        while !self.cur.kind.is(TokenKind::RBracket) && !self.cur.kind.is(TokenKind::Eof) {
            self.expect_word("label")?;
            targets.push(self.parse_local_ref()?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBracket)?;
        Ok(InstKind::IndirectBr {
            addr_ty,
            addr,
            targets,
        })
    }

    fn parse_call_common(&mut self, must_tail: bool) -> Result<CallCommon<'a>, ParseError> {
        let fast_math = self.parse_fast_math_flags();
        let cconv = self.try_parse_cconv()?.unwrap_or(CallConv::C);

        let mut ret_attrs = Vec::new();
        while self.is_return_attr_start() {
            ret_attrs.push(self.parse_attr()?);
        }

        // Optional `addrspace(N)` before return type in call/invoke.
        if self.eat_word("addrspace") {
            self.expect(TokenKind::LParen)?;
            let _ = self.expect_u32()?;
            self.expect(TokenKind::RParen)?;
        }

        let parsed_ty = self.parse_type()?;
        let (ret_ty, fn_ty) = match parsed_ty {
            Type::Func { ret, params, varargs } => {
                let r = (*ret).clone();
                (
                    r,
                    Some(Type::Func {
                        ret,
                        params,
                        varargs,
                    }),
                )
            }
            other => (other, None),
        };

        let callee = self.parse_callee()?;

        // Arguments.
        self.expect(TokenKind::LParen)?;
        let mut args = Vec::new();
        let mut forwards_varargs = false;
        if !self.cur.kind.is(TokenKind::RParen) {
            loop {
                // `musttail call void (ptr, ...) @f(ptr %this, ...)`.
                if must_tail && self.eat(TokenKind::Ellipsis) {
                    forwards_varargs = true;
                    break;
                }
                let ty = self.parse_type()?;
                let mut attrs = Vec::new();
                if ty == Type::Metadata {
                    self.skip_metadata_value()?;
                    args.push(CallArg {
                        ty,
                        attrs,
                        val: Operand::Metadata,
                    });
                } else {
                    while self.is_call_arg_attr_start() {
                        attrs.push(self.parse_attr()?);
                    }
                    let val = self.parse_operand()?;
                    attrs.shrink_to_fit();
                    args.push(CallArg { ty, attrs, val });
                }
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen)?;
        args.shrink_to_fit();

        // Optional operand bundles: `[ "tag"(...), ... ]`.
        let mut operand_bundles = Vec::new();
        let mut attached_call = None;
        let mut fn_attrs = Vec::new();
        let mut attr_groups = Vec::new();

        loop {
            match self.cur.kind {
                TokenKind::LBracket => {
                    attached_call = attached_call.or(self.parse_operand_bundles(&mut operand_bundles)?);
                }
                TokenKind::AttrGroupId(id) => {
                    self.bump();
                    attr_groups.push(id);
                }
                TokenKind::StringLit(_) => {
                    // Distinguish `"quoted_label":` from `"attr"="val"`.
                    if self.peek_next().kind.is(TokenKind::Colon) {
                        break;
                    }
                    fn_attrs.push(self.parse_attr()?);
                }
                TokenKind::Word(w) => {
                    if w == "to" || is_inst_opcode(w) || self.peek_next().kind.is(TokenKind::Colon) {
                        break;
                    }
                    fn_attrs.push(self.parse_attr()?);
                }
                _ => break,
            }
        }

        Ok(CallCommon {
            fast_math,
            cconv,
            ret_attrs,
            ret_ty,
            fn_ty,
            callee,
            args,
            forwards_varargs,
            fn_attrs,
            attr_groups,
            operand_bundles,
            attached_call,
        })
    }

    /// Parse `[ "tag"(<operands>), ... ]`, recording each tag and skipping its operands.
    /// Those of an [`ATTACHED_CALL`] are the function it returns.
    fn parse_operand_bundles(&mut self, tags: &mut Vec<&'a str>) -> Result<Option<GlobalRef<'a>>, ParseError> {
        let mut attached = None;
        self.expect(TokenKind::LBracket)?;
        while !self.cur.kind.is(TokenKind::RBracket) {
            let tag = match self.cur.kind {
                TokenKind::StringLit(tag) => tag,
                _ => {
                    return Err(self.err(
                        self.cur.offset,
                        format!("expected operand bundle tag string, found {:?}", self.cur.kind),
                    ));
                }
            };
            self.bump();
            if tag == ATTACHED_CALL && attached.is_none() {
                self.expect(TokenKind::LParen)?;
                self.parse_type()?;
                attached = Some(self.parse_global_ref()?);
                self.expect(TokenKind::RParen)?;
            } else {
                self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?;
            }
            tags.push(tag);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBracket)?;
        Ok(attached)
    }

    fn parse_callee(&mut self) -> Result<Callee<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::GlobalId(_) | TokenKind::GlobalName(_) | TokenKind::GlobalQuoted(_) => {
                Ok(Callee::Global(self.parse_global_ref()?))
            }
            TokenKind::LocalId(_) | TokenKind::LocalName(_) | TokenKind::LocalQuoted(_) => {
                Ok(Callee::Local(self.parse_local_ref()?))
            }
            TokenKind::Word("asm") => Ok(Callee::InlineAsm(self.parse_inline_asm()?)),
            _ => Ok(Callee::Const(self.parse_constant()?)),
        }
    }

    fn parse_inline_asm(&mut self) -> Result<InlineAsm<'a>, ParseError> {
        self.expect_word("asm")?;
        let mut has_side_effects = false;
        let mut align_stack = false;
        let mut inteldialect = false;
        let mut unwind = false;
        loop {
            if self.eat_word("sideeffect") {
                has_side_effects = true;
            } else if self.eat_word("alignstack") {
                align_stack = true;
            } else if self.eat_word("inteldialect") {
                inteldialect = true;
            } else if self.eat_word("unwind") {
                unwind = true;
            } else {
                break;
            }
        }
        let template = self.expect_string()?;
        self.expect(TokenKind::Comma)?;
        let constraints = self.expect_string()?;
        Ok(InlineAsm {
            has_side_effects,
            align_stack,
            inteldialect,
            unwind,
            template,
            constraints,
        })
    }

    fn parse_call(&mut self) -> Result<InstKind<'a>, ParseError> {
        let tail = match self.cur.kind {
            TokenKind::Word("tail") => {
                self.bump();
                TailCallKind::Tail
            }
            TokenKind::Word("musttail") => {
                self.bump();
                TailCallKind::MustTail
            }
            TokenKind::Word("notail") => {
                self.bump();
                TailCallKind::NoTail
            }
            _ => TailCallKind::None,
        };
        self.expect_word("call")?;
        let c = self.parse_call_common(matches!(tail, TailCallKind::MustTail))?;
        Ok(InstKind::Call {
            tail,
            imprecise_release: false,
            no_arc_exceptions: false,
            fast_math: c.fast_math,
            cconv: c.cconv,
            ret_attrs: c.ret_attrs,
            ret_ty: c.ret_ty,
            fn_ty: c.fn_ty,
            callee: c.callee,
            args: c.args,
            forwards_varargs: c.forwards_varargs,
            fn_attrs: c.fn_attrs,
            attr_groups: c.attr_groups,
            operand_bundles: c.operand_bundles,
            attached_call: c.attached_call,
        })
    }

    fn parse_invoke(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `invoke`
        let c = self.parse_call_common(false)?;
        self.expect_word("to")?;
        self.expect_word("label")?;
        let normal_dest = self.parse_local_ref()?;
        self.expect_word("unwind")?;
        self.expect_word("label")?;
        let unwind_dest = self.parse_local_ref()?;
        Ok(InstKind::Invoke {
            cconv: c.cconv,
            ret_attrs: c.ret_attrs,
            ret_ty: c.ret_ty,
            fn_ty: c.fn_ty,
            callee: c.callee,
            args: c.args,
            fn_attrs: c.fn_attrs,
            attr_groups: c.attr_groups,
            normal_dest,
            unwind_dest,
            operand_bundles: c.operand_bundles,
            attached_call: c.attached_call,
        })
    }

    fn parse_callbr(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `callbr`
        let c = self.parse_call_common(false)?;
        self.expect_word("to")?;
        self.expect_word("label")?;
        let default_dest = self.parse_local_ref()?;
        self.expect(TokenKind::LBracket)?;
        let mut indirect_dests = Vec::new();
        while !self.cur.kind.is(TokenKind::RBracket) && !self.cur.kind.is(TokenKind::Eof) {
            self.expect_word("label")?;
            indirect_dests.push(self.parse_local_ref()?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBracket)?;
        Ok(InstKind::CallBr {
            ret_ty: c.ret_ty,
            callee: c.callee,
            default_dest,
            indirect_dests,
        })
    }

    fn parse_landingpad(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump(); // `landingpad`
        let ty = self.parse_type()?;
        let mut cleanup = false;
        let mut clauses = Vec::new();
        loop {
            if self.eat_word("cleanup") {
                cleanup = true;
            } else if self.eat_word("catch") {
                let cty = self.parse_type()?;
                let cval = self.parse_constant()?;
                clauses.push(LandingPadClause::Catch(cty, cval));
            } else if self.eat_word("filter") {
                let fty = self.parse_type()?;
                let fval = self.parse_constant()?;
                clauses.push(LandingPadClause::Filter(fty, fval));
            } else {
                break;
            }
        }
        Ok(InstKind::LandingPad {
            ty,
            cleanup,
            clauses,
        })
    }

    fn parse_extractvalue(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let agg_ty = self.parse_type()?;
        let agg = self.parse_operand()?;
        let mut indices = Vec::new();
        while self.cur.kind.is(TokenKind::Comma)
            && matches!(self.peek_next().kind, TokenKind::Int(_))
        {
            self.bump();
            indices.push(self.expect_u32()?);
        }
        Ok(InstKind::ExtractValue {
            agg_ty,
            agg,
            indices,
        })
    }

    fn parse_insertvalue(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let agg_ty = self.parse_type()?;
        let agg = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let elem_ty = self.parse_type()?;
        let elem = self.parse_operand()?;
        let mut indices = Vec::new();
        while self.cur.kind.is(TokenKind::Comma)
            && matches!(self.peek_next().kind, TokenKind::Int(_))
        {
            self.bump();
            indices.push(self.expect_u32()?);
        }
        Ok(InstKind::InsertValue {
            agg_ty,
            agg,
            elem_ty,
            elem,
            indices,
        })
    }

    fn parse_extractelement(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let vec_ty = self.parse_type()?;
        let vec = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let idx_ty = self.parse_type()?;
        let idx = self.parse_operand()?;
        Ok(InstKind::ExtractElement {
            vec_ty,
            vec,
            idx_ty,
            idx,
        })
    }

    fn parse_insertelement(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let vec_ty = self.parse_type()?;
        let vec = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let elem_ty = self.parse_type()?;
        let elem = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let idx_ty = self.parse_type()?;
        let idx = self.parse_operand()?;
        Ok(InstKind::InsertElement {
            vec_ty,
            vec,
            elem_ty,
            elem,
            idx_ty,
            idx,
        })
    }

    fn parse_shufflevector(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let v1_ty = self.parse_type()?;
        let v1 = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let v2_ty = self.parse_type()?;
        let v2 = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let mask_ty = self.parse_type()?;
        let mask = self.parse_operand()?;
        Ok(InstKind::ShuffleVector {
            v1_ty,
            v1,
            v2_ty,
            v2,
            mask_ty,
            mask,
        })
    }

    fn parse_va_arg(&mut self) -> Result<InstKind<'a>, ParseError> {
        self.bump();
        let list_ty = self.parse_type()?;
        let list = self.parse_operand()?;
        self.expect(TokenKind::Comma)?;
        let result_ty = self.parse_type()?;
        Ok(InstKind::VaArg {
            list_ty,
            list,
            result_ty,
        })
    }

    // -------------------------------------------------------------------------
    // Operands and constants
    // -------------------------------------------------------------------------

    fn parse_operand(&mut self) -> Result<Operand<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::LocalId(_) | TokenKind::LocalName(_) | TokenKind::LocalQuoted(_) => {
                Ok(Operand::Local(self.parse_local_ref()?))
            }
            _ => Ok(Operand::Const(self.parse_constant()?)),
        }
    }

    fn parse_constant(&mut self) -> Result<Constant<'a>, ParseError> {
        self.enter_nested()?;
        let res = self.parse_constant_inner();
        self.leave_nested();
        res
    }

    fn parse_constant_inner(&mut self) -> Result<Constant<'a>, ParseError> {
        let c = match self.cur.kind {
            TokenKind::Int(s) => Constant::Int(s),
            TokenKind::Float(s) | TokenKind::HexFloat(s) => Constant::Float(s),
            TokenKind::CString(s) => Constant::CString(s),
            TokenKind::Word("true") => Constant::Bool(true),
            TokenKind::Word("false") => Constant::Bool(false),
            TokenKind::Word("null") => Constant::Null,
            TokenKind::Word("zeroinitializer") => Constant::ZeroInitializer,
            TokenKind::Word("undef") => Constant::Undef,
            TokenKind::Word("poison") => Constant::Poison,
            TokenKind::Word("none") => Constant::None,
            TokenKind::GlobalId(_) | TokenKind::GlobalName(_) | TokenKind::GlobalQuoted(_) => {
                return self.parse_global_ref().map(Constant::Global);
            }
            TokenKind::LBracket | TokenKind::LBrace | TokenKind::LAngle => return self.parse_aggregate_constant(),
            TokenKind::Word("splat" | "blockaddress" | "dso_local_equivalent" | "no_cfi" | "asm") => return self.parse_special_constant(),
            TokenKind::Word(w) if (w.starts_with("u0x") || w.starts_with("s0x")) && w.len() > 3 && w[3..].bytes().all(|b| b.is_ascii_hexdigit()) => {
                Constant::Int(w)
            }
            TokenKind::Word(w) => return self.parse_const_expr(w).map(|expr| Constant::Expr(Box::new(expr))),
            _ => return Err(self.err(self.cur.offset, format!("expected constant, found {:?}", self.cur.kind))),
        };
        self.bump();
        Ok(c)
    }

    fn parse_special_constant(&mut self) -> Result<Constant<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::Word("splat") => {
                self.bump();
                self.expect(TokenKind::LParen)?;
                let elem_ty = self.parse_type()?;
                let elem = self.parse_constant()?;
                self.expect(TokenKind::RParen)?;
                Ok(Constant::Splat {
                    elem_ty,
                    elem: Box::new(elem),
                })
            }
            TokenKind::Word("blockaddress") => {
                self.bump();
                self.expect(TokenKind::LParen)?;
                let func = self.parse_global_ref()?;
                self.expect(TokenKind::Comma)?;
                let block = self.parse_local_ref()?;
                self.expect(TokenKind::RParen)?;
                Ok(Constant::BlockAddress { func, block })
            }
            TokenKind::Word("dso_local_equivalent") => {
                self.bump();
                Ok(Constant::DsoLocalEquivalent(self.parse_global_ref()?))
            }
            TokenKind::Word("no_cfi") => {
                self.bump();
                Ok(Constant::NoCfi(self.parse_global_ref()?))
            }
            TokenKind::Word("asm") => Ok(Constant::InlineAsm(self.parse_inline_asm()?)),
            _ => unreachable!(),
        }
    }

    fn parse_aggregate_constant(&mut self) -> Result<Constant<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::LBracket => {
                // With a token ahead, the lexer is past the `[`. At the nesting limit, the
                // elements are too deep.
                if self.peek.is_none()
                    && self.depth < MAX_NESTING_DEPTH
                    && let Some(ints) = self.lexer.int_array()
                {
                    self.bump();
                    return Ok(Constant::IntArray(ints));
                }
                self.bump();
                let elems = self.parse_typed_const_list(TokenKind::RBracket)?;
                self.expect(TokenKind::RBracket)?;
                Ok(Constant::Array(elems))
            }
            TokenKind::LBrace => {
                self.bump();
                let fields = self.parse_typed_const_list(TokenKind::RBrace)?;
                self.expect(TokenKind::RBrace)?;
                Ok(Constant::Struct {
                    packed: false,
                    fields,
                })
            }
            TokenKind::LAngle => {
                self.bump();
                if self.eat(TokenKind::LBrace) {
                    let fields = self.parse_typed_const_list(TokenKind::RBrace)?;
                    self.expect(TokenKind::RBrace)?;
                    self.expect(TokenKind::RAngle)?;
                    Ok(Constant::Struct {
                        packed: true,
                        fields,
                    })
                } else {
                    let elems = self.parse_typed_const_list(TokenKind::RAngle)?;
                    self.expect(TokenKind::RAngle)?;
                    Ok(Constant::Vector(elems))
                }
            }
            _ => unreachable!(),
        }
    }

    fn parse_typed_const_list(
        &mut self,
        close: TokenKind<'_>,
    ) -> Result<Vec<(Type<'a>, Constant<'a>)>, ParseError> {
        let mut items = Vec::new();
        if self.cur.kind.is(close) {
            return Ok(items);
        }
        loop {
            let ty = self.parse_type()?;
            let val = self.parse_constant()?;
            items.push((ty, val));
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        Ok(items)
    }

    // Keep the recursive operand parsing out of the opcode dispatch. In
    // unoptimized builds the temporaries for every arm would otherwise
    // share one large stack frame at every level of a constant expression.
    fn parse_const_expr(&mut self, op_word: &str) -> Result<ConstExpr<'a>, ParseError> {
        let off = self.bump().offset;
        if let Some(op) = parse_cast_op(op_word) {
            return self.parse_const_cast(op);
        }
        if let Some(op) = parse_binary_op(op_word) {
            let _flags = self.parse_arith_flags();
            return self.parse_const_args::<2>(|[(ty, lhs), (_, rhs)]| ConstExpr::Binary { op, ty, lhs, rhs });
        }
        match op_word {
            "getelementptr" => self.parse_const_gep(),
            "icmp" => {
                let _samesign = self.eat_word("samesign");
                let pred = self.parse_icmp_pred()?;
                self.parse_const_args::<2>(|[(ty, lhs), (_, rhs)]| ConstExpr::ICmp { pred, ty, lhs, rhs })
            }
            "fcmp" => {
                let pred = self.parse_fcmp_pred()?;
                self.parse_const_args::<2>(|[(ty, lhs), (_, rhs)]| ConstExpr::FCmp { pred, ty, lhs, rhs })
            }
            "select" => self.parse_const_args::<3>(|[(cond_ty, cond), (true_ty, true_val), (false_ty, false_val)]| ConstExpr::Select {
                cond_ty,
                cond,
                true_ty,
                true_val,
                false_ty,
                false_val,
            }),
            "extractelement" => self.parse_const_args::<2>(|[(vec_ty, vec), (idx_ty, idx)]| ConstExpr::ExtractElement { vec_ty, vec, idx_ty, idx }),
            "insertelement" => self.parse_const_args::<3>(|[(vec_ty, vec), (elem_ty, elem), (idx_ty, idx)]| ConstExpr::InsertElement {
                vec_ty,
                vec,
                elem_ty,
                elem,
                idx_ty,
                idx,
            }),
            "shufflevector" => {
                self.parse_const_args::<3>(|[(v1_ty, v1), (v2_ty, v2), (mask_ty, mask)]| ConstExpr::ShuffleVector { v1_ty, v1, v2_ty, v2, mask_ty, mask })
            }
            "extractvalue" | "insertvalue" => self.parse_const_value(op_word == "insertvalue"),
            _ => Err(self.unsupported(off, UnsupportedKind::UnknownConstExpr(op_word.to_string()), "")),
        }
    }

    fn parse_const_args<const N: usize>(&mut self, make: impl FnOnce([(Type<'a>, Constant<'a>); N]) -> ConstExpr<'a>) -> Result<ConstExpr<'a>, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut args = [const { (Type::Void, Constant::None) }; N];
        for (i, arg) in args.iter_mut().enumerate() {
            if i != 0 {
                self.expect(TokenKind::Comma)?;
            }
            *arg = (self.parse_type()?, self.parse_constant()?);
        }
        self.expect(TokenKind::RParen)?;
        Ok(make(args))
    }

    fn parse_const_cast(&mut self, op: CastOp) -> Result<ConstExpr<'a>, ParseError> {
        // Constant expressions carry no fast-math flags; accept the instruction spelling anyway.
        let _ = self.parse_cast_flags(op);
        self.expect(TokenKind::LParen)?;
        let from_ty = self.parse_type()?;
        let val = self.parse_constant()?;
        self.expect_word("to")?;
        let to_ty = self.parse_type()?;
        self.expect(TokenKind::RParen)?;
        Ok(ConstExpr::Cast { op, from_ty, val, to_ty })
    }

    fn parse_const_gep(&mut self) -> Result<ConstExpr<'a>, ParseError> {
        let mut inbounds = false;
        loop {
            if self.eat_word("inbounds") {
                inbounds = true;
            } else if self.eat_word("nusw") || self.eat_word("nuw") {
                // drop
            } else if self.eat_word("inrange") {
                if self.cur.kind.is(TokenKind::LParen) {
                    self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?;
                }
            } else {
                break;
            }
        }
        self.expect(TokenKind::LParen)?;
        let base_ty = self.parse_type()?;
        self.expect(TokenKind::Comma)?;
        let ptr_ty = self.parse_type()?;
        let ptr = self.parse_constant()?;
        let mut indices = Vec::new();
        while self.eat(TokenKind::Comma) {
            let _ = self.eat_word("inrange");
            let idx_ty = self.parse_type()?;
            let idx = self.parse_constant()?;
            indices.push((idx_ty, idx));
        }
        self.expect(TokenKind::RParen)?;
        Ok(ConstExpr::GetElementPtr { inbounds, base_ty, ptr_ty, ptr, indices })
    }

    fn parse_const_value(&mut self, insert: bool) -> Result<ConstExpr<'a>, ParseError> {
        self.expect(TokenKind::LParen)?;
        let agg_ty = self.parse_type()?;
        let agg = self.parse_constant()?;
        let elem = if insert {
            self.expect(TokenKind::Comma)?;
            Some((self.parse_type()?, self.parse_constant()?))
        } else {
            None
        };
        let mut indices = Vec::new();
        while self.eat(TokenKind::Comma) {
            indices.push(self.expect_u32()?);
        }
        self.expect(TokenKind::RParen)?;
        Ok(match elem {
            Some((elem_ty, elem)) => ConstExpr::InsertValue { agg_ty, agg, elem_ty, elem, indices },
            None => ConstExpr::ExtractValue { agg_ty, agg, indices },
        })
    }

    // -------------------------------------------------------------------------
    // Attributes, linkage, visibility, calling conventions
    // -------------------------------------------------------------------------

    fn try_parse_linkage(&mut self) -> Option<Linkage> {
        let l = match self.cur.kind {
            TokenKind::Word("external") => Linkage::External,
            TokenKind::Word("private") => Linkage::Private,
            TokenKind::Word("internal") => Linkage::Internal,
            TokenKind::Word("available_externally") => Linkage::AvailableExternally,
            TokenKind::Word("linkonce") => Linkage::LinkOnce,
            TokenKind::Word("linkonce_odr") => Linkage::LinkOnceOdr,
            TokenKind::Word("weak") => Linkage::Weak,
            TokenKind::Word("weak_odr") => Linkage::WeakOdr,
            TokenKind::Word("common") => Linkage::Common,
            TokenKind::Word("appending") => Linkage::Appending,
            TokenKind::Word("extern_weak") => Linkage::ExternWeak,
            _ => return None,
        };
        self.bump();
        Some(l)
    }

    fn try_parse_visibility(&mut self) -> Option<Visibility> {
        let v = match self.cur.kind {
            TokenKind::Word("default") => Visibility::Default,
            TokenKind::Word("hidden") => Visibility::Hidden,
            TokenKind::Word("protected") => Visibility::Protected,
            _ => return None,
        };
        self.bump();
        Some(v)
    }

    fn try_parse_cconv(&mut self) -> Result<Option<CallConv>, ParseError> {
        let TokenKind::Word(w) = self.cur.kind else {
            return Ok(None);
        };
        let cc = match w {
            "ccc" => CallConv::C,
            "fastcc" => CallConv::Fast,
            "coldcc" => CallConv::Cold,
            "x86_64_sysvcc" => CallConv::SysV64,
            "win64cc" => CallConv::Win64,
            "preserve_mostcc" => CallConv::PreserveMost,
            "preserve_allcc" => CallConv::PreserveAll,
            "swiftcc" => CallConv::Swift,
            "swifttailcc" => CallConv::SwiftTail,
            "tailcc" => CallConv::Tail,
            "cxx_fast_tlscc" => CallConv::CxxFastTls,
            "cc" => {
                self.bump();
                return Ok(Some(CallConv::Other(self.expect_u32()?)));
            }
            "riscv_vls_cc" => {
                self.bump();
                // `riscv_vls_cc` (ABI VLEN 128) or `riscv_vls_cc(<vlen>)`, vlen a power of two
                // in 32..=65536: `RISCV_VLSCall_32` is 112, each doubling adds one.
                let mut id = 114;
                if self.eat(TokenKind::LParen) {
                    let off = self.cur.offset;
                    let vlen = self.expect_u32()?;
                    if !vlen.is_power_of_two() || !(32..=65536).contains(&vlen) {
                        return Err(self.err(off, format!("unknown RISC-V ABI VLEN {vlen}")));
                    }
                    id = 112 + (vlen.trailing_zeros() - 5);
                    self.expect(TokenKind::RParen)?;
                }
                return Ok(Some(CallConv::Other(id)));
            }
            _ => match other_cconv_id(w) {
                Some(id) => {
                    self.bump();
                    return Ok(Some(CallConv::Other(id)));
                }
                // No return attribute ends in `cc`: read a future convention keyword as an
                // unknown convention, never as an attribute on a default `ccc` call.
                None if w.len() > 2 && w.ends_with("cc") => {
                    self.bump();
                    return Ok(Some(CallConv::Other(u32::MAX)));
                }
                None => return Ok(None),
            },
        };
        self.bump();
        Ok(Some(cc))
    }

    /// True if the current token starts a return attribute (rather than a return type or `addrspace`).
    fn is_return_attr_start(&self) -> bool {
        match self.cur.kind {
            TokenKind::StringLit(_) => true,
            TokenKind::Word(w) => w != "addrspace" && !is_type_keyword(w),
            _ => false,
        }
    }

    /// True if the current token starts a call-argument attribute rather than an operand value.
    fn is_call_arg_attr_start(&self) -> bool {
        match self.cur.kind {
            TokenKind::StringLit(_) => true,
            TokenKind::Word(w) => !is_value_keyword(w),
            _ => false,
        }
    }

    /// Parse a single attribute in return, parameter, function, call, or attribute-group position.
    /// Unknown attributes (including parameterized `foo(...)`) are accepted and preserved cleanly.
    fn parse_attr(&mut self) -> Result<Attr<'a>, ParseError> {
        match self.cur.kind {
            TokenKind::StringLit(key) => {
                self.bump();
                if self.eat(TokenKind::Equals) {
                    let val = self.expect_string()?;
                    Ok(Attr::KeyValue(key, val))
                } else {
                    Ok(Attr::StringFlag(key))
                }
            }
            TokenKind::Word(w) => {
                self.bump();
                match w {
                    "zeroext" => Ok(Attr::ZeroExt),
                    "signext" => Ok(Attr::SignExt),
                    "inreg" => Ok(Attr::InReg),
                    "noalias" => Ok(Attr::NoAlias),
                    "noundef" => Ok(Attr::NoUndef),
                    "dereferenceable" => {
                        self.expect(TokenKind::LParen)?;
                        let bytes = self.expect_u64()?;
                        self.expect(TokenKind::RParen)?;
                        Ok(Attr::Dereferenceable(bytes))
                    }
                    "noinline" => Ok(Attr::NoInline),
                    "alwaysinline" => Ok(Attr::AlwaysInline),
                    "inlinehint" => Ok(Attr::InlineHint),
                    "optnone" => Ok(Attr::OptNone),
                    "optsize" => Ok(Attr::OptSize),
                    "minsize" => Ok(Attr::MinSize),
                    "cold" => Ok(Attr::Cold),
                    "noreturn" => Ok(Attr::NoReturn),
                    "nounwind" => Ok(Attr::NoUnwind),
                    "returns_twice" => Ok(Attr::ReturnsTwice),
                    "naked" => Ok(Attr::Naked),
                    "strictfp" => Ok(Attr::StrictFp),
                    "ssp" => Ok(Attr::Ssp),
                    "sspstrong" => Ok(Attr::SspStrong),
                    "sspreq" => Ok(Attr::SspReq),
                    "byval" => Ok(Attr::ByVal(self.parse_optional_paren_type()?)),
                    "byref" => Ok(Attr::ByRef(self.parse_optional_paren_type()?)),
                    "preallocated" => Ok(Attr::Preallocated(self.parse_optional_paren_type()?)),
                    "inalloca" => Ok(Attr::InAlloca(self.parse_optional_paren_type()?)),
                    "sret" => Ok(Attr::StructRet(self.parse_optional_paren_type()?)),
                    "elementtype" => {
                        self.expect(TokenKind::LParen)?;
                        let ty = self.parse_type()?;
                        self.expect(TokenKind::RParen)?;
                        Ok(Attr::ElementType(ty))
                    }
                    "align" => {
                        let n = if self.eat(TokenKind::LParen) {
                            let v = self.expect_align()?;
                            self.expect(TokenKind::RParen)?;
                            v
                        } else {
                            self.expect_align()?
                        };
                        Ok(Attr::Align(n))
                    }
                    "alignstack" => {
                        // `alignstack(N)` in function headers, `alignstack=N` in attribute groups.
                        let n = if self.eat(TokenKind::LParen) {
                            let v = self.expect_u64()?;
                            self.expect(TokenKind::RParen)?;
                            Some(v)
                        } else if self.eat(TokenKind::Equals) || matches!(self.cur.kind, TokenKind::Int(_)) {
                            Some(self.expect_u64()?)
                        } else {
                            None
                        };
                        Ok(Attr::AlignStack(n))
                    }
                    "uwtable" => {
                        let mode = if self.eat(TokenKind::LParen) {
                            let m = match self.cur.kind {
                                TokenKind::Word(m) => {
                                    self.bump();
                                    Some(m)
                                }
                                _ => None,
                            };
                            self.expect(TokenKind::RParen)?;
                            m
                        } else {
                            None
                        };
                        Ok(Attr::UwTable(mode))
                    }
                    _ => {
                        // Tolerate any parameterized attribute (`memory(...)`, `captures(...)`,
                        // `range(...)`, `initializes(...)`, `nofpclass(...)`, `allocsize(...)`,
                        // `vscale_range(...)`, `dereferenceable_or_null(...)`, etc.).
                        if self.cur.kind.is(TokenKind::LParen) {
                            self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?;
                        } else if self.eat(TokenKind::Equals) {
                            // e.g. `align = 8` or `key = value` in legacy attribute syntax.
                            self.bump();
                        }
                        Ok(Attr::Other(w))
                    }
                }
            }
            _ => Err(self.err(
                self.cur.offset,
                format!("expected attribute, found {:?}", self.cur.kind),
            )),
        }
    }

    fn parse_optional_paren_type(&mut self) -> Result<Option<Type<'a>>, ParseError> {
        if self.eat(TokenKind::LParen) {
            let ty = self.parse_type()?;
            self.expect(TokenKind::RParen)?;
            Ok(Some(ty))
        } else {
            Ok(None)
        }
    }

    // -------------------------------------------------------------------------
    // Debug metadata (line tables) + tolerant metadata skipping
    // -------------------------------------------------------------------------

    fn parse_metadata_def(
        &mut self,
        id: u32,
        debug: &mut DebugMetadata<'a>,
    ) -> Result<(), ParseError> {
        let _distinct = self.eat_word("distinct");
        let kind = self.cur.kind;
        match kind {
            TokenKind::MetadataName("DILocation") => {
                self.bump();
                let loc = self.parse_di_location()?;
                debug.locations.insert(id, loc);
                Ok(())
            }
            TokenKind::MetadataName("DISubprogram") => {
                self.bump();
                let sp = self.parse_di_subprogram()?;
                debug.subprograms.insert(id, sp);
                Ok(())
            }
            TokenKind::MetadataName("DIFile") => {
                self.bump();
                let f = self.parse_di_file()?;
                debug.files.insert(id, f);
                Ok(())
            }
            TokenKind::MetadataName("DICompileUnit") => {
                self.bump();
                let cu = self.parse_di_compile_unit()?;
                debug.compile_units.insert(id, cu);
                Ok(())
            }
            TokenKind::MetadataName("DILexicalBlock") => {
                self.bump();
                let lb = self.parse_di_lexical_block()?;
                debug.lexical_blocks.insert(id, lb);
                Ok(())
            }
            TokenKind::MetadataName("DILexicalBlockFile") => {
                self.bump();
                let lbf = self.parse_di_lexical_block_file()?;
                debug.lexical_block_files.insert(id, lbf);
                Ok(())
            }
            TokenKind::Bang if self.peek_next().kind.is(TokenKind::LBrace) => {
                self.bump();
                self.bump();
                self.parse_md_tuple_rest(id)
            }
            _ => self.skip_metadata_value(),
        }
    }

    /// Body of a `!{...}` tuple after its `{`. A tuple shaped like a module flag
    /// (`!{iN <int>, !"key", <value>}`) is kept for `!llvm.module.flags`, one of strings for
    /// `!llvm.linker.options`; any other is skipped.
    fn parse_md_tuple_rest(&mut self, id: u32) -> Result<(), ParseError> {
        self.enter_nested()?;
        let res = self.parse_md_tuple_rest_inner(id);
        self.leave_nested();
        res
    }

    fn parse_md_tuple_rest_inner(&mut self, id: u32) -> Result<(), ParseError> {
        let mut strings = Vec::new();
        while let TokenKind::MetadataString(s) = self.cur.kind {
            strings.push(s);
            self.bump();
            if self.eat(TokenKind::RBrace) {
                self.string_tuples.insert(id, strings);
                return Ok(());
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        if !strings.is_empty() {
            return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
        }
        let zero_start = matches!((self.cur.kind, self.peek_next().kind), (TokenKind::Word("i64"), TokenKind::Int("0")));
        let behavior = match (self.cur.kind, self.peek_next().kind) {
            (TokenKind::Word(w), TokenKind::Int(n)) if is_int_type_word(w) => n.parse::<u32>().ok(),
            _ => None,
        };
        let Some(behavior) = behavior else {
            return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
        };
        self.bump();
        self.bump();
        if !self.eat(TokenKind::Comma) {
            return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
        }
        if zero_start && let (TokenKind::Word("i64"), TokenKind::Int(end)) = (self.cur.kind, self.peek_next().kind) {
            self.bump();
            self.bump();
            if !self.eat(TokenKind::RBrace) {
                return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
            }
            if end.parse::<i64>().is_ok_and(|n| n > 0) {
                self.nonnegative_i64.insert(id);
            }
            return Ok(());
        }
        let TokenKind::MetadataString(key) = self.cur.kind else {
            return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
        };
        self.bump();
        if !self.eat(TokenKind::Comma) {
            return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
        }
        let value = match (self.cur.kind, self.peek_next().kind) {
            (TokenKind::Word(w), TokenKind::Int(n)) if is_int_type_word(w) => {
                self.bump();
                self.bump();
                n.parse::<i64>().map_or(ModuleFlagValue::Other, ModuleFlagValue::Int)
            }
            (TokenKind::MetadataString(v), _) => {
                self.bump();
                ModuleFlagValue::String(v)
            }
            _ => {
                self.skip_md_tuple_element()?;
                ModuleFlagValue::Other
            }
        };
        if !self.cur.kind.is(TokenKind::RBrace) {
            // More than three operands: not a module flag.
            return self.skip_balanced_rest(TokenKind::LBrace, TokenKind::RBrace);
        }
        self.bump();
        self.flag_tuples.insert(id, ModuleFlag { behavior, key, value });
        Ok(())
    }

    /// Skip one element of a metadata tuple, up to the next `,` or `}` at depth 0.
    fn skip_md_tuple_element(&mut self) -> Result<(), ParseError> {
        while !matches!(self.cur.kind, TokenKind::Comma | TokenKind::RBrace | TokenKind::Eof) {
            match self.cur.kind {
                TokenKind::LParen => self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?,
                TokenKind::LBrace => self.skip_balanced(TokenKind::LBrace, TokenKind::RBrace)?,
                TokenKind::LBracket => self.skip_balanced(TokenKind::LBracket, TokenKind::RBracket)?,
                TokenKind::LAngle => self.skip_balanced(TokenKind::LAngle, TokenKind::RAngle)?,
                TokenKind::Error(e) => return Err(self.err(self.cur.offset, e)),
                _ => {
                    self.bump();
                }
            }
        }
        Ok(())
    }

    fn parse_di_lexical_block(&mut self) -> Result<DILexicalBlock, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut lb = DILexicalBlock::default();
        while !self.cur.kind.is(TokenKind::RParen) && !self.cur.kind.is(TokenKind::Eof) {
            let key = self.parse_di_field_key()?;
            match key {
                "scope" => lb.scope = self.parse_di_md_ref()?,
                "file" => lb.file = self.parse_di_md_ref()?,
                "line" => lb.line = self.parse_di_u32()?,
                "column" => lb.column = self.parse_di_u32()?,
                _ => self.skip_di_field_value()?,
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(lb)
    }

    fn parse_di_lexical_block_file(&mut self) -> Result<DILexicalBlockFile, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut lbf = DILexicalBlockFile::default();
        while !self.cur.kind.is(TokenKind::RParen) && !self.cur.kind.is(TokenKind::Eof) {
            let key = self.parse_di_field_key()?;
            match key {
                "scope" => lbf.scope = self.parse_di_md_ref()?,
                "file" => lbf.file = self.parse_di_md_ref()?,
                "discriminator" => lbf.discriminator = self.parse_di_u32()?,
                _ => self.skip_di_field_value()?,
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(lbf)
    }

    fn parse_di_location(&mut self) -> Result<DILocation, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut loc = DILocation::default();
        while !self.cur.kind.is(TokenKind::RParen) && !self.cur.kind.is(TokenKind::Eof) {
            let key = self.parse_di_field_key()?;
            match key {
                "line" => loc.line = self.parse_di_u32()?,
                "column" => loc.column = self.parse_di_u32()?,
                "scope" => loc.scope = self.parse_di_md_ref()?,
                "inlinedAt" => loc.inlined_at = self.parse_di_md_ref()?,
                _ => self.skip_di_field_value()?,
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(loc)
    }

    fn parse_di_subprogram(&mut self) -> Result<DISubprogram<'a>, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut sp = DISubprogram::default();
        while !self.cur.kind.is(TokenKind::RParen) && !self.cur.kind.is(TokenKind::Eof) {
            let key = self.parse_di_field_key()?;
            match key {
                "name" => sp.name = self.parse_di_string()?,
                "linkageName" => sp.linkage_name = self.parse_di_string()?,
                "file" => sp.file = self.parse_di_md_ref()?,
                "line" => sp.line = self.parse_di_u32()?,
                "scopeLine" => sp.scope_line = self.parse_di_u32()?,
                "unit" => sp.unit = self.parse_di_md_ref()?,
                _ => self.skip_di_field_value()?,
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(sp)
    }

    fn parse_di_file(&mut self) -> Result<DIFile<'a>, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut file = DIFile::default();
        while !self.cur.kind.is(TokenKind::RParen) && !self.cur.kind.is(TokenKind::Eof) {
            let key = self.parse_di_field_key()?;
            match key {
                "filename" => file.filename = self.parse_di_string()?,
                "directory" => file.directory = self.parse_di_string()?,
                _ => self.skip_di_field_value()?,
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(file)
    }

    fn parse_di_compile_unit(&mut self) -> Result<DICompileUnit, ParseError> {
        self.expect(TokenKind::LParen)?;
        let mut cu = DICompileUnit::default();
        while !self.cur.kind.is(TokenKind::RParen) && !self.cur.kind.is(TokenKind::Eof) {
            let key = self.parse_di_field_key()?;
            match key {
                "file" => cu.file = self.parse_di_md_ref()?,
                "isOptimized" => {
                    cu.is_optimized = self.eat_word("true");
                    if !cu.is_optimized {
                        let _ = self.eat_word("false");
                    }
                }
                _ => self.skip_di_field_value()?,
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(cu)
    }

    fn parse_di_field_key(&mut self) -> Result<&'a str, ParseError> {
        let key = match self.cur.kind {
            TokenKind::Word(w) => {
                self.bump();
                w
            }
            _ => {
                return Err(self.err(
                    self.cur.offset,
                    format!("expected metadata field name, found {:?}", self.cur.kind),
                ));
            }
        };
        self.expect(TokenKind::Colon)?;
        Ok(key)
    }

    fn parse_di_u32(&mut self) -> Result<u32, ParseError> {
        match self.cur.kind {
            TokenKind::Int(s) => {
                self.bump();
                Ok(s.parse().unwrap_or(0))
            }
            _ => {
                self.skip_di_field_value()?;
                Ok(0)
            }
        }
    }

    fn parse_di_md_ref(&mut self) -> Result<Option<u32>, ParseError> {
        match self.cur.kind {
            TokenKind::MetadataId(id) => {
                self.bump();
                Ok(Some(id))
            }
            TokenKind::Word("null") => {
                self.bump();
                Ok(None)
            }
            _ => {
                self.skip_di_field_value()?;
                Ok(None)
            }
        }
    }

    fn parse_di_string(&mut self) -> Result<Option<&'a str>, ParseError> {
        match self.cur.kind {
            TokenKind::StringLit(s) | TokenKind::MetadataString(s) => {
                self.bump();
                Ok(Some(s))
            }
            _ => {
                self.skip_di_field_value()?;
                Ok(None)
            }
        }
    }

    /// Skip one field value inside a `!DI*(key: val, ...)` node until `,` or `)` at depth 0.
    fn skip_di_field_value(&mut self) -> Result<(), ParseError> {
        while !matches!(self.cur.kind, TokenKind::Comma | TokenKind::RParen | TokenKind::Eof) {
            match self.cur.kind {
                TokenKind::LParen => self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?,
                TokenKind::LBrace => self.skip_balanced(TokenKind::LBrace, TokenKind::RBrace)?,
                TokenKind::LBracket => self.skip_balanced(TokenKind::LBracket, TokenKind::RBracket)?,
                TokenKind::Error(e) => return Err(self.err(self.cur.offset, e)),
                _ => {
                    self.bump();
                }
            }
        }
        Ok(())
    }

    /// Skip an arbitrary metadata value (`!0`, `!{...}`, `!"str"`, `!DI...(...)`, or typed value).
    fn skip_metadata_value(&mut self) -> Result<(), ParseError> {
        self.enter_nested()?;
        let res = self.skip_metadata_value_inner();
        self.leave_nested();
        res
    }

    fn skip_metadata_value_inner(&mut self) -> Result<(), ParseError> {
        let _distinct = self.eat_word("distinct");
        match self.cur.kind {
            TokenKind::Bang => {
                self.bump();
                if self.cur.kind.is(TokenKind::LBrace) {
                    self.skip_balanced(TokenKind::LBrace, TokenKind::RBrace)?;
                }
                Ok(())
            }
            TokenKind::MetadataId(_) | TokenKind::MetadataString(_) => {
                self.bump();
                Ok(())
            }
            TokenKind::MetadataName(_) => {
                self.bump();
                if self.cur.kind.is(TokenKind::LParen) {
                    if self.peek.is_none() && self.lexer.skip_metadata_body(MAX_NESTING_DEPTH) {
                        self.bump();
                    } else {
                        self.skip_balanced(TokenKind::LParen, TokenKind::RParen)?;
                    }
                }
                Ok(())
            }
            TokenKind::Word("null") => {
                self.bump();
                Ok(())
            }
            _ => {
                // Typed metadata operand inside `metadata <ty> <val>` (e.g. `call void @llvm.dbg.value(metadata ptr %p, ...)`).
                let _ty = self.parse_type()?;
                let _val = self.parse_operand()?;
                Ok(())
            }
        }
    }
}

fn parse_binary_op(w: &str) -> Option<BinaryOp> {
    Some(match w {
        "add" => BinaryOp::Add,
        "fadd" => BinaryOp::FAdd,
        "sub" => BinaryOp::Sub,
        "fsub" => BinaryOp::FSub,
        "mul" => BinaryOp::Mul,
        "fmul" => BinaryOp::FMul,
        "udiv" => BinaryOp::UDiv,
        "sdiv" => BinaryOp::SDiv,
        "fdiv" => BinaryOp::FDiv,
        "urem" => BinaryOp::URem,
        "srem" => BinaryOp::SRem,
        "frem" => BinaryOp::FRem,
        "shl" => BinaryOp::Shl,
        "lshr" => BinaryOp::LShr,
        "ashr" => BinaryOp::AShr,
        "and" => BinaryOp::And,
        "or" => BinaryOp::Or,
        "xor" => BinaryOp::Xor,
        _ => return None,
    })
}

fn parse_cast_op(w: &str) -> Option<CastOp> {
    Some(match w {
        "trunc" => CastOp::Trunc,
        "zext" => CastOp::ZExt,
        "sext" => CastOp::SExt,
        "fptrunc" => CastOp::FPTrunc,
        "fpext" => CastOp::FPExt,
        "fptoui" => CastOp::FPToUI,
        "fptosi" => CastOp::FPToSI,
        "uitofp" => CastOp::UIToFP,
        "sitofp" => CastOp::SIToFP,
        "ptrtoint" => CastOp::PtrToInt,
        "inttoptr" => CastOp::IntToPtr,
        "bitcast" => CastOp::BitCast,
        "addrspacecast" => CastOp::AddrSpaceCast,
        _ => return None,
    })
}

/// LLVM `CallingConv::ID` (`llvm/IR/CallingConv.h`) for every calling-convention keyword of
/// LLParser `parseOptionalCallingConv` without its own `CallConv` variant, so none of them is
/// ever read as `ccc` or as a return attribute. `webkit_jscc` is gone from current LLVM but is
/// kept for older IR. `riscv_vls_cc` and `cc <N>` are handled by the caller.
fn other_cconv_id(w: &str) -> Option<u32> {
    Some(match w {
        "ghccc" => 10,
        "webkit_jscc" => 12,
        "anyregcc" => 13,
        "cfguard_checkcc" => 19,
        "preserve_nonecc" => 21,
        "x86_stdcallcc" => 64,
        "x86_fastcallcc" => 65,
        "arm_apcscc" => 66,
        "arm_aapcscc" => 67,
        "arm_aapcs_vfpcc" => 68,
        "msp430_intrcc" => 69,
        "x86_thiscallcc" => 70,
        "ptx_kernel" => 71,
        "ptx_device" => 72,
        "spir_func" => 75,
        "spir_kernel" => 76,
        "intel_ocl_bicc" => 77,
        "x86_vectorcallcc" => 80,
        "hhvmcc" => 81,
        "hhvm_ccc" => 82,
        "x86_intrcc" => 83,
        "avr_intrcc" => 84,
        "avr_signalcc" => 85,
        "avr_builtincc" => 86,
        "amdgpu_vs" => 87,
        "amdgpu_gs" => 88,
        "amdgpu_ps" => 89,
        "amdgpu_cs" => 90,
        "amdgpu_kernel" => 91,
        "x86_regcallcc" => 92,
        "amdgpu_hs" => 93,
        "amdgpu_ls" => 95,
        "amdgpu_es" => 96,
        "aarch64_vector_pcs" => 97,
        "aarch64_sve_vector_pcs" => 98,
        "wasm_emscripten_invokecc" => 99,
        "amdgpu_gfx" => 100,
        "aarch64_sme_preservemost_from_x0" => 102,
        "aarch64_sme_preservemost_from_x2" => 103,
        "amdgpu_cs_chain" => 104,
        "amdgpu_cs_chain_preserve" => 105,
        "m68k_rtdcc" => 106,
        "graalcc" => 107,
        "riscv_vector_cc" => 110,
        "aarch64_sme_preservemost_from_x1" => 111,
        "amdgpu_gfx_whole_wave" => 124,
        "cheriot_compartmentcallcc" => 125,
        "cheriot_compartmentcalleecc" => 126,
        "cheriot_librarycallcc" => 127,
        "pisa_kernel" => 128,
        _ => return None,
    })
}

/// `iN` integer type keyword.
fn is_int_type_word(w: &str) -> bool {
    w.len() > 1 && w.starts_with('i') && w[1..].bytes().all(|b| b.is_ascii_digit())
}

fn is_type_keyword(w: &str) -> bool {
    matches!(
        w,
        "void"
            | "half"
            | "bfloat"
            | "float"
            | "double"
            | "x86_fp80"
            | "fp128"
            | "ppc_fp128"
            | "ptr"
            | "label"
            | "token"
            | "metadata"
    ) || (w.starts_with('i') && w.len() > 1 && w[1..].bytes().all(|b| b.is_ascii_digit()))
}

fn is_value_keyword(w: &str) -> bool {
    matches!(
        w,
        "true"
            | "false"
            | "null"
            | "zeroinitializer"
            | "undef"
            | "poison"
            | "none"
            | "splat"
            | "blockaddress"
            | "dso_local_equivalent"
            | "no_cfi"
            | "asm"
            | "getelementptr"
            | "icmp"
            | "fcmp"
            | "select"
            | "extractelement"
            | "insertelement"
            | "shufflevector"
            | "extractvalue"
            | "insertvalue"
    ) || parse_binary_op(w).is_some()
        || parse_cast_op(w).is_some()
        || ((w.starts_with("u0x") || w.starts_with("s0x"))
            && w.len() > 3
            && w[3..].bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_toplevel_keyword(w: &str) -> bool {
    matches!(
        w,
        "define"
            | "declare"
            | "attributes"
            | "target"
            | "source_filename"
            | "module"
            | "uselistorder"
            | "uselistorder_bb"
    )
}

fn is_inst_opcode(w: &str) -> bool {
    matches!(
        w,
        "alloca"
            | "load"
            | "store"
            | "getelementptr"
            | "fence"
            | "cmpxchg"
            | "atomicrmw"
            | "fneg"
            | "icmp"
            | "fcmp"
            | "select"
            | "phi"
            | "br"
            | "switch"
            | "ret"
            | "unreachable"
            | "indirectbr"
            | "call"
            | "tail"
            | "musttail"
            | "notail"
            | "invoke"
            | "callbr"
            | "resume"
            | "landingpad"
            | "extractvalue"
            | "insertvalue"
            | "extractelement"
            | "insertelement"
            | "shufflevector"
            | "va_arg"
            | "freeze"
    ) || parse_binary_op(w).is_some()
        || parse_cast_op(w).is_some()
}
