// CodeView function names (tests/run_codeview_names.sh, #1243). `try_map` is
// a provided method reached through `Take`'s impl, so its instance has the
// impl's trait arguments: `O` is `<Bytes as Stream>::Slice`, not `u8`, until
// it is normalized. Forge names it as LLVM does:
// `codeview_names::Parser::try_map<codeview_names::Take,codeview_names::Bytes,u8,...>`.

pub trait Stream {
    type Slice;
    fn slice(&self) -> Self::Slice;
}

pub struct Bytes;

impl Stream for Bytes {
    type Slice = u8;
    fn slice(&self) -> u8 {
        7
    }
}

pub trait Parser<I, O> {
    fn parse(&mut self, input: I) -> O;

    #[inline(never)]
    fn try_map<G: FnOnce(O) -> O2, O2>(mut self, input: I, g: G) -> O2
    where
        Self: Sized,
    {
        g(self.parse(input))
    }
}

pub struct Take;

impl<I: Stream> Parser<I, <I as Stream>::Slice> for Take {
    fn parse(&mut self, input: I) -> I::Slice {
        input.slice()
    }
}

pub fn entry() -> u32 {
    Take.try_map(Bytes, |b: u8| b as u32)
}
