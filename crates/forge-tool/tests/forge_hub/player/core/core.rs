use crate::{dsp, util};

pub fn score(x: u32) -> u32 {
    util::bias(dsp::gain(x))
}
