use crate::flags::SEARCHES_WORD;

pub const SEARCH_CONTROL_WORDS: usize = SEARCHES_WORD + 1;

pub struct ControlWord {
    pub word: usize,
    pub value: u32,
}

pub fn search_control<const N: usize>(words: [ControlWord; N]) -> Vec<u32> {
    words
        .into_iter()
        .fold(vec![0; SEARCH_CONTROL_WORDS], |mut control, entry| {
            control[entry.word] = entry.value;
            control
        })
}
