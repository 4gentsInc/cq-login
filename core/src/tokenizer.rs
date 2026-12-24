//! Unigram tokenizer over the model's own vocabulary (NFKC, split on whitespace, Viterbi per word).

use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

pub const BOS: u32 = 0;
pub const EOS: u32 = 2;
const UNK: u32 = 3;
const FIRST_PIECE: usize = 4;
const WORD_START: char = '\u{2581}';

pub struct Tokenizer {
    pieces: HashMap<Box<[u8]>, (u32, f32)>,
    longest: usize,
    unknown_score: f32,
}

/// Compatibility forms folded, control characters dropped, runs of whitespace collapsed to one space.
fn clean(text: &str) -> String {
    let folded: String = text.nfkc().map(|c| if c.is_whitespace() { ' ' } else { c }).filter(|c| !c.is_control()).collect();
    folded.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Tokenizer {
    pub fn new(vocabulary: impl Iterator<Item = (Box<[u8]>, f32)>) -> Self {
        let mut pieces = HashMap::new();
        let (mut longest, mut lowest) = (0, 0f32);
        for (id, (piece, score)) in vocabulary.enumerate().skip(FIRST_PIECE) {
            if piece.is_empty() {
                continue;
            }
            longest = longest.max(piece.len());
            lowest = lowest.min(score);
            pieces.insert(piece, (id as u32, score));
        }
        Tokenizer { pieces, longest, unknown_score: lowest - 10.0 }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in clean(text).split(' ').filter(|w| !w.is_empty()) {
            self.encode_word(&format!("{WORD_START}{word}"), &mut out);
        }
        out
    }

    fn encode_word(&self, word: &str, out: &mut Vec<u32>) {
        let bytes = word.as_bytes();
        // best[i] = (score, start, id) of the best segmentation that ends at byte i.
        let mut best = vec![(f32::NEG_INFINITY, 0usize, UNK); bytes.len() + 1];
        best[0].0 = 0.0;
        for (start, first) in word.char_indices() {
            let base = best[start].0;
            for end in start + 1..=bytes.len().min(start + self.longest) {
                if !word.is_char_boundary(end) {
                    continue;
                }
                if let Some(&(id, score)) = self.pieces.get(&bytes[start..end]) {
                    if base + score > best[end].0 {
                        best[end] = (base + score, start, id);
                    }
                }
            }
            let end = start + first.len_utf8();
            if base + self.unknown_score > best[end].0 {
                best[end] = (base + self.unknown_score, start, UNK);
            }
        }
        let from = out.len();
        let mut end = bytes.len();
        while end > 0 {
            let (_, start, id) = best[end];
            // Neighbouring unknown characters count as one token.
            if id != UNK || out.len() == from || out.last() != Some(&UNK) {
                out.push(id);
            }
            end = start;
        }
        out[from..].reverse();
    }
}
