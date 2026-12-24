// DeepSeek's word table ("Engram"): before layers 1 and 14, 24 rows of 256 numbers each are added for every token, found by hashing the
// last two, three and four tokens. The rows depend on the tokens alone, so they can be read from the SSD before the layer needs them.
use crate::gguf::{Gguf, Value};

/// Layers with a table.
pub const LAYERS: usize = 2;
/// Rows per token and layer: 8 for the last two tokens, 8 for the last three, 8 for the last four.
pub const ROWS: usize = 24;
/// Tokens that are hashed together, at most.
pub const LAST: usize = 4;
/// A place without a word: before the first token, or in a picture. What lies further back counts as missing too.
pub const NONE: u32 = u32::MAX;

pub struct Table { /// tokens that differ only in capitals, accents or spaces share a word
    words: Vec<u32>, mult: [[u64; LAST]; LAYERS], size: [[u64; ROWS]; LAYERS], /// the tables of both layers lie one after the other in the file
    from: [[u64; ROWS]; LAYERS], pad: u64, /// in the whole file
    pub rows: usize }

impl Table {
    pub fn load(g: &Gguf) -> Result<Table, String> {
        let list = |k: &str, n: usize| match g.meta.get(&format!("deepseek41.{k}")) {
            Some(Value::Ints(v)) if (n == 0 || v.len() == n) && v.iter().all(|&x| x >= 0) => Ok(v.iter().map(|&x| x as u64).collect::<Vec<u64>>()),
            _ => Err(format!("the model file has no usable deepseek41.{k}")),
        };
        for (k, want) in [("ple.ngram_size", LAST as i64), ("ple.heads_per_ngram", 8), ("embedding_length_per_layer_input", 256)] {
            if g.int(&format!("deepseek41.{k}")) != Some(want) { return Err(format!("deepseek41.{k} is not {want}: this word table is not supported")); }
        }
        let words = list("engram.token_map", 0)?;
        let pad = g.int("deepseek41.engram.pad_token_id").and_then(|t| words.get(t as usize).copied()).ok_or("the word table has no word for empty places")?;
        Table::new(words.iter().map(|&w| w as u32).collect(), pad, &list("ple.layer_multipliers", LAYERS * LAST)?, &list("ple.head_vocab_sizes", LAYERS * ROWS)?, &list("ple.head_offsets", LAYERS * ROWS)?)
    }

    fn new(words: Vec<u32>, pad: u64, mult: &[u64], size: &[u64], from: &[u64]) -> Result<Table, String> {
        let mut end = 0;
        for (&s, &f) in size.iter().zip(from) {
            if s == 0 || f != end { return Err("the parts of the word table do not lie one after the other".into()); }
            end += s;
        }
        let most = words.iter().copied().max().unwrap_or(0) as u64;
        if mult.iter().any(|&m| most.checked_mul(m).is_none_or(|x| x > i64::MAX as u64)) || end > u32::MAX as u64 { return Err("the numbers of the word table are too large".into()); }
        Ok(Table { words, pad, rows: end as usize, mult: std::array::from_fn(|l| std::array::from_fn(|i| mult[l * LAST + i])),
                   size: std::array::from_fn(|l| std::array::from_fn(|i| size[l * ROWS + i])), from: std::array::from_fn(|l| std::array::from_fn(|i| from[l * ROWS + i])) })
    }

    /// The word of a token.
    pub fn word(&self, token: u32) -> u32 { self.words.get(token as usize).copied().unwrap_or(NONE) }

    /// The rows for a place in the text: its word and the three before it, the newest first.
    pub fn rows_of(&self, near: [u32; LAST]) -> [[u32; ROWS]; LAYERS] {
        let mut gone = false;
        let w = near.map(|w| { gone |= w == NONE; if gone { self.pad } else { w as u64 } });
        std::array::from_fn(|l| {
            let mut out = [0; ROWS];
            let mut hash = w[0] * self.mult[l][0];
            for n in 1..LAST {
                hash ^= w[n] * self.mult[l][n];
                for i in (n - 1) * 8..n * 8 { out[i] = (hash % self.size[l][i] + self.from[l][i]) as u32; }
            }
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As in the model file: multipliers, and 48 parts whose sizes are the primes above 16 million, 8 for each length, started anew for the next.
    fn table() -> Table {
        const MULT: [u64; 8] = [76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915, 30921347202721, 82619226485591];
        let prime = |n: u64| n % 2 == 1 && (3..4100).step_by(2).all(|d| n % d != 0);
        let mut size: Vec<u64> = vec![];
        for _ in 0..6 {
            let mut at = 15999999;
            for _ in 0..8 {
                at += 1;
                while !prime(at) || size.contains(&at) { at += 1; }
                size.push(at);
            }
        }
        let from: Vec<u64> = (0..48).map(|i| size[..i].iter().sum()).collect();
        Table::new((0..99092).collect(), 2, &MULT, &size, &from).unwrap()
    }

    /// Against DeepSeek's own formula (inference/engram.py), calculated in Python; the second layer's rows follow the first one's 384,006,168.
    #[test]
    fn rows_as_deepseek_finds_them() {
        let t = table();
        assert_eq!(t.rows, 384006168 + 384016682);
        let r = t.rows_of([0, NONE, NONE, NONE]);
        assert_eq!(r[0], [5702652, 24393184, 39183301, 61503783, 78984481, 90144770, 103724983, 121476532, 131476717, 152385926, 164143652, 191599181, 198145581, 217419202, 238329687, 247482304, 257520185, 283540304, 288689443, 315264704, 322314652, 348890037, 367865216, 380066193]);
        assert_eq!(r[1].map(|x| x - 384006168), [14361964, 29977809, 32716444, 61209771, 67456205, 84275051, 108494439, 120604547, 132225184, 150270452, 174805952, 178895254, 193207923, 211610196, 226280582, 252505246, 261362261, 279862797, 301364059, 312864848, 328367036, 349372619, 363873742, 372375971]);
        let r = t.rows_of([48457, 2850, 38790, 11931]);
        assert_eq!(r[0], [8832111, 30367932, 44660993, 51197922, 66979931, 86634460, 105160625, 112044593, 129877910, 155263196, 167052269, 188717705, 204329986, 208134364, 234839190, 247311391, 261362207, 285522834, 302852283, 304873579, 328057483, 347586704, 353606249, 372047647]);
        assert_eq!(r[1].map(|x| x - 384006168), [8050280, 22894072, 41036085, 60603388, 79029033, 91323739, 96079603, 127453136, 131512885, 158868758, 162215321, 188764657, 206162560, 213624314, 224985089, 251881773, 263376554, 281079372, 302999233, 318672210, 331566747, 341640581, 355726511, 379860604]);
    }

    /// Behind a picture nothing counts, not even the words before it.
    #[test]
    fn a_picture_ends_the_text() {
        let t = table();
        assert_eq!(t.rows_of([7, NONE, 5, 6]), t.rows_of([7, NONE, NONE, NONE]));
        assert_ne!(t.rows_of([7, 5, NONE, NONE]), t.rows_of([7, NONE, NONE, NONE]));
    }

    #[test]
    fn a_table_with_gaps_is_refused() { assert!(Table::new(vec![0], 0, &[1; 8], &[5; 48], &[0; 48]).is_err()); }
}
