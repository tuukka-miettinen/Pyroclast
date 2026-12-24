// The sizes of Qwen4 35B-A3B. Qwen3.8-Flash-Next is built the same way, only wider: src/flash/mod.rs compiles the files of this
// folder once more with its own sizes. kernels/qwen4.cpp knows all of these numbers too.
pub const NEXT: bool = false; // Flash-Next
pub const NAME: &str = "Qwen4 35B-A3B";
pub const BLOCKS: usize = 40;
pub static USAGE: Option<&[u8; BLOCKS * EXPERTS]> = None; // how busy each expert usually is
pub const ATTN: usize = 10; // attention layers: blocks 3, 7, .. 39; the others are linear attention
pub const H: usize = 2048;
pub const M: usize = 512; // the middle of an expert
pub const LOW: usize = 256; // a mixer's narrow middle
pub const EXPERTS: usize = 256;
pub const KX: usize = 8; // of them for every token
pub const AH: usize = 16; // query heads of 256
pub const HV: usize = 32; // value heads of a linear attention, of 128
pub const HG: u32 = 64; // threads of a group that multiplies a matrix with H columns
pub const JOIN: &str = "d_mulq_4096"; // the kernel for the draft head's input, two times H
pub const FIRST: usize = 16; // pieces of an expert's first half on the processor, whole blocks of 32 rows each
/// kq.rs: microseconds a thread pool needs for one expert from RAM, and for one token of one expert; and what `time_cpu` finds on the same PC.
pub const KQ_COST: (f64, f64) = (45.0, 2.8);
pub const KQ_TIMED: (f64, f64) = (29.7, 94.6);
/// The n-gram table: 16 parts of so many rows, where they begin, and the values of a row.
pub const PLE_W: usize = 128;
pub const PLE_ROWS: usize = 160003584;
pub const PLE_SIZE: [u32; 16] = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339];
pub const PLE_FROM: [u32; 16] = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747];
