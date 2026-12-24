// The sizes of Qwen3.8-Flash-Next, see src/qwen4/sizes.rs.
pub const NEXT: bool = true;
pub const NAME: &str = "Qwen3.8-Flash-Next";
pub const BLOCKS: usize = 48;
/// For every expert, layer by layer: 255 times the root of the share of words that choose it, counted in 49 answers about many things in
/// ten languages. So that the busy ones are in VRAM before the first word.
pub static USAGE: Option<&[u8; BLOCKS * EXPERTS]> = Some(include_bytes!("usage.bin"));
pub const ATTN: usize = 12;
pub const H: usize = 2560;
pub const M: usize = 640;
pub const LOW: usize = 320;
pub const EXPERTS: usize = 512;
pub const KX: usize = 10;
pub const AH: usize = 24;
pub const HV: usize = 48;
pub const HG: u32 = 160;
pub const JOIN: &str = "d_mulq_5120";
pub const FIRST: usize = 20;
pub const KQ_COST: (f64, f64) = (20.0, 4.4); // what reads prompts fastest on that PC: an expert from RAM alone takes 46
pub const KQ_TIMED: (f64, f64) = (46.4, 152.4);
pub const PLE_W: usize = 160;
pub const PLE_ROWS: usize = 320001536;
pub const PLE_SIZE: [u32; 16] = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171];
pub const PLE_FROM: [u32; 16] = [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275];
