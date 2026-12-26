// NemoChonk Nano 95B A7B (MXFP4_MOE): its weights, its expert maths on the CPU, and its graph on the GPU.
pub mod any;
mod avx2;
mod avx512;
pub mod experts;
pub mod iq;
pub use experts as maths;
pub mod model;
pub(crate) use crate::picture as eyes;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
