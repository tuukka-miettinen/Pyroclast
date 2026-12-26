// Qwen4 35B-A3B (UD-Q8_K_XL, UD-Q4_K_XL, with NVFP4 experts, or GSQ-RCO with experts of 2 to 3 bits): its weights, its expert maths on the CPU, and its graph on the GPU.
pub mod any;
mod avx2;
mod avx512;
pub mod chat;
pub mod experts;
pub mod eyes;
pub mod grids;
pub mod iq;
pub mod kq;
pub mod kvq;
pub mod maths;
pub mod model;
pub mod nv;
pub mod sizes;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
