// Qwen4 35B-A3B (UD-Q8_K_XL, UD-Q4_K_XL, or with NVFP4 experts): its weights, its expert maths on the CPU, and its graph on the GPU.
mod avx2;
mod avx512;
pub mod chat;
pub mod experts;
pub mod eyes;
pub mod kq;
pub mod kvq;
pub mod maths;
pub mod model;
pub mod nv;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
