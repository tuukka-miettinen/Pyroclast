// Qwen4 35B-A3B (UD-Q8_K_XL, UD-Q4_K_XL): its weights, its expert maths on the CPU, and its graph on the GPU.
pub mod chat;
pub mod experts;
pub mod eyes;
pub mod kq;
pub mod maths;
pub mod model;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
