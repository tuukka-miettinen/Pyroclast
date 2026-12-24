// DeepSeek V4.1 Flash (1214, GSQ-RCO with experts of 1.75 to 2.3 bits): in the making.
pub mod args;
pub mod chat;
pub mod experts;
pub use experts as maths;
pub mod eyes;
pub mod model;
pub mod plain;
pub mod raw;
pub mod table;
pub mod test;
pub mod whole;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
