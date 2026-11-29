//! Shared utilities: errors, XLA FFI registration, Hugging Face Hub, [`module::Module`], and PRNG.

/// Framework error and `Result` types.
pub mod error;
/// XLA FFI custom-call registration and handler ABI structs.
pub mod ffi;
#[cfg(feature = "hf")]
pub mod hub;
pub mod module;
pub mod rng;
