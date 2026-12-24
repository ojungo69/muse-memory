//! muse-memory: single-binary, read-only companion for Meta Muse and Markdown memories.
// TEMPORARY: contract stubs use `todo!()`; remove this allow when all modules are implemented.
#![allow(unused_variables, dead_code, unused_imports)]

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod ack;
pub mod bench;
pub mod chunking;
pub mod cli;
pub mod config;
pub mod connect;
pub mod db;
pub mod doctor;
pub mod embeddings;
pub mod error;
pub mod lint;
pub mod mcp;
pub mod redact;
pub mod retrieve;
pub mod search;
