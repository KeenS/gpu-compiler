//! Standard ML core compiler. Lexical scanning, Hindley–Milner unification,
//! free-variable sets, and the optimization of straight-line code run as
//! Vulkan compute shaders; `--cpu` selects the reference solvers.

pub mod ast;
pub mod driver;
pub mod elab;
pub mod error;
pub mod gpu;
pub mod interp;
pub mod lexer;
pub mod opt;
pub mod parser;
pub mod token;
pub mod ty;
