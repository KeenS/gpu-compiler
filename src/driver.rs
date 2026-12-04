//! Command line: `check` prints schemes, `run` evaluates them.

use std::fs;
use std::time::Instant;

use crate::elab::{Backend, Binding, Elaborator, Stats};
use crate::error::{Error, Result, Span};
use crate::gpu;
use crate::interp;
use crate::lexer::lex_cpu;
use crate::opt::{self, OptStats};
use crate::parser::Parser;

pub const HELP: &str = "\
gpu-compiler — a Standard ML compiler that runs lexing and type inference on the GPU

Usage:
  gpu-compiler check [--cpu] FILE
  gpu-compiler run   [--cpu] FILE

check prints the type of each top-level binding.
run evaluates the program. Text written by print comes first, then each binding.

Stages on the GPU (Vulkan), unless --cpu selects the reference solvers:
  lex    blocked scan of comments, strings, and token starts
  infer  parallel union-find of Hindley–Milner equations, one solve per binding group
  free   bottom-up free-variable bitsets, one dispatch per tree level
  opt    peephole, local value numbering, liveness, and a scan that packs each block

Language subset:
  val, fun, datatype, type, infix, infixr, nonfix
  if, fn, case, let, andalso, orelse
  tuples, lists, type ascription, let-polymorphism, equality types
  overloaded + - * ~ and the comparisons < > <= >=

Not supported: modules, exceptions, records, refs, while, raise, handle,
as-patterns.
";

#[derive(Debug)]
pub struct Compiled {
    pub bindings: Vec<Binding>,
    pub values: Vec<String>,
    pub output: String,
    pub stats: Stats,
    pub opt: OptStats,
    pub lex_us: u128,
    pub adapter: Option<String>,
}

pub fn compile(file: &str, src: &str, cpu: bool, execute: bool) -> Result<Compiled> {
    let _ = file;
    let started = Instant::now();
    let tokens = if cpu {
        lex_cpu(src)?
    } else {
        gpu::lex_tokens(src)?
    };
    let lex_us = started.elapsed().as_micros();
    let program = Parser::parse(tokens)?;
    let backend = if cpu { Backend::Cpu } else { Backend::Gpu };
    let (bindings, stats) = Elaborator::elaborate(&program, backend)?;
    let (optimized, opt_stats, free) = opt::optimize(&program, cpu)?;
    let mut values = Vec::new();
    let mut output = String::new();
    if execute {
        let outcome = interp::exec_with(&optimized, &free.lambdas, &free.funs)?;
        #[cfg(debug_assertions)]
        {
            let original = interp::exec(&program)?;
            if original.output != outcome.output || original.bindings != outcome.bindings {
                return Err(Error::new(
                    Span::EMPTY,
                    format!(
                        "optimized program disagreed with the source program\noutput {:?} vs {:?}\nbindings {:?} vs {:?}",
                        original.output, outcome.output, original.bindings, outcome.bindings
                    ),
                ));
            }
        }
        if outcome.bindings.len() != bindings.len() {
            return Err(Error::new(
                crate::error::Span::EMPTY,
                format!(
                    "internal error: evaluator produced {} bindings, elaborator {}",
                    outcome.bindings.len(),
                    bindings.len()
                ),
            ));
        }
        for (got, expected) in outcome.bindings.iter().zip(&bindings) {
            if got.0 != expected.name {
                return Err(Error::new(
                    expected.span,
                    format!(
                        "internal error: evaluator bound '{}', elaborator bound '{}'",
                        got.0, expected.name
                    ),
                ));
            }
            values.push(got.1.clone());
        }
        output = outcome.output;
    }
    let adapter = if cpu {
        None
    } else {
        Some(gpu::adapter_name().map_err(|err| Error::new(crate::error::Span::EMPTY, err))?)
    };
    Ok(Compiled {
        bindings,
        values,
        output,
        stats,
        opt: opt_stats,
        lex_us,
        adapter,
    })
}

pub fn format_stats(compiled: &Compiled) -> String {
    let backend = &compiled.stats.backend;
    let mut lines = vec![format!("lex: {backend} {}µs", compiled.lex_us)];
    lines.push(format!(
        "infer: {backend} solves={} rounds={} nodes={} equations={} unify={}µs",
        compiled.stats.solves,
        compiled.stats.rounds,
        compiled.stats.nodes,
        compiled.stats.equations,
        compiled.stats.unify_us,
    ));
    let opt = &compiled.opt;
    lines.push(format!(
        "opt: {} folded={} cse={} dce={} live_rounds={} free_nodes={} free={}µs opt={}µs",
        opt.backend,
        opt.folded,
        opt.cse,
        opt.dce,
        opt.live_rounds,
        opt.free_nodes,
        opt.free_us,
        opt.opt_us,
    ));
    if let Some(adapter) = &compiled.adapter {
        lines.push(format!("gpu: {adapter}"));
    }
    lines.join("\n")
}

pub fn cli() -> i32 {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("{message}");
            1
        }
    }
}

fn run() -> std::result::Result<i32, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(0);
    }
    let mut cpu = false;
    let positional: Vec<&str> = args
        .iter()
        .filter(|arg| {
            if arg.as_str() == "--cpu" {
                cpu = true;
                false
            } else {
                true
            }
        })
        .map(String::as_str)
        .collect();
    if positional.len() != 2 {
        eprint!("{HELP}");
        return Ok(2);
    }
    let execute = match positional[0] {
        "check" => false,
        "run" => true,
        other => {
            eprintln!("unknown command '{other}'\n{HELP}");
            return Ok(2);
        }
    };
    let path = positional[1];
    let src = fs::read_to_string(path).map_err(|err| format!("cannot read {path}: {err}"))?;
    let compiled = compile(path, &src, cpu, execute).map_err(|err| err.render(path, &src))?;
    if execute && !compiled.output.is_empty() {
        print!("{}", compiled.output);
        if !compiled.output.ends_with('\n') {
            println!();
        }
    }
    for (index, binding) in compiled.bindings.iter().enumerate() {
        if execute {
            println!(
                "val {} = {} : {}",
                binding.name, compiled.values[index], binding.ty
            );
        } else {
            println!("val {} : {}", binding.name, binding.ty);
        }
    }
    eprintln!("{}", format_stats(&compiled));
    Ok(0)
}
