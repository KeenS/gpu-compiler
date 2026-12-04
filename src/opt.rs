//! Free-variable bitsets and SSA optimization.
//!
//! Free sets are a bottom-up scan, one tree level at a time. Inside a
//! function body, arithmetic, `if`, `case`, and refutable `val` patterns
//! become a flat instruction list. Optimization is bulk-synchronous: sparse
//! conditional constant propagation, peephole, dominators, hoisting into
//! phis, global value numbering, liveness, dead-code elimination, then a
//! Hillis–Steele pack. `classic` runs the same pipeline with worklists,
//! immediate dominators, hash value numbering, and a linear pack. The rebuilt
//! expression keeps the original instruction indexes. `--cpu` never touches
//! the device.

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use crate::ast::*;
use crate::error::{Error, Result, Span};
use crate::gpu::CfgGpu;

#[path = "classic.rs"]
mod classic;

const OP_NOP: u32 = 0;
const OP_CINT: u32 = 1;
const OP_COPY: u32 = 2;
const OP_ADD: u32 = 3;
const OP_SUB: u32 = 4;
const OP_MUL: u32 = 5;
const OP_NEG: u32 = 6;
const OP_LOAD: u32 = 7;
const OP_TUPLE: u32 = 8;
const OP_CALL: u32 = 9;
const OP_UNIT: u32 = 11;
const OP_STR: u32 = 13;
const OP_CHAR: u32 = 14;
const OP_REAL: u32 = 15;
const OP_EXPR: u32 = 17;
const OP_FN: u32 = 18;
const OP_BRANCH: u32 = 19;
const OP_PHI: u32 = 20;
const OP_TEST: u32 = 21;
const OP_PROJ: u32 = 22;
const OP_BOOL: u32 = 23;
const OP_SWITCH: u32 = 24;

const LAT_BOT: u32 = 0;
const LAT_INT: u32 = 1;
const LAT_TOP: u32 = 2;
const LAT_BOOL: u32 = 3;

const TEST_INT: u32 = 1;
const TEST_CHAR: u32 = 2;
const TEST_STRING: u32 = 3;
const TEST_CONS: u32 = 4;
const TEST_CON: u32 = 5;
const TEST_CON_ARG: u32 = 6;
/// The default arm of a switch. It is taken when no other arm matches.
const TEST_DEFAULT: u32 = 7;
/// One CFG edge in the block pool: successor, test kind, low immediate, high immediate.
const EDGE_WORDS: usize = 4;

const PROJ_TUPLE: u32 = 1;
const PROJ_CON: u32 = 2;
const PROJ_HEAD: u32 = 3;
const PROJ_TAIL: u32 = 4;

const F_PURE: u32 = 1;
const F_CSE: u32 = 2;
const PURE: u32 = F_PURE | F_CSE;
const NO_TEMP: u32 = u32::MAX;
const NO_BLOCK: u32 = u32::MAX;
const FREE_WORDS: usize = 16;
const NODE_STRIDE: usize = FREE_WORDS * 2 + 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptStats {
    pub backend: String,
    pub folded: u32,
    pub cse: u32,
    pub dce: u32,
    pub live_rounds: u32,
    pub free_nodes: u32,
    pub captures: u32,
    pub free_us: u128,
    pub opt_us: u128,
}

/// Capture lists keyed by the source span of a `fn` expression or a `fun` /
/// `val rec` binding. Names are sorted. The interpreter snapshots them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FreeInfo {
    pub lambdas: BTreeMap<(u32, u32), Vec<String>>,
    pub funs: BTreeMap<(u32, u32), Vec<String>>,
}

#[derive(Default)]
struct Acc {
    folded: u32,
    cse: u32,
    dce: u32,
    live_rounds: u32,
}

pub fn optimize(program: &Program, cpu: bool) -> Result<(Program, OptStats, FreeInfo)> {
    let started = Instant::now();
    let (free, free_nodes) = free_info(program, cpu)?;
    let free_us = started.elapsed().as_micros();
    let started = Instant::now();
    let mut acc = Acc::default();
    let mut scope = Vec::new();
    let mut sigs = SigEnv::default();
    let mut items = Vec::with_capacity(program.items.len());
    for item in &program.items {
        match item {
            Item::Decl(decl) => {
                let optimized = opt_decl(decl, &scope, &mut sigs, cpu, &mut acc)?;
                bound_names(decl, &mut scope);
                items.push(Item::Decl(optimized));
            }
            Item::Expr(expr) => {
                items.push(Item::Expr(optimize_expr(
                    expr, &scope, &mut sigs, cpu, &mut acc,
                )?));
                scope.push("it".to_string());
            }
        }
    }
    let opt_us = started.elapsed().as_micros();
    let captures = free.lambdas.values().map(Vec::len).sum::<usize>() as u32
        + free.funs.values().map(Vec::len).sum::<usize>() as u32;
    let stats = OptStats {
        backend: if cpu { "cpu".into() } else { "gpu".into() },
        folded: acc.folded,
        cse: acc.cse,
        dce: acc.dce,
        live_rounds: acc.live_rounds,
        free_nodes,
        captures,
        free_us,
        opt_us,
    };
    Ok((Program { items }, stats, free))
}

struct FreeBuild {
    nodes: Vec<u32>,
    edges: Vec<u32>,
    levels: Vec<u32>,
    scope: Vec<(String, u32)>,
    id_names: Vec<String>,
    next: u32,
    lambdas: Vec<((u32, u32), u32)>,
    funs: Vec<((u32, u32), u32)>,
}

impl FreeBuild {
    fn fresh(&mut self, name: &str) -> Result<u32> {
        if self.next >= (FREE_WORDS * 32) as u32 {
            return Err(Error::new(Span::EMPTY, "too many local names"));
        }
        let id = self.next;
        self.next += 1;
        self.id_names.push(name.to_string());
        self.scope.push((name.to_string(), id));
        Ok(id)
    }

    fn lookup(&self, name: &str) -> Option<u32> {
        self.scope
            .iter()
            .rev()
            .find(|(found, _)| found == name)
            .map(|(_, id)| *id)
    }

    fn node(&mut self, uses: &[u32], binds: &[u32], children: &[u32]) -> u32 {
        let idx = self.levels.len() as u32;
        let start = self.edges.len() as u32;
        self.edges.extend_from_slice(children);
        let mut level = 0u32;
        for &child in children {
            level = level.max(self.levels[child as usize].saturating_add(1));
        }
        self.levels.push(level);
        let mut words = vec![0u32; NODE_STRIDE];
        for id in uses {
            let id = *id as usize;
            words[id / 32] |= 1u32 << (id % 32);
        }
        for id in binds {
            let id = *id as usize;
            words[FREE_WORDS + id / 32] |= 1u32 << (id % 32);
        }
        words[FREE_WORDS * 2] = start;
        words[FREE_WORDS * 2 + 1] = children.len() as u32;
        self.nodes.extend(words);
        idx
    }

    fn bind_pat(&mut self, pat: &Pat, ids: &mut Vec<u32>) -> Result<()> {
        match &pat.node {
            PatNode::Wild
            | PatNode::LitInt(_)
            | PatNode::LitString(_)
            | PatNode::LitChar(_)
            | PatNode::Unit => {}
            PatNode::Var(name) => ids.push(self.fresh(name)?),
            PatNode::Tuple(pats) => {
                for pat in pats {
                    self.bind_pat(pat, ids)?;
                }
            }
            PatNode::Con(_, Some(inner)) => self.bind_pat(inner, ids)?,
            PatNode::Con(_, None) => {}
            PatNode::Ascribe(inner, _) => self.bind_pat(inner, ids)?,
        }
        Ok(())
    }

    fn visit_expr(&mut self, expr: &Expr) -> Result<u32> {
        match &expr.node {
            ExprNode::Ascribe(inner, _) => self.visit_expr(inner),
            ExprNode::LitInt(_)
            | ExprNode::LitReal(_)
            | ExprNode::LitString(_)
            | ExprNode::LitChar(_)
            | ExprNode::LitUnit => Ok(self.node(&[], &[], &[])),
            ExprNode::Var(name) => {
                let uses: Vec<u32> = self.lookup(name).into_iter().collect();
                Ok(self.node(&uses, &[], &[]))
            }
            ExprNode::App(fun, arg) => {
                let fun = self.visit_expr(fun)?;
                let arg = self.visit_expr(arg)?;
                Ok(self.node(&[], &[], &[fun, arg]))
            }
            ExprNode::Tuple(xs) | ExprNode::Seq(xs) => {
                let mut kids = Vec::new();
                for x in xs {
                    kids.push(self.visit_expr(x)?);
                }
                Ok(self.node(&[], &[], &kids))
            }
            ExprNode::If(cond, yes, no) => {
                let cond = self.visit_expr(cond)?;
                let yes = self.visit_expr(yes)?;
                let no = self.visit_expr(no)?;
                Ok(self.node(&[], &[], &[cond, yes, no]))
            }
            ExprNode::Andalso(left, right) | ExprNode::Orelse(left, right) => {
                let left = self.visit_expr(left)?;
                let right = self.visit_expr(right)?;
                Ok(self.node(&[], &[], &[left, right]))
            }
            ExprNode::Fn(arms) => {
                let mut kids = Vec::new();
                for arm in arms {
                    kids.push(self.arm_node(&arm.pat, &arm.body)?);
                }
                let node = self.node(&[], &[], &kids);
                self.lambdas.push(((expr.span.start, expr.span.end), node));
                Ok(node)
            }
            ExprNode::Case(scrut, arms) => {
                let mut kids = vec![self.visit_expr(scrut)?];
                for arm in arms {
                    kids.push(self.arm_node(&arm.pat, &arm.body)?);
                }
                Ok(self.node(&[], &[], &kids))
            }
            ExprNode::Let(decls, body) => self.visit_let(decls, body),
        }
    }

    fn arm_node(&mut self, pat: &Pat, body: &Expr) -> Result<u32> {
        let saved = self.scope.len();
        let mut ids = Vec::new();
        self.bind_pat(pat, &mut ids)?;
        let body = self.visit_expr(body)?;
        self.scope.truncate(saved);
        Ok(self.node(&[], &ids, &[body]))
    }

    fn clause_node(&mut self, pats: &[Pat], body: &Expr) -> Result<u32> {
        let saved = self.scope.len();
        let mut ids = Vec::new();
        for pat in pats {
            self.bind_pat(pat, &mut ids)?;
        }
        let body = self.visit_expr(body)?;
        self.scope.truncate(saved);
        Ok(self.node(&[], &ids, &[body]))
    }

    fn visit_let(&mut self, decls: &[Decl], body: &Expr) -> Result<u32> {
        let saved = self.scope.len();
        let mut kids = Vec::new();
        for decl in decls {
            kids.push(self.visit_decl(decl)?);
        }
        kids.push(self.visit_expr(body)?);
        let bound: Vec<u32> = self.scope[saved..].iter().map(|(_, id)| *id).collect();
        self.scope.truncate(saved);
        Ok(self.node(&[], &bound, &kids))
    }

    fn visit_decl(&mut self, decl: &Decl) -> Result<u32> {
        match &decl.node {
            DeclNode::Fixity { .. } | DeclNode::Type { .. } => Ok(self.node(&[], &[], &[])),
            DeclNode::Datatype { binds } => {
                let mut ids = Vec::new();
                for bind in binds {
                    for ctor in &bind.ctors {
                        ids.push(self.fresh(&ctor.name)?);
                    }
                }
                Ok(self.node(&[], &ids, &[]))
            }
            DeclNode::Val { rec_: false, binds } => {
                let mut kids = Vec::new();
                for bind in binds {
                    kids.push(self.visit_expr(&bind.expr)?);
                }
                let mut ids = Vec::new();
                for bind in binds {
                    self.bind_pat(&bind.pat, &mut ids)?;
                }
                Ok(self.node(&[], &ids, &kids))
            }
            DeclNode::Val { rec_: true, binds } => {
                let mut ids = Vec::new();
                for bind in binds {
                    ids.push(self.fresh(&rec_var(&bind.pat)?)?);
                }
                let mut kids = Vec::new();
                for bind in binds {
                    let node = self.visit_expr(&bind.expr)?;
                    self.funs.push(((bind.span.start, bind.span.end), node));
                    kids.push(node);
                }
                Ok(self.node(&[], &ids, &kids))
            }
            DeclNode::Fun { binds } => {
                let mut ids = Vec::new();
                for bind in binds {
                    ids.push(self.fresh(&bind.name)?);
                }
                let mut kids = Vec::new();
                for bind in binds {
                    let mut clauses = Vec::new();
                    for clause in &bind.clauses {
                        clauses.push(self.clause_node(&clause.pats, &clause.body)?);
                    }
                    let node = self.node(&[], &[], &clauses);
                    self.funs.push(((bind.span.start, bind.span.end), node));
                    kids.push(node);
                }
                Ok(self.node(&[], &ids, &kids))
            }
        }
    }
}

fn rec_var(pat: &Pat) -> Result<String> {
    match &pat.node {
        PatNode::Var(name) => Ok(name.clone()),
        PatNode::Ascribe(inner, _) => match &inner.node {
            PatNode::Var(name) => Ok(name.clone()),
            _ => Err(Error::new(pat.span, "`val rec` pattern must be a variable")),
        },
        _ => Err(Error::new(pat.span, "`val rec` pattern must be a variable")),
    }
}

fn free_info(program: &Program, cpu: bool) -> Result<(FreeInfo, u32)> {
    let mut build = FreeBuild {
        nodes: Vec::new(),
        edges: Vec::new(),
        levels: Vec::new(),
        scope: Vec::new(),
        id_names: Vec::new(),
        next: 0,
        lambdas: Vec::new(),
        funs: Vec::new(),
    };
    // A basis name has no id until a pattern binds it, so an unshadowed use sets no bit.
    for item in &program.items {
        match item {
            Item::Decl(decl) => {
                build.visit_decl(decl)?;
            }
            Item::Expr(expr) => {
                build.visit_expr(expr)?;
            }
        }
    }
    let n = build.levels.len() as u32;
    let max_level = build.levels.iter().copied().max().unwrap_or(0);
    let sets = solve_free(&build.nodes, &build.edges, &build.levels, n, max_level, cpu)?;
    let mut info = FreeInfo::default();
    for ((start, end), node) in build.lambdas {
        info.lambdas
            .insert((start, end), names_of(&sets, node, &build.id_names));
    }
    for ((start, end), node) in build.funs {
        info.funs
            .insert((start, end), names_of(&sets, node, &build.id_names));
    }
    Ok((info, n))
}

fn names_of(sets: &[u32], node: u32, id_names: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    let base = node as usize * FREE_WORDS;
    for word in 0..FREE_WORDS {
        let mut bits = sets.get(base + word).copied().unwrap_or(0);
        while bits != 0 {
            let bit = bits.trailing_zeros();
            let id = word as u32 * 32 + bit;
            if let Some(name) = id_names.get(id as usize) {
                names.push(name.clone());
            }
            bits &= bits - 1;
        }
    }
    names.sort();
    names.dedup();
    names
}

fn solve_free(
    nodes: &[u32],
    edges: &[u32],
    levels: &[u32],
    n: u32,
    max_level: u32,
    cpu: bool,
) -> Result<Vec<u32>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let cpu_sets = if cpu || cfg!(debug_assertions) {
        Some(free_cpu(nodes, edges, levels, n, max_level))
    } else {
        None
    };
    if cpu {
        return Ok(cpu_sets.unwrap());
    }
    let gpu_sets = crate::gpu::free_sets(nodes, edges, levels, n, max_level)
        .map_err(|err| Error::new(Span::EMPTY, err))?;
    if let Some(cpu_sets) = cpu_sets {
        if cpu_sets != gpu_sets {
            let at = cpu_sets
                .iter()
                .zip(&gpu_sets)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(Error::new(
                Span::EMPTY,
                format!(
                    "free-set mismatch at word {at}: cpu {:#x}, gpu {:#x}",
                    cpu_sets[at], gpu_sets[at]
                ),
            ));
        }
    }
    Ok(gpu_sets)
}

fn free_cpu(nodes: &[u32], edges: &[u32], levels: &[u32], n: u32, max_level: u32) -> Vec<u32> {
    let mut frees = vec![0u32; n as usize * FREE_WORDS];
    for level in 0..=max_level {
        for i in 0..n as usize {
            if levels[i] != level {
                continue;
            }
            let base = i * NODE_STRIDE;
            for word in 0..FREE_WORDS {
                frees[i * FREE_WORDS + word] = nodes[base + word];
            }
            let estart = nodes[base + FREE_WORDS * 2] as usize;
            let ecount = nodes[base + FREE_WORDS * 2 + 1] as usize;
            for edge in 0..ecount {
                let child = edges[estart + edge] as usize;
                for word in 0..FREE_WORDS {
                    frees[i * FREE_WORDS + word] |= frees[child * FREE_WORDS + word];
                }
            }
            for word in 0..FREE_WORDS {
                frees[i * FREE_WORDS + word] &= !nodes[base + FREE_WORDS + word];
            }
        }
    }
    frees
}

fn optimize_expr(
    expr: &Expr,
    outer: &[String],
    sigs: &mut SigEnv,
    cpu: bool,
    acc: &mut Acc,
) -> Result<Expr> {
    match &expr.node {
        ExprNode::Ascribe(inner, _) => optimize_expr(inner, outer, sigs, cpu, acc),
        ExprNode::Fn(arms) => {
            if arms.len() == 1 && simple_name(&arms[0].pat).is_some() {
                let params = pat_names(&arms[0].pat);
                let body = optimize_expr(&arms[0].body, &params, sigs, cpu, acc)?;
                return Ok(Expr::new(
                    expr.span,
                    ExprNode::Fn(vec![MatchArm {
                        pat: arms[0].pat.clone(),
                        body,
                        span: arms[0].span,
                    }]),
                ));
            }
            optimize_expr(&desugar_fn(expr.span, arms), outer, sigs, cpu, acc)
        }
        ExprNode::Let(decls, body) if !flattenable(decls) => {
            sigs.push_scope();
            let built = (|| {
                let mut scope = outer.to_vec();
                let mut decls_out = Vec::new();
                for decl in decls {
                    decls_out.push(opt_decl(decl, &scope, sigs, cpu, acc)?);
                    bound_names(decl, &mut scope);
                }
                let body = optimize_expr(body, &scope, sigs, cpu, acc)?;
                Ok((decls_out, body))
            })();
            sigs.pop_scope();
            let (decls_out, body) = built?;
            Ok(Expr::new(
                expr.span,
                ExprNode::Let(decls_out, Box::new(body)),
            ))
        }
        _ => lower_region(expr, outer, sigs, cpu, acc),
    }
}

fn opt_decl(
    decl: &Decl,
    outer: &[String],
    sigs: &mut SigEnv,
    cpu: bool,
    acc: &mut Acc,
) -> Result<Decl> {
    match &decl.node {
        DeclNode::Fixity { .. } | DeclNode::Type { .. } => Ok(decl.clone()),
        DeclNode::Datatype { binds } => {
            sigs.add_datatypes(binds);
            Ok(decl.clone())
        }
        DeclNode::Val { rec_, binds } => {
            let mut scope = outer.to_vec();
            if *rec_ {
                for bind in binds {
                    scope.push(rec_var(&bind.pat)?);
                }
            }
            let mut out = Vec::new();
            for bind in binds {
                out.push(ValBind {
                    pat: bind.pat.clone(),
                    expr: optimize_expr(&bind.expr, &scope, sigs, cpu, acc)?,
                    span: bind.span,
                });
            }
            Ok(Decl {
                span: decl.span,
                node: DeclNode::Val {
                    rec_: *rec_,
                    binds: out,
                },
            })
        }
        DeclNode::Fun { binds } => {
            let mut scope = outer.to_vec();
            for bind in binds {
                scope.push(bind.name.clone());
            }
            let mut out = Vec::new();
            for bind in binds {
                let bind = desugar_fun(bind);
                let mut clauses = Vec::new();
                for clause in &bind.clauses {
                    let mut params = scope.clone();
                    for pat in &clause.pats {
                        params.extend(pat_names(pat));
                    }
                    clauses.push(FunClause {
                        pats: clause.pats.clone(),
                        body: optimize_expr(&clause.body, &params, sigs, cpu, acc)?,
                        span: clause.span,
                    });
                }
                out.push(FunBind {
                    name: bind.name.clone(),
                    clauses,
                    span: bind.span,
                });
            }
            Ok(Decl {
                span: decl.span,
                node: DeclNode::Fun { binds: out },
            })
        }
    }
}

fn bound_names(decl: &Decl, scope: &mut Vec<String>) {
    match &decl.node {
        DeclNode::Fixity { .. } | DeclNode::Type { .. } => {}
        DeclNode::Datatype { binds } => {
            for bind in binds {
                for ctor in &bind.ctors {
                    scope.push(ctor.name.clone());
                }
            }
        }
        DeclNode::Val { binds, .. } => {
            for bind in binds {
                let mut names = Vec::new();
                pat_names_into(&bind.pat, &mut names);
                scope.extend(names);
            }
        }
        DeclNode::Fun { binds } => {
            for bind in binds {
                scope.push(bind.name.clone());
            }
        }
    }
}

fn pat_names(pat: &Pat) -> Vec<String> {
    let mut names = Vec::new();
    pat_names_into(pat, &mut names);
    names
}

fn pat_names_into(pat: &Pat, names: &mut Vec<String>) {
    match &pat.node {
        PatNode::Wild
        | PatNode::LitInt(_)
        | PatNode::LitString(_)
        | PatNode::LitChar(_)
        | PatNode::Unit => {}
        PatNode::Var(name) => names.push(name.clone()),
        PatNode::Tuple(pats) => {
            for pat in pats {
                pat_names_into(pat, names);
            }
        }
        PatNode::Con(_, Some(inner)) => pat_names_into(inner, names),
        PatNode::Con(_, None) => {}
        PatNode::Ascribe(inner, _) => pat_names_into(inner, names),
    }
}

fn flattenable(decls: &[Decl]) -> bool {
    decls.iter().all(|decl| match &decl.node {
        DeclNode::Type { .. } | DeclNode::Fixity { .. } => true,
        DeclNode::Val { rec_: false, .. } => true,
        _ => false,
    })
}

fn desugar_fn(span: Span, arms: &[MatchArm]) -> Expr {
    let param = ".a0".to_string();
    let body = Expr::new(
        Span::EMPTY,
        ExprNode::Case(
            Box::new(Expr::new(Span::EMPTY, ExprNode::Var(param.clone()))),
            arms.to_vec(),
        ),
    );
    Expr::new(
        span,
        ExprNode::Fn(vec![MatchArm {
            pat: Pat::new(Span::EMPTY, PatNode::Var(param)),
            body,
            span,
        }]),
    )
}

fn desugar_fun(bind: &FunBind) -> FunBind {
    let Some(first) = bind.clauses.first() else {
        return bind.clone();
    };
    let arity = first.pats.len();
    if arity == 0 || bind.clauses.iter().any(|clause| clause.pats.len() != arity) {
        return bind.clone();
    }
    let simple = bind.clauses.len() == 1 && first.pats.iter().all(|pat| simple_name(pat).is_some());
    if simple {
        return bind.clone();
    }
    let pats = (0..arity)
        .map(|i| Pat::new(Span::EMPTY, PatNode::Var(format!(".a{i}"))))
        .collect::<Vec<_>>();
    let scrut = if arity == 1 {
        Expr::new(Span::EMPTY, ExprNode::Var(".a0".into()))
    } else {
        Expr::new(
            Span::EMPTY,
            ExprNode::Tuple(
                (0..arity)
                    .map(|i| Expr::new(Span::EMPTY, ExprNode::Var(format!(".a{i}"))))
                    .collect(),
            ),
        )
    };
    let arms = bind
        .clauses
        .iter()
        .map(|clause| {
            let pat = if arity == 1 {
                clause.pats[0].clone()
            } else {
                Pat::new(clause.span, PatNode::Tuple(clause.pats.clone()))
            };
            MatchArm {
                pat,
                body: clause.body.clone(),
                span: clause.span,
            }
        })
        .collect();
    FunBind {
        name: bind.name.clone(),
        span: bind.span,
        clauses: vec![FunClause {
            pats,
            body: Expr::new(Span::EMPTY, ExprNode::Case(Box::new(scrut), arms)),
            span: bind.span,
        }],
    }
}

fn simple_name(pat: &Pat) -> Option<Option<String>> {
    match &pat.node {
        PatNode::Wild => Some(None),
        PatNode::Var(name) => Some(Some(name.clone())),
        PatNode::Ascribe(inner, _) => simple_name(inner),
        _ => None,
    }
}

struct SwitchArm {
    pat: Pat,
    body: Code,
    result: u32,
}

enum Code {
    Empty,
    Eval(u32),
    Seq(Vec<Code>),
    If {
        cond: u32,
        yes: Box<Code>,
        no: Box<Code>,
        dst: u32,
        yes_r: u32,
        no_r: u32,
        /// Branch instruction. Its `b` lane is 0 (then), 1 (else), or 2 (both)
        /// after constant propagation.
        branch: u32,
        /// Phi instruction at the join. Propagation and hoisting rewrite it in place.
        phi: u32,
    },
    /// One block with one successor per arm. `inst` is `OP_SWITCH`. Its low
    /// immediate is the only live edge after constant propagation, or `NO_TEMP`.
    Switch {
        scrut: u32,
        inst: u32,
        arms: Vec<SwitchArm>,
        dst: u32,
        phi: u32,
    },
}

struct EdgeRec {
    succ: u32,
    kind: u32,
    lo: u32,
    hi: u32,
}

struct PatCode {
    code: Code,
    /// `None` when the pattern cannot fail.
    ok: Option<u32>,
    binds: Vec<(String, u32)>,
}

fn seq(parts: Vec<Code>) -> Code {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Code::Empty => {}
            Code::Seq(inner) => out.extend(inner),
            other => out.push(other),
        }
    }
    match out.len() {
        0 => Code::Empty,
        1 => out.pop().unwrap(),
        _ => Code::Seq(out),
    }
}

struct Region {
    insts: Vec<u32>,
    aux: Vec<u32>,
    names: Vec<Option<String>>,
    defs: Vec<u32>,
    blocks: Vec<u32>,
    /// Successor records for each block. Packed onto `blocks` in `finish`.
    edges: Vec<Vec<EdgeRec>>,
    block_of: Vec<u32>,
    cur: u32,
    scope: Vec<(String, u32)>,
    strs: Vec<String>,
    exprs: Vec<Expr>,
    /// Datatype constructor groups in scope for this region.
    sigs: SigEnv,
}

fn lower_region(
    expr: &Expr,
    outer: &[String],
    sigs: &SigEnv,
    cpu: bool,
    acc: &mut Acc,
) -> Result<Expr> {
    let mut region = Region {
        insts: Vec::new(),
        aux: Vec::new(),
        names: Vec::new(),
        defs: Vec::new(),
        blocks: Vec::new(),
        edges: Vec::new(),
        block_of: Vec::new(),
        cur: 0,
        scope: Vec::new(),
        strs: Vec::new(),
        exprs: Vec::new(),
        sigs: sigs.clone(),
    };
    region.cur = region.new_block();
    for name in outer {
        region.bind_param(name)?;
    }
    let (code, result) = region.lower(expr, cpu, acc)?;
    region.finish(code, result, expr.span, cpu, acc)
}

impl Region {
    fn new_block(&mut self) -> u32 {
        let id = self.edges.len() as u32;
        let start = (self.insts.len() / 8) as u32;
        self.blocks.extend_from_slice(&[start, 0, 0, 0]);
        self.edges.push(Vec::new());
        id
    }

    fn push_edge(&mut self, block: u32, succ: u32, kind: u32, lo: u32, hi: u32) {
        self.edges[block as usize].push(EdgeRec { succ, kind, lo, hi });
    }

    /// Headers stay at `block * 4`. Edge records follow, four words each.
    fn pack_edges(&mut self) {
        let n = self.edges.len();
        let base = n * 4;
        let mut pool = Vec::new();
        for (block, row) in self.edges.iter().enumerate() {
            let at = (base + pool.len()) as u32;
            self.blocks[block * 4 + 2] = if row.is_empty() { 0 } else { at };
            self.blocks[block * 4 + 3] = row.len() as u32;
            for edge in row {
                pool.extend_from_slice(&[edge.succ, edge.kind, edge.lo, edge.hi]);
            }
        }
        self.blocks.extend(pool);
    }

    fn bind_param(&mut self, name: &str) -> Result<u32> {
        let id = self.fresh(Some(name.to_string()))?;
        self.scope.push((name.to_string(), id));
        Ok(id)
    }

    fn fresh(&mut self, name: Option<String>) -> Result<u32> {
        if self.names.len() >= 1024 {
            return Err(Error::new(
                Span::EMPTY,
                "a function has more than 1024 temporaries",
            ));
        }
        let id = self.names.len() as u32;
        self.names.push(name);
        self.defs.push(NO_TEMP);
        Ok(id)
    }

    fn lookup(&self, name: &str) -> Option<u32> {
        self.scope
            .iter()
            .rev()
            .find(|(found, _)| found == name)
            .map(|(_, id)| *id)
    }

    fn intern(&mut self, text: &str) -> u32 {
        if let Some(found) = self.strs.iter().position(|have| have == text) {
            return found as u32;
        }
        self.strs.push(text.to_string());
        (self.strs.len() - 1) as u32
    }

    fn emit(
        &mut self,
        op: u32,
        dst: u32,
        a: u32,
        b: u32,
        lo: u32,
        hi: u32,
        flags: u32,
        extra: &[u32],
    ) -> Result<u32> {
        let start = self.aux.len() as u32;
        let len = extra.len() as u32;
        if start >= (1 << 20) || len >= (1 << 12) {
            return Err(Error::new(
                Span::EMPTY,
                "auxiliary operand list is too long",
            ));
        }
        self.aux.extend_from_slice(extra);
        let idx = (self.insts.len() / 8) as u32;
        let packed = start | (len << 20);
        self.insts
            .extend_from_slice(&[op, dst, a, b, lo, hi, flags, packed]);
        self.block_of.push(self.cur);
        self.blocks[self.cur as usize * 4 + 1] += 1;
        if dst != NO_TEMP {
            self.defs[dst as usize] = idx;
        }
        Ok(idx)
    }

    fn alias(&mut self, temp: u32, name: &str) -> Result<(Code, u32)> {
        if self.names[temp as usize].is_none() {
            self.names[temp as usize] = Some(name.to_string());
            return Ok((Code::Empty, temp));
        }
        let dst = self.fresh(Some(name.to_string()))?;
        let idx = self.emit(OP_COPY, dst, temp, NO_TEMP, 0, 0, PURE, &[])?;
        Ok((Code::Eval(idx), dst))
    }

    fn lower(&mut self, expr: &Expr, cpu: bool, acc: &mut Acc) -> Result<(Code, u32)> {
        match &expr.node {
            ExprNode::Ascribe(inner, _) => self.lower(inner, cpu, acc),
            ExprNode::LitInt(n) => {
                let dst = self.fresh(None)?;
                let (lo, hi) = i64_words(*n);
                let idx = self.emit(OP_CINT, dst, NO_TEMP, NO_TEMP, lo, hi, PURE, &[])?;
                Ok((Code::Eval(idx), dst))
            }
            ExprNode::LitReal(n) => {
                let dst = self.fresh(None)?;
                let bits = n.to_bits();
                let idx = self.emit(
                    OP_REAL,
                    dst,
                    NO_TEMP,
                    NO_TEMP,
                    bits as u32,
                    (bits >> 32) as u32,
                    PURE,
                    &[],
                )?;
                Ok((Code::Eval(idx), dst))
            }
            ExprNode::LitString(text) => {
                let dst = self.fresh(None)?;
                let imm = self.intern(text);
                let idx = self.emit(OP_STR, dst, NO_TEMP, NO_TEMP, imm, 0, PURE, &[])?;
                Ok((Code::Eval(idx), dst))
            }
            ExprNode::LitChar(ch) => {
                let dst = self.fresh(None)?;
                let idx = self.emit(OP_CHAR, dst, NO_TEMP, NO_TEMP, *ch as u32, 0, PURE, &[])?;
                Ok((Code::Eval(idx), dst))
            }
            ExprNode::LitUnit => {
                let dst = self.fresh(None)?;
                let idx = self.emit(OP_UNIT, dst, NO_TEMP, NO_TEMP, 0, 0, PURE, &[])?;
                Ok((Code::Eval(idx), dst))
            }
            ExprNode::Var(name) => {
                if let Some(id) = self.lookup(name) {
                    return Ok((Code::Empty, id));
                }
                let dst = self.fresh(None)?;
                let imm = self.intern(name);
                let idx = self.emit(OP_LOAD, dst, NO_TEMP, NO_TEMP, imm, 0, PURE, &[])?;
                Ok((Code::Eval(idx), dst))
            }
            ExprNode::Tuple(xs) => self.lower_tuple(xs, cpu, acc),
            ExprNode::Seq(xs) => {
                if xs.is_empty() {
                    return self.lower(&Expr::new(expr.span, ExprNode::LitUnit), cpu, acc);
                }
                let mut codes = Vec::new();
                let mut last = NO_TEMP;
                for x in xs {
                    let (code, temp) = self.lower(x, cpu, acc)?;
                    codes.push(code);
                    last = temp;
                }
                Ok((seq(codes), last))
            }
            ExprNode::App(fun, arg) => self.lower_app(fun, arg, cpu, acc),
            ExprNode::Andalso(left, right) => {
                let no = Expr::new(expr.span, ExprNode::Var("false".into()));
                let folded = Expr::new(
                    expr.span,
                    ExprNode::If(left.clone(), right.clone(), Box::new(no)),
                );
                self.lower(&folded, cpu, acc)
            }
            ExprNode::Orelse(left, right) => {
                let yes = Expr::new(expr.span, ExprNode::Var("true".into()));
                let folded = Expr::new(
                    expr.span,
                    ExprNode::If(left.clone(), Box::new(yes), right.clone()),
                );
                self.lower(&folded, cpu, acc)
            }
            ExprNode::If(cond, yes, no) => self.lower_if(cond, yes, no, cpu, acc),
            ExprNode::Case(scrut, arms) => self.lower_case(scrut, arms, cpu, acc),
            ExprNode::Let(decls, body) if flattenable(decls) => {
                self.lower_flat_let(decls, body, cpu, acc)
            }
            ExprNode::Fn(_) => self.opaque(expr, OP_FN, PURE, cpu, acc),
            ExprNode::Let(_, _) => self.opaque(expr, OP_EXPR, 0, cpu, acc),
        }
    }

    fn lower_tuple(&mut self, xs: &[Expr], cpu: bool, acc: &mut Acc) -> Result<(Code, u32)> {
        let mut codes = Vec::new();
        let mut temps = Vec::new();
        for x in xs {
            let (code, temp) = self.lower(x, cpu, acc)?;
            codes.push(code);
            temps.push(temp);
        }
        let dst = self.fresh(None)?;
        let idx = self.emit(OP_TUPLE, dst, NO_TEMP, NO_TEMP, 0, 0, PURE, &temps)?;
        codes.push(Code::Eval(idx));
        Ok((seq(codes), dst))
    }

    fn lower_app(
        &mut self,
        fun: &Expr,
        arg: &Expr,
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        if let Some(name) = bare_var(fun) {
            if self.lookup(name).is_none() {
                if let Some(op) = bin_op(name) {
                    if let ExprNode::Tuple(xs) = &strip(arg).node {
                        if xs.len() == 2 {
                            let (left_c, left_t) = self.lower(&xs[0], cpu, acc)?;
                            let (right_c, right_t) = self.lower(&xs[1], cpu, acc)?;
                            let tuple = self.fresh(None)?;
                            let tuple_i = self.emit(
                                OP_TUPLE,
                                tuple,
                                NO_TEMP,
                                NO_TEMP,
                                0,
                                0,
                                PURE,
                                &[left_t, right_t],
                            )?;
                            let dst = self.fresh(None)?;
                            let bin = self.emit(op, dst, left_t, right_t, 0, 0, F_CSE, &[])?;
                            return Ok((
                                seq(vec![left_c, right_c, Code::Eval(tuple_i), Code::Eval(bin)]),
                                dst,
                            ));
                        }
                    }
                }
                if name == "~" {
                    let (arg_c, arg_t) = self.lower(arg, cpu, acc)?;
                    let dst = self.fresh(None)?;
                    let idx = self.emit(OP_NEG, dst, arg_t, NO_TEMP, 0, 0, F_CSE, &[])?;
                    return Ok((seq(vec![arg_c, Code::Eval(idx)]), dst));
                }
            }
        }
        let (fun_c, fun_t) = self.lower(fun, cpu, acc)?;
        let (arg_c, arg_t) = self.lower(arg, cpu, acc)?;
        let dst = self.fresh(None)?;
        let idx = self.emit(OP_CALL, dst, fun_t, arg_t, 0, 0, 0, &[])?;
        Ok((seq(vec![fun_c, arg_c, Code::Eval(idx)]), dst))
    }

    fn lower_if(
        &mut self,
        cond: &Expr,
        yes: &Expr,
        no: &Expr,
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        if let Some(name) = bare_var(cond) {
            if self.lookup(name).is_none() && (name == "true" || name == "false") {
                return self.lower(if name == "true" { yes } else { no }, cpu, acc);
            }
        }
        let (cond_c, cond_t) = self.lower(cond, cpu, acc)?;
        let (pred, branch) = self.open_branch(cond_t)?;
        let (yes_c, yes_t) = self.lower(yes, cpu, acc)?;
        let then_exit = self.open_else(pred);
        let (no_c, no_t) = self.lower(no, cpu, acc)?;
        let (dst, phi) = self.close_branch(then_exit, yes_t, no_t)?;
        let code = seq(vec![
            cond_c,
            Code::If {
                cond: cond_t,
                yes: Box::new(yes_c),
                no: Box::new(no_c),
                dst,
                yes_r: yes_t,
                no_r: no_t,
                branch,
                phi,
            },
        ]);
        Ok((code, dst))
    }

    fn open_branch(&mut self, cond: u32) -> Result<(u32, u32)> {
        let pred = self.cur;
        let branch = self.emit(OP_BRANCH, NO_TEMP, cond, NO_TEMP, 0, 0, 0, &[])?;
        let then_b = self.new_block();
        self.push_edge(pred, then_b, 0, 0, 0);
        self.cur = then_b;
        Ok((pred, branch))
    }

    fn open_else(&mut self, pred: u32) -> u32 {
        let then_exit = self.cur;
        let else_b = self.new_block();
        self.push_edge(pred, else_b, 0, 0, 0);
        self.cur = else_b;
        then_exit
    }

    fn close_branch(&mut self, then_exit: u32, yes_t: u32, no_t: u32) -> Result<(u32, u32)> {
        let else_exit = self.cur;
        let join = self.new_block();
        self.push_edge(then_exit, join, 0, 0, 0);
        self.push_edge(else_exit, join, 0, 0, 0);
        self.cur = join;
        let dst = self.fresh(None)?;
        let phi = self.emit(OP_PHI, dst, NO_TEMP, NO_TEMP, 0, 0, PURE, &[yes_t, no_t])?;
        Ok((dst, phi))
    }

    fn lower_flat_let(
        &mut self,
        decls: &[Decl],
        body: &Expr,
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        let saved = self.scope.len();
        let mut codes = Vec::new();
        for decl in decls {
            let DeclNode::Val { binds, .. } = &decl.node else {
                continue;
            };
            let mut ready = Vec::new();
            for bind in binds {
                let (code, temp) = self.lower(&bind.expr, cpu, acc)?;
                ready.push((bind.pat.clone(), code, temp));
            }
            for (pat, code, temp) in ready {
                codes.push(code);
                let compiled = self.compile_pat(&pat, temp)?;
                codes.push(compiled.code);
                for (name, src) in compiled.binds {
                    let (alias, named) = self.alias(src, &name)?;
                    codes.push(alias);
                    self.scope.push((name, named));
                }
                if let Some(ok) = compiled.ok {
                    let (guard, _) = self.guard_or_fail(ok)?;
                    codes.push(guard);
                }
            }
        }
        let (body_c, body_t) = self.lower(body, cpu, acc)?;
        codes.push(body_c);
        self.scope.truncate(saved);
        Ok((seq(codes), body_t))
    }

    fn lower_case(
        &mut self,
        scrut: &Expr,
        arms: &[MatchArm],
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        let (code, temp) = self.lower(scrut, cpu, acc)?;
        self.lower_arms(temp, code, arms, cpu, acc)
    }

    fn lower_arms(
        &mut self,
        scrut: u32,
        scrut_code: Code,
        arms: &[MatchArm],
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        // Maranget's scheme CC. One column is the scrutinee; constructor
        // specialization and the default matrix share that test across arms.
        let rows = arms
            .iter()
            .enumerate()
            .map(|(arm, clause)| MatchRow {
                pats: vec![mat_of(&clause.pat)],
                binds: Vec::new(),
                arm,
            })
            .collect();
        let (tree, dst) = self.decide(vec![scrut], vec![0], rows, arms, cpu, acc)?;
        Ok((seq(vec![scrut_code, tree]), dst))
    }

    /// `qba`, then shorter occurrences, then the leftmost column.
    fn decide(
        &mut self,
        mut temps: Vec<u32>,
        mut depths: Vec<u32>,
        mut rows: Vec<MatchRow>,
        arms: &[MatchArm],
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        if rows.is_empty() {
            return self.emit_fail();
        }
        if rows[0].pats.iter().all(Mat::irrefutable) {
            return self.emit_leaf(&rows[0], &temps, arms, cpu, acc);
        }
        let col = choose_column(&rows, &depths, &self.sigs);
        swap_column(&mut rows, &mut temps, &mut depths, col);
        let heads = column_heads(&rows, 0);
        let complete = signature_complete(&self.sigs, &heads);
        if complete && heads.len() == 1 {
            return self.enter(heads[0].clone(), temps, depths, rows, arms, cpu, acc);
        }
        self.switch(heads, complete, temps, depths, rows, arms, cpu, acc)
    }

    /// One successor per constructor, plus a default when the signature is open.
    fn switch(
        &mut self,
        heads: Vec<Head>,
        complete: bool,
        temps: Vec<u32>,
        depths: Vec<u32>,
        rows: Vec<MatchRow>,
        arms: &[MatchArm],
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        if heads.is_empty() {
            let rows = default_rows(temps[0], &rows);
            return self.decide(
                temps[1..].to_vec(),
                depths[1..].to_vec(),
                rows,
                arms,
                cpu,
                acc,
            );
        }
        let switch_b = self.cur;
        let scrut = temps[0];
        let inst = self.emit(OP_SWITCH, NO_TEMP, scrut, NO_TEMP, NO_TEMP, 0, 0, &[])?;
        let mut codes = Vec::new();
        let mut results = Vec::new();
        let mut exits = Vec::new();
        for head in &heads {
            let (kind, lo, hi) = self.head_tag(head)?;
            let arm_b = self.new_block();
            self.push_edge(switch_b, arm_b, kind, lo, hi);
            self.cur = arm_b;
            let (code, dst) = self.enter(
                head.clone(),
                temps.clone(),
                depths.clone(),
                rows.clone(),
                arms,
                cpu,
                acc,
            )?;
            codes.push(SwitchArm {
                pat: head_pat(head),
                body: code,
                result: dst,
            });
            results.push(dst);
            exits.push(self.cur);
        }
        if !complete {
            let arm_b = self.new_block();
            self.push_edge(switch_b, arm_b, TEST_DEFAULT, 0, 0);
            self.cur = arm_b;
            let rows = default_rows(scrut, &rows);
            let (code, dst) = self.decide(
                temps[1..].to_vec(),
                depths[1..].to_vec(),
                rows,
                arms,
                cpu,
                acc,
            )?;
            codes.push(SwitchArm {
                pat: Pat::new(Span::EMPTY, PatNode::Wild),
                body: code,
                result: dst,
            });
            results.push(dst);
            exits.push(self.cur);
        }
        let join = self.new_block();
        for &exit in &exits {
            self.push_edge(exit, join, 0, 0, 0);
        }
        let mut incoming: Vec<(u32, u32)> = exits.into_iter().zip(results).collect();
        incoming.sort_by_key(|(exit, _)| *exit);
        let operands: Vec<u32> = incoming.iter().map(|(_, temp)| *temp).collect();
        self.cur = join;
        let dst = self.fresh(None)?;
        let phi = self.emit(OP_PHI, dst, NO_TEMP, NO_TEMP, 0, 0, PURE, &operands)?;
        Ok((
            Code::Switch {
                scrut,
                inst,
                arms: codes,
                dst,
                phi,
            },
            dst,
        ))
    }

    fn head_tag(&mut self, head: &Head) -> Result<(u32, u32, u32)> {
        Ok(match head {
            Head::Int(n) => {
                let (lo, hi) = i64_words(*n);
                (TEST_INT, lo, hi)
            }
            Head::Char(ch) => (TEST_CHAR, *ch as u32, 0),
            Head::Str(text) => (TEST_STRING, self.intern(text), 0),
            Head::Ctor { name, arity: 0 } => (TEST_CON, self.intern(name), 0),
            Head::Ctor { name, .. } => (TEST_CON_ARG, self.intern(name), 0),
            Head::Cons => (TEST_CONS, 0, 0),
            Head::Product(_) => {
                return Err(Error::new(
                    Span::EMPTY,
                    "a tuple constructor is specialized without a test",
                ));
            }
        })
    }

    /// Project the arguments of `head` and compile the specialized matrix.
    fn enter(
        &mut self,
        head: Head,
        temps: Vec<u32>,
        depths: Vec<u32>,
        rows: Vec<MatchRow>,
        arms: &[MatchArm],
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        let (proj_c, args) = self.project(temps[0], &head)?;
        let mut child_depths = vec![depths[0].saturating_add(1); args.len()];
        let mut child_temps = args;
        child_temps.extend_from_slice(&temps[1..]);
        child_depths.extend_from_slice(&depths[1..]);
        let rows = specialize(&head, temps[0], &rows);
        let (rest_c, dst) = self.decide(child_temps, child_depths, rows, arms, cpu, acc)?;
        Ok((seq(vec![proj_c, rest_c]), dst))
    }

    fn emit_leaf(
        &mut self,
        row: &MatchRow,
        temps: &[u32],
        arms: &[MatchArm],
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        let saved = self.scope.len();
        for (name, temp) in &row.binds {
            self.scope.push((name.clone(), *temp));
        }
        for (pat, temp) in row.pats.iter().zip(temps.iter().copied()) {
            if let Mat::Bind(name) = pat {
                self.scope.push((name.clone(), temp));
            }
        }
        let (body_c, body_t) = self.lower(&arms[row.arm].body, cpu, acc)?;
        self.scope.truncate(saved);
        Ok((body_c, body_t))
    }

    fn project(&mut self, scrut: u32, head: &Head) -> Result<(Code, Vec<u32>)> {
        let mut codes = Vec::new();
        let mut temps = Vec::new();
        let emit_proj = |this: &mut Self,
                         codes: &mut Vec<Code>,
                         temps: &mut Vec<u32>,
                         kind: u32,
                         lo: u32,
                         hi: u32|
         -> Result<()> {
            let dst = this.fresh(None)?;
            let idx = this.emit(OP_PROJ, dst, scrut, kind, lo, hi, PURE, &[])?;
            codes.push(Code::Eval(idx));
            temps.push(dst);
            Ok(())
        };
        match head {
            Head::Product(arity) => {
                for index in 0..*arity {
                    emit_proj(
                        self,
                        &mut codes,
                        &mut temps,
                        PROJ_TUPLE,
                        index as u32,
                        *arity as u32,
                    )?;
                }
            }
            Head::Cons => {
                emit_proj(self, &mut codes, &mut temps, PROJ_HEAD, 0, 0)?;
                emit_proj(self, &mut codes, &mut temps, PROJ_TAIL, 0, 0)?;
            }
            Head::Ctor { name, arity: 1 } => {
                let imm = self.intern(name);
                emit_proj(self, &mut codes, &mut temps, PROJ_CON, imm, 0)?;
            }
            Head::Ctor { arity: 0, .. } | Head::Int(_) | Head::Char(_) | Head::Str(_) => {}
            Head::Ctor { .. } => {
                return Err(Error::new(
                    Span::EMPTY,
                    "a constructor pattern has more than one argument",
                ));
            }
        }
        Ok((seq(codes), temps))
    }

    fn guard_or_fail(&mut self, ok: u32) -> Result<(Code, u32)> {
        let (pred, branch) = self.open_branch(ok)?;
        let unit = self.fresh(None)?;
        let unit_i = self.emit(OP_UNIT, unit, NO_TEMP, NO_TEMP, 0, 0, PURE, &[])?;
        let then_exit = self.open_else(pred);
        let (fail_c, fail_t) = self.emit_fail()?;
        let (dst, phi) = self.close_branch(then_exit, unit, fail_t)?;
        Ok((
            Code::If {
                cond: ok,
                yes: Box::new(Code::Eval(unit_i)),
                no: Box::new(fail_c),
                dst,
                yes_r: unit,
                no_r: fail_t,
                branch,
                phi,
            },
            dst,
        ))
    }

    fn emit_fail(&mut self) -> Result<(Code, u32)> {
        let fail = Expr::new(
            Span::EMPTY,
            ExprNode::Case(
                Box::new(Expr::new(Span::EMPTY, ExprNode::LitUnit)),
                Vec::new(),
            ),
        );
        let imm = self.exprs.len() as u32;
        self.exprs.push(fail);
        let dst = self.fresh(None)?;
        let idx = self.emit(OP_EXPR, dst, NO_TEMP, NO_TEMP, imm, 0, 0, &[])?;
        Ok((Code::Eval(idx), dst))
    }

    fn and_tests(&mut self, oks: &[u32]) -> Result<(Code, Option<u32>)> {
        let Some(first) = oks.first().copied() else {
            return Ok((Code::Empty, None));
        };
        let mut acc = first;
        let mut codes = Vec::new();
        for next in oks.iter().copied().skip(1) {
            let (code, dst) = self.and_temps(acc, next)?;
            codes.push(code);
            acc = dst;
        }
        Ok((seq(codes), Some(acc)))
    }

    fn and_temps(&mut self, left: u32, right: u32) -> Result<(Code, u32)> {
        let (pred, branch) = self.open_branch(left)?;
        let then_exit = self.open_else(pred);
        let false_t = self.fresh(None)?;
        let imm = self.intern("false");
        let idx = self.emit(OP_LOAD, false_t, NO_TEMP, NO_TEMP, imm, 0, PURE, &[])?;
        let (dst, phi) = self.close_branch(then_exit, right, false_t)?;
        Ok((
            Code::If {
                cond: left,
                yes: Box::new(Code::Empty),
                no: Box::new(Code::Eval(idx)),
                dst,
                yes_r: right,
                no_r: false_t,
                branch,
                phi,
            },
            dst,
        ))
    }

    fn compile_pat(&mut self, pat: &Pat, scrut: u32) -> Result<PatCode> {
        match &pat.node {
            PatNode::Wild | PatNode::Unit => Ok(PatCode {
                code: Code::Empty,
                ok: None,
                binds: Vec::new(),
            }),
            PatNode::Var(name) => Ok(PatCode {
                code: Code::Empty,
                ok: None,
                binds: vec![(name.clone(), scrut)],
            }),
            PatNode::Ascribe(inner, _) => self.compile_pat(inner, scrut),
            PatNode::LitInt(n) => {
                let dst = self.fresh(None)?;
                let (lo, hi) = i64_words(*n);
                let idx = self.emit(OP_TEST, dst, scrut, TEST_INT, lo, hi, PURE, &[])?;
                Ok(PatCode {
                    code: Code::Eval(idx),
                    ok: Some(dst),
                    binds: Vec::new(),
                })
            }
            PatNode::LitChar(ch) => {
                let dst = self.fresh(None)?;
                let idx = self.emit(OP_TEST, dst, scrut, TEST_CHAR, *ch as u32, 0, PURE, &[])?;
                Ok(PatCode {
                    code: Code::Eval(idx),
                    ok: Some(dst),
                    binds: Vec::new(),
                })
            }
            PatNode::LitString(text) => {
                let dst = self.fresh(None)?;
                let imm = self.intern(text);
                let idx = self.emit(OP_TEST, dst, scrut, TEST_STRING, imm, 0, PURE, &[])?;
                Ok(PatCode {
                    code: Code::Eval(idx),
                    ok: Some(dst),
                    binds: Vec::new(),
                })
            }
            PatNode::Tuple(pats) => {
                let mut codes = Vec::new();
                let mut binds = Vec::new();
                let mut oks = Vec::new();
                for (index, pat) in pats.iter().enumerate() {
                    if vacuous(pat) {
                        continue;
                    }
                    let dst = self.fresh(None)?;
                    let idx = self.emit(
                        OP_PROJ,
                        dst,
                        scrut,
                        PROJ_TUPLE,
                        index as u32,
                        pats.len() as u32,
                        PURE,
                        &[],
                    )?;
                    codes.push(Code::Eval(idx));
                    let inner = self.compile_pat(pat, dst)?;
                    codes.push(inner.code);
                    binds.extend(inner.binds);
                    if let Some(ok) = inner.ok {
                        oks.push(ok);
                    }
                }
                let (and_c, ok) = self.and_tests(&oks)?;
                codes.push(and_c);
                Ok(PatCode {
                    code: seq(codes),
                    ok,
                    binds,
                })
            }
            PatNode::Con(name, None) => {
                let dst = self.fresh(None)?;
                let imm = self.intern(name);
                let idx = self.emit(OP_TEST, dst, scrut, TEST_CON, imm, 0, PURE, &[])?;
                Ok(PatCode {
                    code: Code::Eval(idx),
                    ok: Some(dst),
                    binds: Vec::new(),
                })
            }
            PatNode::Con(name, Some(arg)) if name == "::" => match cons_pair(arg) {
                Some((head, tail)) => self.compile_cons(scrut, head, tail),
                None => self.compile_con_arg(name, arg, scrut),
            },
            PatNode::Con(name, Some(arg)) => self.compile_con_arg(name, arg, scrut),
        }
    }

    fn compile_cons(&mut self, scrut: u32, head_pat: &Pat, tail_pat: &Pat) -> Result<PatCode> {
        let test = self.fresh(None)?;
        let test_i = self.emit(OP_TEST, test, scrut, TEST_CONS, 0, 0, PURE, &[])?;
        let mut codes = vec![Code::Eval(test_i)];
        let mut binds = Vec::new();
        let mut oks = vec![test];
        for (kind, pat) in [(PROJ_HEAD, head_pat), (PROJ_TAIL, tail_pat)] {
            if vacuous(pat) {
                continue;
            }
            let dst = self.fresh(None)?;
            let idx = self.emit(OP_PROJ, dst, scrut, kind, 0, 0, PURE, &[])?;
            codes.push(Code::Eval(idx));
            let inner = self.compile_pat(pat, dst)?;
            codes.push(inner.code);
            binds.extend(inner.binds);
            if let Some(ok) = inner.ok {
                oks.push(ok);
            }
        }
        let (and_c, ok) = self.and_tests(&oks)?;
        codes.push(and_c);
        Ok(PatCode {
            code: seq(codes),
            ok,
            binds,
        })
    }

    fn compile_con_arg(&mut self, name: &str, arg: &Pat, scrut: u32) -> Result<PatCode> {
        let imm = self.intern(name);
        let test = self.fresh(None)?;
        let test_i = self.emit(OP_TEST, test, scrut, TEST_CON_ARG, imm, 0, PURE, &[])?;
        let mut codes = vec![Code::Eval(test_i)];
        let mut binds = Vec::new();
        let mut oks = vec![test];
        if !vacuous(arg) {
            let dst = self.fresh(None)?;
            let idx = self.emit(OP_PROJ, dst, scrut, PROJ_CON, imm, 0, PURE, &[])?;
            codes.push(Code::Eval(idx));
            let inner = self.compile_pat(arg, dst)?;
            codes.push(inner.code);
            binds.extend(inner.binds);
            if let Some(ok) = inner.ok {
                oks.push(ok);
            }
        }
        let (and_c, ok) = self.and_tests(&oks)?;
        codes.push(and_c);
        Ok(PatCode {
            code: seq(codes),
            ok,
            binds,
        })
    }

    fn opaque(
        &mut self,
        expr: &Expr,
        op: u32,
        flags: u32,
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<(Code, u32)> {
        let mut extra = Vec::new();
        collect_occurs(expr, &self.scope, &mut extra);
        let mut seen = HashSet::new();
        extra.retain(|id| seen.insert(*id));
        let names: Vec<String> = self.scope.iter().map(|(name, _)| name.clone()).collect();
        let mut sigs = self.sigs.clone();
        let optimized = optimize_expr(expr, &names, &mut sigs, cpu, acc)?;
        let imm = self.exprs.len() as u32;
        self.exprs.push(optimized);
        let dst = self.fresh(None)?;
        let idx = self.emit(op, dst, NO_TEMP, NO_TEMP, imm, 0, flags, &extra)?;
        Ok((Code::Eval(idx), dst))
    }

    fn finish(
        mut self,
        code: Code,
        result: u32,
        span: Span,
        cpu: bool,
        acc: &mut Acc,
    ) -> Result<Expr> {
        let n_inst = (self.insts.len() / 8) as u32;
        let n_temps = self.names.len() as u32;
        let n_blocks = self.edges.len() as u32;
        if n_inst > 0 {
            cover_insts(&self.blocks, n_inst)?;
        }
        self.pack_edges();
        let true_id = self
            .strs
            .iter()
            .position(|text| text == "true")
            .map(|i| i as u32)
            .unwrap_or(NO_TEMP);
        let false_id = self
            .strs
            .iter()
            .position(|text| text == "false")
            .map(|i| i as u32)
            .unwrap_or(NO_TEMP);
        let solved = solve_cfg(
            &self.insts,
            &self.aux,
            &self.defs,
            &self.blocks,
            &self.block_of,
            n_temps,
            n_blocks,
            self.cur,
            result,
            true_id,
            false_id,
            cpu,
        )?;
        acc.folded = acc.folded.saturating_add(solved.folded);
        acc.cse = acc.cse.saturating_add(solved.cse);
        acc.dce = acc.dce.saturating_add(solved.dce);
        acc.live_rounds = acc.live_rounds.saturating_add(solved.live_rounds);
        let result = root_to(&solved.roots, result);
        let code = remap(code, &solved.roots);
        let expr = rebuild(
            &solved.insts,
            &solved.aux,
            &self.names,
            &self.defs,
            &self.strs,
            &self.exprs,
            &code,
            result,
            span,
        )?;
        Ok(collapse(expr))
    }
}

fn bare_var(expr: &Expr) -> Option<&str> {
    match &strip(expr).node {
        ExprNode::Var(name) => Some(name),
        _ => None,
    }
}

fn strip(expr: &Expr) -> &Expr {
    match &expr.node {
        ExprNode::Ascribe(inner, _) => strip(inner),
        _ => expr,
    }
}

fn bin_op(name: &str) -> Option<u32> {
    match name {
        "+" => Some(OP_ADD),
        "-" => Some(OP_SUB),
        "*" => Some(OP_MUL),
        _ => None,
    }
}

fn collect_occurs(expr: &Expr, scope: &[(String, u32)], out: &mut Vec<u32>) {
    match &expr.node {
        ExprNode::Ascribe(inner, _) => collect_occurs(inner, scope, out),
        ExprNode::Var(name) => {
            if let Some((_, id)) = scope.iter().rev().find(|(found, _)| found == name) {
                if *id != NO_TEMP {
                    out.push(*id);
                }
            }
        }
        ExprNode::LitInt(_)
        | ExprNode::LitReal(_)
        | ExprNode::LitString(_)
        | ExprNode::LitChar(_)
        | ExprNode::LitUnit => {}
        ExprNode::App(fun, arg) => {
            collect_occurs(fun, scope, out);
            collect_occurs(arg, scope, out);
        }
        ExprNode::Tuple(xs) | ExprNode::Seq(xs) => {
            for x in xs {
                collect_occurs(x, scope, out);
            }
        }
        ExprNode::If(cond, yes, no) => {
            collect_occurs(cond, scope, out);
            collect_occurs(yes, scope, out);
            collect_occurs(no, scope, out);
        }
        ExprNode::Andalso(left, right) | ExprNode::Orelse(left, right) => {
            collect_occurs(left, scope, out);
            collect_occurs(right, scope, out);
        }
        ExprNode::Fn(arms) => {
            for arm in arms {
                let mut inner = scope.to_vec();
                for name in pat_names(&arm.pat) {
                    inner.push((name, NO_TEMP));
                }
                collect_occurs(&arm.body, &inner, out);
            }
        }
        ExprNode::Case(scrut, arms) => {
            collect_occurs(scrut, scope, out);
            for arm in arms {
                let mut inner = scope.to_vec();
                for name in pat_names(&arm.pat) {
                    inner.push((name, NO_TEMP));
                }
                collect_occurs(&arm.body, &inner, out);
            }
        }
        ExprNode::Let(decls, body) => {
            let mut inner = scope.to_vec();
            for decl in decls {
                collect_decl(decl, &mut inner, out);
            }
            collect_occurs(body, &inner, out);
        }
    }
}

fn collect_decl(decl: &Decl, scope: &mut Vec<(String, u32)>, out: &mut Vec<u32>) {
    match &decl.node {
        DeclNode::Fixity { .. } | DeclNode::Type { .. } => {}
        DeclNode::Datatype { binds } => {
            for bind in binds {
                for ctor in &bind.ctors {
                    scope.push((ctor.name.clone(), NO_TEMP));
                }
            }
        }
        DeclNode::Val { rec_, binds } => {
            if *rec_ {
                for bind in binds {
                    if let Ok(name) = rec_var(&bind.pat) {
                        scope.push((name, NO_TEMP));
                    }
                }
                for bind in binds {
                    collect_occurs(&bind.expr, scope, out);
                }
            } else {
                for bind in binds {
                    collect_occurs(&bind.expr, scope, out);
                }
                for bind in binds {
                    for name in pat_names(&bind.pat) {
                        scope.push((name, NO_TEMP));
                    }
                }
            }
        }
        DeclNode::Fun { binds } => {
            for bind in binds {
                scope.push((bind.name.clone(), NO_TEMP));
            }
            for bind in binds {
                for clause in &bind.clauses {
                    let mut inner = scope.clone();
                    for pat in &clause.pats {
                        for name in pat_names(pat) {
                            inner.push((name, NO_TEMP));
                        }
                    }
                    collect_occurs(&clause.body, &inner, out);
                }
            }
        }
    }
}

fn cover_insts(blocks: &[u32], n_inst: u32) -> Result<()> {
    let mut seen = vec![false; n_inst as usize];
    for block in blocks.chunks(4) {
        let start = block[0] as usize;
        let count = block[1] as usize;
        if start.saturating_add(count) > n_inst as usize {
            return Err(Error::new(
                Span::EMPTY,
                "block extends past the instruction list",
            ));
        }
        for index in start..start + count {
            if seen[index] {
                return Err(Error::new(Span::EMPTY, "instruction belongs to two blocks"));
            }
            seen[index] = true;
        }
    }
    if seen.iter().any(|bit| !*bit) {
        return Err(Error::new(Span::EMPTY, "instruction is not in a block"));
    }
    Ok(())
}

fn solve_cfg(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    blocks: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_blocks: u32,
    exit_block: u32,
    result: u32,
    true_id: u32,
    false_id: u32,
    cpu: bool,
) -> Result<CfgGpu> {
    let early = (insts.len() / 8) == 0 || n_blocks == 0 || n_temps == 0;
    if early {
        return Ok(CfgGpu {
            insts: insts.to_vec(),
            aux: aux.to_vec(),
            roots: (0..n_temps).collect(),
            folded: 0,
            cse: 0,
            dce: 0,
            live_rounds: 0,
            packed: Vec::new(),
        });
    }
    let cpu_out = if cpu || cfg!(debug_assertions) {
        Some(
            optimize_cfg_cpu(
                insts, aux, defs, blocks, block_of, n_temps, n_blocks, exit_block, result, true_id,
                false_id,
            )
            .map_err(|err| Error::new(Span::EMPTY, err))?,
        )
    } else {
        None
    };
    if cpu {
        return Ok(cpu_out.unwrap());
    }
    let gpu_out = crate::gpu::optimize_cfg(
        insts, aux, defs, blocks, block_of, n_temps, n_blocks, exit_block, result, true_id,
        false_id,
    )
    .map_err(|err| Error::new(Span::EMPTY, err))?;
    if let Some(cpu_out) = cpu_out {
        same("instructions", &cpu_out.insts, &gpu_out.insts)?;
        same("aux", &cpu_out.aux, &gpu_out.aux)?;
        same("roots", &cpu_out.roots, &gpu_out.roots)?;
        same("packed", &cpu_out.packed, &gpu_out.packed)?;
        if cpu_out.folded != gpu_out.folded
            || cpu_out.cse != gpu_out.cse
            || cpu_out.dce != gpu_out.dce
        {
            return Err(Error::new(
                Span::EMPTY,
                format!(
                    "opt counters mismatch: cpu folded {} cse {} dce {}, gpu folded {} cse {} dce {}",
                    cpu_out.folded,
                    cpu_out.cse,
                    cpu_out.dce,
                    gpu_out.folded,
                    gpu_out.cse,
                    gpu_out.dce
                ),
            ));
        }
    }
    Ok(gpu_out)
}

fn same(what: &str, cpu: &[u32], gpu: &[u32]) -> Result<()> {
    if cpu == gpu {
        return Ok(());
    }
    let at = cpu
        .iter()
        .zip(gpu)
        .position(|(a, b)| a != b)
        .unwrap_or(cpu.len().min(gpu.len()));
    let left = cpu.get(at).copied();
    let right = gpu.get(at).copied();
    Err(Error::new(
        Span::EMPTY,
        format!(
            "{what} mismatch at {at} (cpu {left:?}, gpu {right:?}, len {} vs {})",
            cpu.len(),
            gpu.len()
        ),
    ))
}

fn root_to(roots: &[u32], temp: u32) -> u32 {
    if temp == NO_TEMP {
        return temp;
    }
    roots.get(temp as usize).copied().unwrap_or(temp)
}

fn remap(code: Code, roots: &[u32]) -> Code {
    match code {
        Code::If {
            cond,
            yes,
            no,
            dst,
            yes_r,
            no_r,
            branch,
            phi,
        } => Code::If {
            cond: root_to(roots, cond),
            yes: Box::new(remap(*yes, roots)),
            no: Box::new(remap(*no, roots)),
            dst: root_to(roots, dst),
            yes_r: root_to(roots, yes_r),
            no_r: root_to(roots, no_r),
            branch,
            phi,
        },
        Code::Switch {
            scrut,
            inst,
            arms,
            dst,
            phi,
        } => Code::Switch {
            scrut: root_to(roots, scrut),
            inst,
            arms: arms
                .into_iter()
                .map(|arm| SwitchArm {
                    pat: arm.pat,
                    body: remap(arm.body, roots),
                    result: root_to(roots, arm.result),
                })
                .collect(),
            dst: root_to(roots, dst),
            phi,
        },
        Code::Seq(parts) => Code::Seq(parts.into_iter().map(|part| remap(part, roots)).collect()),
        other => other,
    }
}

struct Rebuild<'a> {
    insts: &'a [u32],
    aux: &'a [u32],
    names: &'a [Option<String>],
    defs: &'a [u32],
    strs: &'a [String],
    exprs: &'a [Expr],
}

fn rebuild(
    insts: &[u32],
    aux: &[u32],
    names: &[Option<String>],
    defs: &[u32],
    strs: &[String],
    exprs: &[Expr],
    code: &Code,
    result: u32,
    span: Span,
) -> Result<Expr> {
    let rb = Rebuild {
        insts,
        aux,
        names,
        defs,
        strs,
        exprs,
    };
    let mut decls = Vec::new();
    rb.emit_code(code, &mut decls)?;
    let body = if rb.available(result) {
        rb.temp_var(result)
    } else {
        Expr::new(Span::EMPTY, ExprNode::LitUnit)
    };
    Ok(finish_let(decls, body, span))
}

impl Rebuild<'_> {
    fn word(&self, inst: u32, lane: u32) -> u32 {
        self.insts[inst as usize * 8 + lane as usize]
    }

    fn available(&self, temp: u32) -> bool {
        if temp == NO_TEMP || temp as usize >= self.names.len() {
            return false;
        }
        let def = self.defs[temp as usize];
        if def == NO_TEMP {
            return self.names[temp as usize].is_some();
        }
        def as usize * 8 < self.insts.len() && self.word(def, 0) != OP_NOP
    }

    fn temp_name(&self, temp: u32) -> String {
        self.names
            .get(temp as usize)
            .and_then(|name| name.clone())
            .unwrap_or_else(|| format!(".t{temp}"))
    }

    fn temp_var(&self, temp: u32) -> Expr {
        Expr::new(Span::EMPTY, ExprNode::Var(self.temp_name(temp)))
    }

    fn aux_of(&self, inst: u32) -> &[u32] {
        let packed = self.word(inst, 7);
        let start = (packed & 0x000f_ffff) as usize;
        let len = (packed >> 20) as usize;
        let end = start.saturating_add(len).min(self.aux.len());
        let start = start.min(end);
        &self.aux[start..end]
    }

    fn emit_code(&self, code: &Code, decls: &mut Vec<Decl>) -> Result<()> {
        match code {
            Code::Empty => Ok(()),
            Code::Eval(inst) => self.emit_inst(*inst, decls),
            Code::Seq(parts) => {
                for part in parts {
                    self.emit_code(part, decls)?;
                }
                Ok(())
            }
            Code::If {
                cond,
                yes,
                no,
                dst,
                yes_r,
                no_r,
                branch,
                phi,
            } => self.emit_if(*cond, yes, no, *dst, *yes_r, *no_r, *branch, *phi, decls),
            Code::Switch {
                scrut,
                inst,
                arms,
                dst,
                phi,
            } => self.emit_switch(*scrut, *inst, arms, *dst, *phi, decls),
        }
    }

    fn inst_op(&self, inst: u32) -> u32 {
        if (inst as usize).saturating_mul(8).saturating_add(8) > self.insts.len() {
            return OP_NOP;
        }
        self.word(inst, 0)
    }

    fn branch_mode(&self, branch: u32) -> u32 {
        if self.inst_op(branch) == OP_NOP {
            return 2;
        }
        let mode = self.word(branch, 3);
        if mode <= 1 { mode } else { 2 }
    }

    fn effect_free(&self, code: &Code) -> bool {
        match code {
            Code::Empty => true,
            Code::Eval(inst) => {
                let op = self.inst_op(*inst);
                op == OP_NOP
                    || op == OP_BRANCH
                    || op == OP_PHI
                    || op == OP_SWITCH
                    || self.word(*inst, 6) & F_PURE != 0
            }
            Code::Seq(parts) => parts.iter().all(|part| self.effect_free(part)),
            Code::If { yes, no, .. } => self.effect_free(yes) && self.effect_free(no),
            Code::Switch { arms, .. } => arms.iter().all(|arm| self.effect_free(&arm.body)),
        }
    }

    fn emit_effect_if(
        &self,
        cond: u32,
        branch: u32,
        yes: &Code,
        no: &Code,
        decls: &mut Vec<Decl>,
    ) -> Result<()> {
        let yes_e = self.nested(yes, NO_TEMP)?;
        let no_e = self.nested(no, NO_TEMP)?;
        let rhs = Expr::new(
            Span::EMPTY,
            ExprNode::If(
                Box::new(self.temp_var(cond)),
                Box::new(yes_e),
                Box::new(no_e),
            ),
        );
        decls.push(simple_val(format!(".e{branch}"), rhs));
        Ok(())
    }

    fn emit_if(
        &self,
        cond: u32,
        yes: &Code,
        no: &Code,
        dst: u32,
        yes_r: u32,
        no_r: u32,
        branch: u32,
        phi: u32,
        decls: &mut Vec<Decl>,
    ) -> Result<()> {
        let mode = self.branch_mode(branch);
        let phi_op = self.inst_op(phi);
        if mode == 0 || mode == 1 {
            let (arm, result) = if mode == 0 { (yes, yes_r) } else { (no, no_r) };
            self.emit_code(arm, decls)?;
            if phi_op != OP_NOP && phi_op != OP_PHI && phi_op != OP_BRANCH {
                self.emit_literal_operands(phi, decls)?;
                self.emit_inst(phi, decls)?;
            } else if phi_op == OP_PHI && dst != result {
                decls.push(simple_val(self.temp_name(dst), self.temp_var(result)));
            }
            return Ok(());
        }
        if phi_op != OP_PHI {
            let pure_arms = self.effect_free(yes) && self.effect_free(no);
            if !pure_arms {
                self.emit_effect_if(cond, branch, yes, no, decls)?;
            }
            if phi_op != OP_NOP && phi_op != OP_BRANCH {
                self.emit_literal_operands(phi, decls)?;
                self.emit_inst(phi, decls)?;
            }
            return Ok(());
        }
        let yes_e = self.nested(yes, yes_r)?;
        let no_e = self.nested(no, no_r)?;
        let rhs = Expr::new(
            Span::EMPTY,
            ExprNode::If(
                Box::new(self.temp_var(cond)),
                Box::new(yes_e),
                Box::new(no_e),
            ),
        );
        decls.push(simple_val(self.temp_name(dst), rhs));
        Ok(())
    }

    fn emit_switch(
        &self,
        scrut: u32,
        inst: u32,
        arms: &[SwitchArm],
        dst: u32,
        phi: u32,
        decls: &mut Vec<Decl>,
    ) -> Result<()> {
        let folded = if self.inst_op(inst) == OP_SWITCH {
            self.word(inst, 4)
        } else {
            NO_TEMP
        };
        let phi_op = self.inst_op(phi);
        if folded != NO_TEMP {
            if let Some(arm) = arms.get(folded as usize) {
                self.emit_code(&arm.body, decls)?;
                if phi_op != OP_NOP
                    && phi_op != OP_PHI
                    && phi_op != OP_BRANCH
                    && phi_op != OP_SWITCH
                {
                    self.emit_literal_operands(phi, decls)?;
                    self.emit_inst(phi, decls)?;
                } else if phi_op == OP_PHI && dst != arm.result {
                    decls.push(simple_val(self.temp_name(dst), self.temp_var(arm.result)));
                }
                return Ok(());
            }
        }
        if phi_op != OP_PHI {
            if !arms.iter().all(|arm| self.effect_free(&arm.body)) {
                let case_arms = arms
                    .iter()
                    .map(|arm| {
                        Ok(MatchArm {
                            pat: arm.pat.clone(),
                            body: self.nested(&arm.body, NO_TEMP)?,
                            span: Span::EMPTY,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let rhs = Expr::new(
                    Span::EMPTY,
                    ExprNode::Case(Box::new(self.temp_var(scrut)), case_arms),
                );
                decls.push(simple_val(format!(".e{inst}"), rhs));
            }
            if phi_op != OP_NOP && phi_op != OP_BRANCH && phi_op != OP_SWITCH {
                self.emit_literal_operands(phi, decls)?;
                self.emit_inst(phi, decls)?;
            }
            return Ok(());
        }
        let case_arms = arms
            .iter()
            .map(|arm| {
                Ok(MatchArm {
                    pat: arm.pat.clone(),
                    body: self.nested(&arm.body, arm.result)?,
                    span: Span::EMPTY,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let rhs = Expr::new(
            Span::EMPTY,
            ExprNode::Case(Box::new(self.temp_var(scrut)), case_arms),
        );
        decls.push(simple_val(self.temp_name(dst), rhs));
        Ok(())
    }

    fn nested(&self, code: &Code, result: u32) -> Result<Expr> {
        let mut decls = Vec::new();
        self.emit_code(code, &mut decls)?;
        let body = if self.available(result) {
            self.temp_var(result)
        } else {
            Expr::new(Span::EMPTY, ExprNode::LitUnit)
        };
        Ok(collapse(finish_let(decls, body, Span::EMPTY)))
    }

    fn emit_literal_operands(&self, inst: u32, decls: &mut Vec<Decl>) -> Result<()> {
        let mut temps = vec![self.word(inst, 2), self.word(inst, 3)];
        temps.extend(self.aux_of(inst).iter().copied());
        for temp in temps {
            if temp == NO_TEMP || temp as usize >= self.defs.len() {
                continue;
            }
            let def = self.defs[temp as usize];
            if def == NO_TEMP || def == inst {
                continue;
            }
            let op = self.inst_op(def);
            if matches!(op, OP_CINT | OP_BOOL | OP_UNIT | OP_STR | OP_CHAR | OP_REAL) {
                self.emit_inst(def, decls)?;
            }
        }
        Ok(())
    }

    fn emit_inst(&self, inst: u32, decls: &mut Vec<Decl>) -> Result<()> {
        if inst as usize * 8 + 8 > self.insts.len() {
            return Ok(());
        }
        let op = self.word(inst, 0);
        if op == OP_NOP || op == OP_BRANCH || op == OP_PHI || op == OP_SWITCH {
            return Ok(());
        }
        let dst = self.word(inst, 1);
        if dst == NO_TEMP {
            return Ok(());
        }
        let rhs = self.rhs(inst, op)?;
        decls.push(simple_val(self.temp_name(dst), rhs));
        Ok(())
    }

    fn rhs(&self, inst: u32, op: u32) -> Result<Expr> {
        let a = self.word(inst, 2);
        let b = self.word(inst, 3);
        let lo = self.word(inst, 4);
        let hi = self.word(inst, 5);
        let expr = match op {
            OP_CINT => ExprNode::LitInt(words_i64(lo, hi)),
            OP_COPY => return Ok(self.temp_var(a)),
            OP_ADD => bin_app("+", self.temp_var(a), self.temp_var(b)),
            OP_SUB => bin_app("-", self.temp_var(a), self.temp_var(b)),
            OP_MUL => bin_app("*", self.temp_var(a), self.temp_var(b)),
            OP_NEG => ExprNode::App(Box::new(var_expr("~")), Box::new(self.temp_var(a))),
            OP_LOAD => ExprNode::Var(self.strs.get(lo as usize).cloned().unwrap_or_default()),
            OP_TUPLE => ExprNode::Tuple(
                self.aux_of(inst)
                    .iter()
                    .copied()
                    .map(|temp| self.temp_var(temp))
                    .collect(),
            ),
            OP_CALL => ExprNode::App(Box::new(self.temp_var(a)), Box::new(self.temp_var(b))),
            OP_UNIT => ExprNode::LitUnit,
            OP_STR => ExprNode::LitString(self.strs.get(lo as usize).cloned().unwrap_or_default()),
            OP_CHAR => ExprNode::LitChar(char::from_u32(lo).unwrap_or('\0')),
            OP_REAL => {
                let bits = (hi as u64) << 32 | lo as u64;
                ExprNode::LitReal(f64::from_bits(bits))
            }
            OP_BOOL => ExprNode::Var(if lo == 0 {
                "false".into()
            } else {
                "true".into()
            }),
            OP_FN | OP_EXPR => {
                return Ok(self
                    .exprs
                    .get(lo as usize)
                    .cloned()
                    .unwrap_or_else(|| Expr::new(Span::EMPTY, ExprNode::LitUnit)));
            }
            OP_TEST => return self.rebuild_test(inst),
            OP_PROJ => return self.rebuild_proj(inst),
            other => {
                return Err(Error::new(
                    Span::EMPTY,
                    format!("cannot rebuild opcode {other}"),
                ));
            }
        };
        Ok(Expr::new(Span::EMPTY, expr))
    }

    fn rebuild_test(&self, inst: u32) -> Result<Expr> {
        let scrut = self.temp_var(self.word(inst, 2));
        let kind = self.word(inst, 3);
        let lo = self.word(inst, 4);
        let hi = self.word(inst, 5);
        let expr = match kind {
            TEST_INT => {
                let lit = Expr::new(Span::EMPTY, ExprNode::LitInt(words_i64(lo, hi)));
                Expr::new(Span::EMPTY, bin_app("=", scrut, lit))
            }
            TEST_CHAR => {
                let lit = Expr::new(
                    Span::EMPTY,
                    ExprNode::LitChar(char::from_u32(lo).unwrap_or('\0')),
                );
                Expr::new(Span::EMPTY, bin_app("=", scrut, lit))
            }
            TEST_STRING => {
                let text = self.strs.get(lo as usize).cloned().unwrap_or_default();
                let lit = Expr::new(Span::EMPTY, ExprNode::LitString(text));
                Expr::new(Span::EMPTY, bin_app("=", scrut, lit))
            }
            TEST_CONS => self.bool_case(
                scrut,
                Pat::new(
                    Span::EMPTY,
                    PatNode::Con(
                        "::".into(),
                        Some(Box::new(Pat::new(
                            Span::EMPTY,
                            PatNode::Tuple(vec![
                                Pat::new(Span::EMPTY, PatNode::Wild),
                                Pat::new(Span::EMPTY, PatNode::Wild),
                            ]),
                        ))),
                    ),
                ),
            ),
            TEST_CON => {
                let name = self.strs.get(lo as usize).cloned().unwrap_or_default();
                self.bool_case(scrut, Pat::new(Span::EMPTY, PatNode::Con(name, None)))
            }
            TEST_CON_ARG => {
                let name = self.strs.get(lo as usize).cloned().unwrap_or_default();
                self.bool_case(
                    scrut,
                    Pat::new(
                        Span::EMPTY,
                        PatNode::Con(name, Some(Box::new(Pat::new(Span::EMPTY, PatNode::Wild)))),
                    ),
                )
            }
            other => {
                return Err(Error::new(
                    Span::EMPTY,
                    format!("cannot rebuild test kind {other}"),
                ));
            }
        };
        Ok(expr)
    }

    fn rebuild_proj(&self, inst: u32) -> Result<Expr> {
        let scrut = self.temp_var(self.word(inst, 2));
        let kind = self.word(inst, 3);
        let lo = self.word(inst, 4);
        let hi = self.word(inst, 5);
        let wild = Pat::new(Span::EMPTY, PatNode::Wild);
        let var = |name: &str| Pat::new(Span::EMPTY, PatNode::Var(name.to_string()));
        let (pat, name) = match kind {
            PROJ_TUPLE => {
                let index = lo as usize;
                let arity = hi as usize;
                if arity == 0 || index >= arity {
                    return Err(Error::new(Span::EMPTY, "tuple projection is out of range"));
                }
                let picked = format!(".p{index}");
                let mut pats = Vec::with_capacity(arity);
                for slot in 0..arity {
                    if slot == index {
                        pats.push(var(&picked));
                    } else {
                        pats.push(wild.clone());
                    }
                }
                (Pat::new(Span::EMPTY, PatNode::Tuple(pats)), picked)
            }
            PROJ_CON => {
                let cname = self.strs.get(lo as usize).cloned().unwrap_or_default();
                (
                    Pat::new(Span::EMPTY, PatNode::Con(cname, Some(Box::new(var(".c"))))),
                    ".c".into(),
                )
            }
            PROJ_HEAD => (
                Pat::new(
                    Span::EMPTY,
                    PatNode::Con(
                        "::".into(),
                        Some(Box::new(Pat::new(
                            Span::EMPTY,
                            PatNode::Tuple(vec![var(".h"), wild.clone()]),
                        ))),
                    ),
                ),
                ".h".into(),
            ),
            PROJ_TAIL => (
                Pat::new(
                    Span::EMPTY,
                    PatNode::Con(
                        "::".into(),
                        Some(Box::new(Pat::new(
                            Span::EMPTY,
                            PatNode::Tuple(vec![wild, var(".t")]),
                        ))),
                    ),
                ),
                ".t".into(),
            ),
            other => {
                return Err(Error::new(
                    Span::EMPTY,
                    format!("cannot rebuild projection kind {other}"),
                ));
            }
        };
        let body = Expr::new(Span::EMPTY, ExprNode::Var(name));
        let unit = Expr::new(Span::EMPTY, ExprNode::LitUnit);
        Ok(self.arm_case(scrut, pat, body, unit))
    }

    fn bool_case(&self, scrut: Expr, pat: Pat) -> Expr {
        let yes = Expr::new(Span::EMPTY, ExprNode::Var("true".into()));
        let no = Expr::new(Span::EMPTY, ExprNode::Var("false".into()));
        self.arm_case(scrut, pat, yes, no)
    }

    fn arm_case(&self, scrut: Expr, pat: Pat, yes: Expr, no: Expr) -> Expr {
        Expr::new(
            Span::EMPTY,
            ExprNode::Case(
                Box::new(scrut),
                vec![
                    MatchArm {
                        pat,
                        body: yes,
                        span: Span::EMPTY,
                    },
                    MatchArm {
                        pat: Pat::new(Span::EMPTY, PatNode::Wild),
                        body: no,
                        span: Span::EMPTY,
                    },
                ],
            ),
        )
    }
}

/// One row of a clause matrix. `binds` are variables discovered while
/// specializing an earlier column; they name the temporary of that column.
#[derive(Clone)]
struct MatchRow {
    pats: Vec<Mat>,
    binds: Vec<(String, u32)>,
    arm: usize,
}

#[derive(Clone)]
enum Mat {
    Any,
    Bind(String),
    Con(Head, Vec<Mat>),
}

impl Mat {
    fn irrefutable(&self) -> bool {
        matches!(self, Mat::Any | Mat::Bind(_))
    }
}

/// Head constructor of a pattern. Literals are nullary constructors of an
/// infinite signature, so a switch on them always keeps a default.
#[derive(Clone, PartialEq, Eq)]
enum Head {
    Ctor { name: String, arity: u8 },
    Cons,
    Int(i64),
    Char(char),
    Str(String),
    Product(u16),
}

impl Head {
    fn arity(&self) -> usize {
        match self {
            Head::Cons => 2,
            Head::Product(n) => *n as usize,
            Head::Ctor { arity, .. } => *arity as usize,
            Head::Int(_) | Head::Char(_) | Head::Str(_) => 0,
        }
    }
}

fn head_pat(head: &Head) -> Pat {
    let node = match head {
        Head::Int(n) => PatNode::LitInt(*n),
        Head::Char(ch) => PatNode::LitChar(*ch),
        Head::Str(text) => PatNode::LitString(text.clone()),
        Head::Ctor { name, arity: 0 } => PatNode::Con(name.clone(), None),
        Head::Ctor { name, .. } => PatNode::Con(
            name.clone(),
            Some(Box::new(Pat::new(Span::EMPTY, PatNode::Wild))),
        ),
        Head::Cons => PatNode::Con(
            "::".into(),
            Some(Box::new(Pat::new(
                Span::EMPTY,
                PatNode::Tuple(vec![
                    Pat::new(Span::EMPTY, PatNode::Wild),
                    Pat::new(Span::EMPTY, PatNode::Wild),
                ]),
            ))),
        ),
        Head::Product(_) => PatNode::Wild,
    };
    Pat::new(Span::EMPTY, node)
}

fn mat_of(pat: &Pat) -> Mat {
    match &pat.node {
        PatNode::Wild | PatNode::Unit => Mat::Any,
        PatNode::Ascribe(inner, _) => mat_of(inner),
        PatNode::Var(name) => Mat::Bind(name.clone()),
        PatNode::LitInt(n) => Mat::Con(Head::Int(*n), Vec::new()),
        PatNode::LitChar(ch) => Mat::Con(Head::Char(*ch), Vec::new()),
        PatNode::LitString(text) => Mat::Con(Head::Str(text.clone()), Vec::new()),
        PatNode::Tuple(pats) => Mat::Con(
            Head::Product(pats.len() as u16),
            pats.iter().map(mat_of).collect(),
        ),
        PatNode::Con(name, None) => Mat::Con(
            Head::Ctor {
                name: name.clone(),
                arity: 0,
            },
            Vec::new(),
        ),
        PatNode::Con(name, Some(arg)) if name == "::" => match cons_pair(arg) {
            Some((head, tail)) => Mat::Con(Head::Cons, vec![mat_of(head), mat_of(tail)]),
            None => Mat::Con(
                Head::Ctor {
                    name: name.clone(),
                    arity: 1,
                },
                vec![mat_of(arg)],
            ),
        },
        PatNode::Con(name, Some(arg)) => Mat::Con(
            Head::Ctor {
                name: name.clone(),
                arity: 1,
            },
            vec![mat_of(arg)],
        ),
    }
}

fn column_heads(rows: &[MatchRow], col: usize) -> Vec<Head> {
    let mut heads = Vec::new();
    for row in rows {
        if let Mat::Con(head, _) = &row.pats[col] {
            if !heads.contains(head) {
                heads.push(head.clone());
            }
        }
    }
    heads
}

/// One constructor of a declared datatype, with the arity the matcher uses.
/// An argument of tuple type is still one argument.
#[derive(Clone, Debug)]
struct CtorHead {
    name: String,
    arity: u8,
}

/// Constructor groups visible to pattern compilation. Inner declarations
/// shadow outer ones until their scope ends.
#[derive(Clone, Debug, Default)]
struct SigEnv {
    bindings: Vec<(String, u32)>,
    groups: Vec<Vec<CtorHead>>,
    marks: Vec<usize>,
}

impl SigEnv {
    fn push_scope(&mut self) {
        self.marks.push(self.bindings.len());
    }

    fn pop_scope(&mut self) {
        let n = self.marks.pop().unwrap_or(0);
        self.bindings.truncate(n);
    }

    fn add_datatypes(&mut self, binds: &[DataBind]) {
        for bind in binds {
            let id = self.groups.len() as u32;
            let members: Vec<CtorHead> = bind
                .ctors
                .iter()
                .map(|ctor| CtorHead {
                    name: ctor.name.clone(),
                    arity: u8::from(ctor.arg.is_some()),
                })
                .collect();
            for member in &members {
                self.bindings.push((member.name.clone(), id));
            }
            self.groups.push(members);
        }
    }

    fn group_id(&self, name: &str) -> Option<u32> {
        self.bindings
            .iter()
            .rev()
            .find(|(found, _)| found == name)
            .map(|(_, id)| *id)
    }
}

/// `true` and `false` exhaust `bool`. `nil` and `::` exhaust lists.
/// A product has one constructor. A user datatype is exhausted when the
/// column lists every constructor from its declaration. Integers, characters,
/// and strings stay open.
fn signature_complete(sigs: &SigEnv, heads: &[Head]) -> bool {
    if heads.len() == 1 && matches!(heads[0], Head::Product(_)) {
        return true;
    }
    let nil = heads
        .iter()
        .any(|head| matches!(head, Head::Ctor { name, arity: 0 } if name == "nil"));
    let cons = heads.iter().any(|head| matches!(head, Head::Cons));
    let list_only = heads.iter().all(|head| {
        matches!(head, Head::Cons) || matches!(head, Head::Ctor { name, arity: 0 } if name == "nil")
    });
    if list_only && nil && cons && heads.len() == 2 {
        return true;
    }
    let tru = heads
        .iter()
        .any(|head| matches!(head, Head::Ctor { name, arity: 0 } if name == "true"));
    let fal = heads
        .iter()
        .any(|head| matches!(head, Head::Ctor { name, arity: 0 } if name == "false"));
    let bool_only = heads.iter().all(
        |head| matches!(head, Head::Ctor { name, arity: 0 } if name == "true" || name == "false"),
    );
    if bool_only && tru && fal && heads.len() == 2 {
        return true;
    }
    let Some(Head::Ctor { name, .. }) = heads.first() else {
        return false;
    };
    let Some(id) = sigs.group_id(name) else {
        return false;
    };
    let group = &sigs.groups[id as usize];
    if heads.len() != group.len() {
        return false;
    }
    heads.iter().all(|head| {
        let Head::Ctor { name, arity } = head else {
            return false;
        };
        sigs.group_id(name) == Some(id)
            && group
                .iter()
                .any(|ctor| ctor.name == *name && ctor.arity == *arity)
    })
}

/// Heuristic `qba` from Maranget 2008, maximized. `q` is the constructor
/// prefix. `b` prefers fewer switch children. `a` prefers smaller arities.
/// Ties break toward a shallower occurrence, then the leftmost column.
fn choose_column(rows: &[MatchRow], depths: &[u32], sigs: &SigEnv) -> usize {
    let mut best_at = 0usize;
    let mut best: Option<(u32, i32, i32, i32, i32)> = None;
    for col in 0..rows[0].pats.len() {
        let heads = column_heads(rows, col);
        if heads.is_empty() {
            continue;
        }
        let mut prefix = 0u32;
        for row in rows {
            if matches!(row.pats[col], Mat::Con(_, _)) {
                prefix += 1;
            } else {
                break;
            }
        }
        let branch = heads.len() as i32 + i32::from(!signature_complete(sigs, &heads));
        let arity: i32 = heads.iter().map(Head::arity).sum::<usize>() as i32;
        let key = (
            prefix,
            -branch,
            -arity,
            -(depths.get(col).copied().unwrap_or(0) as i32),
            -(col as i32),
        );
        if best.is_none_or(|have| key > have) {
            best = Some(key);
            best_at = col;
        }
    }
    best_at
}

fn swap_column(rows: &mut [MatchRow], temps: &mut [u32], depths: &mut [u32], col: usize) {
    if col == 0 {
        return;
    }
    for row in rows {
        row.pats.swap(0, col);
    }
    temps.swap(0, col);
    depths.swap(0, col);
}

fn specialize(head: &Head, scrut: u32, rows: &[MatchRow]) -> Vec<MatchRow> {
    let wilds = head.arity();
    let mut out = Vec::new();
    for row in rows {
        match &row.pats[0] {
            Mat::Con(found, args) if found == head => {
                let mut pats = args.clone();
                pats.extend(row.pats[1..].iter().cloned());
                out.push(MatchRow {
                    pats,
                    binds: row.binds.clone(),
                    arm: row.arm,
                });
            }
            Mat::Con(_, _) => {}
            Mat::Any => {
                let mut pats = vec![Mat::Any; wilds];
                pats.extend(row.pats[1..].iter().cloned());
                out.push(MatchRow {
                    pats,
                    binds: row.binds.clone(),
                    arm: row.arm,
                });
            }
            Mat::Bind(name) => {
                let mut pats = vec![Mat::Any; wilds];
                pats.extend(row.pats[1..].iter().cloned());
                let mut binds = row.binds.clone();
                binds.push((name.clone(), scrut));
                out.push(MatchRow {
                    pats,
                    binds,
                    arm: row.arm,
                });
            }
        }
    }
    out
}

fn default_rows(scrut: u32, rows: &[MatchRow]) -> Vec<MatchRow> {
    let mut out = Vec::new();
    for row in rows {
        match &row.pats[0] {
            Mat::Con(_, _) => {}
            Mat::Any => out.push(MatchRow {
                pats: row.pats[1..].to_vec(),
                binds: row.binds.clone(),
                arm: row.arm,
            }),
            Mat::Bind(name) => {
                let mut binds = row.binds.clone();
                binds.push((name.clone(), scrut));
                out.push(MatchRow {
                    pats: row.pats[1..].to_vec(),
                    binds,
                    arm: row.arm,
                });
            }
        }
    }
    out
}

fn vacuous(pat: &Pat) -> bool {
    match &pat.node {
        PatNode::Wild | PatNode::Unit => true,
        PatNode::Ascribe(inner, _) => vacuous(inner),
        _ => false,
    }
}

fn cons_pair(pat: &Pat) -> Option<(&Pat, &Pat)> {
    match &pat.node {
        PatNode::Tuple(xs) if xs.len() == 2 => Some((&xs[0], &xs[1])),
        PatNode::Ascribe(inner, _) => cons_pair(inner),
        _ => None,
    }
}

fn var_expr(name: &str) -> Expr {
    Expr::new(Span::EMPTY, ExprNode::Var(name.to_string()))
}

fn bin_app(op: &str, left: Expr, right: Expr) -> ExprNode {
    let tuple = Expr::new(Span::EMPTY, ExprNode::Tuple(vec![left, right]));
    ExprNode::App(Box::new(var_expr(op)), Box::new(tuple))
}

fn simple_val(name: String, expr: Expr) -> Decl {
    let span = expr.span;
    Decl {
        span,
        node: DeclNode::Val {
            rec_: false,
            binds: vec![ValBind {
                pat: Pat::new(span, PatNode::Var(name)),
                expr,
                span,
            }],
        },
    }
}

fn finish_let(decls: Vec<Decl>, mut body: Expr, span: Span) -> Expr {
    if decls.is_empty() {
        if body.span == Span::EMPTY {
            body.span = span;
        }
        return body;
    }
    Expr::new(span, ExprNode::Let(decls, Box::new(body)))
}

fn collapse(expr: Expr) -> Expr {
    let span = expr.span;
    let node = match expr.node {
        ExprNode::App(fun, arg) => {
            ExprNode::App(Box::new(collapse(*fun)), Box::new(collapse(*arg)))
        }
        ExprNode::Tuple(xs) => ExprNode::Tuple(xs.into_iter().map(collapse).collect()),
        ExprNode::If(cond, yes, no) => ExprNode::If(
            Box::new(collapse(*cond)),
            Box::new(collapse(*yes)),
            Box::new(collapse(*no)),
        ),
        ExprNode::Andalso(left, right) => {
            ExprNode::Andalso(Box::new(collapse(*left)), Box::new(collapse(*right)))
        }
        ExprNode::Orelse(left, right) => {
            ExprNode::Orelse(Box::new(collapse(*left)), Box::new(collapse(*right)))
        }
        ExprNode::Fn(arms) => ExprNode::Fn(
            arms.into_iter()
                .map(|arm| MatchArm {
                    body: collapse(arm.body),
                    ..arm
                })
                .collect(),
        ),
        ExprNode::Case(scrut, arms) => ExprNode::Case(
            Box::new(collapse(*scrut)),
            arms.into_iter()
                .map(|arm| MatchArm {
                    body: collapse(arm.body),
                    ..arm
                })
                .collect(),
        ),
        ExprNode::Let(decls, body) => {
            let decls: Vec<Decl> = decls.into_iter().map(collapse_decl).collect();
            let body = collapse(*body);
            if decls.len() == 1 {
                if let Some(name) = decl_var(&decls[0]) {
                    if let ExprNode::Var(body_name) = &body.node {
                        if body_name == &name {
                            return decls.into_iter().next().and_then(decl_expr).unwrap_or(body);
                        }
                    }
                }
            }
            ExprNode::Let(decls, Box::new(body))
        }
        ExprNode::Seq(xs) => ExprNode::Seq(xs.into_iter().map(collapse).collect()),
        ExprNode::Ascribe(inner, ty) => ExprNode::Ascribe(Box::new(collapse(*inner)), ty),
        other => other,
    };
    Expr::new(span, node)
}

fn collapse_decl(decl: Decl) -> Decl {
    match decl.node {
        DeclNode::Val { rec_, binds } => Decl {
            span: decl.span,
            node: DeclNode::Val {
                rec_,
                binds: binds
                    .into_iter()
                    .map(|bind| ValBind {
                        expr: collapse(bind.expr),
                        ..bind
                    })
                    .collect(),
            },
        },
        DeclNode::Fun { binds } => Decl {
            span: decl.span,
            node: DeclNode::Fun {
                binds: binds
                    .into_iter()
                    .map(|bind| FunBind {
                        clauses: bind
                            .clauses
                            .into_iter()
                            .map(|clause| FunClause {
                                body: collapse(clause.body),
                                ..clause
                            })
                            .collect(),
                        ..bind
                    })
                    .collect(),
            },
        },
        other => Decl {
            span: decl.span,
            node: other,
        },
    }
}

fn decl_var(decl: &Decl) -> Option<String> {
    let DeclNode::Val { rec_: false, binds } = &decl.node else {
        return None;
    };
    if binds.len() != 1 {
        return None;
    }
    match &binds[0].pat.node {
        PatNode::Var(name) => Some(name.clone()),
        _ => None,
    }
}

fn decl_expr(decl: Decl) -> Option<Expr> {
    let DeclNode::Val { binds, .. } = decl.node else {
        return None;
    };
    binds.into_iter().next().map(|bind| bind.expr)
}

fn i64_words(n: i64) -> (u32, u32) {
    let bits = n as u64;
    (bits as u32, (bits >> 32) as u32)
}

fn words_i64(lo: u32, hi: u32) -> i64 {
    ((hi as u64) << 32 | lo as u64) as i64
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Cell {
    tag: u32,
    lo: u32,
    hi: u32,
}

fn bot() -> Cell {
    Cell {
        tag: LAT_BOT,
        lo: 0,
        hi: 0,
    }
}

fn top() -> Cell {
    Cell {
        tag: LAT_TOP,
        lo: 0,
        hi: 0,
    }
}

fn cell_at(lat: &[u32], temp: u32, n_temps: u32) -> Cell {
    if temp == NO_TEMP || temp >= n_temps {
        return top();
    }
    let base = temp as usize * 4;
    Cell {
        tag: lat[base],
        lo: lat[base + 1],
        hi: lat[base + 2],
    }
}

fn write_cell(lat: &mut [u32], temp: u32, cell: Cell) {
    let base = temp as usize * 4;
    lat[base] = cell.tag;
    lat[base + 1] = cell.lo;
    lat[base + 2] = cell.hi;
    lat[base + 3] = 0;
}

fn meet(left: Cell, right: Cell) -> Cell {
    if left.tag == LAT_BOT {
        return right;
    }
    if right.tag == LAT_BOT {
        return left;
    }
    if left.tag == LAT_TOP
        || right.tag == LAT_TOP
        || left.tag != right.tag
        || left.lo != right.lo
        || left.hi != right.hi
    {
        return top();
    }
    left
}

fn as_int(cell: Cell) -> Option<i32> {
    if cell.tag == LAT_INT && fits_i32(cell.lo, cell.hi) {
        Some(cell.lo as i32)
    } else {
        None
    }
}

fn cell_i32(value: i32) -> Cell {
    let (lo, hi) = extend_i32(value);
    Cell {
        tag: LAT_INT,
        lo,
        hi,
    }
}

fn fold_bin(op: u32, x: i32, y: i32) -> Cell {
    let folded = if op == OP_ADD {
        checked_add(x, y)
    } else if op == OP_SUB {
        checked_neg(y).and_then(|neg| checked_add(x, neg))
    } else {
        checked_mul(x, y)
    };
    folded.map(cell_i32).unwrap_or_else(top)
}

pub(super) fn edge_count(blocks: &[u32], block: u32) -> u32 {
    blocks.get(block as usize * 4 + 3).copied().unwrap_or(0)
}

fn edge_pos(blocks: &[u32], block: u32, lane: u32) -> usize {
    blocks.get(block as usize * 4 + 2).copied().unwrap_or(0) as usize + lane as usize * EDGE_WORDS
}

pub(super) fn succ_of(blocks: &[u32], block: u32, lane: u32) -> u32 {
    if lane >= edge_count(blocks, block) {
        return NO_BLOCK;
    }
    blocks
        .get(edge_pos(blocks, block, lane))
        .copied()
        .unwrap_or(NO_BLOCK)
}

fn edge_tag(blocks: &[u32], block: u32, lane: u32) -> (u32, u32, u32) {
    if lane >= edge_count(blocks, block) {
        return (0, 0, 0);
    }
    let at = edge_pos(blocks, block, lane);
    (
        blocks.get(at + 1).copied().unwrap_or(0),
        blocks.get(at + 2).copied().unwrap_or(0),
        blocks.get(at + 3).copied().unwrap_or(0),
    )
}

pub(super) fn edge_stride(blocks: &[u32], n_blocks: u32) -> u32 {
    let mut n = 1u32;
    for block in 0..n_blocks {
        n = n.max(edge_count(blocks, block));
    }
    n
}

pub(super) fn write_succ(blocks: &mut [u32], block: u32, lane: u32, succ: u32) {
    if lane >= edge_count(blocks, block) {
        return;
    }
    let at = edge_pos(blocks, block, lane);
    if at < blocks.len() {
        blocks[at] = succ;
    }
}

fn block_control(insts: &[u32], blocks: &[u32], block: u32) -> Option<(u32, u32)> {
    let start = blocks.get(block as usize * 4).copied().unwrap_or(0);
    let count = blocks.get(block as usize * 4 + 1).copied().unwrap_or(0);
    let mut found = None;
    for k in 0..count {
        let inst = start + k;
        let op = word(insts, inst, 0);
        if op == OP_BRANCH || op == OP_SWITCH {
            found = Some((inst, op));
        }
    }
    found
}

/// Executable bits for every edge slot of `block`. Plain edges are live when
/// the block is reached. A branch keeps the `true` or `false` edge. A switch
/// on a constant integer keeps the matching arm, or the default when nothing
/// matches.
pub(super) fn edge_bits(
    insts: &[u32],
    blocks: &[u32],
    lat: &[u32],
    n_temps: u32,
    block: u32,
    stride: u32,
) -> Vec<u32> {
    let mut bits = vec![0u32; stride as usize];
    let n = edge_count(blocks, block).min(stride);
    let Some((ctrl, op)) = block_control(insts, blocks, block) else {
        for lane in 0..n {
            bits[lane as usize] = u32::from(succ_of(blocks, block, lane) != NO_BLOCK);
        }
        return bits;
    };
    if op == OP_BRANCH {
        let cond = cell_at(lat, word(insts, ctrl, 2), n_temps);
        let (e0, e1) = if cond.tag == LAT_BOOL && cond.lo == 1 {
            (u32::from(succ_of(blocks, block, 0) != NO_BLOCK), 0)
        } else if cond.tag == LAT_BOOL && cond.lo == 0 {
            (0, u32::from(succ_of(blocks, block, 1) != NO_BLOCK))
        } else if cond.tag != LAT_BOT {
            (
                u32::from(succ_of(blocks, block, 0) != NO_BLOCK),
                u32::from(succ_of(blocks, block, 1) != NO_BLOCK),
            )
        } else {
            (0, 0)
        };
        if stride > 0 {
            bits[0] = e0;
        }
        if stride > 1 {
            bits[1] = e1;
        }
        return bits;
    }
    let cell = cell_at(lat, word(insts, ctrl, 2), n_temps);
    if cell.tag == LAT_BOT {
        return bits;
    }
    if cell.tag == LAT_INT {
        let mut matched = false;
        for lane in 0..n {
            let (kind, lo, hi) = edge_tag(blocks, block, lane);
            if kind == TEST_INT
                && lo == cell.lo
                && hi == cell.hi
                && succ_of(blocks, block, lane) != NO_BLOCK
            {
                bits[lane as usize] = 1;
                matched = true;
            }
        }
        if !matched {
            for lane in 0..n {
                let (kind, _, _) = edge_tag(blocks, block, lane);
                if kind == TEST_DEFAULT && succ_of(blocks, block, lane) != NO_BLOCK {
                    bits[lane as usize] = 1;
                }
            }
        }
        return bits;
    }
    for lane in 0..n {
        bits[lane as usize] = u32::from(succ_of(blocks, block, lane) != NO_BLOCK);
    }
    bits
}

pub(super) fn edge_index(block: u32, lane: u32, stride: u32) -> usize {
    block as usize * stride as usize + lane as usize
}

fn eval_phi(
    insts: &[u32],
    aux: &[u32],
    blocks: &[u32],
    lat: &[u32],
    edges: &[u32],
    block_of: &[u32],
    n_blocks: u32,
    n_temps: u32,
    inst: u32,
    stride: u32,
) -> Cell {
    let block = block_of.get(inst as usize).copied().unwrap_or(0);
    let packed = word(insts, inst, 7);
    let n = aux_len(packed);
    let start = aux_start(packed);
    let mut acc = bot();
    let mut any = false;
    let mut seen = 0u32;
    for pred in 0..n_blocks {
        let slots = edge_count(blocks, pred);
        for lane in 0..slots {
            if succ_of(blocks, pred, lane) != block {
                continue;
            }
            if seen < n
                && edges
                    .get(edge_index(pred, lane, stride))
                    .copied()
                    .unwrap_or(0)
                    == 1
            {
                any = true;
                let operand = aux.get((start + seen) as usize).copied().unwrap_or(NO_TEMP);
                acc = meet(acc, cell_at(lat, operand, n_temps));
            }
            seen += 1;
        }
    }
    if !any {
        return bot();
    }
    if seen != n {
        return top();
    }
    acc
}

fn eval_inst(
    insts: &[u32],
    aux: &[u32],
    blocks: &[u32],
    lat: &[u32],
    edges: &[u32],
    block_of: &[u32],
    n_blocks: u32,
    n_temps: u32,
    inst: u32,
    true_id: u32,
    false_id: u32,
    stride: u32,
) -> Cell {
    let op = word(insts, inst, 0);
    let a = word(insts, inst, 2);
    let b = word(insts, inst, 3);
    let lo = word(insts, inst, 4);
    let hi = word(insts, inst, 5);
    if op == OP_CINT {
        return Cell {
            tag: LAT_INT,
            lo,
            hi,
        };
    }
    if op == OP_BOOL {
        return Cell {
            tag: LAT_BOOL,
            lo,
            hi: 0,
        };
    }
    if op == OP_COPY {
        return cell_at(lat, a, n_temps);
    }
    if op == OP_PHI {
        return eval_phi(
            insts, aux, blocks, lat, edges, block_of, n_blocks, n_temps, inst, stride,
        );
    }
    if op == OP_LOAD {
        if lo == true_id && true_id != NO_TEMP {
            return Cell {
                tag: LAT_BOOL,
                lo: 1,
                hi: 0,
            };
        }
        if lo == false_id && false_id != NO_TEMP {
            return Cell {
                tag: LAT_BOOL,
                lo: 0,
                hi: 0,
            };
        }
        return top();
    }
    if op == OP_NEG {
        let src = cell_at(lat, a, n_temps);
        if src.tag == LAT_BOT {
            return src;
        }
        let Some(bits) = as_int(src) else {
            return top();
        };
        let Some(neg) = checked_neg(bits) else {
            return top();
        };
        return cell_i32(neg);
    }
    if op == OP_ADD || op == OP_SUB || op == OP_MUL {
        let lhs = cell_at(lat, a, n_temps);
        let rhs = cell_at(lat, b, n_temps);
        if lhs.tag == LAT_BOT || rhs.tag == LAT_BOT {
            return bot();
        }
        let (Some(x), Some(y)) = (as_int(lhs), as_int(rhs)) else {
            return top();
        };
        return fold_bin(op, x, y);
    }
    if op == OP_TEST && b == TEST_INT {
        let src = cell_at(lat, a, n_temps);
        if src.tag == LAT_BOT {
            return src;
        }
        if src.tag == LAT_INT {
            return Cell {
                tag: LAT_BOOL,
                lo: u32::from(src.lo == lo && src.hi == hi),
                hi: 0,
            };
        }
        return top();
    }
    top()
}

fn sccp_round(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    blocks: &[u32],
    block_of: &[u32],
    lat_src: &[u32],
    lat_dst: &mut [u32],
    edges_src: &[u32],
    edges_dst: &mut [u32],
    reach: &mut [u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    true_id: u32,
    false_id: u32,
    stride: u32,
) -> bool {
    for block in 0..n_blocks {
        let mut on = u32::from(block == 0);
        for pred in 0..n_blocks {
            let slots = edge_count(blocks, pred);
            for lane in 0..slots {
                if succ_of(blocks, pred, lane) == block
                    && edges_src
                        .get(edge_index(pred, lane, stride))
                        .copied()
                        .unwrap_or(0)
                        == 1
                {
                    on = 1;
                }
            }
        }
        reach[block as usize] = on;
    }
    let mut dirty = false;
    for temp in 0..n_temps {
        let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
        let cell = if def == NO_TEMP || def >= n_inst {
            top()
        } else {
            let block = block_of.get(def as usize).copied().unwrap_or(0);
            if reach.get(block as usize).copied().unwrap_or(0) == 0 {
                bot()
            } else {
                eval_inst(
                    insts, aux, blocks, lat_src, edges_src, block_of, n_blocks, n_temps, def,
                    true_id, false_id, stride,
                )
            }
        };
        if cell_at(lat_src, temp, n_temps) != cell {
            dirty = true;
        }
        write_cell(lat_dst, temp, cell);
    }
    for block in 0..n_blocks {
        let bits = if reach[block as usize] == 1 {
            edge_bits(insts, blocks, lat_dst, n_temps, block, stride)
        } else {
            vec![0u32; stride as usize]
        };
        for lane in 0..stride {
            let bit = bits.get(lane as usize).copied().unwrap_or(0);
            let slot = edge_index(block, lane, stride);
            if edges_src.get(slot).copied().unwrap_or(0) != bit {
                dirty = true;
            }
            if slot < edges_dst.len() {
                edges_dst[slot] = bit;
            }
        }
    }
    dirty
}

fn write_nop(insts: &mut [u32], inst: u32) {
    let base = inst as usize * 8;
    insts[base] = OP_NOP;
    insts[base + 2] = NO_TEMP;
    insts[base + 3] = NO_TEMP;
    insts[base + 7] = 0;
}

fn write_cint(insts: &mut [u32], inst: u32, dst: u32, lo: u32, hi: u32) {
    let base = inst as usize * 8;
    insts[base..base + 8].copy_from_slice(&[OP_CINT, dst, NO_TEMP, NO_TEMP, lo, hi, PURE, 0]);
}

fn write_bool(insts: &mut [u32], inst: u32, dst: u32, bit: u32) {
    let base = inst as usize * 8;
    insts[base..base + 8].copy_from_slice(&[OP_BOOL, dst, NO_TEMP, NO_TEMP, bit, 0, PURE, 0]);
}

fn write_copy(insts: &mut [u32], inst: u32, dst: u32, src: u32) {
    let base = inst as usize * 8;
    insts[base..base + 8].copy_from_slice(&[OP_COPY, dst, src, NO_TEMP, 0, 0, PURE, 0]);
}

fn apply_sccp(
    insts: &mut [u32],
    aux: &[u32],
    blocks: &mut [u32],
    block_of: &[u32],
    lat: &[u32],
    edges: &[u32],
    reach: &[u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    stride: u32,
) {
    for inst in 0..n_inst {
        let block = block_of.get(inst as usize).copied().unwrap_or(0);
        if reach.get(block as usize).copied().unwrap_or(0) == 0 {
            if word(insts, inst, 0) != OP_NOP {
                write_nop(insts, inst);
            }
            continue;
        }
        let op = word(insts, inst, 0);
        if op == OP_BRANCH {
            let e0 = edges
                .get(edge_index(block, 0, stride))
                .copied()
                .unwrap_or(0);
            let e1 = edges
                .get(edge_index(block, 1, stride))
                .copied()
                .unwrap_or(0);
            let mode = if e0 == 1 && e1 == 0 {
                0
            } else if e0 == 0 && e1 == 1 {
                1
            } else {
                2
            };
            insts[inst as usize * 8 + 3] = mode;
            continue;
        }
        if op == OP_SWITCH {
            let mut live = NO_TEMP;
            let mut count = 0u32;
            let slots = edge_count(blocks, block);
            for lane in 0..slots {
                if edges
                    .get(edge_index(block, lane, stride))
                    .copied()
                    .unwrap_or(0)
                    == 1
                {
                    live = lane;
                    count += 1;
                }
            }
            insts[inst as usize * 8 + 4] = if count == 1 { live } else { NO_TEMP };
            continue;
        }
        let dst = word(insts, inst, 1);
        if dst == NO_TEMP || dst >= n_temps {
            continue;
        }
        let cell = cell_at(lat, dst, n_temps);
        if cell.tag == LAT_INT {
            let same = op == OP_CINT
                && word(insts, inst, 1) == dst
                && word(insts, inst, 4) == cell.lo
                && word(insts, inst, 5) == cell.hi;
            if !same {
                write_cint(insts, inst, dst, cell.lo, cell.hi);
            }
            continue;
        }
        if cell.tag == LAT_BOOL {
            let same =
                op == OP_BOOL && word(insts, inst, 1) == dst && word(insts, inst, 4) == cell.lo;
            if !same {
                write_bool(insts, inst, dst, cell.lo);
            }
            continue;
        }
        if op != OP_PHI {
            continue;
        }
        let packed = word(insts, inst, 7);
        let n = aux_len(packed);
        let start = aux_start(packed);
        let mut live = NO_TEMP;
        let mut count = 0u32;
        let mut seen = 0u32;
        for pred in 0..n_blocks {
            let slots = edge_count(blocks, pred);
            for lane in 0..slots {
                if succ_of(blocks, pred, lane) != block {
                    continue;
                }
                if seen < n
                    && edges
                        .get(edge_index(pred, lane, stride))
                        .copied()
                        .unwrap_or(0)
                        == 1
                {
                    let operand = aux.get((start + seen) as usize).copied().unwrap_or(NO_TEMP);
                    if count == 0 {
                        live = operand;
                    } else if operand != live {
                        live = NO_TEMP;
                    }
                    count += 1;
                }
                seen += 1;
            }
        }
        if seen == n && count > 0 && live != NO_TEMP {
            write_copy(insts, inst, dst, live);
        }
    }
    for block in 0..n_blocks {
        let slots = edge_count(blocks, block);
        let dead = reach.get(block as usize).copied().unwrap_or(0) == 0;
        for lane in 0..slots {
            if dead
                || edges
                    .get(edge_index(block, lane, stride))
                    .copied()
                    .unwrap_or(0)
                    == 0
            {
                write_succ(blocks, block, lane, NO_BLOCK);
            }
        }
    }
}

fn sccp(
    insts: &mut [u32],
    blocks: &mut [u32],
    aux: &[u32],
    defs: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    true_id: u32,
    false_id: u32,
) -> std::result::Result<(), String> {
    let mut lat_a = vec![0u32; n_temps as usize * 4];
    let mut lat_b = vec![0u32; n_temps as usize * 4];
    for temp in 0..n_temps {
        let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
        lat_a[temp as usize * 4] = if def == NO_TEMP { LAT_TOP } else { LAT_BOT };
    }
    let stride = edge_stride(blocks, n_blocks);
    let mut edges_a = vec![0u32; n_blocks as usize * stride as usize];
    let mut edges_b = vec![0u32; n_blocks as usize * stride as usize];
    let mut reach = vec![0u32; n_blocks as usize];
    let cap = n_inst
        .saturating_add(n_blocks)
        .saturating_mul(2)
        .saturating_add(8);
    let mut latest_b = false;
    let mut settled = false;
    for _ in 0..cap {
        let dirty = if latest_b {
            sccp_round(
                insts,
                aux,
                defs,
                blocks,
                block_of,
                &lat_b,
                &mut lat_a,
                &edges_b,
                &mut edges_a,
                &mut reach,
                n_temps,
                n_inst,
                n_blocks,
                true_id,
                false_id,
                stride,
            )
        } else {
            sccp_round(
                insts,
                aux,
                defs,
                blocks,
                block_of,
                &lat_a,
                &mut lat_b,
                &edges_a,
                &mut edges_b,
                &mut reach,
                n_temps,
                n_inst,
                n_blocks,
                true_id,
                false_id,
                stride,
            )
        };
        latest_b = !latest_b;
        if !dirty {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err("constant propagation did not converge".into());
    }
    let lat = if latest_b { &lat_b } else { &lat_a };
    let edges = if latest_b { &edges_b } else { &edges_a };
    apply_sccp(
        insts, aux, blocks, block_of, lat, edges, &reach, n_temps, n_inst, n_blocks, stride,
    );
    Ok(())
}

fn mask_word(word: u32, index: u32, n_blocks: u32) -> u32 {
    let base = index.saturating_mul(32);
    if base >= n_blocks {
        return 0;
    }
    let keep = n_blocks - base;
    if keep >= 32 {
        word
    } else {
        word & ((1u32 << keep) - 1)
    }
}

fn dominators(blocks: &[u32], n_blocks: u32) -> std::result::Result<Vec<u32>, String> {
    let words = n_blocks.div_ceil(32).max(1) as usize;
    let mut dom = vec![0u32; n_blocks as usize * words];
    for block in 0..n_blocks {
        let base = block as usize * words;
        if block == 0 {
            dom[base] = 1;
        } else {
            for w in 0..words {
                dom[base + w] = mask_word(u32::MAX, w as u32, n_blocks);
            }
        }
    }
    let cap = n_blocks.saturating_add(2);
    let mut settled = false;
    for _ in 0..cap {
        let mut next = dom.clone();
        let mut dirty = false;
        for block in 0..n_blocks {
            let base = block as usize * words;
            let mut row = vec![0u32; words];
            if block == 0 {
                row[0] = 1;
            } else {
                for word in &mut row {
                    *word = u32::MAX;
                }
                let mut preds = 0u32;
                for pred in 0..n_blocks {
                    let slots = edge_count(blocks, pred);
                    let mut hits = false;
                    for lane in 0..slots {
                        if succ_of(blocks, pred, lane) == block {
                            hits = true;
                        }
                    }
                    if hits {
                        preds += 1;
                        let from = pred as usize * words;
                        for w in 0..words {
                            row[w] &= dom[from + w];
                        }
                    }
                }
                if preds == 0 {
                    row.fill(0);
                }
                let bit = block & 31;
                let word_i = (block >> 5) as usize;
                if word_i < words {
                    row[word_i] |= 1u32 << bit;
                }
            }
            for w in 0..words {
                let masked = mask_word(row[w], w as u32, n_blocks);
                if masked != dom[base + w] {
                    dirty = true;
                }
                next[base + w] = masked;
            }
        }
        dom = next;
        if !dirty {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err("dominators did not converge".into());
    }
    Ok(dom)
}

fn dominates(dom: &[u32], words: u32, ancestor: u32, block: u32, n_blocks: u32) -> bool {
    if ancestor >= n_blocks || block >= n_blocks || words == 0 {
        return false;
    }
    let w = ancestor >> 5;
    let bit = ancestor & 31;
    let index = block as usize * words as usize + w as usize;
    dom.get(index).copied().unwrap_or(0) & (1u32 << bit) != 0
}

fn is_literal(op: u32) -> bool {
    matches!(op, OP_CINT | OP_BOOL | OP_UNIT | OP_STR | OP_CHAR | OP_REAL)
}

fn literal_key(insts: &[u32], defs: &[u32], n_inst: u32, temp: u32) -> Option<(u32, u32, u32)> {
    if temp == NO_TEMP {
        return None;
    }
    let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
    if def == NO_TEMP || def >= n_inst {
        return None;
    }
    let op = word(insts, def, 0);
    if !is_literal(op) {
        return None;
    }
    Some((op, word(insts, def, 4), word(insts, def, 5)))
}

fn same_operand(
    insts: &[u32],
    defs: &[u32],
    roots: &[u32],
    n_temps: u32,
    n_inst: u32,
    left: u32,
    right: u32,
) -> bool {
    if root_of(roots, left, n_temps) == root_of(roots, right, n_temps) {
        return true;
    }
    match (
        literal_key(insts, defs, n_inst, left),
        literal_key(insts, defs, n_inst, right),
    ) {
        (Some(l), Some(r)) => l == r,
        _ => false,
    }
}

fn use_counts(insts: &[u32], aux: &[u32], n_inst: u32, n_temps: u32) -> Vec<u32> {
    let mut uses = vec![0u32; n_temps as usize];
    for inst in 0..n_inst {
        if word(insts, inst, 0) == OP_NOP {
            continue;
        }
        let mut note = |temp: u32| {
            if temp != NO_TEMP && temp < n_temps {
                uses[temp as usize] = uses[temp as usize].wrapping_add(1);
            }
        };
        note(word(insts, inst, 2));
        note(word(insts, inst, 3));
        let packed = word(insts, inst, 7);
        let start = aux_start(packed) as usize;
        let n = aux_len(packed) as usize;
        for k in 0..n {
            note(aux.get(start + k).copied().unwrap_or(NO_TEMP));
        }
    }
    uses
}

fn operand_available(
    insts: &[u32],
    defs: &[u32],
    dom: &[u32],
    block_of: &[u32],
    words: u32,
    n_inst: u32,
    n_blocks: u32,
    temp: u32,
    phi_block: u32,
    n_temps: u32,
) -> bool {
    if temp == NO_TEMP {
        return true;
    }
    if temp >= n_temps {
        return false;
    }
    let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
    if def == NO_TEMP || def >= n_inst {
        return true;
    }
    if is_literal(word(insts, def, 0)) {
        return true;
    }
    let def_block = block_of.get(def as usize).copied().unwrap_or(0);
    dominates(dom, words, def_block, phi_block, n_blocks)
}

fn operands_available(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    dom: &[u32],
    block_of: &[u32],
    words: u32,
    n_inst: u32,
    n_blocks: u32,
    n_temps: u32,
    inst: u32,
    phi_block: u32,
) -> bool {
    let check = |temp| {
        operand_available(
            insts, defs, dom, block_of, words, n_inst, n_blocks, temp, phi_block, n_temps,
        )
    };
    if !check(word(insts, inst, 2)) || !check(word(insts, inst, 3)) {
        return false;
    }
    let packed = word(insts, inst, 7);
    let start = aux_start(packed) as usize;
    let n = aux_len(packed) as usize;
    (0..n).all(|k| check(aux.get(start + k).copied().unwrap_or(NO_TEMP)))
}

fn hoist_congruent(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    roots: &[u32],
    n_temps: u32,
    n_inst: u32,
    earlier: u32,
    inst: u32,
) -> bool {
    let op = word(insts, inst, 0);
    if word(insts, earlier, 0) != op || op == OP_NOP || op == OP_COPY {
        return false;
    }
    if word(insts, earlier, 4) != word(insts, inst, 4)
        || word(insts, earlier, 5) != word(insts, inst, 5)
    {
        return false;
    }
    if !same_operand(
        insts,
        defs,
        roots,
        n_temps,
        n_inst,
        word(insts, earlier, 2),
        word(insts, inst, 2),
    ) || !same_operand(
        insts,
        defs,
        roots,
        n_temps,
        n_inst,
        word(insts, earlier, 3),
        word(insts, inst, 3),
    ) {
        return false;
    }
    let left = word(insts, earlier, 7);
    let right = word(insts, inst, 7);
    let ln = aux_len(left);
    let rn = aux_len(right);
    if ln != rn {
        return false;
    }
    let ls = aux_start(left) as usize;
    let rs = aux_start(right) as usize;
    (0..ln as usize).all(|k| {
        same_operand(
            insts,
            defs,
            roots,
            n_temps,
            n_inst,
            aux.get(ls + k).copied().unwrap_or(0),
            aux.get(rs + k).copied().unwrap_or(0),
        )
    })
}

fn hoist(
    insts: &mut [u32],
    aux: &[u32],
    defs: &[u32],
    roots: &[u32],
    dom: &[u32],
    uses: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    cse: &mut u32,
) {
    let words = n_blocks.div_ceil(32).max(1);
    for inst in 0..n_inst {
        if word(insts, inst, 0) != OP_PHI {
            continue;
        }
        let dst = word(insts, inst, 1);
        if dst == NO_TEMP || dst >= n_temps {
            continue;
        }
        let packed = word(insts, inst, 7);
        let n = aux_len(packed);
        let start = aux_start(packed);
        if n < 2 {
            continue;
        }
        let first_temp = aux.get(start as usize).copied().unwrap_or(NO_TEMP);
        if first_temp >= n_temps {
            continue;
        }
        let rep = defs.get(first_temp as usize).copied().unwrap_or(NO_TEMP);
        if rep == NO_TEMP || rep >= n_inst {
            continue;
        }
        let op = word(insts, rep, 0);
        if op == OP_NOP || op == OP_COPY || word(insts, rep, 6) & F_CSE == 0 {
            continue;
        }
        let phi_block = block_of.get(inst as usize).copied().unwrap_or(0);
        if !operands_available(
            insts, aux, defs, dom, block_of, words, n_inst, n_blocks, n_temps, rep, phi_block,
        ) {
            continue;
        }
        let mut ok = true;
        for k in 0..n {
            let temp = aux.get((start + k) as usize).copied().unwrap_or(NO_TEMP);
            if temp >= n_temps || uses.get(temp as usize).copied().unwrap_or(0) != 1 {
                ok = false;
                break;
            }
            let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
            if def == NO_TEMP
                || def >= n_inst
                || !hoist_congruent(insts, aux, defs, roots, n_temps, n_inst, rep, def)
            {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let base = inst as usize * 8;
        let from = rep as usize * 8;
        let saved = dst;
        insts.copy_within(from..from + 8, base);
        insts[base + 1] = saved;
        for k in 0..n {
            let def = defs[aux[(start + k) as usize] as usize];
            write_nop(insts, def);
            *cse = cse.wrapping_add(1);
        }
    }
}

fn optimize_cfg_cpu(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    blocks: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_blocks: u32,
    exit_block: u32,
    result_temp: u32,
    true_id: u32,
    false_id: u32,
) -> std::result::Result<CfgGpu, String> {
    let n_inst = (insts.len() / 8) as u32;
    if n_inst == 0 || n_blocks == 0 || n_temps == 0 {
        return Ok(CfgGpu {
            insts: insts.to_vec(),
            aux: aux.to_vec(),
            roots: (0..n_temps).collect(),
            folded: 0,
            cse: 0,
            dce: 0,
            live_rounds: 0,
            packed: Vec::new(),
        });
    }
    if n_temps > 1024 {
        return Err("a function has more than 1024 temporaries".into());
    }
    if n_blocks > 1024 {
        return Err("a function has more than 1024 blocks".into());
    }
    let mut blocks = blocks.to_vec();
    let mut folded = 0u32;
    let mut buf_a = insts.to_vec();
    let mut buf_b = vec![0u32; insts.len()];
    sccp(
        &mut buf_a,
        &mut blocks,
        aux,
        defs,
        block_of,
        n_temps,
        n_inst,
        n_blocks,
        true_id,
        false_id,
    )?;
    for _ in 0..n_inst.max(1) {
        let mut dirty = 0u32;
        for inst in 0..n_inst {
            let (words, did) = peephole_at(&buf_a, defs, n_temps, n_inst, inst);
            let base = inst as usize * 8;
            buf_b[base..base + 8].copy_from_slice(&words);
            if did {
                folded = folded.wrapping_add(1);
                dirty = dirty.wrapping_add(1);
            }
        }
        std::mem::swap(&mut buf_a, &mut buf_b);
        if dirty == 0 {
            break;
        }
    }

    let mut roots_a: Vec<u32> = (0..n_temps).collect();
    let mut roots_b = roots_a.clone();
    for inst in 0..n_inst {
        let dst = word(&buf_a, inst, 1);
        if dst == NO_TEMP || dst >= n_temps {
            continue;
        }
        let op = word(&buf_a, inst, 0);
        if op == OP_COPY {
            let src = word(&buf_a, inst, 2);
            roots_b[dst as usize] = if src != NO_TEMP && src < n_temps {
                src
            } else {
                dst
            };
        } else {
            roots_b[dst as usize] = dst;
        }
    }
    std::mem::swap(&mut roots_a, &mut roots_b);
    for _ in 0..12 {
        compress(&roots_a, &mut roots_b, n_temps);
        std::mem::swap(&mut roots_a, &mut roots_b);
    }
    let dom = dominators(&blocks, n_blocks)?;
    let uses = use_counts(&buf_a, aux, n_inst, n_temps);
    let mut cse = 0u32;
    hoist(
        &mut buf_a, aux, defs, &roots_a, &dom, &uses, block_of, n_temps, n_inst, n_blocks, &mut cse,
    );
    let dom_words = n_blocks.div_ceil(32).max(1);
    // Each round publishes one more dependence level. Later rounds see the
    // compressed roots, so a literal unified on round 1 makes `x + 1` match
    // on round 2. Rounds after the fixpoint add nothing.
    for _ in 0..n_inst.max(1) {
        roots_b.copy_from_slice(&roots_a);
        let mut added = 0u32;
        for inst in 0..n_inst {
            let dst = word(&buf_a, inst, 1);
            let op = word(&buf_a, inst, 0);
            if dst == NO_TEMP || dst >= n_temps {
                continue;
            }
            if op == OP_NOP || op == OP_COPY || word(&buf_a, inst, 6) & F_CSE == 0 {
                roots_b[dst as usize] = root_of(&roots_a, dst, n_temps);
                continue;
            }
            if op == OP_PHI {
                let packed = word(&buf_a, inst, 7);
                let n = aux_len(packed);
                let start = aux_start(packed);
                if n > 0 {
                    let first = root_of(
                        &roots_a,
                        aux.get(start as usize).copied().unwrap_or(NO_TEMP),
                        n_temps,
                    );
                    let mut same = true;
                    for k in 1..n {
                        let temp = aux.get((start + k) as usize).copied().unwrap_or(NO_TEMP);
                        if root_of(&roots_a, temp, n_temps) != first {
                            same = false;
                        }
                    }
                    if same && first != dst && first != NO_TEMP {
                        roots_b[dst as usize] = first;
                        if first != root_of(&roots_a, dst, n_temps) {
                            added = added.wrapping_add(1);
                        }
                        continue;
                    }
                }
            }
            let block = *block_of.get(inst as usize).unwrap_or(&0);
            let mut chosen = root_of(&roots_a, dst, n_temps);
            for earlier in 0..inst {
                if !congruent(&buf_a, aux, &roots_a, n_temps, earlier, inst) {
                    continue;
                }
                let earlier_block = *block_of.get(earlier as usize).unwrap_or(&0);
                if !dominates(&dom, dom_words, earlier_block, block, n_blocks) {
                    continue;
                }
                let cand = root_of(&roots_a, word(&buf_a, earlier, 1), n_temps);
                if cand != chosen {
                    added = added.wrapping_add(1);
                }
                chosen = cand;
                break;
            }
            roots_b[dst as usize] = chosen;
        }
        std::mem::swap(&mut roots_a, &mut roots_b);
        for _ in 0..12 {
            compress(&roots_a, &mut roots_b, n_temps);
            std::mem::swap(&mut roots_a, &mut roots_b);
        }
        cse = cse.wrapping_add(added);
        if added == 0 {
            break;
        }
    }
    let roots = roots_a;
    let aux_out: Vec<u32> = aux
        .iter()
        .copied()
        .map(|temp| root_of(&roots, temp, n_temps))
        .collect();
    for inst in 0..n_inst {
        let base = inst as usize * 8;
        buf_b[base..base + 8].copy_from_slice(&buf_a[base..base + 8]);
        let op = buf_a[base];
        let dst = buf_a[base + 1];
        if op == OP_NOP {
            continue;
        }
        buf_b[base + 2] = root_of(&roots, buf_a[base + 2], n_temps);
        buf_b[base + 3] = root_of(&roots, buf_a[base + 3], n_temps);
        let flags = buf_a[base + 6];
        let drop_copy = op == OP_COPY;
        let drop_dup =
            flags & F_CSE != 0 && dst != NO_TEMP && dst < n_temps && roots[dst as usize] != dst;
        if drop_copy || drop_dup {
            buf_b[base] = OP_NOP;
            buf_b[base + 2] = NO_TEMP;
            buf_b[base + 3] = NO_TEMP;
            buf_b[base + 7] = 0;
        }
    }
    std::mem::swap(&mut buf_a, &mut buf_b);

    let words = n_temps.div_ceil(32).max(1) as usize;
    let stride = words * 2;
    let mut live_a = vec![0u32; n_blocks as usize * stride];
    let mut live_b = vec![0u32; live_a.len()];
    let mut live_rounds = 0u32;
    let cap = n_blocks.saturating_mul(2).saturating_add(4);
    loop {
        let mut dirty = 0u32;
        for block in 0..n_blocks {
            dirty = dirty.wrapping_add(live_block(
                &buf_a,
                &blocks,
                &aux_out,
                &roots,
                &live_a,
                &mut live_b,
                n_temps,
                words,
                exit_block,
                result_temp,
                block,
            ));
        }
        live_rounds += 1;
        if dirty == 0 || live_rounds > cap {
            break;
        }
        std::mem::swap(&mut live_a, &mut live_b);
    }
    if live_rounds > cap {
        return Err("liveness did not converge".into());
    }
    let mut dce = 0u32;
    buf_b.copy_from_slice(&buf_a);
    for block in 0..n_blocks {
        dce = dce.wrapping_add(dce_block(
            &buf_a, &mut buf_b, &blocks, &aux_out, &live_a, n_temps, words, block,
        ));
    }
    let final_insts = buf_b;
    let keep: Vec<u32> = final_insts
        .chunks(8)
        .map(|w| u32::from(w[0] != 0))
        .collect();
    let mut scan_a = keep.clone();
    let mut scan_b = vec![0u32; keep.len()];
    let mut offset = 1u32;
    while offset < n_inst {
        for i in 0..n_inst as usize {
            let mut value = scan_a[i];
            if i as u32 >= offset {
                value = value.wrapping_add(scan_a[i - offset as usize]);
            }
            scan_b[i] = value;
        }
        std::mem::swap(&mut scan_a, &mut scan_b);
        offset = offset.wrapping_mul(2);
    }
    let sum: u32 = keep.iter().sum();
    let mut packed = vec![0u32; sum as usize * 8];
    if sum == 0 {
        packed.clear();
    } else {
        for (i, bit) in keep.iter().copied().enumerate() {
            if bit == 0 {
                continue;
            }
            let pos = (scan_a[i] - 1) as usize;
            let from = i * 8;
            let to = pos * 8;
            packed[to..to + 8].copy_from_slice(&final_insts[from..from + 8]);
        }
    }
    Ok(CfgGpu {
        insts: final_insts,
        aux: aux_out,
        roots,
        folded,
        cse,
        dce,
        live_rounds,
        packed,
    })
}

fn word(insts: &[u32], inst: u32, lane: u32) -> u32 {
    insts[inst as usize * 8 + lane as usize]
}

fn peephole_at(
    insts: &[u32],
    defs: &[u32],
    n_temps: u32,
    n_inst: u32,
    inst: u32,
) -> ([u32; 8], bool) {
    let base = inst as usize * 8;
    let mut out = [0u32; 8];
    out.copy_from_slice(&insts[base..base + 8]);
    let op = out[0];
    let dst = out[1];
    let a = out[2];
    let b = out[3];
    if op == OP_SUB && a == b && a != NO_TEMP {
        return (cint_words(dst, 0, 0), true);
    }
    if op == OP_ADD || op == OP_SUB || op == OP_MUL {
        let ca = const_of(insts, defs, n_temps, n_inst, a);
        let cb = const_of(insts, defs, n_temps, n_inst, b);
        if op != OP_MUL && cb.0 == 1 && is_zero(cb.1, cb.2) {
            return (copy_words(dst, a), true);
        }
        if op == OP_ADD && ca.0 == 1 && is_zero(ca.1, ca.2) {
            return (copy_words(dst, b), true);
        }
        if op == OP_MUL
            && ((ca.0 == 1 && is_zero(ca.1, ca.2)) || (cb.0 == 1 && is_zero(cb.1, cb.2)))
        {
            return (cint_words(dst, 0, 0), true);
        }
        if op == OP_MUL && ca.0 == 1 && is_one(ca.1, ca.2) {
            return (copy_words(dst, b), true);
        }
        if op == OP_MUL && cb.0 == 1 && is_one(cb.1, cb.2) {
            return (copy_words(dst, a), true);
        }
        if ca.0 == 1 && cb.0 == 1 && fits_i32(ca.1, ca.2) && fits_i32(cb.1, cb.2) {
            let x = ca.1 as i32;
            let y = cb.1 as i32;
            let folded = if op == OP_ADD {
                checked_add(x, y)
            } else if op == OP_SUB {
                checked_neg(y).and_then(|neg| checked_add(x, neg))
            } else {
                checked_mul(x, y)
            };
            if let Some(value) = folded {
                let (lo, hi) = extend_i32(value);
                return (cint_words(dst, lo, hi), true);
            }
        }
        // Add and mul commute. Ordering the operands lets `x + 1` and `1 + x`
        // land on the same value number.
        if (op == OP_ADD || op == OP_MUL) && a != NO_TEMP && b != NO_TEMP && a > b {
            out[2] = b;
            out[3] = a;
            return (out, true);
        }
    }
    if op == OP_NEG {
        let ca = const_of(insts, defs, n_temps, n_inst, a);
        if ca.0 == 1 && fits_i32(ca.1, ca.2) {
            if let Some(value) = checked_neg(ca.1 as i32) {
                let (lo, hi) = extend_i32(value);
                return (cint_words(dst, lo, hi), true);
            }
        }
    }
    (out, false)
}

fn copy_words(dst: u32, src: u32) -> [u32; 8] {
    [OP_COPY, dst, src, NO_TEMP, 0, 0, PURE, 0]
}

fn cint_words(dst: u32, lo: u32, hi: u32) -> [u32; 8] {
    [OP_CINT, dst, NO_TEMP, NO_TEMP, lo, hi, PURE, 0]
}

fn const_of(insts: &[u32], defs: &[u32], n_temps: u32, n_inst: u32, temp: u32) -> (u32, u32, u32) {
    if temp == NO_TEMP || temp >= n_temps {
        return (0, 0, 0);
    }
    let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
    if def == NO_TEMP || def >= n_inst {
        return (0, 0, 0);
    }
    if word(insts, def, 0) != OP_CINT {
        return (0, 0, 0);
    }
    (1, word(insts, def, 4), word(insts, def, 5))
}

fn fits_i32(lo: u32, hi: u32) -> bool {
    (hi == 0 && lo <= 0x7fff_ffff) || (hi == 0xffff_ffff && (lo & 0x8000_0000) != 0)
}

fn is_zero(lo: u32, hi: u32) -> bool {
    lo == 0 && hi == 0
}

fn is_one(lo: u32, hi: u32) -> bool {
    lo == 1 && hi == 0
}

fn checked_add(x: i32, y: i32) -> Option<i32> {
    let su = (x as u32).wrapping_add(y as u32);
    let sx = (x as u32) >> 31;
    let sy = (y as u32) >> 31;
    let ss = su >> 31;
    if sx == sy && sx != ss {
        None
    } else {
        Some(su as i32)
    }
}

fn checked_neg(x: i32) -> Option<i32> {
    if x == i32::MIN {
        None
    } else {
        Some(x.wrapping_neg())
    }
}

fn checked_mul(x: i32, y: i32) -> Option<i32> {
    if x == 0 || y == 0 {
        return Some(0);
    }
    if x == 1 {
        return Some(y);
    }
    if y == 1 {
        return Some(x);
    }
    if (x == i32::MIN && y == -1) || (y == i32::MIN && x == -1) {
        return None;
    }
    let p = x.wrapping_mul(y);
    if x != -1 && p / x != y {
        return None;
    }
    if y != -1 && p / y != x {
        return None;
    }
    Some(p)
}

fn extend_i32(value: i32) -> (u32, u32) {
    let lo = value as u32;
    if value < 0 {
        (lo, 0xffff_ffff)
    } else {
        (lo, 0)
    }
}

fn compress(src: &[u32], dst: &mut [u32], n_temps: u32) {
    for temp in 0..n_temps as usize {
        let mid = src[temp];
        if mid == NO_TEMP || mid >= n_temps {
            dst[temp] = temp as u32;
        } else {
            dst[temp] = src[mid as usize];
        }
    }
}

fn root_of(roots: &[u32], temp: u32, n_temps: u32) -> u32 {
    if temp == NO_TEMP || temp >= n_temps {
        temp
    } else {
        roots[temp as usize]
    }
}

fn aux_len(packed: u32) -> u32 {
    packed >> 20
}

fn aux_start(packed: u32) -> u32 {
    packed & 0x000f_ffff
}

fn congruent(
    insts: &[u32],
    aux: &[u32],
    roots: &[u32],
    n_temps: u32,
    earlier: u32,
    inst: u32,
) -> bool {
    let op = word(insts, inst, 0);
    if word(insts, earlier, 0) != op || op == OP_NOP || op == OP_COPY {
        return false;
    }
    if word(insts, earlier, 4) != word(insts, inst, 4)
        || word(insts, earlier, 5) != word(insts, inst, 5)
    {
        return false;
    }
    if root_of(roots, word(insts, earlier, 2), n_temps)
        != root_of(roots, word(insts, inst, 2), n_temps)
    {
        return false;
    }
    if root_of(roots, word(insts, earlier, 3), n_temps)
        != root_of(roots, word(insts, inst, 3), n_temps)
    {
        return false;
    }
    aux_eq(
        aux,
        roots,
        n_temps,
        word(insts, earlier, 7),
        word(insts, inst, 7),
    )
}

fn aux_eq(aux: &[u32], roots: &[u32], n_temps: u32, left: u32, right: u32) -> bool {
    let ln = aux_len(left);
    let rn = aux_len(right);
    if ln != rn {
        return false;
    }
    let ls = aux_start(left) as usize;
    let rs = aux_start(right) as usize;
    for k in 0..ln as usize {
        let l = aux.get(ls + k).copied().unwrap_or(0);
        let r = aux.get(rs + k).copied().unwrap_or(0);
        if root_of(roots, l, n_temps) != root_of(roots, r, n_temps) {
            return false;
        }
    }
    true
}

fn live_block(
    insts: &[u32],
    blocks: &[u32],
    aux: &[u32],
    roots: &[u32],
    live_src: &[u32],
    live_dst: &mut [u32],
    n_temps: u32,
    words: usize,
    exit_block: u32,
    result_temp: u32,
    block: u32,
) -> u32 {
    let mut dirty = 0u32;
    let mut live = vec![0u32; 32];
    let stride = words * 2;
    let mut real = false;
    let slots = edge_count(blocks, block);
    for lane in 0..slots {
        let succ = succ_of(blocks, block, lane);
        if succ == NO_BLOCK {
            continue;
        }
        let base = succ as usize * stride;
        if base + words > live_src.len() {
            continue;
        }
        real = true;
        for word in 0..words {
            live[word] |= live_src[base + word];
        }
    }
    if !real && block == exit_block {
        live.fill(0);
        let mut seeded = result_temp;
        if seeded != NO_TEMP && seeded < n_temps {
            seeded = roots[seeded as usize];
        }
        set_bit(&mut live, seeded, n_temps);
    }
    let out_base = block as usize * stride + words;
    for word in 0..words {
        if live[word] != live_src[out_base + word] {
            dirty = dirty.wrapping_add(1);
        }
        live_dst[out_base + word] = live[word];
    }
    let start = blocks[block as usize * 4];
    let count = blocks[block as usize * 4 + 1];
    if count > 0 {
        let mut k = count;
        while k > 0 {
            k -= 1;
            let inst = start + k;
            let op = word(insts, inst, 0);
            if op == OP_NOP {
                continue;
            }
            let dst = word(insts, inst, 1);
            let pure = word(insts, inst, 6) & F_PURE != 0;
            if pure && !test_bit(&live, dst, n_temps) {
                continue;
            }
            clear_bit(&mut live, dst, n_temps);
            add_uses(&mut live, insts, aux, inst, n_temps);
        }
    }
    let in_base = block as usize * stride;
    for word in 0..words {
        if live[word] != live_src[in_base + word] {
            dirty = dirty.wrapping_add(1);
        }
        live_dst[in_base + word] = live[word];
    }
    dirty
}

fn dce_block(
    inst_in: &[u32],
    inst_out: &mut [u32],
    blocks: &[u32],
    aux: &[u32],
    live_src: &[u32],
    n_temps: u32,
    words: usize,
    block: u32,
) -> u32 {
    let mut removed = 0u32;
    let stride = words * 2;
    let mut live = vec![0u32; 32];
    let out_base = block as usize * stride + words;
    for word in 0..words {
        live[word] = live_src[out_base + word];
    }
    let start = blocks[block as usize * 4];
    let count = blocks[block as usize * 4 + 1];
    if count > 0 {
        let mut k = count;
        while k > 0 {
            k -= 1;
            let inst = start + k;
            let op = word(inst_in, inst, 0);
            if op == OP_NOP {
                continue;
            }
            let dst = word(inst_in, inst, 1);
            let pure = word(inst_in, inst, 6) & F_PURE != 0;
            if pure && !test_bit(&live, dst, n_temps) {
                let base = inst as usize * 8;
                inst_out[base] = OP_NOP;
                inst_out[base + 2] = NO_TEMP;
                inst_out[base + 3] = NO_TEMP;
                inst_out[base + 7] = 0;
                removed = removed.wrapping_add(1);
                continue;
            }
            clear_bit(&mut live, dst, n_temps);
            add_uses(&mut live, inst_in, aux, inst, n_temps);
        }
    }
    removed
}

fn test_bit(live: &[u32], temp: u32, n_temps: u32) -> bool {
    if temp == NO_TEMP || temp >= n_temps {
        return false;
    }
    let word = (temp >> 5) as usize;
    let bit = temp & 31;
    live.get(word).copied().unwrap_or(0) & (1u32 << bit) != 0
}

fn set_bit(live: &mut [u32], temp: u32, n_temps: u32) {
    if temp == NO_TEMP || temp >= n_temps {
        return;
    }
    let word = (temp >> 5) as usize;
    let bit = temp & 31;
    if let Some(slot) = live.get_mut(word) {
        *slot |= 1u32 << bit;
    }
}

fn clear_bit(live: &mut [u32], temp: u32, n_temps: u32) {
    if temp == NO_TEMP || temp >= n_temps {
        return;
    }
    let word = (temp >> 5) as usize;
    let bit = temp & 31;
    if let Some(slot) = live.get_mut(word) {
        *slot &= !(1u32 << bit);
    }
}

fn add_uses(live: &mut [u32], insts: &[u32], aux: &[u32], inst: u32, n_temps: u32) {
    set_bit(live, word(insts, inst, 2), n_temps);
    set_bit(live, word(insts, inst, 3), n_temps);
    let packed = word(insts, inst, 7);
    let start = aux_start(packed) as usize;
    let len = aux_len(packed) as usize;
    for k in 0..len {
        if let Some(temp) = aux.get(start + k).copied() {
            set_bit(live, temp, n_temps);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    struct Built {
        insts: Vec<u32>,
        aux: Vec<u32>,
        defs: Vec<u32>,
        blocks: Vec<u32>,
        block_of: Vec<u32>,
        n_temps: u32,
        n_blocks: u32,
        exit_block: u32,
        result_temp: u32,
    }

    struct Builder {
        insts: Vec<u32>,
        aux: Vec<u32>,
        defs: Vec<u32>,
        blocks: Vec<u32>,
        /// Plain edges for each header, in block order. Packed after the headers.
        edges: Vec<Vec<[u32; 4]>>,
        block_of: Vec<u32>,
        n_temps: u32,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                insts: Vec::new(),
                aux: Vec::new(),
                defs: vec![NO_TEMP],
                blocks: Vec::new(),
                edges: Vec::new(),
                block_of: Vec::new(),
                n_temps: 1,
            }
        }

        fn fresh(&mut self) -> u32 {
            let temp = self.n_temps;
            self.n_temps += 1;
            self.defs.push(NO_TEMP);
            temp
        }

        fn emit(
            &mut self,
            block: u32,
            op: u32,
            dst: u32,
            a: u32,
            b: u32,
            lo: u32,
            hi: u32,
            flags: u32,
            extra: &[u32],
        ) {
            let start = self.aux.len() as u32;
            self.aux.extend_from_slice(extra);
            let packed = start | ((extra.len() as u32) << 20);
            let inst = (self.insts.len() / 8) as u32;
            self.insts
                .extend_from_slice(&[op, dst, a, b, lo, hi, flags, packed]);
            self.block_of.push(block);
            if dst != NO_TEMP {
                self.defs[dst as usize] = inst;
            }
        }

        fn finish_block(&mut self, start: u32, succ0: u32, succ1: u32) {
            let count = (self.insts.len() / 8) as u32 - start;
            self.blocks.extend_from_slice(&[start, count, 0, 0]);
            let mut row = Vec::new();
            if succ0 != NO_BLOCK {
                row.push([succ0, 0, 0, 0]);
            }
            if succ1 != NO_BLOCK {
                row.push([succ1, 0, 0, 0]);
            }
            self.edges.push(row);
        }

        /// Headers stay at `block * 4`. Each edge is `[succ, kind, lo, hi]`.
        fn pack(&self) -> (Vec<u32>, u32) {
            let n = self.edges.len();
            let mut blocks = self.blocks.clone();
            let mut pool = Vec::new();
            for (block, row) in self.edges.iter().enumerate() {
                let at = (n * 4 + pool.len()) as u32;
                blocks[block * 4 + 2] = if row.is_empty() { 0 } else { at };
                blocks[block * 4 + 3] = row.len() as u32;
                for edge in row {
                    pool.extend_from_slice(edge);
                }
            }
            blocks.extend(pool);
            (blocks, n as u32)
        }
    }

    /// Entry holds a parameter, a dominating `x + 1`, an `x + 0` for the
    /// peephole, and a dead `2 + 3` for constant folding. Each diamond is a
    /// branch, two copies of `x + 1`, and a phi. Even diamonds branch on
    /// true. Odd diamonds branch on the parameter.
    fn diamond_cfg(diamonds: u32) -> Built {
        let mut b = Builder::new();
        let param = 0u32;
        let one = b.fresh();
        let truth = b.fresh();
        let base_add = b.fresh();
        let zero = b.fresh();
        let plus_zero = b.fresh();
        let two = b.fresh();
        let three = b.fresh();
        let sum = b.fresh();
        let mut arms = Vec::with_capacity(diamonds as usize);
        for _ in 0..diamonds {
            arms.push((b.fresh(), b.fresh(), b.fresh()));
        }

        let entry = b.insts.len() / 8;
        b.emit(0, OP_CINT, one, NO_TEMP, NO_TEMP, 1, 0, PURE, &[]);
        b.emit(0, OP_BOOL, truth, NO_TEMP, NO_TEMP, 1, 0, PURE, &[]);
        b.emit(0, OP_ADD, base_add, param, one, 0, 0, F_CSE, &[]);
        b.emit(0, OP_CINT, zero, NO_TEMP, NO_TEMP, 0, 0, PURE, &[]);
        b.emit(0, OP_ADD, plus_zero, param, zero, 0, 0, F_CSE, &[]);
        b.emit(0, OP_CINT, two, NO_TEMP, NO_TEMP, 2, 0, PURE, &[]);
        b.emit(0, OP_CINT, three, NO_TEMP, NO_TEMP, 3, 0, PURE, &[]);
        b.emit(0, OP_ADD, sum, two, three, 0, 0, F_CSE, &[]);
        let first_cond = if diamonds == 0 { NO_BLOCK } else { 1 };
        b.finish_block(entry as u32, first_cond, NO_BLOCK);

        for i in 0..diamonds {
            let cond = 1 + i * 4;
            let then_b = cond + 1;
            let else_b = cond + 2;
            let join = cond + 3;
            let next = if i + 1 == diamonds {
                NO_BLOCK
            } else {
                cond + 4
            };
            let (then_t, else_t, phi_t) = arms[i as usize];
            let cond_temp = if i % 2 == 0 { truth } else { param };
            let start = (b.insts.len() / 8) as u32;
            b.emit(cond, OP_BRANCH, NO_TEMP, cond_temp, NO_TEMP, 0, 0, 0, &[]);
            b.finish_block(start, then_b, else_b);
            let start = (b.insts.len() / 8) as u32;
            b.emit(then_b, OP_ADD, then_t, param, one, 0, 0, F_CSE, &[]);
            b.finish_block(start, join, NO_BLOCK);
            let start = (b.insts.len() / 8) as u32;
            b.emit(else_b, OP_ADD, else_t, param, one, 0, 0, F_CSE, &[]);
            b.finish_block(start, join, NO_BLOCK);
            let start = (b.insts.len() / 8) as u32;
            b.emit(
                join,
                OP_PHI,
                phi_t,
                NO_TEMP,
                NO_TEMP,
                0,
                0,
                PURE,
                &[then_t, else_t],
            );
            b.finish_block(start, next, NO_BLOCK);
        }

        let exit_block = if diamonds == 0 { 0 } else { diamonds * 4 };
        let result_temp = if diamonds == 0 {
            base_add
        } else {
            arms[(diamonds - 1) as usize].2
        };
        let (blocks, n_blocks) = b.pack();
        Built {
            insts: b.insts,
            aux: b.aux,
            defs: b.defs,
            blocks,
            block_of: b.block_of,
            n_temps: b.n_temps,
            n_blocks,
            exit_block,
            result_temp,
        }
    }

    fn solve(built: &Built, kind: &str) -> std::result::Result<CfgGpu, String> {
        match kind {
            "dense" => optimize_cfg_cpu(
                &built.insts,
                &built.aux,
                &built.defs,
                &built.blocks,
                &built.block_of,
                built.n_temps,
                built.n_blocks,
                built.exit_block,
                built.result_temp,
                NO_TEMP,
                NO_TEMP,
            ),
            "classic" => classic::optimize_cfg_classic(
                &built.insts,
                &built.aux,
                &built.defs,
                &built.blocks,
                &built.block_of,
                built.n_temps,
                built.n_blocks,
                built.exit_block,
                built.result_temp,
                NO_TEMP,
                NO_TEMP,
            ),
            "gpu" => crate::gpu::optimize_cfg(
                &built.insts,
                &built.aux,
                &built.defs,
                &built.blocks,
                &built.block_of,
                built.n_temps,
                built.n_blocks,
                built.exit_block,
                built.result_temp,
                NO_TEMP,
                NO_TEMP,
            ),
            _ => Err(kind.into()),
        }
    }

    fn assert_same(tag: &str, left: &CfgGpu, right: &CfgGpu) {
        assert_eq!(left.folded, right.folded, "{tag} folded");
        assert_eq!(left.cse, right.cse, "{tag} cse");
        assert_eq!(left.dce, right.dce, "{tag} dce");
        assert_eq!(left.insts, right.insts, "{tag} insts");
        assert_eq!(left.aux, right.aux, "{tag} aux");
        assert_eq!(left.roots, right.roots, "{tag} roots");
        assert_eq!(left.packed, right.packed, "{tag} packed");
    }

    fn succ_cfg(edges: &[(u32, u32)]) -> Vec<u32> {
        let n = edges.len();
        let mut blocks = vec![0u32; n * 4];
        let mut pool = Vec::new();
        for (block, &(succ0, succ1)) in edges.iter().enumerate() {
            let mut row = Vec::new();
            if succ0 != NO_BLOCK {
                row.push(succ0);
            }
            if succ1 != NO_BLOCK {
                row.push(succ1);
            }
            let at = (n * 4 + pool.len()) as u32;
            blocks[block * 4 + 2] = if row.is_empty() { 0 } else { at };
            blocks[block * 4 + 3] = row.len() as u32;
            for succ in row {
                pool.extend_from_slice(&[succ, 0, 0, 0]);
            }
        }
        blocks.extend(pool);
        blocks
    }

    #[test]
    fn classic_dominators_match_the_bitset_solver() {
        let samples = [
            vec![(NO_BLOCK, NO_BLOCK)],
            vec![
                (1, NO_BLOCK),
                (2, 3),
                (4, NO_BLOCK),
                (4, NO_BLOCK),
                (NO_BLOCK, NO_BLOCK),
            ],
            vec![
                (1, NO_BLOCK),
                (2, 3),
                (4, NO_BLOCK),
                (4, NO_BLOCK),
                (NO_BLOCK, NO_BLOCK),
                (NO_BLOCK, NO_BLOCK),
            ],
            (0..32)
                .map(|block| {
                    if block + 1 == 32 {
                        (NO_BLOCK, NO_BLOCK)
                    } else {
                        (block + 1, NO_BLOCK)
                    }
                })
                .collect::<Vec<_>>(),
        ];
        for edges in samples {
            let blocks = succ_cfg(&edges);
            let n_blocks = edges.len() as u32;
            let dense = dominators(&blocks, n_blocks).unwrap();
            let classic = classic::dominators_classic(&blocks, n_blocks).unwrap();
            assert_eq!(dense, classic, "dominators for {n_blocks} blocks");
        }
    }

    #[test]
    fn classic_matches_dense_and_gpu_on_diamonds() {
        for diamonds in [1, 4, 12, 48] {
            let built = diamond_cfg(diamonds);
            let dense = solve(&built, "dense").unwrap();
            let classic = solve(&built, "classic").unwrap();
            assert!(dense.folded >= 1, "peephole folded x + 0");
            assert!(dense.cse >= 1, "shared adds were eliminated");
            assert!(dense.dce >= 1, "dead 2 + 3 was removed");
            assert_same(&format!("classic diamonds={diamonds}"), &dense, &classic);
            match solve(&built, "gpu") {
                Ok(gpu) => assert_same(&format!("gpu diamonds={diamonds}"), &dense, &gpu),
                Err(err) if err.contains("no Vulkan") => {}
                Err(err) => panic!("gpu optimizer failed: {err}"),
            }
        }
    }

    #[test]
    fn classic_speed_against_dense_and_gpu() {
        let (sizes, reps): (&[u32], usize) = if cfg!(debug_assertions) {
            (&[8], 1)
        } else {
            (&[16, 48, 96], 5)
        };
        eprintln!("optimizer median microseconds after one warmup, {reps} reps");
        let _ = std::io::Write::flush(&mut std::io::stderr());
        for &diamonds in sizes {
            let built = diamond_cfg(diamonds);
            let n_inst = (built.insts.len() / 8) as u32;
            let n_blocks = built.n_blocks;
            let dense = solve(&built, "dense").unwrap();
            let classic = solve(&built, "classic").unwrap();
            assert_same(
                &format!("speed classic diamonds={diamonds}"),
                &dense,
                &classic,
            );
            let gpu = match solve(&built, "gpu") {
                Ok(gpu) => {
                    assert_same(&format!("speed gpu diamonds={diamonds}"), &dense, &gpu);
                    Some(())
                }
                Err(err) if err.contains("no Vulkan") => None,
                Err(err) => panic!("gpu optimizer failed: {err}"),
            };
            let classic_us = median_us(reps, || {
                solve(&built, "classic").unwrap();
            });
            let dense_us = median_us(reps, || {
                solve(&built, "dense").unwrap();
            });
            let gpu_us = gpu.map(|_| {
                median_us(reps, || {
                    solve(&built, "gpu").unwrap();
                })
            });
            eprintln!(
                "diamonds={diamonds} blocks={n_blocks} temps={} insts={n_inst} classic={classic_us} dense={dense_us} gpu={}",
                built.n_temps,
                gpu_us
                    .map(|us| us.to_string())
                    .unwrap_or_else(|| "unavailable".into())
            );
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
    }

    /// Balanced binary CFG. Identical adds live only in the leaves, so no
    /// earlier add dominates the next and every value-number lookup walks
    /// the whole bucket.
    fn leaf_add_cfg(leaves: u32) -> Built {
        let internals = leaves.saturating_sub(1);
        let n_blocks = internals + leaves;
        let mut b = Builder::new();
        let param = 0u32;
        let one = b.fresh();
        let mut leaf_temps = Vec::with_capacity(leaves as usize);
        for _ in 0..leaves {
            leaf_temps.push(b.fresh());
        }
        let start = (b.insts.len() / 8) as u32;
        b.emit(0, OP_CINT, one, NO_TEMP, NO_TEMP, 1, 0, PURE, &[]);
        b.finish_block(start, child(0, n_blocks), child2(0, n_blocks));
        for block in 1..internals {
            let start = (b.insts.len() / 8) as u32;
            b.finish_block(start, child(block, n_blocks), child2(block, n_blocks));
        }
        for (index, block) in (internals..n_blocks).enumerate() {
            let start = (b.insts.len() / 8) as u32;
            b.emit(
                block,
                OP_ADD,
                leaf_temps[index],
                param,
                one,
                0,
                0,
                F_CSE,
                &[],
            );
            b.finish_block(start, NO_BLOCK, NO_BLOCK);
        }
        let (blocks, n_blocks) = b.pack();
        Built {
            insts: b.insts,
            aux: b.aux,
            defs: b.defs,
            blocks,
            block_of: b.block_of,
            n_temps: b.n_temps,
            n_blocks,
            exit_block: internals,
            result_temp: leaf_temps[0],
        }
    }

    fn child(block: u32, n_blocks: u32) -> u32 {
        let next = block * 2 + 1;
        if next < n_blocks { next } else { NO_BLOCK }
    }

    fn child2(block: u32, n_blocks: u32) -> u32 {
        let next = block * 2 + 2;
        if next < n_blocks { next } else { NO_BLOCK }
    }

    /// `1 + x` is stored with the larger temporary first. Ordering add and mul
    /// operands makes it the same value as `x + 1`. `x - x` folds to zero.
    fn commute_cfg() -> Built {
        let mut b = Builder::new();
        let param = 0u32;
        let one = b.fresh();
        let sum_lo = b.fresh();
        let sum_hi = b.fresh();
        let diff = b.fresh();
        let start = (b.insts.len() / 8) as u32;
        b.emit(0, OP_CINT, one, NO_TEMP, NO_TEMP, 1, 0, PURE, &[]);
        b.emit(0, OP_ADD, sum_lo, param, one, 0, 0, F_CSE, &[]);
        b.emit(0, OP_ADD, sum_hi, one, param, 0, 0, F_CSE, &[]);
        b.emit(0, OP_SUB, diff, param, param, 0, 0, F_CSE, &[]);
        b.finish_block(start, NO_BLOCK, NO_BLOCK);
        let (blocks, n_blocks) = b.pack();
        Built {
            insts: b.insts,
            aux: b.aux,
            defs: b.defs,
            blocks,
            block_of: b.block_of,
            n_temps: b.n_temps,
            n_blocks,
            exit_block: 0,
            result_temp: sum_hi,
        }
    }

    #[test]
    fn commutative_adds_and_self_sub_fold() {
        let built = commute_cfg();
        let dense = solve(&built, "dense").unwrap();
        let classic = solve(&built, "classic").unwrap();
        assert!(dense.folded >= 2, "ordered 1 + x and folded x - x");
        assert!(dense.cse >= 1, "x + 1 and 1 + x share a value");
        assert!(dense.dce >= 1, "dead zero was removed");
        assert_eq!(
            dense.roots[3], 2,
            "the swapped add roots at the earlier add"
        );
        assert_same("commute classic", &dense, &classic);
        match solve(&built, "gpu") {
            Ok(gpu) => assert_same("commute gpu", &dense, &gpu),
            Err(err) if err.contains("no Vulkan") => {}
            Err(err) => panic!("gpu optimizer failed: {err}"),
        }
    }

    /// Block ids at and above 128 used to keep the initial all-ones dominator
    /// row, so these leaves were value-numbered together on the GPU only.
    #[test]
    fn sibling_leaves_agree_across_solvers() {
        for leaves in [2, 65, 96, 128] {
            let built = leaf_add_cfg(leaves);
            let dense = solve(&built, "dense").unwrap();
            let classic = solve(&built, "classic").unwrap();
            assert_same(
                &format!("sibling classic leaves={leaves}"),
                &dense,
                &classic,
            );
            assert_eq!(dense.cse, 0, "sibling adds do not dominate each other");
            match solve(&built, "gpu") {
                Ok(gpu) => assert_same(&format!("sibling gpu leaves={leaves}"), &dense, &gpu),
                Err(err) if err.contains("no Vulkan") => {}
                Err(err) => panic!("gpu optimizer failed: {err}"),
            }
        }
    }

    fn median_us(reps: usize, mut run: impl FnMut()) -> u128 {
        run();
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let start = Instant::now();
            run();
            samples.push(start.elapsed().as_micros());
        }
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}
