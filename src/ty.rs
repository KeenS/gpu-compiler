//! Flat type pool and first-order unification.
//!
//! Every type is a node. A node is either a variable or a constructor
//! (`int`, `list`, `->`, a tuple, a datatype, ...) with child node ids.
//! Inference emits equations between nodes. Solving the system is ordinary
//! first-order unification: union the two sides, and when both are
//! constructors, decompose them into equations on their children.
//!
//! The CPU solver below is the reference. The GPU solver in `gpu.rs` runs the
//! same rules as a bulk-synchronous union-find: each round links current
//! roots in parallel, compresses paths, then decomposes constructor pairs.

use std::collections::HashSet;

use crate::error::Span;

pub const KIND_VAR: u32 = 0;
pub const KIND_INT: u32 = 1;
pub const KIND_BOOL: u32 = 2;
pub const KIND_REAL: u32 = 3;
pub const KIND_STRING: u32 = 4;
pub const KIND_CHAR: u32 = 5;
pub const KIND_UNIT: u32 = 6;
pub const KIND_ARROW: u32 = 7;
pub const KIND_TUPLE: u32 = 8;
pub const KIND_LIST: u32 = 9;
pub const KIND_NAMED: u32 = 10;

pub const NO_DESC: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: u32,
    pub extra: u32,
    pub child_start: u32,
    pub child_count: u32,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Equation {
    pub lhs: u32,
    pub rhs: u32,
    pub span: Span,
}

#[derive(Clone, Debug, Default)]
pub struct Pool {
    pub nodes: Vec<Node>,
    pub children: Vec<u32>,
    pub eqs: Vec<Equation>,
}

impl Pool {
    pub fn var(&mut self, span: Span) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            kind: KIND_VAR,
            extra: 0,
            child_start: 0,
            child_count: 0,
            span,
        });
        id
    }

    pub fn ctor(&mut self, kind: u32, extra: u32, kids: &[u32], span: Span) -> u32 {
        let child_start = self.children.len() as u32;
        self.children.extend_from_slice(kids);
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            kind,
            extra,
            child_start,
            child_count: kids.len() as u32,
            span,
        });
        id
    }

    pub fn arrow(&mut self, dom: u32, cod: u32, span: Span) -> u32 {
        self.ctor(KIND_ARROW, 0, &[dom, cod], span)
    }

    pub fn tuple(&mut self, elems: &[u32], span: Span) -> u32 {
        self.ctor(KIND_TUPLE, elems.len() as u32, elems, span)
    }

    pub fn list(&mut self, elem: u32, span: Span) -> u32 {
        self.ctor(KIND_LIST, 0, &[elem], span)
    }

    pub fn eq(&mut self, lhs: u32, rhs: u32, span: Span) {
        self.eqs.push(Equation { lhs, rhs, span });
    }

    pub fn children_of(&self, id: u32) -> &[u32] {
        let n = &self.nodes[id as usize];
        let s = n.child_start as usize;
        let e = s + n.child_count as usize;
        &self.children[s..e]
    }
}

#[derive(Clone, Debug)]
pub struct Subst {
    pub parent: Vec<u32>,
    /// Representative constructor node of each class, or [`NO_DESC`].
    pub desc: Vec<u32>,
}

#[derive(Clone, Debug)]
pub enum UnifyFail {
    Mismatch { left: u32, right: u32, span: Span },
    Occurs { span: Span },
}

impl Subst {
    pub fn find(&self, node: u32) -> u32 {
        if self.parent.is_empty() || node as usize >= self.parent.len() {
            return node;
        }
        let mut x = node;
        let limit = self.parent.len() + 1;
        for _ in 0..limit {
            let p = self.parent[x as usize];
            if p == x {
                return x;
            }
            x = p;
        }
        x
    }

    pub fn descriptor(&self, pool: &Pool, root: u32) -> Option<u32> {
        if root as usize >= self.desc.len() {
            let kind = pool
                .nodes
                .get(root as usize)
                .map(|n| n.kind)
                .unwrap_or(KIND_VAR);
            return (kind != KIND_VAR).then_some(root);
        }
        let d = self.desc[root as usize];
        if d != NO_DESC {
            return Some(d);
        }
        let kind = pool.nodes[root as usize].kind;
        (kind != KIND_VAR).then_some(root)
    }
}

/// Iterative unification. Representative of a class is its minimum node id,
/// matching the GPU solver's linking rule closely enough that both accept the
/// same systems. Occurs-check is left to [`zonk`].
pub fn unify_cpu(pool: &Pool) -> Result<Subst, UnifyFail> {
    let n = pool.nodes.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut desc = vec![NO_DESC; n];
    let mut queue: Vec<(u32, u32, Span)> =
        pool.eqs.iter().map(|e| (e.lhs, e.rhs, e.span)).collect();
    while let Some((a0, b0, span)) = queue.pop() {
        let mut a = find_mut(&mut parent, a0);
        let mut b = find_mut(&mut parent, b0);
        if a == b {
            continue;
        }
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        let da = desc_of(pool, &desc, a);
        let db = desc_of(pool, &desc, b);
        parent[b as usize] = a;
        match (da, db) {
            (None, None) => {}
            (Some(d), None) | (None, Some(d)) => desc[a as usize] = d,
            (Some(d1), Some(d2)) => {
                let n1 = &pool.nodes[d1 as usize];
                let n2 = &pool.nodes[d2 as usize];
                if n1.kind != n2.kind || n1.extra != n2.extra || n1.child_count != n2.child_count {
                    return Err(UnifyFail::Mismatch {
                        left: d1,
                        right: d2,
                        span,
                    });
                }
                desc[a as usize] = d1;
                let c1 = n1.child_start;
                let c2 = n2.child_start;
                for k in 0..n1.child_count {
                    queue.push((
                        pool.children[(c1 + k) as usize],
                        pool.children[(c2 + k) as usize],
                        span,
                    ));
                }
            }
        }
    }
    for i in 0..n {
        find_mut(&mut parent, i as u32);
    }
    Ok(Subst { parent, desc })
}

fn desc_of(pool: &Pool, desc: &[u32], root: u32) -> Option<u32> {
    let d = desc[root as usize];
    if d != NO_DESC {
        return Some(d);
    }
    (pool.nodes[root as usize].kind != KIND_VAR).then_some(root)
}

fn find_mut(parent: &mut [u32], mut i: u32) -> u32 {
    let mut root = i;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[i as usize] != root {
        let next = parent[i as usize];
        parent[i as usize] = root;
        i = next;
    }
    root
}

#[derive(Clone, Debug, PartialEq)]
pub enum ZType {
    Var(u32),
    Int,
    Bool,
    Real,
    String,
    Char,
    Unit,
    Arrow(Box<ZType>, Box<ZType>),
    Tuple(Vec<ZType>),
    List(Box<ZType>),
    Named(u32, Vec<ZType>),
}

pub fn zonk(pool: &Pool, subst: &Subst, node: u32) -> Result<ZType, UnifyFail> {
    let mut stack = HashSet::new();
    let mut memo = vec![None; pool.nodes.len()];
    zonk_inner(pool, subst, node, &mut stack, &mut memo)
}

fn zonk_inner(
    pool: &Pool,
    subst: &Subst,
    node: u32,
    stack: &mut HashSet<u32>,
    memo: &mut Vec<Option<ZType>>,
) -> Result<ZType, UnifyFail> {
    let root = subst.find(node);
    if let Some(done) = memo.get(root as usize).and_then(|s| s.clone()) {
        return Ok(done);
    }
    if !stack.insert(root) {
        let span = pool
            .nodes
            .get(root as usize)
            .map(|n| n.span)
            .unwrap_or(Span::EMPTY);
        return Err(UnifyFail::Occurs { span });
    }
    let built = if let Some(d) = subst.descriptor(pool, root) {
        let n = &pool.nodes[d as usize];
        let kids: Result<Vec<ZType>, _> = pool
            .children_of(d)
            .iter()
            .map(|c| zonk_inner(pool, subst, *c, stack, memo))
            .collect();
        let kids = kids?;
        match n.kind {
            KIND_INT => ZType::Int,
            KIND_BOOL => ZType::Bool,
            KIND_REAL => ZType::Real,
            KIND_STRING => ZType::String,
            KIND_CHAR => ZType::Char,
            KIND_UNIT => ZType::Unit,
            KIND_ARROW => ZType::Arrow(Box::new(kids[0].clone()), Box::new(kids[1].clone())),
            KIND_TUPLE => ZType::Tuple(kids),
            KIND_LIST => ZType::List(Box::new(kids[0].clone())),
            KIND_NAMED => ZType::Named(n.extra, kids),
            _ => ZType::Var(root),
        }
    } else {
        ZType::Var(root)
    };
    stack.remove(&root);
    if (root as usize) < memo.len() {
        memo[root as usize] = Some(built.clone());
    }
    Ok(built)
}

/// Semantic type stored in a scheme. `Bound` is quantified. `Open` is a pool
/// node that may still be refined by later equations (a monomorphic variable
/// from an outer scope, or a type that escaped the value restriction).
#[derive(Clone, Debug)]
pub struct Scheme {
    pub quant: Vec<Quant>,
    pub body: SType,
}

#[derive(Clone, Debug)]
pub struct Quant {
    pub id: u32,
    pub eq: bool,
}

#[derive(Clone, Debug)]
pub enum SType {
    Bound(u32),
    Open(u32),
    Int,
    Bool,
    Real,
    String,
    Char,
    Unit,
    Arrow(Box<SType>, Box<SType>),
    Tuple(Vec<SType>),
    List(Box<SType>),
    Named(u32, Vec<SType>),
}

impl Scheme {
    pub fn mono_open(node: u32) -> Self {
        Self {
            quant: Vec::new(),
            body: SType::Open(node),
        }
    }
}

pub fn kind_name(kind: u32, extra: u32, tycons: &[String]) -> String {
    match kind {
        KIND_VAR => "a type variable".into(),
        KIND_INT => "int".into(),
        KIND_BOOL => "bool".into(),
        KIND_REAL => "real".into(),
        KIND_STRING => "string".into(),
        KIND_CHAR => "char".into(),
        KIND_UNIT => "unit".into(),
        KIND_ARROW => "a function type".into(),
        KIND_TUPLE => format!("a tuple of {extra}"),
        KIND_LIST => "a list".into(),
        KIND_NAMED => tycons
            .get(extra as usize)
            .cloned()
            .unwrap_or_else(|| "a datatype".into()),
        _ => "a type".into(),
    }
}

/// Print a zonked type. `var_name` assigns `'a`, `'b`, ... in first-seen order.
pub fn format_ztype(ty: &ZType, eq: &dyn Fn(u32) -> bool, tycons: &[String]) -> String {
    let mut names = Vec::<(u32, String)>::new();
    fn name_of(names: &mut Vec<(u32, String)>, id: u32, eq: bool) -> String {
        if let Some((_, n)) = names.iter().find(|(i, _)| *i == id) {
            return n.clone();
        }
        let n = tyvar_name(names.len(), eq);
        names.push((id, n.clone()));
        n
    }
    fn go(
        ty: &ZType,
        ctx: u8,
        names: &mut Vec<(u32, String)>,
        eq: &dyn Fn(u32) -> bool,
        tycons: &[String],
    ) -> String {
        match ty {
            ZType::Var(id) => name_of(names, *id, eq(*id)),
            ZType::Int => "int".into(),
            ZType::Bool => "bool".into(),
            ZType::Real => "real".into(),
            ZType::String => "string".into(),
            ZType::Char => "char".into(),
            ZType::Unit => "unit".into(),
            ZType::Arrow(a, b) => parens(
                ctx > 1,
                format!(
                    "{} -> {}",
                    go(a, 2, names, eq, tycons),
                    go(b, 1, names, eq, tycons)
                ),
            ),
            ZType::Tuple(xs) => parens(
                ctx > 2,
                xs.iter()
                    .map(|t| go(t, 3, names, eq, tycons))
                    .collect::<Vec<_>>()
                    .join(" * "),
            ),
            ZType::List(t) => parens(ctx > 3, format!("{} list", go(t, 3, names, eq, tycons))),
            ZType::Named(id, args) => {
                let name = tycons.get(*id as usize).map(|s| s.as_str()).unwrap_or("t");
                if args.is_empty() {
                    name.into()
                } else if args.len() == 1 {
                    parens(
                        ctx > 3,
                        format!("{} {name}", go(&args[0], 3, names, eq, tycons)),
                    )
                } else {
                    let inner = args
                        .iter()
                        .map(|t| go(t, 0, names, eq, tycons))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("({inner}) {name}")
                }
            }
        }
    }
    go(ty, 0, &mut names, eq, tycons)
}

pub fn tyvar_name(index: usize, eq: bool) -> String {
    let ticks = if eq { "''" } else { "'" };
    let letter = (b'a' + (index % 26) as u8) as char;
    if index < 26 {
        format!("{ticks}{letter}")
    } else {
        format!("{ticks}{letter}{}", index / 26)
    }
}

fn parens(wrap: bool, s: String) -> String {
    if wrap { format!("({s})") } else { s }
}
