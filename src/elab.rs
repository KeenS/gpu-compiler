//! Hindley–Milner elaboration for the Standard ML core subset.
//!
//! Each `val` / `fun` binding group becomes one simultaneous system of type
//! equations. Nested `let` groups are solved first (unification is monotonic),
//! then generalized under the value restriction. The solver is either the CPU
//! reference or the GPU union-find.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::ast::*;
use crate::error::{Error, Result, Span};
use crate::gpu;
use crate::ty::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct Stats {
    pub backend: String,
    pub solves: u32,
    pub rounds: u32,
    pub nodes: u32,
    pub equations: u32,
    pub unify_us: u128,
}

#[derive(Clone, Debug)]
pub struct Binding {
    pub name: String,
    pub ty: String,
    pub span: Span,
}

#[derive(Clone)]
enum EnvEntry {
    Scheme(Scheme),
    /// `a * a -> a` with `a` in {int, real}, default int. Used for `+`, `-`, `*`.
    Num,
    /// `a -> a`, same class as [`EnvEntry::Num`]. Used for `~`.
    Neg,
    /// `a * a -> bool` with `a` in {int, real, char, string}, default int.
    Order,
    /// `''a * ''a -> bool`.
    Eq,
}

#[derive(Clone, Copy)]
enum Class {
    Num,
    Neg,
    Order,
}

struct Overload {
    node: u32,
    class: Class,
    span: Span,
    defaulted: bool,
}

struct EqUse {
    node: u32,
    span: Span,
}

enum TypeEntry {
    Prim(u32),
    List,
    TyCon {
        id: u32,
        arity: usize,
        admits_eq: bool,
    },
    Syn {
        params: Vec<String>,
        body: Ty,
    },
}

struct TyConInfo {
    admits_eq: bool,
}

pub struct Elaborator {
    backend: Backend,
    pool: Pool,
    subst: Subst,
    env: Vec<HashMap<String, EnvEntry>>,
    ctors: HashMap<String, Scheme>,
    types: HashMap<String, TypeEntry>,
    tycon_names: Vec<String>,
    tycon_info: Vec<TyConInfo>,
    overloads: Vec<Overload>,
    eq_uses: Vec<EqUse>,
    eq_nodes: HashSet<u32>,
    explicit: HashMap<String, u32>,
    bases: HashMap<u32, u32>,
    stats: Stats,
}

impl Elaborator {
    fn new(backend: Backend) -> Self {
        let mut el = Self {
            backend,
            pool: Pool::default(),
            subst: Subst {
                parent: Vec::new(),
                desc: Vec::new(),
            },
            env: vec![HashMap::new()],
            ctors: HashMap::new(),
            types: HashMap::new(),
            tycon_names: Vec::new(),
            tycon_info: Vec::new(),
            overloads: Vec::new(),
            eq_uses: Vec::new(),
            eq_nodes: HashSet::new(),
            explicit: HashMap::new(),
            bases: HashMap::new(),
            stats: Stats {
                backend: match backend {
                    Backend::Cpu => "cpu".into(),
                    Backend::Gpu => "gpu".into(),
                },
                solves: 0,
                rounds: 0,
                nodes: 0,
                equations: 0,
                unify_us: 0,
            },
        };
        el.install_basis();
        el
    }

    fn install_basis(&mut self) {
        for (name, kind) in [
            ("int", KIND_INT),
            ("bool", KIND_BOOL),
            ("real", KIND_REAL),
            ("string", KIND_STRING),
            ("char", KIND_CHAR),
            ("unit", KIND_UNIT),
        ] {
            self.types.insert(name.into(), TypeEntry::Prim(kind));
        }
        self.types.insert("list".into(), TypeEntry::List);

        let a = || SType::Bound(0);
        let list_a = || SType::List(Box::new(a()));
        let pair = |x: SType, y: SType| SType::Tuple(vec![x, y]);
        let arrow = |d, c| SType::Arrow(Box::new(d), Box::new(c));
        let forall1 = |body| Scheme {
            quant: vec![Quant { id: 0, eq: false }],
            body,
        };

        let mut val = HashMap::new();
        let mut ctor = HashMap::new();
        let add = |val: &mut HashMap<_, _>,
                   ctor: &mut HashMap<_, _>,
                   name: &str,
                   scheme: Scheme,
                   is_ctor: bool| {
            if is_ctor {
                ctor.insert(name.into(), scheme.clone());
            }
            val.insert(name.into(), EnvEntry::Scheme(scheme));
        };

        add(
            &mut val,
            &mut ctor,
            "true",
            Scheme {
                quant: vec![],
                body: SType::Bool,
            },
            true,
        );
        add(
            &mut val,
            &mut ctor,
            "false",
            Scheme {
                quant: vec![],
                body: SType::Bool,
            },
            true,
        );
        add(&mut val, &mut ctor, "nil", forall1(list_a()), true);
        add(
            &mut val,
            &mut ctor,
            "::",
            forall1(arrow(pair(a(), list_a()), list_a())),
            true,
        );
        add(
            &mut val,
            &mut ctor,
            "@",
            forall1(arrow(pair(list_a(), list_a()), list_a())),
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "hd",
            forall1(arrow(list_a(), a())),
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "tl",
            forall1(arrow(list_a(), list_a())),
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "null",
            forall1(arrow(list_a(), SType::Bool)),
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "not",
            Scheme {
                quant: vec![],
                body: arrow(SType::Bool, SType::Bool),
            },
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "print",
            Scheme {
                quant: vec![],
                body: arrow(SType::String, SType::Unit),
            },
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "size",
            Scheme {
                quant: vec![],
                body: arrow(SType::String, SType::Int),
            },
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "chr",
            Scheme {
                quant: vec![],
                body: arrow(SType::Int, SType::Char),
            },
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "ord",
            Scheme {
                quant: vec![],
                body: arrow(SType::Char, SType::Int),
            },
            false,
        );
        let int_binop = Scheme {
            quant: vec![],
            body: arrow(pair(SType::Int, SType::Int), SType::Int),
        };
        add(&mut val, &mut ctor, "div", int_binop.clone(), false);
        add(&mut val, &mut ctor, "mod", int_binop, false);
        add(
            &mut val,
            &mut ctor,
            "/",
            Scheme {
                quant: vec![],
                body: arrow(pair(SType::Real, SType::Real), SType::Real),
            },
            false,
        );
        add(
            &mut val,
            &mut ctor,
            "^",
            Scheme {
                quant: vec![],
                body: arrow(pair(SType::String, SType::String), SType::String),
            },
            false,
        );

        for name in ["+", "-", "*"] {
            val.insert(name.into(), EnvEntry::Num);
        }
        val.insert("~".into(), EnvEntry::Neg);
        for name in ["<", ">", "<=", ">="] {
            val.insert(name.into(), EnvEntry::Order);
        }
        val.insert("=".into(), EnvEntry::Eq);
        val.insert("<>".into(), EnvEntry::Eq);

        self.env[0] = val;
        self.ctors = ctor;
    }

    pub fn elaborate(program: &Program, backend: Backend) -> Result<(Vec<Binding>, Stats)> {
        if backend == Backend::Gpu {
            // Fail before typechecking if the discrete GPU cannot be opened.
            gpu::adapter_name().map_err(|e| Error::new(Span::EMPTY, e))?;
        }
        let mut el = Elaborator::new(backend);
        let mut pending: Vec<(String, Scheme, Span)> = Vec::new();
        for item in &program.items {
            match item {
                Item::Decl(d) => pending.extend(el.elab_decl(d)?),
                Item::Expr(e) => {
                    let saved = std::mem::take(&mut el.explicit);
                    let ty = el.infer(e)?;
                    el.solve_now()?;
                    let scheme = el.generalize(ty, false)?;
                    pending.push(("it".into(), scheme, e.span));
                    el.explicit = saved;
                }
            }
        }
        el.stats.nodes = el.pool.nodes.len() as u32;
        el.stats.equations = el.pool.eqs.len() as u32;
        let mut bindings = Vec::new();
        for (name, scheme, span) in pending {
            let ty = el.format_scheme(&scheme)?;
            bindings.push(Binding { name, ty, span });
        }
        Ok((bindings, el.stats))
    }
}

impl Elaborator {
    fn elab_decl(&mut self, decl: &Decl) -> Result<Vec<(String, Scheme, Span)>> {
        match &decl.node {
            DeclNode::Val { rec_, binds } => self.elab_val(*rec_, binds),
            DeclNode::Fun { binds } => self.elab_fun(binds),
            DeclNode::Type { binds } => {
                self.elab_type(binds)?;
                Ok(Vec::new())
            }
            DeclNode::Datatype { binds } => {
                self.elab_datatype(binds)?;
                Ok(Vec::new())
            }
            DeclNode::Fixity { .. } => Ok(Vec::new()),
        }
    }

    fn elab_type(&mut self, binds: &[TypeBind]) -> Result<()> {
        for b in binds {
            let allowed: HashSet<String> = b.tyvars.iter().map(|v| v.name.clone()).collect();
            if allowed.len() != b.tyvars.len() {
                return Err(Error::new(b.span, "duplicate type parameter"));
            }
            self.check_bound_tyvars(&b.ty, &allowed)?;
            self.types.insert(
                b.name.clone(),
                TypeEntry::Syn {
                    params: b.tyvars.iter().map(|v| v.name.clone()).collect(),
                    body: b.ty.clone(),
                },
            );
        }
        Ok(())
    }

    fn elab_datatype(&mut self, binds: &[DataBind]) -> Result<()> {
        let group: HashSet<String> = binds.iter().map(|b| b.name.clone()).collect();
        if group.len() != binds.len() {
            return Err(Error::new(binds[0].span, "duplicate datatype name"));
        }
        let mut ids = Vec::new();
        for b in binds {
            let allowed: HashSet<String> = b.tyvars.iter().map(|v| v.name.clone()).collect();
            if allowed.len() != b.tyvars.len() {
                return Err(Error::new(b.span, "duplicate type parameter"));
            }
            for c in &b.ctors {
                if let Some(arg) = &c.arg {
                    self.check_bound_tyvars(arg, &allowed)?;
                }
            }
            let id = self.tycon_names.len() as u32;
            self.tycon_names.push(b.name.clone());
            self.tycon_info.push(TyConInfo { admits_eq: false });
            self.types.insert(
                b.name.clone(),
                TypeEntry::TyCon {
                    id,
                    arity: b.tyvars.len(),
                    admits_eq: false,
                },
            );
            ids.push(id);
        }
        for (b, id) in binds.iter().zip(ids) {
            let params: HashSet<String> = b.tyvars.iter().map(|v| v.name.clone()).collect();
            let mut admits = true;
            for c in &b.ctors {
                if let Some(arg) = &c.arg {
                    if !self.ast_admits(arg, &params, &group) {
                        admits = false;
                    }
                }
            }
            if b.tyvars.iter().any(|v| v.eq) && !admits {
                return Err(Error::new(
                    b.span,
                    format!("datatype '{}' does not admit equality", b.name),
                ));
            }
            self.tycon_info[id as usize].admits_eq = admits;
            if let TypeEntry::TyCon { admits_eq, .. } = self.types.get_mut(&b.name).unwrap() {
                *admits_eq = admits;
            }
            let mut seen = HashSet::new();
            for c in &b.ctors {
                if !seen.insert(c.name.clone()) {
                    return Err(Error::new(
                        c.span,
                        format!("duplicate constructor '{}'", c.name),
                    ));
                }
                let scheme = self.constructor_scheme(b, id, c)?;
                self.ctors.insert(c.name.clone(), scheme.clone());
                self.insert(&c.name, EnvEntry::Scheme(scheme));
            }
        }
        Ok(())
    }

    fn constructor_scheme(&self, bind: &DataBind, id: u32, ctor: &Ctor) -> Result<Scheme> {
        let mut param_index = HashMap::new();
        for (i, tv) in bind.tyvars.iter().enumerate() {
            param_index.insert(tv.name.clone(), i as u32);
        }
        let args = bind
            .tyvars
            .iter()
            .enumerate()
            .map(|(i, _)| SType::Bound(i as u32))
            .collect();
        let result = SType::Named(id, args);
        let body = if let Some(arg) = &ctor.arg {
            let arg_ty = self.ty_to_stype(arg, &param_index)?;
            SType::Arrow(Box::new(arg_ty), Box::new(result))
        } else {
            result
        };
        Ok(Scheme {
            quant: bind
                .tyvars
                .iter()
                .enumerate()
                .map(|(i, tv)| Quant {
                    id: i as u32,
                    eq: tv.eq,
                })
                .collect(),
            body,
        })
    }

    fn elab_val(&mut self, rec_: bool, binds: &[ValBind]) -> Result<Vec<(String, Scheme, Span)>> {
        let saved_explicit = std::mem::take(&mut self.explicit);
        let mut prebound: HashMap<String, u32> = HashMap::new();
        if rec_ {
            for b in binds {
                let (name, ascription) = rec_var(&b.pat)?;
                if prebound.contains_key(&name) {
                    return Err(Error::new(b.span, format!("duplicate binding '{name}'")));
                }
                let node = self.pool.var(b.pat.span);
                if let Some(ty) = ascription {
                    let t = self.lower_ty(ty)?;
                    self.pool.eq(node, t, b.pat.span);
                }
                prebound.insert(name.clone(), node);
                self.insert(&name, EnvEntry::Scheme(Scheme::mono_open(node)));
            }
        }
        let mut groups = Vec::new();
        for b in binds {
            let rhs = self.infer(&b.expr)?;
            let mut bound = Vec::new();
            self.bind_pat(&b.pat, rhs, &mut bound, &prebound)?;
            groups.push((bound, self.nonexpansive(&b.expr)));
        }
        self.solve_now()?;
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for ((bound, nonexp), b) in groups.into_iter().zip(binds) {
            for (name, node) in bound {
                if !seen.insert(name.clone()) {
                    return Err(Error::new(b.span, format!("duplicate binding '{name}'")));
                }
                let scheme = self.generalize(node, nonexp)?;
                self.insert(&name, EnvEntry::Scheme(scheme.clone()));
                out.push((name, scheme, b.span));
            }
        }
        self.explicit = saved_explicit;
        Ok(out)
    }

    fn elab_fun(&mut self, binds: &[FunBind]) -> Result<Vec<(String, Scheme, Span)>> {
        let saved_explicit = std::mem::take(&mut self.explicit);
        let mut nodes = Vec::new();
        for b in binds {
            let node = self.pool.var(b.span);
            nodes.push(node);
            self.insert(&b.name, EnvEntry::Scheme(Scheme::mono_open(node)));
        }
        for (b, node) in binds.iter().zip(nodes.iter().copied()) {
            self.elab_clauses(b, node)?;
        }
        self.solve_now()?;
        let mut out = Vec::new();
        for (b, node) in binds.iter().zip(nodes) {
            let scheme = self.generalize(node, true)?;
            self.insert(&b.name, EnvEntry::Scheme(scheme.clone()));
            out.push((b.name.clone(), scheme, b.span));
        }
        self.explicit = saved_explicit;
        Ok(out)
    }

    fn elab_clauses(&mut self, fun: &FunBind, fn_node: u32) -> Result<()> {
        let Some(first) = fun.clauses.first() else {
            return Err(Error::new(fun.span, "function has no clauses"));
        };
        let n = first.pats.len();
        let arg_tys: Vec<u32> = (0..n).map(|_| self.pool.var(fun.span)).collect();
        let result = self.pool.var(fun.span);
        let mut ty = result;
        for arg in arg_tys.iter().rev() {
            ty = self.pool.arrow(*arg, ty, fun.span);
        }
        self.pool.eq(fn_node, ty, fun.span);
        for clause in &fun.clauses {
            if clause.pats.len() != n {
                return Err(Error::new(
                    clause.span,
                    format!(
                        "clause of '{}' has {} arguments, expected {n}",
                        fun.name,
                        clause.pats.len()
                    ),
                ));
            }
            self.env.push(HashMap::new());
            for (pat, arg_ty) in clause.pats.iter().zip(&arg_tys) {
                let mut bound = Vec::new();
                self.bind_pat(pat, *arg_ty, &mut bound, &HashMap::new())?;
                for (name, node) in bound {
                    self.insert(&name, EnvEntry::Scheme(Scheme::mono_open(node)));
                }
            }
            let body_ty = self.infer(&clause.body)?;
            self.pool.eq(body_ty, result, clause.body.span);
            self.env.pop();
        }
        Ok(())
    }

    fn infer(&mut self, expr: &Expr) -> Result<u32> {
        let span = expr.span;
        match &expr.node {
            ExprNode::LitInt(_) => Ok(self.base(KIND_INT, span)),
            ExprNode::LitReal(_) => Ok(self.base(KIND_REAL, span)),
            ExprNode::LitString(_) => Ok(self.base(KIND_STRING, span)),
            ExprNode::LitChar(_) => Ok(self.base(KIND_CHAR, span)),
            ExprNode::LitUnit => Ok(self.base(KIND_UNIT, span)),
            ExprNode::Var(name) => self.infer_var(name, span),
            ExprNode::App(fun, arg) => {
                let ft = self.infer(fun)?;
                let at = self.infer(arg)?;
                let rt = self.pool.var(span);
                let arr = self.pool.arrow(at, rt, span);
                self.pool.eq(ft, arr, span);
                Ok(rt)
            }
            ExprNode::Tuple(xs) => {
                let mut elems = Vec::new();
                for x in xs {
                    elems.push(self.infer(x)?);
                }
                Ok(self.pool.tuple(&elems, span))
            }
            ExprNode::If(c, t, e) => {
                let ct = self.infer(c)?;
                let cond_ty = self.base(KIND_BOOL, c.span);
                self.pool.eq(ct, cond_ty, c.span);
                let tt = self.infer(t)?;
                let et = self.infer(e)?;
                self.pool.eq(tt, et, span);
                Ok(tt)
            }
            ExprNode::Andalso(a, b) | ExprNode::Orelse(a, b) => {
                let at = self.infer(a)?;
                let bt = self.infer(b)?;
                let boolean = self.base(KIND_BOOL, span);
                self.pool.eq(at, boolean, a.span);
                self.pool.eq(bt, boolean, b.span);
                Ok(boolean)
            }
            ExprNode::Fn(arms) => self.infer_match_fn(arms, span),
            ExprNode::Case(scrut, arms) => {
                let st = self.infer(scrut)?;
                let result = self.pool.var(span);
                for arm in arms {
                    self.env.push(HashMap::new());
                    let mut bound = Vec::new();
                    self.bind_pat(&arm.pat, st, &mut bound, &HashMap::new())?;
                    for (name, node) in bound {
                        self.insert(&name, EnvEntry::Scheme(Scheme::mono_open(node)));
                    }
                    let bt = self.infer(&arm.body)?;
                    self.pool.eq(bt, result, arm.body.span);
                    self.env.pop();
                }
                Ok(result)
            }
            ExprNode::Let(decls, body) => {
                self.env.push(HashMap::new());
                for d in decls {
                    self.elab_decl(d)?;
                }
                let t = self.infer(body)?;
                self.env.pop();
                Ok(t)
            }
            ExprNode::Seq(xs) => {
                let mut last = self.base(KIND_UNIT, span);
                for x in xs {
                    last = self.infer(x)?;
                }
                Ok(last)
            }
            ExprNode::Ascribe(e, ty) => {
                let et = self.infer(e)?;
                let tt = self.lower_ty(ty)?;
                self.pool.eq(et, tt, span);
                Ok(et)
            }
        }
    }

    fn infer_match_fn(&mut self, arms: &[MatchArm], span: Span) -> Result<u32> {
        let arg = self.pool.var(span);
        let result = self.pool.var(span);
        for arm in arms {
            self.env.push(HashMap::new());
            let mut bound = Vec::new();
            self.bind_pat(&arm.pat, arg, &mut bound, &HashMap::new())?;
            for (name, node) in bound {
                self.insert(&name, EnvEntry::Scheme(Scheme::mono_open(node)));
            }
            let bt = self.infer(&arm.body)?;
            self.pool.eq(bt, result, arm.body.span);
            self.env.pop();
        }
        Ok(self.pool.arrow(arg, result, span))
    }

    fn infer_var(&mut self, name: &str, span: Span) -> Result<u32> {
        let entry = self.lookup(name, span)?;
        match entry {
            EnvEntry::Scheme(scheme) => self.instantiate(&scheme, span),
            EnvEntry::Num => {
                let a = self.fresh_over(Class::Num, span);
                let pair = self.pool.tuple(&[a, a], span);
                Ok(self.pool.arrow(pair, a, span))
            }
            EnvEntry::Neg => {
                let a = self.fresh_over(Class::Neg, span);
                Ok(self.pool.arrow(a, a, span))
            }
            EnvEntry::Order => {
                let a = self.fresh_over(Class::Order, span);
                let pair = self.pool.tuple(&[a, a], span);
                let boolean = self.base(KIND_BOOL, span);
                Ok(self.pool.arrow(pair, boolean, span))
            }
            EnvEntry::Eq => {
                let a = self.pool.var(span);
                self.eq_uses.push(EqUse { node: a, span });
                let pair = self.pool.tuple(&[a, a], span);
                let boolean = self.base(KIND_BOOL, span);
                Ok(self.pool.arrow(pair, boolean, span))
            }
        }
    }

    fn fresh_over(&mut self, class: Class, span: Span) -> u32 {
        let node = self.pool.var(span);
        self.overloads.push(Overload {
            node,
            class,
            span,
            defaulted: false,
        });
        node
    }

    fn instantiate(&mut self, scheme: &Scheme, span: Span) -> Result<u32> {
        let mut map = HashMap::new();
        for q in &scheme.quant {
            let v = self.pool.var(span);
            if q.eq {
                self.eq_uses.push(EqUse { node: v, span });
            }
            map.insert(q.id, v);
        }
        self.stype_node(&scheme.body, &map, span)
    }

    fn stype_node(&mut self, ty: &SType, map: &HashMap<u32, u32>, span: Span) -> Result<u32> {
        Ok(match ty {
            SType::Bound(id) => *map
                .get(id)
                .ok_or_else(|| Error::new(span, "internal error: unbound scheme variable"))?,
            SType::Open(id) => *id,
            SType::Int => self.base(KIND_INT, span),
            SType::Bool => self.base(KIND_BOOL, span),
            SType::Real => self.base(KIND_REAL, span),
            SType::String => self.base(KIND_STRING, span),
            SType::Char => self.base(KIND_CHAR, span),
            SType::Unit => self.base(KIND_UNIT, span),
            SType::Arrow(a, b) => {
                let a = self.stype_node(a, map, span)?;
                let b = self.stype_node(b, map, span)?;
                self.pool.arrow(a, b, span)
            }
            SType::Tuple(xs) => {
                let mut elems = Vec::new();
                for x in xs {
                    elems.push(self.stype_node(x, map, span)?);
                }
                self.pool.tuple(&elems, span)
            }
            SType::List(t) => {
                let e = self.stype_node(t, map, span)?;
                self.pool.list(e, span)
            }
            SType::Named(id, args) => {
                let mut kids = Vec::new();
                for a in args {
                    kids.push(self.stype_node(a, map, span)?);
                }
                self.pool.ctor(KIND_NAMED, *id, &kids, span)
            }
        })
    }

    fn bind_pat(
        &mut self,
        pat: &Pat,
        ty: u32,
        out: &mut Vec<(String, u32)>,
        prebound: &HashMap<String, u32>,
    ) -> Result<()> {
        match &pat.node {
            PatNode::Wild => Ok(()),
            PatNode::Var(name) => {
                if out.iter().any(|(n, _)| n == name) {
                    return Err(Error::new(
                        pat.span,
                        format!("duplicate pattern variable '{name}'"),
                    ));
                }
                if let Some(existing) = prebound.get(name) {
                    self.pool.eq(*existing, ty, pat.span);
                    out.push((name.clone(), *existing));
                } else {
                    out.push((name.clone(), ty));
                }
                Ok(())
            }
            PatNode::LitInt(_) => {
                let lit = self.base(KIND_INT, pat.span);
                self.pool.eq(ty, lit, pat.span);
                Ok(())
            }
            PatNode::LitString(_) => {
                let lit = self.base(KIND_STRING, pat.span);
                self.pool.eq(ty, lit, pat.span);
                Ok(())
            }
            PatNode::LitChar(_) => {
                let lit = self.base(KIND_CHAR, pat.span);
                self.pool.eq(ty, lit, pat.span);
                Ok(())
            }
            PatNode::Unit => {
                let lit = self.base(KIND_UNIT, pat.span);
                self.pool.eq(ty, lit, pat.span);
                Ok(())
            }
            PatNode::Tuple(ps) => {
                let elems: Vec<u32> = ps.iter().map(|p| self.pool.var(p.span)).collect();
                let tup = self.pool.tuple(&elems, pat.span);
                self.pool.eq(ty, tup, pat.span);
                for (p, elem) in ps.iter().zip(elems) {
                    self.bind_pat(p, elem, out, prebound)?;
                }
                Ok(())
            }
            PatNode::Con(name, None) => {
                let scheme =
                    self.ctors.get(name).cloned().ok_or_else(|| {
                        Error::new(pat.span, format!("unknown constructor '{name}'"))
                    })?;
                let node = self.instantiate(&scheme, pat.span)?;
                self.pool.eq(ty, node, pat.span);
                Ok(())
            }
            PatNode::Con(name, Some(arg)) => {
                let scheme =
                    self.ctors.get(name).cloned().ok_or_else(|| {
                        Error::new(pat.span, format!("unknown constructor '{name}'"))
                    })?;
                let node = self.instantiate(&scheme, pat.span)?;
                let arg_ty = self.pool.var(arg.span);
                let arr = self.pool.arrow(arg_ty, ty, pat.span);
                self.pool.eq(node, arr, pat.span);
                self.bind_pat(arg, arg_ty, out, prebound)
            }
            PatNode::Ascribe(p, ascribed) => {
                let t = self.lower_ty(ascribed)?;
                self.pool.eq(ty, t, pat.span);
                self.bind_pat(p, ty, out, prebound)
            }
        }
    }

    fn solve_now(&mut self) -> Result<()> {
        for _ in 0..12 {
            let started = Instant::now();
            let (subst, rounds) = match self.backend {
                Backend::Cpu => {
                    let subst = unify_cpu(&self.pool).map_err(|f| self.unify_error(f))?;
                    (subst, 1u32)
                }
                Backend::Gpu => {
                    let solved = gpu::unify(&self.pool).map_err(|f| match f {
                        gpu::GpuFail::Unify(u) => self.unify_error(u),
                        gpu::GpuFail::Device(msg) => Error::new(Span::EMPTY, msg),
                    })?;
                    (solved.subst, solved.rounds)
                }
            };
            self.stats.unify_us += started.elapsed().as_micros();
            self.stats.solves += 1;
            self.stats.rounds += rounds;
            self.subst = subst;
            // The GPU solve already rejected cycles. Zonking every node here
            // would pull the whole pool back onto the host.
            if self.backend == Backend::Cpu {
                self.occurs_check()?;
            }
            if !self.apply_defaults()? {
                self.check_eq_uses()?;
                return Ok(());
            }
        }
        Err(Error::new(
            Span::EMPTY,
            "overload resolution did not finish",
        ))
    }

    fn occurs_check(&mut self) -> Result<()> {
        for i in 0..self.pool.nodes.len() {
            zonk(&self.pool, &self.subst, i as u32).map_err(|f| self.unify_error(f))?;
        }
        Ok(())
    }

    fn apply_defaults(&mut self) -> Result<bool> {
        let mut added = false;
        let pending: Vec<(usize, u32, Class, Span)> = self
            .overloads
            .iter()
            .enumerate()
            .filter(|(_, o)| !o.defaulted)
            .map(|(i, o)| (i, o.node, o.class, o.span))
            .collect();
        for (i, node, class, span) in pending {
            let z = zonk(&self.pool, &self.subst, node).map_err(|f| self.unify_error(f))?;
            if let ZType::Var(_) = z {
                let kind = match class {
                    Class::Num | Class::Neg | Class::Order => KIND_INT,
                };
                let d = self.base(kind, span);
                self.pool.eq(node, d, span);
                self.overloads[i].defaulted = true;
                added = true;
            } else if !class_allows(class, &z) {
                return Err(Error::new(
                    span,
                    format!("operator is not overloaded at type {}", self.format_z(&z)),
                ));
            } else {
                self.overloads[i].defaulted = true;
            }
        }
        Ok(added)
    }

    fn check_eq_uses(&mut self) -> Result<()> {
        let uses: Vec<(u32, Span)> = self.eq_uses.iter().map(|u| (u.node, u.span)).collect();
        for (node, span) in uses {
            let z = zonk(&self.pool, &self.subst, node).map_err(|f| self.unify_error(f))?;
            self.require_eq(&z, span)?;
        }
        Ok(())
    }

    fn require_eq(&mut self, ty: &ZType, span: Span) -> Result<()> {
        match ty {
            ZType::Var(root) => {
                self.eq_nodes.insert(*root);
                Ok(())
            }
            ZType::Int | ZType::Bool | ZType::Char | ZType::String | ZType::Unit => Ok(()),
            ZType::Real => Err(Error::new(span, "real does not admit equality")),
            ZType::Arrow(_, _) => Err(Error::new(span, "a function type does not admit equality")),
            ZType::List(t) => self.require_eq(t, span),
            ZType::Tuple(xs) => {
                for x in xs {
                    self.require_eq(x, span)?;
                }
                Ok(())
            }
            ZType::Named(id, args) => {
                if !self
                    .tycon_info
                    .get(*id as usize)
                    .map(|t| t.admits_eq)
                    .unwrap_or(false)
                {
                    let name = self
                        .tycon_names
                        .get(*id as usize)
                        .map(|s| s.as_str())
                        .unwrap_or("datatype");
                    return Err(Error::new(span, format!("{name} does not admit equality")));
                }
                for a in args {
                    self.require_eq(a, span)?;
                }
                Ok(())
            }
        }
    }

    fn generalize(&mut self, node: u32, nonexpansive: bool) -> Result<Scheme> {
        let z = zonk(&self.pool, &self.subst, node).map_err(|f| self.unify_error(f))?;
        let env_free = self.env_free_roots();
        let mut quant = Vec::new();
        let mut seen: HashMap<u32, u32> = HashMap::new();
        let body = self.abstract_ty(&z, nonexpansive, &env_free, &mut quant, &mut seen);
        Ok(Scheme { quant, body })
    }

    fn abstract_ty(
        &self,
        ty: &ZType,
        nonexpansive: bool,
        env_free: &HashSet<u32>,
        quant: &mut Vec<Quant>,
        seen: &mut HashMap<u32, u32>,
    ) -> SType {
        match ty {
            ZType::Var(root) => {
                if nonexpansive && !env_free.contains(root) {
                    if let Some(id) = seen.get(root) {
                        return SType::Bound(*id);
                    }
                    let id = quant.len() as u32;
                    let eq = self.root_is_eq(*root);
                    quant.push(Quant { id, eq });
                    seen.insert(*root, id);
                    SType::Bound(id)
                } else {
                    SType::Open(*root)
                }
            }
            ZType::Int => SType::Int,
            ZType::Bool => SType::Bool,
            ZType::Real => SType::Real,
            ZType::String => SType::String,
            ZType::Char => SType::Char,
            ZType::Unit => SType::Unit,
            ZType::Arrow(a, b) => SType::Arrow(
                Box::new(self.abstract_ty(a, nonexpansive, env_free, quant, seen)),
                Box::new(self.abstract_ty(b, nonexpansive, env_free, quant, seen)),
            ),
            ZType::Tuple(xs) => SType::Tuple(
                xs.iter()
                    .map(|t| self.abstract_ty(t, nonexpansive, env_free, quant, seen))
                    .collect(),
            ),
            ZType::List(t) => SType::List(Box::new(self.abstract_ty(
                t,
                nonexpansive,
                env_free,
                quant,
                seen,
            ))),
            ZType::Named(id, args) => SType::Named(
                *id,
                args.iter()
                    .map(|t| self.abstract_ty(t, nonexpansive, env_free, quant, seen))
                    .collect(),
            ),
        }
    }

    fn env_free_roots(&self) -> HashSet<u32> {
        let mut out = HashSet::new();
        for frame in &self.env {
            for entry in frame.values() {
                if let EnvEntry::Scheme(scheme) = entry {
                    self.collect_open(&scheme.body, &mut out);
                }
            }
        }
        out
    }

    fn collect_open(&self, ty: &SType, out: &mut HashSet<u32>) {
        match ty {
            SType::Open(id) => {
                out.insert(self.subst.find(*id));
            }
            SType::Arrow(a, b) => {
                self.collect_open(a, out);
                self.collect_open(b, out);
            }
            SType::Tuple(xs) | SType::Named(_, xs) => {
                for x in xs {
                    self.collect_open(x, out);
                }
            }
            SType::List(t) => self.collect_open(t, out),
            _ => {}
        }
    }

    fn root_is_eq(&self, root: u32) -> bool {
        self.eq_nodes.iter().any(|n| self.subst.find(*n) == root)
    }

    fn nonexpansive(&self, expr: &Expr) -> bool {
        match &expr.node {
            ExprNode::LitInt(_)
            | ExprNode::LitReal(_)
            | ExprNode::LitString(_)
            | ExprNode::LitChar(_)
            | ExprNode::LitUnit
            | ExprNode::Var(_)
            | ExprNode::Fn(_) => true,
            ExprNode::Tuple(xs) => xs.iter().all(|e| self.nonexpansive(e)),
            ExprNode::Ascribe(e, _) => self.nonexpansive(e),
            ExprNode::App(f, a) => self.is_ctor_var(f) && self.nonexpansive(a),
            ExprNode::Let(ds, body) => {
                self.nonexpansive(body) && ds.iter().all(|d| self.nonexpansive_decl(d))
            }
            _ => false,
        }
    }

    fn nonexpansive_decl(&self, decl: &Decl) -> bool {
        match &decl.node {
            DeclNode::Val { rec_, binds } => {
                !rec_ && binds.iter().all(|b| self.nonexpansive(&b.expr))
                    || *rec_ && binds.iter().all(|b| self.nonexpansive(&b.expr))
            }
            DeclNode::Fun { .. }
            | DeclNode::Type { .. }
            | DeclNode::Datatype { .. }
            | DeclNode::Fixity { .. } => true,
        }
    }

    fn is_ctor_var(&self, expr: &Expr) -> bool {
        match &expr.node {
            ExprNode::Var(name) => self.ctors.contains_key(name),
            _ => false,
        }
    }

    fn lower_ty(&mut self, ty: &Ty) -> Result<u32> {
        let expanded = self.expand_ty(ty, &mut Vec::new())?;
        self.lower_expanded(&expanded)
    }

    fn lower_expanded(&mut self, ty: &Ty) -> Result<u32> {
        match &ty.node {
            TyNode::Var(name, eq) => {
                if let Some(id) = self.explicit.get(name).copied() {
                    if *eq {
                        self.eq_uses.push(EqUse {
                            node: id,
                            span: ty.span,
                        });
                    }
                    return Ok(id);
                }
                let id = self.pool.var(ty.span);
                if *eq {
                    self.eq_uses.push(EqUse {
                        node: id,
                        span: ty.span,
                    });
                }
                self.explicit.insert(name.clone(), id);
                Ok(id)
            }
            TyNode::Arrow(a, b) => {
                let a = self.lower_expanded(a)?;
                let b = self.lower_expanded(b)?;
                Ok(self.pool.arrow(a, b, ty.span))
            }
            TyNode::Tuple(xs) => {
                let mut elems = Vec::new();
                for x in xs {
                    elems.push(self.lower_expanded(x)?);
                }
                Ok(self.pool.tuple(&elems, ty.span))
            }
            TyNode::Named(name, args) => {
                let entry = self.types.get(name).map(|e| match e {
                    TypeEntry::Prim(k) => TypeEntry::Prim(*k),
                    TypeEntry::List => TypeEntry::List,
                    TypeEntry::TyCon {
                        id,
                        arity,
                        admits_eq,
                    } => TypeEntry::TyCon {
                        id: *id,
                        arity: *arity,
                        admits_eq: *admits_eq,
                    },
                    TypeEntry::Syn { .. } => {
                        unreachable!("synonym survived expansion")
                    }
                });
                // Re-borrow issue: entry owns the data. Match on a cloned summary.
                match entry {
                    Some(TypeEntry::Prim(kind)) => {
                        if !args.is_empty() {
                            return Err(Error::new(
                                ty.span,
                                format!("type {name} takes no arguments"),
                            ));
                        }
                        Ok(self.base(kind, ty.span))
                    }
                    Some(TypeEntry::List) => {
                        if args.len() != 1 {
                            return Err(Error::new(ty.span, "list takes one type argument"));
                        }
                        let e = self.lower_expanded(&args[0])?;
                        Ok(self.pool.list(e, ty.span))
                    }
                    Some(TypeEntry::TyCon { id, arity, .. }) => {
                        if args.len() != arity {
                            return Err(Error::new(
                                ty.span,
                                format!("type {name} expects {arity} argument(s)"),
                            ));
                        }
                        let mut kids = Vec::new();
                        for a in args {
                            kids.push(self.lower_expanded(a)?);
                        }
                        Ok(self.pool.ctor(KIND_NAMED, id, &kids, ty.span))
                    }
                    Some(TypeEntry::Syn { .. }) => {
                        Err(Error::new(ty.span, "internal error: synonym"))
                    }
                    None => Err(Error::new(ty.span, format!("unknown type '{name}'"))),
                }
            }
        }
    }

    fn expand_ty(&self, ty: &Ty, stack: &mut Vec<String>) -> Result<Ty> {
        match &ty.node {
            TyNode::Var(name, eq) => Ok(Ty::new(ty.span, TyNode::Var(name.clone(), *eq))),
            TyNode::Arrow(a, b) => Ok(Ty::new(
                ty.span,
                TyNode::Arrow(
                    Box::new(self.expand_ty(a, stack)?),
                    Box::new(self.expand_ty(b, stack)?),
                ),
            )),
            TyNode::Tuple(xs) => {
                let mut out = Vec::new();
                for x in xs {
                    out.push(self.expand_ty(x, stack)?);
                }
                Ok(Ty::new(ty.span, TyNode::Tuple(out)))
            }
            TyNode::Named(name, args) => {
                let mut expanded_args = Vec::new();
                for a in args {
                    expanded_args.push(self.expand_ty(a, stack)?);
                }
                let syn = match self.types.get(name) {
                    Some(TypeEntry::Syn { params, body }) => Some((params.clone(), body.clone())),
                    _ => None,
                };
                if let Some((params, body)) = syn {
                    if stack.iter().any(|s| s == name) {
                        return Err(Error::new(ty.span, format!("cyclic type synonym '{name}'")));
                    }
                    if expanded_args.len() != params.len() {
                        return Err(Error::new(
                            ty.span,
                            format!("type {name} expects {} argument(s)", params.len()),
                        ));
                    }
                    let map: HashMap<&str, &Ty> = params
                        .iter()
                        .zip(expanded_args.iter())
                        .map(|(p, a)| (p.as_str(), a))
                        .collect();
                    let substituted = subst_ty(&body, &map);
                    stack.push(name.clone());
                    let out = self.expand_ty(&substituted, stack)?;
                    stack.pop();
                    Ok(out)
                } else {
                    Ok(Ty::new(ty.span, TyNode::Named(name.clone(), expanded_args)))
                }
            }
        }
    }

    fn ty_to_stype(&self, ty: &Ty, params: &HashMap<String, u32>) -> Result<SType> {
        let expanded = self.expand_ty(ty, &mut Vec::new())?;
        self.stype_of(&expanded, params)
    }

    fn stype_of(&self, ty: &Ty, params: &HashMap<String, u32>) -> Result<SType> {
        match &ty.node {
            TyNode::Var(name, _) => params
                .get(name)
                .map(|id| SType::Bound(*id))
                .ok_or_else(|| Error::new(ty.span, format!("unbound type variable {name}"))),
            TyNode::Arrow(a, b) => Ok(SType::Arrow(
                Box::new(self.stype_of(a, params)?),
                Box::new(self.stype_of(b, params)?),
            )),
            TyNode::Tuple(xs) => {
                let mut out = Vec::new();
                for x in xs {
                    out.push(self.stype_of(x, params)?);
                }
                Ok(SType::Tuple(out))
            }
            TyNode::Named(name, args) => match self.types.get(name) {
                Some(TypeEntry::Prim(KIND_INT)) => Ok(SType::Int),
                Some(TypeEntry::Prim(KIND_BOOL)) => Ok(SType::Bool),
                Some(TypeEntry::Prim(KIND_REAL)) => Ok(SType::Real),
                Some(TypeEntry::Prim(KIND_STRING)) => Ok(SType::String),
                Some(TypeEntry::Prim(KIND_CHAR)) => Ok(SType::Char),
                Some(TypeEntry::Prim(KIND_UNIT)) => Ok(SType::Unit),
                Some(TypeEntry::Prim(_)) => {
                    Err(Error::new(ty.span, "internal error: bad primitive"))
                }
                Some(TypeEntry::List) => {
                    if args.len() != 1 {
                        return Err(Error::new(ty.span, "list takes one type argument"));
                    }
                    Ok(SType::List(Box::new(self.stype_of(&args[0], params)?)))
                }
                Some(TypeEntry::TyCon { id, arity, .. }) => {
                    if args.len() != *arity {
                        return Err(Error::new(
                            ty.span,
                            format!("type {name} expects {arity} argument(s)"),
                        ));
                    }
                    let mut kids = Vec::new();
                    for a in args {
                        kids.push(self.stype_of(a, params)?);
                    }
                    Ok(SType::Named(*id, kids))
                }
                Some(TypeEntry::Syn { .. }) => Err(Error::new(ty.span, "internal error: synonym")),
                None => Err(Error::new(ty.span, format!("unknown type '{name}'"))),
            },
        }
    }

    fn check_bound_tyvars(&self, ty: &Ty, allowed: &HashSet<String>) -> Result<()> {
        match &ty.node {
            TyNode::Var(name, _) => {
                if allowed.contains(name) {
                    Ok(())
                } else {
                    Err(Error::new(
                        ty.span,
                        format!("type variable {name} is not bound by this declaration"),
                    ))
                }
            }
            TyNode::Arrow(a, b) => {
                self.check_bound_tyvars(a, allowed)?;
                self.check_bound_tyvars(b, allowed)
            }
            TyNode::Tuple(xs) | TyNode::Named(_, xs) => {
                for x in xs {
                    self.check_bound_tyvars(x, allowed)?;
                }
                Ok(())
            }
        }
    }

    fn ast_admits(&self, ty: &Ty, params: &HashSet<String>, group: &HashSet<String>) -> bool {
        match &ty.node {
            TyNode::Var(name, _) => params.contains(name),
            TyNode::Arrow(_, _) => false,
            TyNode::Tuple(xs) => xs.iter().all(|t| self.ast_admits(t, params, group)),
            TyNode::Named(name, args) => {
                // Snapshot the type entry so synonym expansion can borrow `self` again.
                let class = match self.types.get(name) {
                    Some(TypeEntry::Prim(k)) => {
                        if *k == KIND_REAL {
                            0
                        } else {
                            1
                        }
                    }
                    Some(TypeEntry::List) => 2,
                    Some(TypeEntry::TyCon { admits_eq, .. }) => {
                        if *admits_eq || group.contains(name) {
                            3
                        } else {
                            4
                        }
                    }
                    Some(TypeEntry::Syn { .. }) => 5,
                    None => 6,
                };
                match class {
                    0 => false,
                    1 => args.is_empty(),
                    2 | 3 => args.iter().all(|t| self.ast_admits(t, params, group)),
                    5 => self
                        .expand_ty(ty, &mut Vec::new())
                        .map(|t| self.ast_admits(&t, params, group))
                        .unwrap_or(false),
                    _ => false,
                }
            }
        }
    }

    fn base(&mut self, kind: u32, span: Span) -> u32 {
        if let Some(id) = self.bases.get(&kind) {
            return *id;
        }
        let id = self.pool.ctor(kind, 0, &[], span);
        self.bases.insert(kind, id);
        id
    }

    fn insert(&mut self, name: &str, entry: EnvEntry) {
        self.env
            .last_mut()
            .expect("env")
            .insert(name.to_string(), entry);
    }

    fn lookup(&self, name: &str, span: Span) -> Result<EnvEntry> {
        for frame in self.env.iter().rev() {
            if let Some(entry) = frame.get(name) {
                return Ok(entry.clone());
            }
        }
        Err(Error::new(span, format!("unbound value '{name}'")))
    }

    fn unify_error(&self, fail: UnifyFail) -> Error {
        match fail {
            UnifyFail::Mismatch { left, right, span } => {
                let l = self.describe(left);
                let r = self.describe(right);
                Error::new(span, format!("cannot unify {l} with {r}"))
            }
            UnifyFail::Occurs { span } => {
                Error::new(span, "occurs check failed: this type would be infinite")
            }
        }
    }

    fn describe(&self, node: u32) -> String {
        let n = &self.pool.nodes[node as usize];
        kind_name(n.kind, n.extra, &self.tycon_names)
    }

    fn format_z(&self, ty: &ZType) -> String {
        let eq = |id: u32| self.root_is_eq(id);
        format_ztype(ty, &eq, &self.tycon_names)
    }

    fn format_scheme(&self, scheme: &Scheme) -> Result<String> {
        let mut names: Vec<(u8, u32, String)> = Vec::new();
        for q in &scheme.quant {
            let nm = tyvar_name(names.len(), q.eq);
            names.push((0, q.id, nm));
        }
        let text = self.fmt_stype(&scheme.body, &mut names, 0)?;
        Ok(text)
    }

    fn fmt_stype(&self, ty: &SType, names: &mut Vec<(u8, u32, String)>, ctx: u8) -> Result<String> {
        match ty {
            SType::Bound(id) => Ok(self.remember(names, 0, *id, false)),
            SType::Open(id) => {
                let z = zonk(&self.pool, &self.subst, *id).map_err(|f| self.unify_error(f))?;
                Ok(self.fmt_z_named(&z, names, ctx))
            }
            SType::Int => Ok("int".into()),
            SType::Bool => Ok("bool".into()),
            SType::Real => Ok("real".into()),
            SType::String => Ok("string".into()),
            SType::Char => Ok("char".into()),
            SType::Unit => Ok("unit".into()),
            SType::Arrow(a, b) => {
                let s = format!(
                    "{} -> {}",
                    self.fmt_stype(a, names, 2)?,
                    self.fmt_stype(b, names, 1)?
                );
                Ok(wrap(ctx > 1, s))
            }
            SType::Tuple(xs) => {
                let mut parts = Vec::new();
                for x in xs {
                    parts.push(self.fmt_stype(x, names, 3)?);
                }
                Ok(wrap(ctx > 2, parts.join(" * ")))
            }
            SType::List(t) => Ok(wrap(
                ctx > 3,
                format!("{} list", self.fmt_stype(t, names, 3)?),
            )),
            SType::Named(id, args) => {
                let name = self
                    .tycon_names
                    .get(*id as usize)
                    .map(|s| s.as_str())
                    .unwrap_or("t");
                if args.is_empty() {
                    Ok(name.into())
                } else if args.len() == 1 {
                    Ok(wrap(
                        ctx > 3,
                        format!("{} {name}", self.fmt_stype(&args[0], names, 3)?),
                    ))
                } else {
                    let mut parts = Vec::new();
                    for a in args {
                        parts.push(self.fmt_stype(a, names, 0)?);
                    }
                    Ok(format!("({}) {name}", parts.join(", ")))
                }
            }
        }
    }

    fn fmt_z_named(&self, ty: &ZType, names: &mut Vec<(u8, u32, String)>, ctx: u8) -> String {
        match ty {
            ZType::Var(id) => self.remember(names, 1, *id, self.root_is_eq(*id)),
            ZType::Int => "int".into(),
            ZType::Bool => "bool".into(),
            ZType::Real => "real".into(),
            ZType::String => "string".into(),
            ZType::Char => "char".into(),
            ZType::Unit => "unit".into(),
            ZType::Arrow(a, b) => wrap(
                ctx > 1,
                format!(
                    "{} -> {}",
                    self.fmt_z_named(a, names, 2),
                    self.fmt_z_named(b, names, 1)
                ),
            ),
            ZType::Tuple(xs) => wrap(
                ctx > 2,
                xs.iter()
                    .map(|t| self.fmt_z_named(t, names, 3))
                    .collect::<Vec<_>>()
                    .join(" * "),
            ),
            ZType::List(t) => wrap(ctx > 3, format!("{} list", self.fmt_z_named(t, names, 3))),
            ZType::Named(id, args) => {
                let name = self
                    .tycon_names
                    .get(*id as usize)
                    .map(|s| s.as_str())
                    .unwrap_or("t");
                if args.is_empty() {
                    name.into()
                } else if args.len() == 1 {
                    wrap(
                        ctx > 3,
                        format!("{} {name}", self.fmt_z_named(&args[0], names, 3)),
                    )
                } else {
                    let inner = args
                        .iter()
                        .map(|t| self.fmt_z_named(t, names, 0))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("({inner}) {name}")
                }
            }
        }
    }

    fn remember(&self, names: &mut Vec<(u8, u32, String)>, tag: u8, id: u32, eq: bool) -> String {
        if let Some((_, _, n)) = names.iter().find(|(t, i, _)| *t == tag && *i == id) {
            return n.clone();
        }
        // Equality-ness of a bound var is already in the stored name. For a
        // fresh open var, `eq` selects `''`.
        let eq_flag = if tag == 0 {
            self.quant_is_eq_placeholder(names, id)
        } else {
            eq
        };
        let nm =
            if let Some((_, _, existing)) = names.iter().find(|(t, i, _)| *t == tag && *i == id) {
                existing.clone()
            } else {
                let nm = tyvar_name(names.len(), eq_flag);
                names.push((tag, id, nm.clone()));
                nm
            };
        nm
    }

    fn quant_is_eq_placeholder(&self, _names: &[(u8, u32, String)], _id: u32) -> bool {
        false
    }
}

fn class_allows(class: Class, ty: &ZType) -> bool {
    match class {
        Class::Num | Class::Neg => matches!(ty, ZType::Int | ZType::Real),
        Class::Order => matches!(ty, ZType::Int | ZType::Real | ZType::Char | ZType::String),
    }
}

fn wrap(cond: bool, s: String) -> String {
    if cond { format!("({s})") } else { s }
}

fn rec_var(pat: &Pat) -> Result<(String, Option<&Ty>)> {
    match &pat.node {
        PatNode::Var(name) => Ok((name.clone(), None)),
        PatNode::Ascribe(inner, ty) => match &inner.node {
            PatNode::Var(name) => Ok((name.clone(), Some(ty))),
            _ => Err(Error::new(pat.span, "`val rec` pattern must be a variable")),
        },
        _ => Err(Error::new(pat.span, "`val rec` pattern must be a variable")),
    }
}

fn subst_ty(ty: &Ty, map: &HashMap<&str, &Ty>) -> Ty {
    match &ty.node {
        TyNode::Var(name, eq) => {
            if let Some(rep) = map.get(name.as_str()) {
                (*rep).clone()
            } else {
                Ty::new(ty.span, TyNode::Var(name.clone(), *eq))
            }
        }
        TyNode::Arrow(a, b) => Ty::new(
            ty.span,
            TyNode::Arrow(Box::new(subst_ty(a, map)), Box::new(subst_ty(b, map))),
        ),
        TyNode::Tuple(xs) => Ty::new(
            ty.span,
            TyNode::Tuple(xs.iter().map(|t| subst_ty(t, map)).collect()),
        ),
        TyNode::Named(name, args) => {
            if let Some(rep) = map.get(name.as_str()) {
                if args.is_empty() {
                    return (*rep).clone();
                }
            }
            Ty::new(
                ty.span,
                TyNode::Named(
                    name.clone(),
                    args.iter().map(|t| subst_ty(t, map)).collect(),
                ),
            )
        }
    }
}
