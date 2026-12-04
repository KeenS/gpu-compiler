//! Tree interpreter for the elaborated Standard ML subset.
//!
//! Recursive `fun` and `val rec` bindings point at a shared group whose
//! captured environment is the scope *outside* the group. Looking a recursive
//! name up rebuilds that value; the group does not store it, so the `Rc`s
//! do not form a cycle.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::ast::*;
use crate::error::{Error, Result, Span};

pub struct Outcome {
    pub bindings: Vec<(String, String)>,
    pub output: String,
}

#[derive(Clone, Copy)]
enum Prim {
    Cons,
    Append,
    Hd,
    Tl,
    Null,
    Not,
    Print,
    Size,
    Chr,
    Ord,
    Div,
    Mod,
    RealDiv,
    Concat,
    Add,
    Sub,
    Mul,
    Neg,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone)]
enum Value {
    Int(i64),
    Real(f64),
    String(String),
    Char(char),
    Unit,
    Bool(bool),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Ctor {
        name: String,
        arg: Option<Box<Value>>,
    },
    CtorFun(String),
    Fn {
        arms: Vec<MatchArm>,
        env: Rc<Env>,
    },
    Rec {
        group: Rc<RecGroup>,
        index: usize,
        applied: Vec<Value>,
    },
    ValRec {
        group: Rc<ValRecGroup>,
        index: usize,
    },
    Prim(Prim),
}

struct Env {
    parent: Option<Rc<Env>>,
    binds: HashMap<String, Value>,
}

struct FunCode {
    name: String,
    clauses: Vec<FunClause>,
}

struct RecGroup {
    outer: Rc<Env>,
    funs: Vec<FunCode>,
}

struct ValRecGroup {
    outer: Rc<Env>,
    items: Vec<(String, Vec<MatchArm>)>,
}

struct Cx<'a> {
    lambdas: &'a BTreeMap<(u32, u32), Vec<String>>,
    funs: &'a BTreeMap<(u32, u32), Vec<String>>,
    /// The basis environment. Trimmed closures parent here, not at the
    /// definition-site chain, so a closure keeps only the names it captures.
    root: &'a Rc<Env>,
}

pub fn exec(program: &Program) -> Result<Outcome> {
    exec_with(program, &BTreeMap::new(), &BTreeMap::new())
}

pub fn exec_with(
    program: &Program,
    lambdas: &BTreeMap<(u32, u32), Vec<String>>,
    funs: &BTreeMap<(u32, u32), Vec<String>>,
) -> Result<Outcome> {
    let root = basis();
    let cx = Cx {
        lambdas,
        funs,
        root: &root,
    };
    let mut env = Rc::clone(&root);
    let mut output = String::new();
    let mut bindings = Vec::new();
    for item in &program.items {
        match item {
            Item::Decl(decl) => {
                let (next, bound) = eval_decl(decl, env, &cx, &mut output)?;
                env = next;
                bindings.extend(bound);
            }
            Item::Expr(expr) => {
                let value = eval(expr, &env, &cx, &mut output)?;
                let rendered = render_value(&value);
                env = extend(env, std::iter::once(("it".to_string(), value)));
                bindings.push(("it".to_string(), rendered));
            }
        }
    }
    Ok(Outcome { bindings, output })
}

fn snapshot(env: &Env, names: &[String], root: &Rc<Env>) -> Rc<Env> {
    let mut binds = HashMap::new();
    for name in names {
        if let Some(value) = lookup(env, name) {
            binds.insert(name.clone(), value);
        }
    }
    Rc::new(Env {
        parent: Some(Rc::clone(root)),
        binds,
    })
}

fn capture_env(env: &Rc<Env>, keys: &[(u32, u32)], cx: &Cx<'_>) -> Rc<Env> {
    let mut names = Vec::new();
    for key in keys {
        match cx.funs.get(key) {
            Some(list) => names.extend(list.iter().cloned()),
            None => return Rc::clone(env),
        }
    }
    names.sort();
    names.dedup();
    snapshot(env, &names, cx.root)
}

fn basis() -> Rc<Env> {
    let mut binds = HashMap::new();
    let add = |binds: &mut HashMap<String, Value>, name: &str, value: Value| {
        binds.insert(name.to_string(), value);
    };
    add(&mut binds, "true", Value::Bool(true));
    add(&mut binds, "false", Value::Bool(false));
    add(&mut binds, "nil", Value::List(Vec::new()));
    add(&mut binds, "::", Value::Prim(Prim::Cons));
    add(&mut binds, "@", Value::Prim(Prim::Append));
    add(&mut binds, "hd", Value::Prim(Prim::Hd));
    add(&mut binds, "tl", Value::Prim(Prim::Tl));
    add(&mut binds, "null", Value::Prim(Prim::Null));
    add(&mut binds, "not", Value::Prim(Prim::Not));
    add(&mut binds, "print", Value::Prim(Prim::Print));
    add(&mut binds, "size", Value::Prim(Prim::Size));
    add(&mut binds, "chr", Value::Prim(Prim::Chr));
    add(&mut binds, "ord", Value::Prim(Prim::Ord));
    add(&mut binds, "div", Value::Prim(Prim::Div));
    add(&mut binds, "mod", Value::Prim(Prim::Mod));
    add(&mut binds, "/", Value::Prim(Prim::RealDiv));
    add(&mut binds, "^", Value::Prim(Prim::Concat));
    add(&mut binds, "+", Value::Prim(Prim::Add));
    add(&mut binds, "-", Value::Prim(Prim::Sub));
    add(&mut binds, "*", Value::Prim(Prim::Mul));
    add(&mut binds, "~", Value::Prim(Prim::Neg));
    add(&mut binds, "<", Value::Prim(Prim::Lt));
    add(&mut binds, ">", Value::Prim(Prim::Gt));
    add(&mut binds, "<=", Value::Prim(Prim::Le));
    add(&mut binds, ">=", Value::Prim(Prim::Ge));
    add(&mut binds, "=", Value::Prim(Prim::Eq));
    add(&mut binds, "<>", Value::Prim(Prim::Ne));
    Rc::new(Env {
        parent: None,
        binds,
    })
}

fn extend(parent: Rc<Env>, pairs: impl IntoIterator<Item = (String, Value)>) -> Rc<Env> {
    let mut binds = HashMap::new();
    for (name, value) in pairs {
        binds.insert(name, value);
    }
    Rc::new(Env {
        parent: Some(parent),
        binds,
    })
}

fn lookup(env: &Env, name: &str) -> Option<Value> {
    let mut cursor = env;
    loop {
        if let Some(value) = cursor.binds.get(name) {
            return Some(value.clone());
        }
        match &cursor.parent {
            Some(parent) => cursor = parent,
            None => return None,
        }
    }
}

fn eval_decl(
    decl: &Decl,
    env: Rc<Env>,
    cx: &Cx<'_>,
    out: &mut String,
) -> Result<(Rc<Env>, Vec<(String, String)>)> {
    match &decl.node {
        DeclNode::Fixity { .. } | DeclNode::Type { .. } => Ok((env, Vec::new())),
        DeclNode::Datatype { binds } => {
            let mut pairs = Vec::new();
            for bind in binds {
                for ctor in &bind.ctors {
                    let value = if ctor.arg.is_some() {
                        Value::CtorFun(ctor.name.clone())
                    } else {
                        Value::Ctor {
                            name: ctor.name.clone(),
                            arg: None,
                        }
                    };
                    pairs.push((ctor.name.clone(), value));
                }
            }
            Ok((extend(env, pairs), Vec::new()))
        }
        DeclNode::Fun { binds } => {
            let keys: Vec<(u32, u32)> = binds
                .iter()
                .map(|bind| (bind.span.start, bind.span.end))
                .collect();
            let outer = capture_env(&env, &keys, cx);
            let group = Rc::new(RecGroup {
                outer,
                funs: binds
                    .iter()
                    .map(|bind| FunCode {
                        name: bind.name.clone(),
                        clauses: bind.clauses.clone(),
                    })
                    .collect(),
            });
            let mut pairs = Vec::new();
            let mut rendered = Vec::new();
            for (index, bind) in binds.iter().enumerate() {
                let value = Value::Rec {
                    group: Rc::clone(&group),
                    index,
                    applied: Vec::new(),
                };
                rendered.push((bind.name.clone(), render_value(&value)));
                pairs.push((bind.name.clone(), value));
            }
            Ok((extend(env, pairs), rendered))
        }
        DeclNode::Val { rec_, binds } => {
            if *rec_ {
                eval_val_rec(binds, env, cx)
            } else {
                let mut pairs = Vec::new();
                let mut rendered = Vec::new();
                for bind in binds {
                    let value = eval(&bind.expr, &env, cx, out)?;
                    let matched = match_pat(&bind.pat, &value)?
                        .ok_or_else(|| Error::new(bind.span, "pattern match failed"))?;
                    for (name, bound) in matched {
                        rendered.push((name.clone(), render_value(&bound)));
                        pairs.push((name, bound));
                    }
                }
                Ok((extend(env, pairs), rendered))
            }
        }
    }
}

fn eval_val_rec(
    binds: &[ValBind],
    env: Rc<Env>,
    cx: &Cx<'_>,
) -> Result<(Rc<Env>, Vec<(String, String)>)> {
    let mut items = Vec::new();
    for bind in binds {
        let name = rec_name(&bind.pat)?;
        if items.iter().any(|(found, _)| found == &name) {
            return Err(Error::new(bind.span, format!("duplicate binding '{name}'")));
        }
        items.push((name, fn_arms(&bind.expr)?));
    }
    let keys: Vec<(u32, u32)> = binds
        .iter()
        .map(|bind| (bind.span.start, bind.span.end))
        .collect();
    let outer = capture_env(&env, &keys, cx);
    let group = Rc::new(ValRecGroup { outer, items });
    let mut pairs = Vec::new();
    let mut rendered = Vec::new();
    for index in 0..group.items.len() {
        let value = Value::ValRec {
            group: Rc::clone(&group),
            index,
        };
        rendered.push((group.items[index].0.clone(), render_value(&value)));
        pairs.push((group.items[index].0.clone(), value));
    }
    Ok((extend(env, pairs), rendered))
}

fn rec_name(pat: &Pat) -> Result<String> {
    match &pat.node {
        PatNode::Var(name) => Ok(name.clone()),
        PatNode::Ascribe(inner, _) => match &inner.node {
            PatNode::Var(name) => Ok(name.clone()),
            _ => Err(Error::new(pat.span, "`val rec` pattern must be a variable")),
        },
        _ => Err(Error::new(pat.span, "`val rec` pattern must be a variable")),
    }
}

fn fn_arms(expr: &Expr) -> Result<Vec<MatchArm>> {
    match &expr.node {
        ExprNode::Fn(arms) => Ok(arms.clone()),
        ExprNode::Ascribe(inner, _) => fn_arms(inner),
        _ => Err(Error::new(
            expr.span,
            "`val rec` right-hand side must be an `fn` expression",
        )),
    }
}

fn eval(expr: &Expr, env: &Rc<Env>, cx: &Cx<'_>, out: &mut String) -> Result<Value> {
    let span = expr.span;
    match &expr.node {
        ExprNode::LitInt(n) => Ok(Value::Int(*n)),
        ExprNode::LitReal(n) => Ok(Value::Real(*n)),
        ExprNode::LitString(s) => Ok(Value::String(s.clone())),
        ExprNode::LitChar(c) => Ok(Value::Char(*c)),
        ExprNode::LitUnit => Ok(Value::Unit),
        ExprNode::Var(name) => {
            lookup(env, name).ok_or_else(|| Error::new(span, format!("unbound value '{name}'")))
        }
        ExprNode::App(fun, arg) => {
            let fun = eval(fun, env, cx, out)?;
            let arg = eval(arg, env, cx, out)?;
            apply(fun, arg, span, cx, out)
        }
        ExprNode::Tuple(xs) => {
            let mut values = Vec::with_capacity(xs.len());
            for x in xs {
                values.push(eval(x, env, cx, out)?);
            }
            Ok(Value::Tuple(values))
        }
        ExprNode::If(cond, yes, no) => match eval(cond, env, cx, out)? {
            Value::Bool(true) => eval(yes, env, cx, out),
            Value::Bool(false) => eval(no, env, cx, out),
            _ => Err(Error::new(cond.span, "if condition must be bool")),
        },
        ExprNode::Andalso(left, right) => match eval(left, env, cx, out)? {
            Value::Bool(false) => Ok(Value::Bool(false)),
            Value::Bool(true) => match eval(right, env, cx, out)? {
                Value::Bool(b) => Ok(Value::Bool(b)),
                _ => Err(Error::new(right.span, "andalso expects bool")),
            },
            _ => Err(Error::new(left.span, "andalso expects bool")),
        },
        ExprNode::Orelse(left, right) => match eval(left, env, cx, out)? {
            Value::Bool(true) => Ok(Value::Bool(true)),
            Value::Bool(false) => match eval(right, env, cx, out)? {
                Value::Bool(b) => Ok(Value::Bool(b)),
                _ => Err(Error::new(right.span, "orelse expects bool")),
            },
            _ => Err(Error::new(left.span, "orelse expects bool")),
        },
        ExprNode::Fn(arms) => {
            let key = (span.start, span.end);
            let closed = if let Some(names) = cx.lambdas.get(&key) {
                snapshot(env, names, cx.root)
            } else {
                Rc::clone(env)
            };
            Ok(Value::Fn {
                arms: arms.clone(),
                env: closed,
            })
        }
        ExprNode::Case(scrut, arms) => {
            let scrut_value = eval(scrut, env, cx, out)?;
            for arm in arms {
                if let Some(bound) = match_pat(&arm.pat, &scrut_value)? {
                    let env = extend(Rc::clone(env), bound);
                    return eval(&arm.body, &env, cx, out);
                }
            }
            Err(Error::new(span, "match failed"))
        }
        ExprNode::Let(decls, body) => {
            let mut env = Rc::clone(env);
            for decl in decls {
                env = eval_decl(decl, env, cx, out)?.0;
            }
            eval(body, &env, cx, out)
        }
        ExprNode::Seq(xs) => {
            let mut last = Value::Unit;
            for x in xs {
                last = eval(x, env, cx, out)?;
            }
            Ok(last)
        }
        ExprNode::Ascribe(inner, _) => eval(inner, env, cx, out),
    }
}

fn apply(fun: Value, arg: Value, span: Span, cx: &Cx<'_>, out: &mut String) -> Result<Value> {
    match fun {
        Value::Prim(prim) => apply_prim(prim, arg, span, out),
        Value::CtorFun(name) => Ok(Value::Ctor {
            name,
            arg: Some(Box::new(arg)),
        }),
        Value::Fn { arms, env } => {
            for arm in &arms {
                if let Some(bound) = match_pat(&arm.pat, &arg)? {
                    let env = extend(Rc::clone(&env), bound);
                    return eval(&arm.body, &env, cx, out);
                }
            }
            Err(Error::new(span, "match failed"))
        }
        Value::ValRec { group, index } => {
            let mut binds = HashMap::new();
            for i in 0..group.items.len() {
                binds.insert(
                    group.items[i].0.clone(),
                    Value::ValRec {
                        group: Rc::clone(&group),
                        index: i,
                    },
                );
            }
            let env = Rc::new(Env {
                parent: Some(Rc::clone(&group.outer)),
                binds,
            });
            for arm in &group.items[index].1 {
                if let Some(bound) = match_pat(&arm.pat, &arg)? {
                    let env = extend(env, bound);
                    return eval(&arm.body, &env, cx, out);
                }
            }
            Err(Error::new(span, "match failed"))
        }
        Value::Rec {
            group,
            index,
            mut applied,
        } => {
            let arity = group.funs[index]
                .clauses
                .first()
                .map(|c| c.pats.len())
                .unwrap_or(0);
            if arity == 0 {
                return Err(Error::new(span, "function has no clauses"));
            }
            applied.push(arg);
            if applied.len() < arity {
                return Ok(Value::Rec {
                    group,
                    index,
                    applied,
                });
            }
            let mut rec_binds = HashMap::new();
            for i in 0..group.funs.len() {
                rec_binds.insert(
                    group.funs[i].name.clone(),
                    Value::Rec {
                        group: Rc::clone(&group),
                        index: i,
                        applied: Vec::new(),
                    },
                );
            }
            let rec_env = Rc::new(Env {
                parent: Some(Rc::clone(&group.outer)),
                binds: rec_binds,
            });
            for clause in &group.funs[index].clauses {
                if clause.pats.len() != arity {
                    return Err(Error::new(
                        clause.span,
                        "clause has a different number of arguments",
                    ));
                }
                let mut bound = Vec::new();
                let mut matched = true;
                for (pat, value) in clause.pats.iter().zip(&applied) {
                    match match_pat(pat, value)? {
                        Some(pairs) => bound.extend(pairs),
                        None => {
                            matched = false;
                            break;
                        }
                    }
                }
                if matched {
                    let env = extend(rec_env, bound);
                    return eval(&clause.body, &env, cx, out);
                }
            }
            Err(Error::new(span, "match failed"))
        }
        _ => Err(Error::new(span, "application of a non-function")),
    }
}

fn apply_prim(prim: Prim, arg: Value, span: Span, out: &mut String) -> Result<Value> {
    match prim {
        Prim::Cons => match arg {
            Value::Tuple(xs) if xs.len() == 2 => {
                let mut xs = xs.into_iter();
                let head = xs.next().unwrap();
                match xs.next().unwrap() {
                    Value::List(mut tail) => {
                        tail.insert(0, head);
                        Ok(Value::List(tail))
                    }
                    _ => Err(Error::new(span, ":: expects a list as its second element")),
                }
            }
            _ => Err(Error::new(span, ":: expects a pair")),
        },
        Prim::Append => {
            let (left, right) = pair(arg, span)?;
            match (left, right) {
                (Value::List(mut xs), Value::List(ys)) => {
                    xs.extend(ys);
                    Ok(Value::List(xs))
                }
                _ => Err(Error::new(span, "@ expects two lists")),
            }
        }
        Prim::Hd => match arg {
            Value::List(xs) if !xs.is_empty() => Ok(xs[0].clone()),
            Value::List(_) => Err(Error::new(span, "hd of an empty list")),
            _ => Err(Error::new(span, "hd expects a list")),
        },
        Prim::Tl => match arg {
            Value::List(xs) if !xs.is_empty() => Ok(Value::List(xs[1..].to_vec())),
            Value::List(_) => Err(Error::new(span, "tl of an empty list")),
            _ => Err(Error::new(span, "tl expects a list")),
        },
        Prim::Null => match arg {
            Value::List(xs) => Ok(Value::Bool(xs.is_empty())),
            _ => Err(Error::new(span, "null expects a list")),
        },
        Prim::Not => match arg {
            Value::Bool(b) => Ok(Value::Bool(!b)),
            _ => Err(Error::new(span, "not expects bool")),
        },
        Prim::Print => match arg {
            Value::String(s) => {
                out.push_str(&s);
                Ok(Value::Unit)
            }
            _ => Err(Error::new(span, "print expects a string")),
        },
        Prim::Size => match arg {
            Value::String(s) => Ok(Value::Int(s.chars().count() as i64)),
            _ => Err(Error::new(span, "size expects a string")),
        },
        Prim::Chr => match arg {
            Value::Int(n) if (0..=255).contains(&n) => {
                Ok(Value::Char(char::from_u32(n as u32).unwrap_or('\0')))
            }
            Value::Int(_) => Err(Error::new(span, "chr expects an integer in 0..255")),
            _ => Err(Error::new(span, "chr expects an integer")),
        },
        Prim::Ord => match arg {
            Value::Char(c) => Ok(Value::Int(c as i64)),
            _ => Err(Error::new(span, "ord expects a character")),
        },
        Prim::Div => int_binop(arg, span, "div", div_floor),
        Prim::Mod => int_binop(arg, span, "mod", mod_floor),
        Prim::RealDiv => match pair(arg, span)? {
            (Value::Real(a), Value::Real(b)) => {
                if b == 0.0 {
                    Err(Error::new(span, "division by zero"))
                } else {
                    Ok(Value::Real(a / b))
                }
            }
            _ => Err(Error::new(span, "/ expects two reals")),
        },
        Prim::Concat => match pair(arg, span)? {
            (Value::String(a), Value::String(b)) => Ok(Value::String(a + &b)),
            _ => Err(Error::new(span, "^ expects two strings")),
        },
        Prim::Add => num_binop(arg, span, "+", |a, b| a.checked_add(b), |a, b| a + b),
        Prim::Sub => num_binop(arg, span, "-", |a, b| a.checked_sub(b), |a, b| a - b),
        Prim::Mul => num_binop(arg, span, "*", |a, b| a.checked_mul(b), |a, b| a * b),
        Prim::Neg => match arg {
            Value::Int(n) => n
                .checked_neg()
                .map(Value::Int)
                .ok_or_else(|| Error::new(span, "integer overflow")),
            Value::Real(n) => Ok(Value::Real(-n)),
            _ => Err(Error::new(span, "~ expects an int or a real")),
        },
        Prim::Lt => cmp_op(arg, span, |order| order.is_lt()),
        Prim::Gt => cmp_op(arg, span, |order| order.is_gt()),
        Prim::Le => cmp_op(arg, span, |order| order.is_le()),
        Prim::Ge => cmp_op(arg, span, |order| order.is_ge()),
        Prim::Eq => {
            let (left, right) = pair(arg, span)?;
            Ok(Value::Bool(equal(&left, &right, span)?))
        }
        Prim::Ne => {
            let (left, right) = pair(arg, span)?;
            Ok(Value::Bool(!equal(&left, &right, span)?))
        }
    }
}

fn pair(arg: Value, span: Span) -> Result<(Value, Value)> {
    match arg {
        Value::Tuple(xs) if xs.len() == 2 => {
            let mut xs = xs.into_iter();
            Ok((xs.next().unwrap(), xs.next().unwrap()))
        }
        _ => Err(Error::new(span, "expected a pair")),
    }
}

fn int_binop(arg: Value, span: Span, name: &str, op: fn(i64, i64) -> Option<i64>) -> Result<Value> {
    match pair(arg, span)? {
        (Value::Int(a), Value::Int(b)) => op(a, b).map(Value::Int).ok_or_else(|| {
            if b == 0 {
                Error::new(span, "division by zero")
            } else {
                Error::new(span, "integer overflow")
            }
        }),
        _ => Err(Error::new(span, format!("{name} expects two integers"))),
    }
}

fn num_binop(
    arg: Value,
    span: Span,
    name: &str,
    on_int: fn(i64, i64) -> Option<i64>,
    on_real: fn(f64, f64) -> f64,
) -> Result<Value> {
    match pair(arg, span)? {
        (Value::Int(a), Value::Int(b)) => on_int(a, b)
            .map(Value::Int)
            .ok_or_else(|| Error::new(span, "integer overflow")),
        (Value::Real(a), Value::Real(b)) => Ok(Value::Real(on_real(a, b))),
        _ => Err(Error::new(
            span,
            format!("{name} expects two ints or two reals"),
        )),
    }
}

fn cmp_op(arg: Value, span: Span, pred: impl Fn(std::cmp::Ordering) -> bool) -> Result<Value> {
    let (left, right) = pair(arg, span)?;
    Ok(Value::Bool(pred(compare(&left, &right, span)?)))
}

fn compare(left: &Value, right: &Value, span: Span) -> Result<std::cmp::Ordering> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => Ok(a.cmp(b)),
        (Value::Real(a), Value::Real(b)) => a
            .partial_cmp(b)
            .ok_or_else(|| Error::new(span, "cannot compare NaN")),
        (Value::Char(a), Value::Char(b)) => Ok(a.cmp(b)),
        (Value::String(a), Value::String(b)) => Ok(a.cmp(b)),
        _ => Err(Error::new(span, "comparison is not defined at this type")),
    }
}

fn div_floor(a: i64, b: i64) -> Option<i64> {
    if b == 0 || (a == i64::MIN && b == -1) {
        return None;
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && (a < 0) != (b < 0) {
        Some(q - 1)
    } else {
        Some(q)
    }
}

fn mod_floor(a: i64, b: i64) -> Option<i64> {
    if b == 0 || (a == i64::MIN && b == -1) {
        return None;
    }
    let r = a % b;
    if r != 0 && (a < 0) != (b < 0) {
        Some(r + b)
    } else {
        Some(r)
    }
}

fn equal(left: &Value, right: &Value, span: Span) -> Result<bool> {
    if is_fn(left) || is_fn(right) {
        return Err(Error::new(span, "a function type does not admit equality"));
    }
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => Ok(a == b),
        (Value::Real(_), Value::Real(_)) => Err(Error::new(span, "real does not admit equality")),
        (Value::String(a), Value::String(b)) => Ok(a == b),
        (Value::Char(a), Value::Char(b)) => Ok(a == b),
        (Value::Unit, Value::Unit) => Ok(true),
        (Value::Bool(a), Value::Bool(b)) => Ok(a == b),
        (Value::List(a), Value::List(b)) => {
            if a.len() != b.len() {
                return Ok(false);
            }
            for (x, y) in a.iter().zip(b) {
                if !equal(x, y, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (Value::Tuple(a), Value::Tuple(b)) => {
            if a.len() != b.len() {
                return Ok(false);
            }
            for (x, y) in a.iter().zip(b) {
                if !equal(x, y, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (Value::Ctor { name: n1, arg: a1 }, Value::Ctor { name: n2, arg: a2 }) => {
            if n1 != n2 {
                return Ok(false);
            }
            match (a1, a2) {
                (None, None) => Ok(true),
                (Some(x), Some(y)) => equal(x, y, span),
                _ => Ok(false),
            }
        }
        _ => Ok(false),
    }
}

fn is_fn(value: &Value) -> bool {
    matches!(
        value,
        Value::Fn { .. }
            | Value::Rec { .. }
            | Value::ValRec { .. }
            | Value::CtorFun(_)
            | Value::Prim(_)
    )
}

fn match_pat(pat: &Pat, value: &Value) -> Result<Option<Vec<(String, Value)>>> {
    match &pat.node {
        PatNode::Wild => Ok(Some(Vec::new())),
        PatNode::Var(name) => Ok(Some(vec![(name.clone(), value.clone())])),
        PatNode::LitInt(n) => Ok((int_of(value) == Some(*n)).then(Vec::new)),
        PatNode::LitString(s) => Ok(matches!(value, Value::String(t) if t == s).then(Vec::new)),
        PatNode::LitChar(c) => Ok(matches!(value, Value::Char(d) if d == c).then(Vec::new)),
        PatNode::Unit => Ok(matches!(value, Value::Unit).then(Vec::new)),
        PatNode::Tuple(ps) => {
            let Value::Tuple(vs) = value else {
                return Ok(None);
            };
            if ps.len() != vs.len() {
                return Ok(None);
            }
            let mut out = Vec::new();
            for (p, v) in ps.iter().zip(vs) {
                match match_pat(p, v)? {
                    Some(bound) => push_all(&mut out, bound, p.span)?,
                    None => return Ok(None),
                }
            }
            Ok(Some(out))
        }
        PatNode::Ascribe(inner, _) => match_pat(inner, value),
        PatNode::Con(name, None) => Ok(match (name.as_str(), value) {
            ("true", Value::Bool(true)) | ("false", Value::Bool(false)) => Some(Vec::new()),
            ("true", Value::Bool(false)) | ("false", Value::Bool(true)) => None,
            ("nil", Value::List(xs)) if xs.is_empty() => Some(Vec::new()),
            ("nil", Value::List(_)) => None,
            _ => match value {
                Value::Ctor {
                    name: found,
                    arg: None,
                } if found == name => Some(Vec::new()),
                _ => None,
            },
        }),
        PatNode::Con(name, Some(argpat)) if name == "::" => {
            if let Value::List(xs) = value {
                if xs.is_empty() {
                    return Ok(None);
                }
                let head = xs[0].clone();
                let tail = Value::List(xs[1..].to_vec());
                return match_pat(argpat, &Value::Tuple(vec![head, tail]));
            }
            match value {
                Value::Ctor {
                    name: found,
                    arg: Some(inner),
                } if found == "::" => match_pat(argpat, inner),
                _ => Ok(None),
            }
        }
        PatNode::Con(name, Some(argpat)) => match value {
            Value::Ctor {
                name: found,
                arg: Some(inner),
            } if found == name => match_pat(argpat, inner),
            _ => Ok(None),
        },
    }
}

fn int_of(value: &Value) -> Option<i64> {
    match value {
        Value::Int(n) => Some(*n),
        _ => None,
    }
}

fn push_all(out: &mut Vec<(String, Value)>, bound: Vec<(String, Value)>, span: Span) -> Result<()> {
    for (name, value) in bound {
        if out.iter().any(|(found, _)| found == &name) {
            return Err(Error::new(
                span,
                format!("duplicate pattern variable '{name}'"),
            ));
        }
        out.push((name, value));
    }
    Ok(())
}

fn render_value(value: &Value) -> String {
    match value {
        Value::Int(n) => {
            if *n < 0 {
                format!("~{}", n.unsigned_abs())
            } else {
                format!("{n}")
            }
        }
        Value::Real(n) => render_real(*n),
        Value::String(s) => escape_string(s),
        Value::Char(c) => format!("#\"{}\"", escape_char(*c)),
        Value::Unit => "()".into(),
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::List(xs) => {
            let body = xs.iter().map(render_value).collect::<Vec<_>>().join(", ");
            format!("[{body}]")
        }
        Value::Tuple(xs) => {
            let body = xs.iter().map(render_value).collect::<Vec<_>>().join(", ");
            format!("({body})")
        }
        Value::Ctor { name, arg: None } => name.clone(),
        Value::Ctor {
            name,
            arg: Some(arg),
        } => {
            if atomic(arg) {
                format!("{name} {}", render_value(arg))
            } else {
                format!("{name} ({})", render_value(arg))
            }
        }
        Value::CtorFun(_)
        | Value::Fn { .. }
        | Value::Rec { .. }
        | Value::ValRec { .. }
        | Value::Prim(_) => "fn".into(),
    }
}

fn atomic(value: &Value) -> bool {
    !matches!(value, Value::Ctor { arg: Some(_), .. })
}

fn render_real(n: f64) -> String {
    if n.is_nan() {
        return "nan".into();
    }
    if n.is_infinite() {
        return if n.is_sign_negative() {
            "~inf".into()
        } else {
            "inf".into()
        };
    }
    let neg = n.is_sign_negative();
    let mut body = format!("{}", n.abs());
    if !body.contains('.') && !body.contains('e') && !body.contains('E') {
        body.push_str(".0");
    }
    if neg { format!("~{body}") } else { body }
}

fn escape_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        out.push_str(&escape_char(c));
    }
    out.push('"');
    out
}

fn escape_char(c: char) -> String {
    match c {
        '\\' => "\\\\".into(),
        '"' => "\\\"".into(),
        '\n' => "\\n".into(),
        '\t' => "\\t".into(),
        '\r' => "\\r".into(),
        c if (c as u32) < 32 => format!("\\{:03}", c as u32),
        c => c.to_string(),
    }
}
