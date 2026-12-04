//! Recursive-descent parser for a subset of the Standard ML core.
//!
//! Fixity and constructor arity are tracked in a scope stack because both are
//! lexical: `infix` and `datatype` change how the following text is parsed,
//! and a `let` pops those changes at `end`.

use std::collections::HashMap;

use crate::ast::*;
use crate::error::{Error, Result, Span};
use crate::token::{Token, TokenKind};

#[derive(Clone, Copy)]
struct Fixity {
    prec: u8,
    right: bool,
}

struct Frame {
    /// `None` shadows an outer fixity (`nonfix`).
    fixity: HashMap<String, Option<Fixity>>,
    /// Arity 0 or 1. Infix constructors such as `::` have arity 1.
    ctors: HashMap<String, u8>,
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    frames: Vec<Frame>,
}

impl Parser {
    pub fn parse(tokens: Vec<Token>) -> Result<Program> {
        let mut p = Parser {
            tokens,
            pos: 0,
            frames: vec![basis_frame()],
        };
        p.parse_program()
    }

    fn parse_program(&mut self) -> Result<Program> {
        let mut items = Vec::new();
        while !self.at(&TokenKind::Eof) {
            if self.eat_kind(&TokenKind::Semi) {
                continue;
            }
            if self.peek().kind.starts_decl() {
                items.push(Item::Decl(self.parse_decl()?));
            } else {
                items.push(Item::Expr(self.parse_exp()?));
            }
        }
        Ok(Program { items })
    }

    fn parse_decl(&mut self) -> Result<Decl> {
        let span = self.peek().span;
        match &self.peek().kind {
            TokenKind::Val => self.parse_val(),
            TokenKind::Fun => self.parse_fun(),
            TokenKind::Type => self.parse_type(),
            TokenKind::Datatype => self.parse_datatype(),
            TokenKind::Infix => self.parse_fixity(false),
            TokenKind::Infixr => self.parse_fixity(true),
            TokenKind::Nonfix => self.parse_nonfix(),
            TokenKind::Abstype
            | TokenKind::Exception
            | TokenKind::Local
            | TokenKind::Open
            | TokenKind::Withtype => {
                let name = format!("{:?}", self.peek().kind).to_ascii_lowercase();
                Err(self.error(span, format!("{name} declarations are not supported")))
            }
            _ => Err(self.error(span, "expected a declaration")),
        }
    }

    fn parse_val(&mut self) -> Result<Decl> {
        let start = self.bump().span;
        let rec_ = self.eat_kind(&TokenKind::Rec);
        let mut binds = vec![self.parse_valbind()?];
        while self.eat_kind(&TokenKind::And) {
            binds.push(self.parse_valbind()?);
        }
        let end = binds.last().map(|b| b.span).unwrap_or(start);
        Ok(Decl {
            span: start.merge(end),
            node: DeclNode::Val { rec_, binds },
        })
    }

    fn parse_valbind(&mut self) -> Result<ValBind> {
        let pat = self.parse_pat()?;
        self.expect(&TokenKind::Equals, "expected '=' after a val pattern")?;
        let expr = self.parse_exp()?;
        let span = pat.span.merge(expr.span);
        Ok(ValBind { pat, expr, span })
    }

    fn parse_fun(&mut self) -> Result<Decl> {
        let start = self.bump().span;
        let mut binds = vec![self.parse_funbind()?];
        while self.eat_kind(&TokenKind::And) {
            binds.push(self.parse_funbind()?);
        }
        let end = binds.last().map(|b| b.span).unwrap_or(start);
        Ok(Decl {
            span: start.merge(end),
            node: DeclNode::Fun { binds },
        })
    }

    fn parse_funbind(&mut self) -> Result<FunBind> {
        let first = self.parse_funclause()?;
        let name = first.name.clone();
        let mut span = first.span;
        let mut clauses = vec![first.clause];
        while self.at(&TokenKind::Bar) {
            self.bump();
            let next = self.parse_funclause()?;
            if next.name != name {
                return Err(self.error(
                    next.span,
                    format!(
                        "clause defines '{name_next}', expected '{name}'",
                        name_next = next.name
                    ),
                ));
            }
            span = span.merge(next.span);
            clauses.push(next.clause);
        }
        Ok(FunBind {
            name,
            clauses,
            span,
        })
    }

    fn parse_funclause(&mut self) -> Result<ParsedClause> {
        let start = self.peek().span;
        if self.eat_kind(&TokenKind::Op) {
            let name = self.parse_vid()?;
            let mut pats = Vec::new();
            while self.starts_atpat() {
                pats.push(self.parse_atpat()?);
            }
            if pats.is_empty() {
                return Err(self.error(start, "a function clause needs an argument pattern"));
            }
            self.expect(&TokenKind::Equals, "expected '=' in a function clause")?;
            let body = self.parse_exp()?;
            return Ok(ParsedClause {
                name,
                clause: FunClause {
                    pats,
                    span: start.merge(body.span),
                    body,
                },
                span: start.merge(self.prev_span()),
            });
        }
        if self.lookahead_infix_clause() {
            let left = self.parse_atpat()?;
            let name = self.parse_vid()?;
            let right = self.parse_atpat()?;
            self.expect(&TokenKind::Equals, "expected '=' in a function clause")?;
            let body = self.parse_exp()?;
            let pat = Pat::new(
                left.span.merge(right.span),
                PatNode::Tuple(vec![left, right]),
            );
            let span = start.merge(body.span);
            return Ok(ParsedClause {
                name,
                clause: FunClause {
                    pats: vec![pat],
                    body,
                    span,
                },
                span,
            });
        }
        let name = self.parse_vid()?;
        let mut pats = Vec::new();
        while self.starts_atpat() {
            pats.push(self.parse_atpat()?);
        }
        if pats.is_empty() {
            return Err(self.error(
                start,
                "a function clause needs an argument pattern (use `val` to bind a value)",
            ));
        }
        self.expect(&TokenKind::Equals, "expected '=' in a function clause")?;
        let body = self.parse_exp()?;
        let span = start.merge(body.span);
        Ok(ParsedClause {
            name,
            clause: FunClause { pats, body, span },
            span,
        })
    }

    fn lookahead_infix_clause(&self) -> bool {
        let Some(after_left) = self.skip_atpat(self.pos) else {
            return false;
        };
        let Some(name) = self.vid_at(after_left) else {
            return false;
        };
        if self.lookup_fixity(&name).is_none() {
            return false;
        }
        let after_op = after_left + 1;
        self.skip_atpat(after_op).is_some()
    }

    fn skip_atpat(&self, i: usize) -> Option<usize> {
        let tok = self.tokens.get(i)?;
        match &tok.kind {
            TokenKind::Wild | TokenKind::Int(_) | TokenKind::String(_) | TokenKind::Char(_) => {
                Some(i + 1)
            }
            TokenKind::Real(_) => Some(i + 1),
            TokenKind::Op => {
                let n = self.vid_at(i + 1)?;
                let _ = n;
                Some(i + 2)
            }
            TokenKind::Ident(_) | TokenKind::Sym(_) => Some(i + 1),
            TokenKind::LParen => {
                skip_balanced(&self.tokens, i, &TokenKind::LParen, &TokenKind::RParen)
            }
            TokenKind::LBrack => {
                skip_balanced(&self.tokens, i, &TokenKind::LBrack, &TokenKind::RBrack)
            }
            _ => None,
        }
    }

    fn parse_type(&mut self) -> Result<Decl> {
        let start = self.bump().span;
        let mut binds = Vec::new();
        loop {
            binds.push(self.parse_typebind()?);
            if !self.eat_kind(&TokenKind::And) {
                break;
            }
        }
        let end = binds.last().map(|b| b.span).unwrap_or(start);
        Ok(Decl {
            span: start.merge(end),
            node: DeclNode::Type { binds },
        })
    }

    fn parse_typebind(&mut self) -> Result<TypeBind> {
        let start = self.peek().span;
        let tyvars = self.parse_tyvarseq()?;
        let name = self.expect_tycon_name()?;
        self.expect(&TokenKind::Equals, "expected '=' in a type declaration")?;
        let ty = self.parse_ty()?;
        Ok(TypeBind {
            span: start.merge(ty.span),
            tyvars,
            name,
            ty,
        })
    }

    fn parse_datatype(&mut self) -> Result<Decl> {
        let start = self.bump().span;
        let mut binds = Vec::new();
        loop {
            binds.push(self.parse_databind()?);
            if !self.eat_kind(&TokenKind::And) {
                break;
            }
        }
        for b in &binds {
            for c in &b.ctors {
                let arity = if c.arg.is_some() { 1 } else { 0 };
                self.define_ctor(&c.name, arity);
            }
        }
        let end = binds.last().map(|b| b.span).unwrap_or(start);
        Ok(Decl {
            span: start.merge(end),
            node: DeclNode::Datatype { binds },
        })
    }

    fn parse_databind(&mut self) -> Result<DataBind> {
        let start = self.peek().span;
        let tyvars = self.parse_tyvarseq()?;
        let name = self.expect_tycon_name()?;
        self.expect(&TokenKind::Equals, "expected '=' in a datatype declaration")?;
        let mut ctors = vec![self.parse_ctor()?];
        while self.eat_kind(&TokenKind::Bar) {
            ctors.push(self.parse_ctor()?);
        }
        let end = ctors.last().map(|c| c.span).unwrap_or(start);
        Ok(DataBind {
            tyvars,
            name,
            ctors,
            span: start.merge(end),
        })
    }

    fn parse_ctor(&mut self) -> Result<Ctor> {
        let start = self.peek().span;
        let _ = self.eat_kind(&TokenKind::Op);
        let name = self.parse_vid()?;
        let arg = if self.eat_kind(&TokenKind::Of) {
            Some(self.parse_ty()?)
        } else {
            None
        };
        let end = arg.as_ref().map(|t| t.span).unwrap_or(start);
        Ok(Ctor {
            name,
            arg,
            span: start.merge(end),
        })
    }

    fn parse_fixity(&mut self, right: bool) -> Result<Decl> {
        let start = self.bump().span;
        let prec = if let TokenKind::Int(n) = self.peek().kind {
            if !(0..=9).contains(&n) {
                return Err(self.error(self.peek().span, "infix precedence must be 0..9"));
            }
            self.bump();
            n as u8
        } else {
            0
        };
        let mut names = Vec::new();
        while let Some(name) = self.try_vid() {
            names.push(name);
        }
        if names.is_empty() {
            return Err(self.error(start, "expected an identifier after infix"));
        }
        let fix = Fixity { prec, right };
        for n in &names {
            self.define_fixity(n, Some(fix));
        }
        Ok(Decl {
            span: start,
            node: DeclNode::Fixity { names },
        })
    }

    fn parse_nonfix(&mut self) -> Result<Decl> {
        let start = self.bump().span;
        let mut names = Vec::new();
        while let Some(name) = self.try_vid() {
            names.push(name);
        }
        if names.is_empty() {
            return Err(self.error(start, "expected an identifier after nonfix"));
        }
        for n in &names {
            self.define_fixity(n, None);
        }
        Ok(Decl {
            span: start,
            node: DeclNode::Fixity { names },
        })
    }

    fn parse_exp(&mut self) -> Result<Expr> {
        let span = self.peek().span;
        match &self.peek().kind {
            TokenKind::If => self.parse_if(),
            TokenKind::Fn => self.parse_fn(),
            TokenKind::Case => self.parse_case(),
            TokenKind::While => Err(self.error(span, "`while` is not supported")),
            TokenKind::Raise => Err(self.error(span, "`raise` is not supported")),
            TokenKind::Handle => Err(self.error(span, "`handle` is not supported")),
            _ => self.parse_orelse(),
        }
    }

    fn parse_if(&mut self) -> Result<Expr> {
        let start = self.bump().span;
        let cond = self.parse_exp()?;
        self.expect(&TokenKind::Then, "expected 'then'")?;
        let yes = self.parse_exp()?;
        self.expect(&TokenKind::Else, "expected 'else'")?;
        let no = self.parse_exp()?;
        let span = start.merge(no.span);
        Ok(Expr::new(
            span,
            ExprNode::If(Box::new(cond), Box::new(yes), Box::new(no)),
        ))
    }

    fn parse_fn(&mut self) -> Result<Expr> {
        let start = self.bump().span;
        let arms = self.parse_match()?;
        let end = arms.last().map(|a| a.span).unwrap_or(start);
        Ok(Expr::new(start.merge(end), ExprNode::Fn(arms)))
    }

    fn parse_case(&mut self) -> Result<Expr> {
        let start = self.bump().span;
        let scrut = self.parse_exp()?;
        self.expect(&TokenKind::Of, "expected 'of'")?;
        let arms = self.parse_match()?;
        let end = arms.last().map(|a| a.span).unwrap_or(start);
        Ok(Expr::new(
            start.merge(end),
            ExprNode::Case(Box::new(scrut), arms),
        ))
    }

    fn parse_match(&mut self) -> Result<Vec<MatchArm>> {
        let mut arms = vec![self.parse_arm()?];
        while self.eat_kind(&TokenKind::Bar) {
            arms.push(self.parse_arm()?);
        }
        Ok(arms)
    }

    fn parse_arm(&mut self) -> Result<MatchArm> {
        let pat = self.parse_pat()?;
        self.expect(&TokenKind::DArrow, "expected '=>'")?;
        let body = self.parse_exp()?;
        let span = pat.span.merge(body.span);
        Ok(MatchArm { pat, body, span })
    }

    fn parse_orelse(&mut self) -> Result<Expr> {
        let mut left = self.parse_andalso()?;
        while self.eat_kind(&TokenKind::Orelse) {
            let right = self.parse_andalso()?;
            let span = left.span.merge(right.span);
            left = Expr::new(span, ExprNode::Orelse(Box::new(left), Box::new(right)));
        }
        Ok(left)
    }

    fn parse_andalso(&mut self) -> Result<Expr> {
        let mut left = self.parse_ascribe()?;
        while self.eat_kind(&TokenKind::Andalso) {
            let right = self.parse_ascribe()?;
            let span = left.span.merge(right.span);
            left = Expr::new(span, ExprNode::Andalso(Box::new(left), Box::new(right)));
        }
        Ok(left)
    }

    fn parse_ascribe(&mut self) -> Result<Expr> {
        let mut expr = self.parse_infix(0)?;
        while self.eat_kind(&TokenKind::Colon) {
            let ty = self.parse_ty()?;
            let span = expr.span.merge(ty.span);
            expr = Expr::new(span, ExprNode::Ascribe(Box::new(expr), ty));
        }
        Ok(expr)
    }

    fn parse_infix(&mut self, min: u8) -> Result<Expr> {
        let mut left = self.parse_app()?;
        loop {
            let Some((name, fix)) = self.peek_infix() else {
                break;
            };
            if fix.prec < min {
                break;
            }
            let op_span = self.bump().span;
            let next_min = if fix.right { fix.prec } else { fix.prec + 1 };
            let right = self.parse_infix(next_min)?;
            left = infix_app(name, left, right, op_span);
        }
        Ok(left)
    }

    fn parse_app(&mut self) -> Result<Expr> {
        let mut fun = self.parse_atexp()?;
        while self.starts_atexp() {
            let arg = self.parse_atexp()?;
            let span = fun.span.merge(arg.span);
            fun = Expr::new(span, ExprNode::App(Box::new(fun), Box::new(arg)));
        }
        Ok(fun)
    }

    fn parse_atexp(&mut self) -> Result<Expr> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                Ok(Expr::new(tok.span, ExprNode::LitInt(n)))
            }
            TokenKind::Real(n) => {
                self.bump();
                Ok(Expr::new(tok.span, ExprNode::LitReal(n)))
            }
            TokenKind::String(s) => {
                self.bump();
                Ok(Expr::new(tok.span, ExprNode::LitString(s)))
            }
            TokenKind::Char(c) => {
                self.bump();
                Ok(Expr::new(tok.span, ExprNode::LitChar(c)))
            }
            TokenKind::Op => {
                self.bump();
                let name = self.parse_vid()?;
                let span = tok.span.merge(self.prev_span());
                Ok(Expr::new(span, ExprNode::Var(name)))
            }
            TokenKind::Ident(s) | TokenKind::Sym(s) => {
                if self.lookup_fixity(&s).is_some() {
                    return Err(self.error(
                        tok.span,
                        format!("infix identifier '{s}' needs 'op' when used as a value"),
                    ));
                }
                self.bump();
                Ok(Expr::new(tok.span, ExprNode::Var(s)))
            }
            TokenKind::LParen => self.parse_paren_exp(),
            TokenKind::LBrack => self.parse_list_exp(),
            TokenKind::Let => self.parse_let(),
            TokenKind::LBrace => Err(self.error(tok.span, "record expressions are not supported")),
            TokenKind::Hash => Err(self.error(tok.span, "record selectors are not supported")),
            TokenKind::Dot => Err(self.error(tok.span, "qualified names are not supported")),
            _ => Err(self.error(tok.span, "expected an expression")),
        }
    }

    fn parse_paren_exp(&mut self) -> Result<Expr> {
        let start = self.bump().span;
        if self.eat_kind(&TokenKind::RParen) {
            return Ok(Expr::new(start.merge(self.prev_span()), ExprNode::LitUnit));
        }
        let first = self.parse_exp()?;
        if self.at(&TokenKind::Comma) {
            let mut xs = vec![first];
            while self.eat_kind(&TokenKind::Comma) {
                xs.push(self.parse_exp()?);
            }
            self.expect(&TokenKind::RParen, "expected ')'")?;
            let span = start.merge(self.prev_span());
            return Ok(Expr::new(span, ExprNode::Tuple(xs)));
        }
        if self.at(&TokenKind::Semi) {
            let mut xs = vec![first];
            while self.eat_kind(&TokenKind::Semi) {
                if self.at(&TokenKind::RParen) {
                    break;
                }
                xs.push(self.parse_exp()?);
            }
            self.expect(&TokenKind::RParen, "expected ')'")?;
            let span = start.merge(self.prev_span());
            return Ok(Expr::new(span, ExprNode::Seq(xs)));
        }
        self.expect(&TokenKind::RParen, "expected ')'")?;
        Ok(first)
    }

    fn parse_list_exp(&mut self) -> Result<Expr> {
        let start = self.bump().span;
        if self.eat_kind(&TokenKind::RBrack) {
            let span = start.merge(self.prev_span());
            return Ok(Expr::new(span, ExprNode::Var("nil".into())));
        }
        let mut xs = vec![self.parse_exp()?];
        while self.eat_kind(&TokenKind::Comma) {
            xs.push(self.parse_exp()?);
        }
        self.expect(&TokenKind::RBrack, "expected ']'")?;
        let end = self.prev_span();
        let mut acc = Expr::new(end, ExprNode::Var("nil".into()));
        for elem in xs.into_iter().rev() {
            acc = infix_app("::".into(), elem, acc, end);
        }
        acc.span = start.merge(end);
        Ok(acc)
    }

    fn parse_let(&mut self) -> Result<Expr> {
        let start = self.bump().span;
        self.push_frame();
        let decls = self.parse_decls_until(&TokenKind::In)?;
        self.expect(&TokenKind::In, "expected 'in'")?;
        let body = self.parse_seq_until_end()?;
        self.expect(&TokenKind::End, "expected 'end'")?;
        self.pop_frame();
        let span = start.merge(self.prev_span());
        Ok(Expr::new(span, ExprNode::Let(decls, Box::new(body))))
    }

    fn parse_seq_until_end(&mut self) -> Result<Expr> {
        let first = self.parse_exp()?;
        if !self.at(&TokenKind::Semi) {
            return Ok(first);
        }
        let mut xs = vec![first];
        while self.eat_kind(&TokenKind::Semi) {
            if self.at(&TokenKind::End) {
                break;
            }
            xs.push(self.parse_exp()?);
        }
        let span = xs.first().unwrap().span.merge(xs.last().unwrap().span);
        Ok(Expr::new(span, ExprNode::Seq(xs)))
    }

    fn parse_decls_until(&mut self, end: &TokenKind) -> Result<Vec<Decl>> {
        let mut decls = Vec::new();
        while !self.at(end) && !self.at(&TokenKind::Eof) {
            if self.eat_kind(&TokenKind::Semi) {
                continue;
            }
            if !self.peek().kind.starts_decl() {
                return Err(self.error(self.peek().span, "expected a declaration"));
            }
            decls.push(self.parse_decl()?);
        }
        Ok(decls)
    }

    fn parse_pat(&mut self) -> Result<Pat> {
        let mut pat = self.parse_infpat(0)?;
        while self.eat_kind(&TokenKind::Colon) {
            let ty = self.parse_ty()?;
            let span = pat.span.merge(ty.span);
            pat = Pat::new(span, PatNode::Ascribe(Box::new(pat), ty));
        }
        Ok(pat)
    }

    fn parse_infpat(&mut self, min: u8) -> Result<Pat> {
        let mut left = self.parse_conpat()?;
        loop {
            let Some((name, fix)) = self.peek_infix_ctor() else {
                break;
            };
            if fix.prec < min {
                break;
            }
            self.bump();
            let next_min = if fix.right { fix.prec } else { fix.prec + 1 };
            let right = self.parse_infpat(next_min)?;
            let span = left.span.merge(right.span);
            let tuple = Pat::new(span, PatNode::Tuple(vec![left, right]));
            left = Pat::new(span, PatNode::Con(name, Some(Box::new(tuple))));
        }
        Ok(left)
    }

    fn parse_conpat(&mut self) -> Result<Pat> {
        if self.eat_kind(&TokenKind::Op) {
            let start = self.prev_span();
            let name = self.parse_vid()?;
            return self.finish_con_or_var(name, start, true);
        }
        if let Some(name) = self.peek_vid() {
            if self.lookup_ctor(&name) == Some(1) && self.con_arg_follows() {
                let start = self.bump().span;
                let arg = self.parse_atpat()?;
                let span = start.merge(arg.span);
                return Ok(Pat::new(span, PatNode::Con(name, Some(Box::new(arg)))));
            }
        }
        self.parse_atpat()
    }

    fn finish_con_or_var(&mut self, name: String, start: Span, from_op: bool) -> Result<Pat> {
        match self.lookup_ctor(&name) {
            Some(1) if self.starts_atpat() => {
                let arg = self.parse_atpat()?;
                let span = start.merge(arg.span);
                Ok(Pat::new(span, PatNode::Con(name, Some(Box::new(arg)))))
            }
            Some(0) => Ok(Pat::new(
                start.merge(self.prev_span()),
                PatNode::Con(name, None),
            )),
            Some(1) => Err(self.error(start, format!("constructor '{name}' expects an argument"))),
            _ if from_op => Ok(Pat::new(start.merge(self.prev_span()), PatNode::Var(name))),
            _ => Ok(Pat::new(start, PatNode::Var(name))),
        }
    }

    /// A unary constructor is applied only when an atomic pattern really follows,
    /// and that pattern is not `=` / `=>` / a bar that closes the clause.
    fn con_arg_follows(&self) -> bool {
        let i = self.pos + 1;
        let Some(tok) = self.tokens.get(i) else {
            return false;
        };
        match &tok.kind {
            TokenKind::Wild
            | TokenKind::Int(_)
            | TokenKind::Real(_)
            | TokenKind::String(_)
            | TokenKind::Char(_)
            | TokenKind::LParen
            | TokenKind::LBrack
            | TokenKind::Op => true,
            TokenKind::Ident(s) | TokenKind::Sym(s) => {
                !(self.lookup_fixity(s).is_some() && self.lookup_ctor(s).is_some())
            }
            _ => false,
        }
    }

    fn parse_atpat(&mut self) -> Result<Pat> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Wild => {
                self.bump();
                Ok(Pat::new(tok.span, PatNode::Wild))
            }
            TokenKind::Int(n) => {
                self.bump();
                Ok(Pat::new(tok.span, PatNode::LitInt(n)))
            }
            TokenKind::String(s) => {
                self.bump();
                Ok(Pat::new(tok.span, PatNode::LitString(s)))
            }
            TokenKind::Char(c) => {
                self.bump();
                Ok(Pat::new(tok.span, PatNode::LitChar(c)))
            }
            TokenKind::Real(_) => {
                Err(self.error(tok.span, "real literals cannot appear in patterns"))
            }
            TokenKind::LParen => self.parse_paren_pat(),
            TokenKind::LBrack => self.parse_list_pat(),
            TokenKind::Op => {
                self.bump();
                let name = self.parse_vid()?;
                self.finish_con_or_var(name, tok.span, true)
            }
            TokenKind::Ident(s) | TokenKind::Sym(s) => {
                self.bump();
                match self.lookup_ctor(&s) {
                    Some(0) => Ok(Pat::new(tok.span, PatNode::Con(s, None))),
                    Some(1) => {
                        Err(self.error(tok.span, format!("constructor '{s}' expects an argument")))
                    }
                    _ => Ok(Pat::new(tok.span, PatNode::Var(s))),
                }
            }
            TokenKind::As => Err(self.error(tok.span, "`as` patterns are not supported")),
            _ => Err(self.error(tok.span, "expected a pattern")),
        }
    }

    fn parse_paren_pat(&mut self) -> Result<Pat> {
        let start = self.bump().span;
        if self.eat_kind(&TokenKind::RParen) {
            return Ok(Pat::new(start.merge(self.prev_span()), PatNode::Unit));
        }
        let first = self.parse_pat()?;
        if self.at(&TokenKind::Comma) {
            let mut ps = vec![first];
            while self.eat_kind(&TokenKind::Comma) {
                ps.push(self.parse_pat()?);
            }
            self.expect(&TokenKind::RParen, "expected ')'")?;
            let span = start.merge(self.prev_span());
            return Ok(Pat::new(span, PatNode::Tuple(ps)));
        }
        self.expect(&TokenKind::RParen, "expected ')'")?;
        Ok(first)
    }

    fn parse_list_pat(&mut self) -> Result<Pat> {
        let start = self.bump().span;
        if self.eat_kind(&TokenKind::RBrack) {
            return Ok(Pat::new(
                start.merge(self.prev_span()),
                PatNode::Con("nil".into(), None),
            ));
        }
        let mut ps = vec![self.parse_pat()?];
        while self.eat_kind(&TokenKind::Comma) {
            ps.push(self.parse_pat()?);
        }
        self.expect(&TokenKind::RBrack, "expected ']'")?;
        let end = self.prev_span();
        let mut acc = Pat::new(end, PatNode::Con("nil".into(), None));
        for elem in ps.into_iter().rev() {
            let span = elem.span.merge(acc.span);
            let tuple = Pat::new(span, PatNode::Tuple(vec![elem, acc]));
            acc = Pat::new(span, PatNode::Con("::".into(), Some(Box::new(tuple))));
        }
        acc.span = start.merge(end);
        Ok(acc)
    }

    fn parse_ty(&mut self) -> Result<Ty> {
        let left = self.parse_ty_tuple()?;
        if self.eat_kind(&TokenKind::Arrow) {
            let right = self.parse_ty()?;
            let span = left.span.merge(right.span);
            return Ok(Ty::new(
                span,
                TyNode::Arrow(Box::new(left), Box::new(right)),
            ));
        }
        Ok(left)
    }

    fn parse_ty_tuple(&mut self) -> Result<Ty> {
        let mut xs = vec![self.parse_ty_app()?];
        while self.at_star() {
            self.bump();
            xs.push(self.parse_ty_app()?);
        }
        if xs.len() == 1 {
            Ok(xs.remove(0))
        } else {
            let span = xs.first().unwrap().span.merge(xs.last().unwrap().span);
            Ok(Ty::new(span, TyNode::Tuple(xs)))
        }
    }

    fn parse_ty_app(&mut self) -> Result<Ty> {
        let mut ty = self.parse_atty()?;
        while self.is_tycon_next() {
            let name = self.expect_tycon_name()?;
            let span = ty.span.merge(self.prev_span());
            ty = Ty::new(span, TyNode::Named(name, vec![ty]));
        }
        Ok(ty)
    }

    fn parse_atty(&mut self) -> Result<Ty> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::LParen => {
                self.bump();
                if self.eat_kind(&TokenKind::RParen) {
                    return Err(self.error(tok.span, "`()` is not a type; use `unit`"));
                }
                let first = self.parse_ty()?;
                if self.eat_kind(&TokenKind::Comma) {
                    let mut args = vec![first];
                    loop {
                        args.push(self.parse_ty()?);
                        if !self.eat_kind(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "expected ')'")?;
                    let name = self.expect_tycon_name()?;
                    let mut ty =
                        Ty::new(tok.span.merge(self.prev_span()), TyNode::Named(name, args));
                    while self.is_tycon_next() {
                        let name = self.expect_tycon_name()?;
                        let span = ty.span.merge(self.prev_span());
                        ty = Ty::new(span, TyNode::Named(name, vec![ty]));
                    }
                    return Ok(ty);
                }
                self.expect(&TokenKind::RParen, "expected ')'")?;
                Ok(first)
            }
            TokenKind::Ident(s) => {
                self.bump();
                if let Some(tv) = tyvar_of(&s, tok.span) {
                    Ok(Ty::new(tok.span, TyNode::Var(tv.name, tv.eq)))
                } else {
                    Ok(Ty::new(tok.span, TyNode::Named(s, vec![])))
                }
            }
            _ => Err(self.error(tok.span, "expected a type")),
        }
    }

    fn parse_tyvarseq(&mut self) -> Result<Vec<TyVar>> {
        if self.at(&TokenKind::LParen) && self.paren_starts_tyvars() {
            self.bump();
            let mut vs = vec![self.expect_tyvar()?];
            while self.eat_kind(&TokenKind::Comma) {
                vs.push(self.expect_tyvar()?);
            }
            self.expect(&TokenKind::RParen, "expected ')' after type variables")?;
            return Ok(vs);
        }
        if self.peek_is_tyvar() {
            return Ok(vec![self.expect_tyvar()?]);
        }
        Ok(Vec::new())
    }

    fn paren_starts_tyvars(&self) -> bool {
        match self.tokens.get(self.pos + 1).map(|t| &t.kind) {
            Some(TokenKind::Ident(s)) => s.starts_with('\''),
            _ => false,
        }
    }

    fn peek_is_tyvar(&self) -> bool {
        match &self.peek().kind {
            TokenKind::Ident(s) => s.starts_with('\''),
            _ => false,
        }
    }

    fn expect_tyvar(&mut self) -> Result<TyVar> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                tyvar_of(&s, tok.span)
                    .ok_or_else(|| self.error(tok.span, "expected a type variable"))
            }
            _ => Err(self.error(tok.span, "expected a type variable")),
        }
    }

    fn expect_tycon_name(&mut self) -> Result<String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) if !s.starts_with('\'') => {
                self.bump();
                Ok(s)
            }
            _ => Err(self.error(tok.span, "expected a type name")),
        }
    }

    fn is_tycon_next(&self) -> bool {
        match &self.peek().kind {
            TokenKind::Ident(s) => !s.starts_with('\''),
            _ => false,
        }
    }

    fn at_star(&self) -> bool {
        matches!(&self.peek().kind, TokenKind::Sym(s) if s == "*")
    }

    fn starts_atexp(&self) -> bool {
        if self.peek_infix().is_some() {
            return false;
        }
        matches!(
            self.peek().kind,
            TokenKind::Int(_)
                | TokenKind::Real(_)
                | TokenKind::String(_)
                | TokenKind::Char(_)
                | TokenKind::Ident(_)
                | TokenKind::Sym(_)
                | TokenKind::Op
                | TokenKind::LParen
                | TokenKind::LBrack
                | TokenKind::Let
                | TokenKind::LBrace
                | TokenKind::Hash
        )
    }

    fn starts_atpat(&self) -> bool {
        match &self.peek().kind {
            TokenKind::Wild
            | TokenKind::Int(_)
            | TokenKind::String(_)
            | TokenKind::Char(_)
            | TokenKind::LParen
            | TokenKind::LBrack
            | TokenKind::Op => true,
            TokenKind::Real(_) => true,
            TokenKind::Ident(s) | TokenKind::Sym(s) => {
                !(self.lookup_fixity(s).is_some() && self.lookup_ctor(s) == Some(1))
            }
            _ => false,
        }
    }

    fn peek_infix(&self) -> Option<(String, Fixity)> {
        let name = match &self.peek().kind {
            TokenKind::Equals => "=".to_string(),
            TokenKind::Ident(s) | TokenKind::Sym(s) => s.clone(),
            _ => return None,
        };
        let fix = self.lookup_fixity(&name)?;
        Some((name, fix))
    }

    fn peek_infix_ctor(&self) -> Option<(String, Fixity)> {
        let (name, fix) = self.peek_infix()?;
        if self.lookup_ctor(&name) == Some(1) {
            Some((name, fix))
        } else {
            None
        }
    }

    fn parse_vid(&mut self) -> Result<String> {
        if let Some(name) = self.try_vid() {
            Ok(name)
        } else {
            Err(self.error(self.peek().span, "expected an identifier"))
        }
    }

    fn try_vid(&mut self) -> Option<String> {
        let name = self.peek_vid()?;
        self.bump();
        Some(name)
    }

    fn peek_vid(&self) -> Option<String> {
        self.vid_at(self.pos)
    }

    fn vid_at(&self, i: usize) -> Option<String> {
        match self.tokens.get(i).map(|t| &t.kind) {
            Some(TokenKind::Ident(s) | TokenKind::Sym(s)) => Some(s.clone()),
            Some(TokenKind::Equals) => Some("=".to_string()),
            _ => None,
        }
    }

    fn lookup_fixity(&self, name: &str) -> Option<Fixity> {
        for frame in self.frames.iter().rev() {
            if let Some(slot) = frame.fixity.get(name) {
                return *slot;
            }
        }
        None
    }

    fn lookup_ctor(&self, name: &str) -> Option<u8> {
        for frame in self.frames.iter().rev() {
            if let Some(arity) = frame.ctors.get(name) {
                return Some(*arity);
            }
        }
        None
    }

    fn define_fixity(&mut self, name: &str, fix: Option<Fixity>) {
        self.frames
            .last_mut()
            .unwrap()
            .fixity
            .insert(name.to_string(), fix);
    }

    fn define_ctor(&mut self, name: &str, arity: u8) {
        self.frames
            .last_mut()
            .unwrap()
            .ctors
            .insert(name.to_string(), arity);
    }

    fn push_frame(&mut self) {
        self.frames.push(Frame {
            fixity: HashMap::new(),
            ctors: HashMap::new(),
        });
    }

    fn pop_frame(&mut self) {
        self.frames.pop();
    }

    fn at(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(kind)
    }

    fn eat_kind(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, msg: &str) -> Result<()> {
        if self.eat_kind(kind) {
            Ok(())
        } else {
            Err(self.error(self.peek().span, msg))
        }
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("token stream has EOF"))
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn prev_span(&self) -> Span {
        if self.pos == 0 {
            Span::EMPTY
        } else {
            self.tokens[self.pos - 1].span
        }
    }

    fn error(&self, span: Span, message: impl Into<String>) -> Error {
        Error::new(span, message)
    }
}

struct ParsedClause {
    name: String,
    clause: FunClause,
    span: Span,
}

fn infix_app(name: String, left: Expr, right: Expr, op_span: Span) -> Expr {
    let span = left.span.merge(right.span).merge(op_span);
    let tuple = Expr::new(span, ExprNode::Tuple(vec![left, right]));
    let op = Expr::new(op_span, ExprNode::Var(name));
    Expr::new(span, ExprNode::App(Box::new(op), Box::new(tuple)))
}

fn tyvar_of(name: &str, span: Span) -> Option<TyVar> {
    if !name.starts_with('\'') {
        return None;
    }
    let eq = name.starts_with("''");
    Some(TyVar {
        name: name.to_string(),
        eq,
        span,
    })
}

fn skip_balanced(
    tokens: &[Token],
    open_at: usize,
    open: &TokenKind,
    close: &TokenKind,
) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, tok) in tokens[open_at..].iter().enumerate() {
        if std::mem::discriminant(&tok.kind) == std::mem::discriminant(open) {
            depth += 1;
        } else if std::mem::discriminant(&tok.kind) == std::mem::discriminant(close) {
            depth -= 1;
            if depth == 0 {
                return Some(open_at + offset + 1);
            }
        }
    }
    None
}

fn basis_frame() -> Frame {
    let mut fixity = HashMap::new();
    let mut ctors = HashMap::new();
    let infix = |prec, right| Some(Fixity { prec, right });
    for name in ["::", "@"] {
        fixity.insert(name.into(), infix(5, true));
    }
    for name in ["=", "<>", "<", ">", "<=", ">="] {
        fixity.insert(name.into(), infix(4, false));
    }
    for name in ["+", "-", "^"] {
        fixity.insert(name.into(), infix(6, false));
    }
    for name in ["*", "/", "div", "mod"] {
        fixity.insert(name.into(), infix(7, false));
    }
    ctors.insert("nil".into(), 0);
    ctors.insert("::".into(), 1);
    ctors.insert("true".into(), 0);
    ctors.insert("false".into(), 0);
    Frame { fixity, ctors }
}
