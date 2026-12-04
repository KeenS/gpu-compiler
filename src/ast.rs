use crate::error::Span;

#[derive(Clone, Debug)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Clone, Debug)]
pub enum Item {
    Decl(Decl),
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct Decl {
    pub span: Span,
    pub node: DeclNode,
}

#[derive(Clone, Debug)]
pub enum DeclNode {
    Val {
        rec_: bool,
        binds: Vec<ValBind>,
    },
    Fun {
        binds: Vec<FunBind>,
    },
    Type {
        binds: Vec<TypeBind>,
    },
    Datatype {
        binds: Vec<DataBind>,
    },
    /// Parser already applied these; kept so the elaborator can ignore them.
    Fixity {
        names: Vec<String>,
    },
}

#[derive(Clone, Debug)]
pub struct ValBind {
    pub pat: Pat,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FunBind {
    pub name: String,
    pub clauses: Vec<FunClause>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FunClause {
    /// Argument patterns, left to right. An infix clause is one tuple pattern.
    pub pats: Vec<Pat>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct TypeBind {
    pub tyvars: Vec<TyVar>,
    pub name: String,
    pub ty: Ty,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct DataBind {
    pub tyvars: Vec<TyVar>,
    pub name: String,
    pub ctors: Vec<Ctor>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Ctor {
    pub name: String,
    pub arg: Option<Ty>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct TyVar {
    pub name: String,
    pub eq: bool,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub span: Span,
    pub node: ExprNode,
}

#[derive(Clone, Debug)]
pub enum ExprNode {
    LitInt(i64),
    LitReal(f64),
    LitString(String),
    LitChar(char),
    LitUnit,
    Var(String),
    App(Box<Expr>, Box<Expr>),
    Tuple(Vec<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Andalso(Box<Expr>, Box<Expr>),
    Orelse(Box<Expr>, Box<Expr>),
    Fn(Vec<MatchArm>),
    Case(Box<Expr>, Vec<MatchArm>),
    Let(Vec<Decl>, Box<Expr>),
    Seq(Vec<Expr>),
    Ascribe(Box<Expr>, Ty),
}

#[derive(Clone, Debug)]
pub struct MatchArm {
    pub pat: Pat,
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Pat {
    pub span: Span,
    pub node: PatNode,
}

#[derive(Clone, Debug)]
pub enum PatNode {
    Wild,
    Var(String),
    LitInt(i64),
    LitString(String),
    LitChar(char),
    /// `()` .
    Unit,
    Tuple(Vec<Pat>),
    /// `name` or `name pat`. Infix constructors are stored as a constructor
    /// applied to a tuple pattern, matching the type `'a * 'b -> ...`.
    Con(String, Option<Box<Pat>>),
    Ascribe(Box<Pat>, Ty),
}

#[derive(Clone, Debug)]
pub struct Ty {
    pub span: Span,
    pub node: TyNode,
}

#[derive(Clone, Debug)]
pub enum TyNode {
    Var(String, bool),
    Named(String, Vec<Ty>),
    Arrow(Box<Ty>, Box<Ty>),
    Tuple(Vec<Ty>),
}

impl Expr {
    pub fn new(span: Span, node: ExprNode) -> Self {
        Self { span, node }
    }
}

impl Pat {
    pub fn new(span: Span, node: PatNode) -> Self {
        Self { span, node }
    }
}

impl Ty {
    pub fn new(span: Span, node: TyNode) -> Self {
        Self { span, node }
    }
}
