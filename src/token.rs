use crate::error::Span;

/// Lexemes of the Standard ML core subset this compiler accepts.
///
/// Symbolic reserved words (`=`, `=>`, `->`, `|`, `:`, `#`) are their own
/// variants. Other symbols stay [`TokenKind::Sym`] so infix status can be
/// decided by the parser.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Sym(String),
    Int(i64),
    Real(f64),
    String(String),
    Char(char),
    Wild,
    Abstype,
    And,
    Andalso,
    As,
    Case,
    Datatype,
    Do,
    Else,
    End,
    Exception,
    Fn,
    Fun,
    Handle,
    If,
    In,
    Infix,
    Infixr,
    Let,
    Local,
    Nonfix,
    Of,
    Op,
    Open,
    Orelse,
    Raise,
    Rec,
    Sharing,
    Sig,
    Signature,
    Struct,
    Structure,
    Then,
    Type,
    Val,
    While,
    With,
    Withtype,
    LParen,
    RParen,
    LBrack,
    RBrack,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Dot,
    Hash,
    Equals,
    DArrow,
    Arrow,
    Bar,
    Colon,
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl TokenKind {
    pub fn starts_decl(&self) -> bool {
        matches!(
            self,
            TokenKind::Val
                | TokenKind::Fun
                | TokenKind::Type
                | TokenKind::Datatype
                | TokenKind::Infix
                | TokenKind::Infixr
                | TokenKind::Nonfix
                | TokenKind::Abstype
                | TokenKind::Exception
                | TokenKind::Local
                | TokenKind::Open
                | TokenKind::Withtype
        )
    }
}
