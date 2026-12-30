use crate::lang::ast::*;
use crate::lang::error::{HayashiError, Result};
use crate::lang::lexer::{Lexer, Token};

/// Parse one complete formula expression from runtime text.
pub fn parse_formula_text(source: &str) -> Result<Formula> {
    let mut lexer = Lexer::new(source.trim());
    let tokens = lexer
        .tokenize()?
        .into_iter()
        .filter(|(token, _)| token != &Token::Newline)
        .collect();
    let mut parser = Parser::new(tokens);
    let expr = parser.parse_expr()?;
    parser.skip_newlines();
    if parser.peek() != &Token::Eof {
        return Err(HayashiError::Parse {
            line: parser.line(),
            msg: format!(
                "unexpected token after formula: {:?}",
                parser.peek().clone()
            ),
        });
    }
    match expr {
        Expr::Formula(formula) => Ok(formula),
        _ => Err(HayashiError::Parse {
            line: 1,
            msg: "expected a formula containing '~'".into(),
        }),
    }
}

pub struct Parser {
    tokens: Vec<(Token, usize)>,
    pos: usize,
    paren_depth: usize,
    bracket_depth: usize, // rastreia [ ]
    brace_depth: usize,   // rastreia { }
}

impl Parser {
    pub fn new(tokens: Vec<(Token, usize)>) -> Self {
        Self {
            tokens,
            pos: 0,
            paren_depth: 0,
            bracket_depth: 0,
            brace_depth: 0,
        }
    }

    fn peek(&mut self) -> &Token {
        if self.paren_depth > 0 || self.bracket_depth > 0 || self.brace_depth > 0 {
            while self.tokens.get(self.pos).map(|(t, _)| t) == Some(&Token::Newline) {
                self.pos += 1;
            }
        }
        self.tokens
            .get(self.pos)
            .map(|(t, _)| t)
            .unwrap_or(&Token::Eof)
    }

    fn peek_raw_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset).map(|(t, _)| t)
    }

    /// Detects whether `match` at the current position starts a match expression.
    /// `match` is a contextual keyword: it is only a match expression when followed
    /// by a scrutinee and an opening brace at the top level.
    fn is_match_expr(&self) -> bool {
        let Some((Token::Ident(s), _)) = self.tokens.get(self.pos) else {
            return false;
        };
        if s != "match" {
            return false;
        }
        let mut i = self.pos + 1;
        let mut parens = 0;
        let mut brackets = 0;
        let mut braces = 0;
        while let Some((t, _)) = self.tokens.get(i) {
            match t {
                Token::LParen => parens += 1,
                Token::RParen => {
                    if parens > 0 {
                        parens -= 1;
                    } else if parens == 0 && braces == 0 && brackets == 0 {
                        return false;
                    }
                }
                Token::LBracket => brackets += 1,
                Token::RBracket => {
                    if brackets > 0 {
                        brackets -= 1;
                    } else if parens == 0 && braces == 0 && brackets == 0 {
                        return false;
                    }
                }
                Token::LBrace => {
                    if braces == 0 && parens == 0 && brackets == 0 {
                        return true;
                    }
                    braces += 1;
                }
                Token::RBrace if braces > 0 => {
                    braces -= 1;
                }
                Token::RBrace => {}
                Token::Newline | Token::Eof | Token::Comma
                    if parens == 0 && brackets == 0 && braces == 0 =>
                {
                    return false;
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn line(&self) -> usize {
        self.tokens.get(self.pos).map(|(_, l)| *l).unwrap_or(0)
    }

    /// Checks if the next non-Newline token is `|>` (for multi-line pipe continuation).
    fn next_non_newline_is_pipe_right(&self) -> bool {
        let mut i = self.pos;
        while let Some((Token::Newline, _)) = self.tokens.get(i) {
            i += 1;
        }
        matches!(self.tokens.get(i), Some((Token::PipeRight, _)))
    }

    fn advance(&mut self) -> &Token {
        if self.paren_depth > 0 || self.bracket_depth > 0 || self.brace_depth > 0 {
            while self.tokens.get(self.pos).map(|(t, _)| t) == Some(&Token::Newline) {
                self.pos += 1;
            }
        }
        let t = self
            .tokens
            .get(self.pos)
            .map(|(t, _)| t)
            .unwrap_or(&Token::Eof);
        if t == &Token::LParen {
            self.paren_depth += 1;
        }
        if t == &Token::RParen && self.paren_depth > 0 {
            self.paren_depth -= 1;
        }
        if t == &Token::LBracket {
            self.bracket_depth += 1;
        }
        if t == &Token::RBracket && self.bracket_depth > 0 {
            self.bracket_depth -= 1;
        }
        // Note: LBrace/RBrace are NOT tracked here.
        // brace_depth is managed manually only in parse_dict_expr
        // to avoid suppressing Newlines inside if/for/fn blocks.
        self.pos += 1;
        t
    }

    fn expect_ident(&mut self) -> Result<String> {
        let line = self.line();
        match self.advance().clone() {
            Token::Ident(s) => Ok(s),
            t => Err(HayashiError::Parse {
                line,
                msg: format!("expected identifier, got {t:?}"),
            }),
        }
    }

    fn expect(&mut self, expected: &Token) -> Result<()> {
        let line = self.line();
        let got = self.advance().clone();
        if &got == expected {
            Ok(())
        } else {
            Err(HayashiError::Parse {
                line,
                msg: format!("expected {expected:?}, got {got:?}"),
            })
        }
    }

    fn skip_newlines(&mut self) {
        while self.peek() == &Token::Newline {
            self.advance();
        }
    }

    // ── FString ──────────────────────────────────────────────────────────────

    /// Parse an f-string template into `Vec<FStringPart>` at parse time.
    ///
    /// The `template` string is the raw content after the `f"…"` delimiters,
    /// exactly as produced by the lexer.  This runs once per source location;
    /// the resulting `Vec<FStringPart>` is stored in the AST and evaluated
    /// directly at runtime without re-lexing or re-parsing.
    fn parse_fstring_parts(
        &mut self,
        template: &str,
    ) -> crate::lang::error::Result<Vec<FStringPart>> {
        let mut parts: Vec<FStringPart> = Vec::new();
        let mut lit = String::new();
        let mut chars = template.chars().peekable();

        while let Some(c) = chars.next() {
            if c == '{' {
                if chars.peek() == Some(&'{') {
                    // escaped brace: {{ → {
                    chars.next();
                    lit.push('{');
                    continue;
                }
                self.parse_fstring_interp(&mut chars, &mut lit, &mut parts)?;
            } else if c == '}' {
                if chars.peek() == Some(&'}') {
                    // escaped brace: }} → }
                    chars.next();
                }
                lit.push('}');
            } else {
                lit.push(c);
            }
        }
        if !lit.is_empty() {
            parts.push(FStringPart::Lit(lit));
        }
        Ok(parts)
    }

    fn parse_fstring_interp<I>(
        &self,
        chars: &mut std::iter::Peekable<I>,
        lit: &mut String,
        parts: &mut Vec<FStringPart>,
    ) -> crate::lang::error::Result<()>
    where
        I: Iterator<Item = char>,
    {
        // flush accumulated literal
        if !lit.is_empty() {
            parts.push(FStringPart::Lit(std::mem::take(lit)));
        }
        // collect expression (and optional format spec) until matching '}'
        let mut expr_str = String::new();
        let mut fmt_spec = String::new();
        let mut in_fmt = false;
        let mut depth: usize = 1;
        for c2 in chars.by_ref() {
            if c2 == '{' {
                depth += 1;
            }
            if c2 == '}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            if c2 == ':' && depth == 1 && !in_fmt {
                in_fmt = true;
                continue;
            }
            if in_fmt {
                fmt_spec.push(c2);
            } else {
                expr_str.push(c2);
            }
        }
        // parse the interpolated expression
        let mut lexer = crate::lang::lexer::Lexer::new(&expr_str);
        let tokens = lexer.tokenize()?;
        let mut inner = Parser::new(tokens);
        let expr = inner.parse_expr()?;
        parts.push(FStringPart::Interp {
            expr: Box::new(expr),
            fmt: if fmt_spec.is_empty() {
                None
            } else {
                Some(fmt_spec)
            },
        });
        Ok(())
    }

    // ── TString (template/eval string) ───────────────────────────────────────

    /// Parse a t-string template into `Vec<TStringPart>` at parse time.
    ///
    /// The `template` string is the raw content after the `t"…"` delimiters.
    /// Each `{expr}` is parsed as a Hayashi expression. At runtime the parts
    /// are interpolated, concatenated, and the resulting source string is
    /// re-lexed and re-parsed as a fresh expression.
    fn parse_template_parts(
        &mut self,
        template: &str,
    ) -> crate::lang::error::Result<Vec<TStringPart>> {
        let mut parts: Vec<TStringPart> = Vec::new();
        let mut lit = String::new();
        let mut chars = template.chars().peekable();

        while let Some(c) = chars.next() {
            if c == '{' {
                if chars.peek() == Some(&'{') {
                    // escaped brace: {{ → {
                    chars.next();
                    lit.push('{');
                    continue;
                }
                self.parse_template_interp(&mut chars, &mut lit, &mut parts)?;
            } else if c == '}' {
                if chars.peek() == Some(&'}') {
                    // escaped brace: }} → }
                    chars.next();
                }
                lit.push('}');
            } else {
                lit.push(c);
            }
        }
        if !lit.is_empty() {
            parts.push(TStringPart::Lit(lit));
        }
        Ok(parts)
    }

    fn parse_template_interp<I>(
        &self,
        chars: &mut std::iter::Peekable<I>,
        lit: &mut String,
        parts: &mut Vec<TStringPart>,
    ) -> crate::lang::error::Result<()>
    where
        I: Iterator<Item = char>,
    {
        // flush accumulated literal
        if !lit.is_empty() {
            parts.push(TStringPart::Lit(std::mem::take(lit)));
        }
        // collect expression until matching '}'
        let mut expr_str = String::new();
        let mut depth: usize = 1;
        for c2 in chars.by_ref() {
            if c2 == '{' {
                depth += 1;
            }
            if c2 == '}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            expr_str.push(c2);
        }
        // parse the interpolated expression
        let mut lexer = crate::lang::lexer::Lexer::new(&expr_str);
        let tokens = lexer.tokenize()?;
        let mut inner = Parser::new(tokens);
        let expr = inner.parse_expr()?;
        parts.push(TStringPart::Interp {
            expr: Box::new(expr),
        });
        Ok(())
    }

    // ── Formula ──────────────────────────────────────────────────────────────

    fn parse_formula(&mut self, lhs: String) -> Result<Formula> {
        // consumes ~
        self.advance();
        let mut rhs = Vec::new();
        let mut fe = Vec::new();
        let mut in_fe = false;
        let mut intercept = true;
        let mut saw_rhs_item = false;
        let mut expecting_rhs_item = true;
        let mut expecting_fe_item = false;

        loop {
            match self.peek().clone() {
                Token::Newline | Token::Eof | Token::RParen | Token::Comma => {
                    let line = self.line();
                    if !saw_rhs_item {
                        return Err(HayashiError::Parse {
                            line,
                            msg: "formula RHS requires a term or intercept control".into(),
                        });
                    }
                    if (!in_fe && expecting_rhs_item) || (in_fe && expecting_fe_item) {
                        return Err(HayashiError::Parse {
                            line,
                            msg: if in_fe {
                                "fixed-effects section requires an identifier".into()
                            } else {
                                "formula RHS contains an empty term".into()
                            },
                        });
                    }
                    break;
                }
                Token::Pipe if !in_fe => {
                    let line = self.line();
                    if !saw_rhs_item || expecting_rhs_item {
                        return Err(HayashiError::Parse {
                            line,
                            msg: "formula RHS contains an empty term before '|'".into(),
                        });
                    }
                    self.advance();
                    in_fe = true;
                    expecting_fe_item = true;
                }
                Token::Plus => {
                    let line = self.line();
                    let expecting_item = if in_fe {
                        expecting_fe_item
                    } else {
                        expecting_rhs_item
                    };
                    if expecting_item {
                        return Err(HayashiError::Parse {
                            line,
                            msg: if in_fe {
                                "fixed-effects section contains an empty term".into()
                            } else {
                                "formula RHS contains an empty term".into()
                            },
                        });
                    }
                    self.advance();
                    if in_fe {
                        expecting_fe_item = true;
                    } else {
                        expecting_rhs_item = true;
                    }
                }
                Token::Minus if !in_fe => {
                    let line = self.line();
                    self.advance();
                    if self.peek() == &Token::Int(1) {
                        self.advance();
                        intercept = false;
                    } else {
                        return Err(HayashiError::Parse {
                            line,
                            msg: "only '- 1' is supported in formulas".into(),
                        });
                    }
                    saw_rhs_item = true;
                    expecting_rhs_item = false;
                }
                Token::Int(0) if !in_fe => {
                    if !expecting_rhs_item {
                        return Err(HayashiError::Parse {
                            line: self.line(),
                            msg: "expected '+' before intercept control".into(),
                        });
                    }
                    self.advance();
                    intercept = false;
                    saw_rhs_item = true;
                    expecting_rhs_item = false;
                }
                Token::Int(1) if !in_fe => {
                    if !expecting_rhs_item {
                        return Err(HayashiError::Parse {
                            line: self.line(),
                            msg: "expected '+' before intercept control".into(),
                        });
                    }
                    self.advance();
                    intercept = true;
                    saw_rhs_item = true;
                    expecting_rhs_item = false;
                }
                _ => {
                    if in_fe {
                        let line = self.line();
                        if !expecting_fe_item {
                            return Err(HayashiError::Parse {
                                line,
                                msg: "expected '+' between fixed-effect identifiers".into(),
                            });
                        }
                        let Token::Ident(name) = self.peek().clone() else {
                            return Err(HayashiError::Parse {
                                line,
                                msg: "fixed-effects section requires an identifier".into(),
                            });
                        };
                        self.advance();
                        fe.push(name);
                        expecting_fe_item = false;
                        continue;
                    }

                    if !expecting_rhs_item {
                        return Err(HayashiError::Parse {
                            line: self.line(),
                            msg: "expected '+' between formula terms".into(),
                        });
                    }

                    // parse_formula_terms pode retornar 1 ou 3 termos (expansão x1*x2)
                    let terms = self.parse_formula_terms()?;
                    rhs.extend(terms);
                    saw_rhs_item = true;
                    expecting_rhs_item = false;
                }
            }
        }
        Ok(Formula {
            lhs,
            rhs,
            fe,
            intercept,
        })
    }

    /// Parseia um ou mais termos do RHS.
    ///
    /// Retorna Vec porque `x1*x2` expande em `[x1, x2, x1:x2]`.
    ///
    /// Gramática:
    ///   terms  = primary ( ':' primary )*        -- interação pura
    ///          | primary '*' primary              -- expansão completa
    ///   primary = 'C' '(' expr ')'
    ///           | formula_expr
    fn parse_formula_terms(&mut self) -> Result<Vec<RhsTerm>> {
        let left = self.parse_formula_primary()?;

        // x1 * x2  →  [x1, x2, x1:x2]
        if self.peek() == &Token::Star {
            self.advance();
            let right = self.parse_formula_primary()?;
            return Ok(vec![
                left.clone(),
                right.clone(),
                RhsTerm::Interaction(Box::new(left), Box::new(right)),
            ]);
        }

        // x1:x2:x3  →  encadeia interações
        let mut lhs = left;
        while self.peek() == &Token::Colon {
            self.advance();
            let rhs = self.parse_formula_primary()?;
            lhs = RhsTerm::Interaction(Box::new(lhs), Box::new(rhs));
        }

        Ok(vec![lhs])
    }

    /// Parseia o elemento atômico de um termo de fórmula.
    fn parse_formula_primary(&mut self) -> Result<RhsTerm> {
        // C(expr) — dummy encoding
        if let Token::Ident(name) = self.peek().clone() {
            if name == "C" && self.peek_raw_at(1) == Some(&Token::LParen) {
                self.advance(); // consome 'C'
                self.advance(); // consome '('
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                return Ok(RhsTerm::Categorical(Box::new(inner)));
            }
        }

        // Qualquer outra expressão — parse_formula_expr para antes de '+', '|'
        let expr = self.parse_formula_expr()?;
        Ok(RhsTerm::Expr(Box::new(expr)))
    }

    /// Parseia uma expressão dentro de um termo de fórmula.
    ///
    /// Para antes de '+', '-', '|' e ',' de nível superior (sem parênteses),
    /// que têm significado especial na gramática de fórmulas.
    /// Consome: unário, '^', chamadas de função, indexação, fields.
    /// Não consome: '+', '-', '|', ',', '*' (a menos que dentro de parênteses).
    fn parse_formula_expr(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;

        // '^' e '**' são seguros de consumir — não ambíguos na fórmula
        while matches!(self.peek(), Token::Caret | Token::StarStar) {
            let op = BinOp::Pow;
            self.advance();
            let rhs = self.parse_unary()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }

        Ok(lhs)
    }

    // ── Arithmetic expression (Pratt parsing) ────────────────────────────────
    //
    // Precedence (from lowest to highest):
    //   or  ||
    //   and  &&
    //   comparison  > < >= <= == !=
    //   additive    + -
    //   multiplicative  * /
    //   power       ^
    //   unary       - !
    //   primary

    pub fn parse_expr(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_or()?;

        // Range operators: a..b (exclusive) or a..=b (inclusive)
        if self.peek() == &Token::DotDotEq {
            self.advance();
            let rhs = self.parse_or()?;
            return Ok(Expr::RangeInclusive(Box::new(lhs), Box::new(rhs)));
        }
        if self.peek() == &Token::DotDot {
            self.advance();
            let rhs = self.parse_or()?;
            return Ok(Expr::Range(Box::new(lhs), Box::new(rhs)));
        }

        // Checks if the next non-Newline token is |> to allow multi-line pipe
        if self.peek() != &Token::PipeRight && !self.next_non_newline_is_pipe_right() {
            return Ok(lhs);
        }
        let source = lhs.clone();
        while self.peek() == &Token::PipeRight || self.next_non_newline_is_pipe_right() {
            self.skip_newlines(); // consumes Newlines before |>
            self.advance();
            let rhs = self.parse_or()?;
            lhs = match rhs {
                Expr::Call {
                    func,
                    mut args,
                    opts,
                } => {
                    let mut found = false;
                    for arg in args.iter_mut() {
                        if let Expr::Var(ref name) = arg {
                            if name == "_" {
                                *arg = lhs.clone();
                                found = true;
                            }
                        }
                    }
                    if !found {
                        args.insert(0, lhs);
                    }
                    Expr::Call { func, args, opts }
                }
                Expr::Var(name) => Expr::Call {
                    func: name,
                    args: vec![lhs],
                    opts: vec![],
                },
                closure @ Expr::Closure { .. } => Expr::Apply {
                    func: Box::new(closure),
                    args: vec![lhs],
                },
                _ => {
                    return Err(HayashiError::Parse {
                        line: self.line(),
                        msg: "|> right side must be a function call or closure".into(),
                    })
                }
            };
        }
        Ok(Expr::Pipe {
            source: Box::new(source),
            expr: Box::new(lhs),
        })
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.peek() == &Token::Or {
            self.advance();
            let rhs = self.parse_and()?;
            lhs = Expr::BinOp {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_comparison()?;
        while self.peek() == &Token::And {
            self.advance();
            let rhs = self.parse_comparison()?;
            lhs = Expr::BinOp {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_additive()?;
        loop {
            let op = match self.peek() {
                Token::Gt => BinOp::Gt,
                Token::Lt => BinOp::Lt,
                Token::GtEq => BinOp::GtEq,
                Token::LtEq => BinOp::LtEq,
                Token::EqEq => BinOp::Eq,
                Token::BangEq => BinOp::Ne,
                Token::In => BinOp::In,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_additive()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            let op = match self.peek() {
                Token::Plus => BinOp::Add,
                Token::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_multiplicative()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_power()?;
        loop {
            let op = match self.peek() {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                Token::Percent => BinOp::Mod,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_power()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<Expr> {
        let base = self.parse_unary()?;
        if matches!(self.peek(), Token::Caret | Token::StarStar) {
            self.advance();
            let exp = self.parse_unary()?; // right-associative
            Ok(Expr::BinOp {
                op: BinOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exp),
            })
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Token::Minus => {
                self.advance();
                let inner = self.parse_primary()?;
                Ok(Expr::Neg(Box::new(inner)))
            }
            Token::Bang => {
                self.advance();
                let inner = self.parse_primary()?;
                Ok(Expr::Not(Box::new(inner)))
            }
            _ => self.parse_postfix(),
        }
    }

    // Postfix: handles v[idx] after parse_primary
    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.peek() == &Token::LBracket {
                self.advance();
                let idx = self.parse_expr()?;
                self.expect(&Token::RBracket)?;
                expr = Expr::Index {
                    obj: Box::new(expr),
                    idx: Box::new(idx),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        let line = self.line();
        match self.peek().clone() {
            Token::Float(f) => {
                self.advance();
                Ok(Expr::Float(f))
            }
            Token::Int(i) => {
                self.advance();
                Ok(Expr::Int(i))
            }
            Token::Bool(b) => {
                self.advance();
                Ok(Expr::Bool(b))
            }
            Token::StringLit(s) => {
                self.advance();
                Ok(Expr::Str(s))
            }
            Token::Nil => {
                self.advance();
                Ok(Expr::Nil)
            }

            // if cond { then_expr } else { else_expr }  (expression)
            Token::If => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect(&Token::LBrace)?;
                let then_expr = self.parse_expr()?;
                self.expect(&Token::RBrace)?;
                if self.peek() != &Token::Else {
                    return Err(HayashiError::Parse {
                        line,
                        msg: "if-expression requires else branch".into(),
                    });
                }
                self.advance();
                self.expect(&Token::LBrace)?;
                let else_expr = self.parse_expr()?;
                self.expect(&Token::RBrace)?;
                Ok(Expr::If {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                })
            }
            Token::FStringLit(s) => {
                let s = s.clone();
                self.advance();
                let parts = self.parse_fstring_parts(&s)?;
                Ok(Expr::FString(parts))
            }
            Token::TemplateLit(s) => {
                let s = s.clone();
                self.advance();
                let parts = self.parse_template_parts(&s)?;
                Ok(Expr::Template(parts))
            }

            // Grouping: (expr)
            Token::LParen => {
                self.advance();
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(inner)
            }

            // List literal: [e1, e2, ...] — allows line breaks between elements
            Token::LBracket => {
                self.advance(); // advances LBracket (increments bracket_depth)
                self.skip_newlines();
                let mut items = Vec::new();
                // bracket_depth > 0 now: peek() already skips Newlines automatically
                while !matches!(self.peek(), Token::RBracket | Token::Eof) {
                    items.push(self.parse_expr()?);
                    if self.peek() == &Token::Comma {
                        self.advance();
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                self.expect(&Token::RBracket)?; // decrementa bracket_depth
                Ok(Expr::List(items))
            }

            // Dict literal: {"key": value, ...} or expression block: { stmt; ...; expr }
            Token::LBrace => {
                if self.is_dict_literal() {
                    self.parse_dict_literal(line)
                } else {
                    self.parse_block_expr()
                }
            }

            // Formula without LHS: ~ z1 + z2
            Token::Tilde => {
                let formula = self.parse_formula(String::new())?;
                Ok(Expr::Formula(formula))
            }

            // Forma funcional obsoleta: quietly(expr)
            Token::Quietly => {
                self.advance();
                self.expect(&Token::LParen)?;
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(Expr::Quietly(Box::new(inner)))
            }

            // parallel for as expression: let r = parallel for x in iter { ... }
            Token::Parallel => {
                let line = self.line();
                let (var, var2, iter, body, threads) = self.parse_parallel_for(line)?;
                // Store the ForIter as a boxed Expr to break the recursive type
                // cycle (ForIter contains Expr, Expr now contains ForIter).
                let iter_expr = match iter {
                    ForIter::Range(s, e) => Expr::Range(Box::new(s), Box::new(e)),
                    ForIter::RangeInclusive(s, e) => Expr::RangeInclusive(Box::new(s), Box::new(e)),
                    ForIter::Items(e) => e,
                };
                Ok(Expr::ParallelFor {
                    var,
                    var2,
                    iter: Box::new(iter_expr),
                    body,
                    threads: threads.map(Box::new),
                })
            }

            // Match expression: match expr { pat => result, ... }
            // `match` is a contextual keyword: it starts a match expression only
            // when followed by a scrutinee expression and an opening brace.
            Token::Ident(ref s) if s == "match" && self.is_match_expr() => {
                self.parse_match_expr(line)
            }

            Token::Ident(name) => self.parse_ident_primary(name, line),

            // Time-series operators: L.price, L2.price, F.gdp, D.wage
            Token::TsLag(n) => {
                self.advance();
                let var = self.expect_ident()?;
                Ok(Expr::TsOp {
                    op: TsOpKind::Lag,
                    var,
                    n,
                })
            }
            Token::TsLead(n) => {
                self.advance();
                let var = self.expect_ident()?;
                Ok(Expr::TsOp {
                    op: TsOpKind::Lead,
                    var,
                    n,
                })
            }
            Token::TsDiff(n) => {
                self.advance();
                let var = self.expect_ident()?;
                Ok(Expr::TsOp {
                    op: TsOpKind::Diff,
                    var,
                    n,
                })
            }

            // Closure: |x, y| expr
            Token::Pipe => {
                self.advance();
                let mut params = Vec::new();
                while !matches!(self.peek(), Token::Pipe | Token::Eof) {
                    params.push(self.expect_ident()?);
                    if self.peek() == &Token::Comma {
                        self.advance();
                    }
                }
                self.expect(&Token::Pipe)?;
                let body = self.parse_expr()?;
                Ok(Expr::Closure {
                    params,
                    body: Box::new(body),
                })
            }

            // Keywords used as identifiers in expression context
            Token::Count
            | Token::Replace
            | Token::Load
            | Token::Export
            | Token::Print
            | Token::Predict
            | Token::Generate
            | Token::Return
            | Token::Break
            | Token::Continue
            | Token::In => {
                let name = match self.peek() {
                    Token::Count => "count",
                    Token::Replace => "replace",
                    Token::Load => "load",
                    Token::Export => "export",
                    Token::Print => "print",
                    Token::Predict => "predict",
                    Token::Generate => "generate",
                    Token::Return => "return",
                    Token::Break => "break",
                    Token::Continue => "continue",
                    Token::In => "in",
                    _ => "?",
                }
                .to_string();
                self.advance();
                if self.peek() == &Token::LParen {
                    self.advance();
                    let (args, opts) = self.parse_call_args()?;
                    self.expect(&Token::RParen)?;
                    Ok(Expr::Call {
                        func: name,
                        args,
                        opts,
                    })
                } else {
                    Ok(Expr::Var(name))
                }
            }

            _ => Err(HayashiError::Parse {
                line,
                msg: format!("unexpected token {:?}", self.peek()),
            }),
        }
    }

    fn parse_dict_literal(&mut self, _line: usize) -> Result<Expr> {
        self.advance(); // consumes LBrace
                        // Increments manually: inside the dict, Newlines are ignored
        self.brace_depth += 1;
        let mut pairs = Vec::new();
        while !matches!(self.peek(), Token::RBrace | Token::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), Token::RBrace | Token::Eof) {
                break;
            }
            let key = self.parse_expr()?;
            self.skip_newlines();
            self.expect(&Token::Colon)?;
            self.skip_newlines();
            let val = self.parse_expr()?;
            pairs.push((key, val));
            self.skip_newlines();
            if self.peek() == &Token::Comma {
                self.advance();
            }
        }
        self.brace_depth -= 1; // decrementa antes do RBrace
        self.expect(&Token::RBrace)?;
        Ok(Expr::Dict(pairs))
    }

    fn parse_match_expr(&mut self, _line: usize) -> Result<Expr> {
        self.advance();
        let scrutinee = self.parse_expr()?;
        self.expect(&Token::LBrace)?;
        self.skip_newlines();
        let mut arms = Vec::new();
        while !matches!(self.peek(), Token::RBrace | Token::Eof) {
            let pattern = self.parse_expr()?;
            self.expect(&Token::FatArrow)?;
            let result = self.parse_expr()?;
            arms.push((pattern, result));
            if self.peek() == &Token::Comma {
                self.advance();
            }
            self.skip_newlines();
        }
        self.expect(&Token::RBrace)?;
        Ok(Expr::Match {
            expr: Box::new(scrutinee),
            arms,
        })
    }

    fn parse_ident_primary(&mut self, name: String, _line: usize) -> Result<Expr> {
        self.advance();

        if self.peek() == &Token::ColonColon {
            self.advance();
            let member = self.expect_ident()?;
            let qualified = format!("{name}::{member}");
            if self.peek() == &Token::LParen {
                self.advance();
                let (args, opts) = self.parse_call_args()?;
                self.expect(&Token::RParen)?;
                return Ok(Expr::Call {
                    func: qualified,
                    args,
                    opts,
                });
            }
            return Ok(Expr::Var(qualified));
        }

        if self.peek() == &Token::Tilde {
            let formula = self.parse_formula(name)?;
            return Ok(Expr::Formula(formula));
        }

        if self.peek() == &Token::LParen {
            self.advance();
            let (args, opts) = self.parse_call_args()?;
            self.expect(&Token::RParen)?;
            let mut expr = Expr::Call {
                func: name,
                args,
                opts,
            };

            while self.peek() == &Token::Dot {
                self.advance();
                let field = self.expect_ident()?;
                let (fargs, fopts) = if self.peek() == &Token::LParen {
                    self.advance();
                    let r = self.parse_call_args()?;
                    self.expect(&Token::RParen)?;
                    r
                } else {
                    (vec![], vec![])
                };
                expr = Expr::Field {
                    obj: Box::new(expr),
                    field,
                    args: fargs,
                    opts: fopts,
                };
            }
            return Ok(expr);
        }

        let mut expr = Expr::Var(name);
        while self.peek() == &Token::Dot {
            self.advance();
            let field = self.expect_ident()?;
            let (fargs, fopts) = if self.peek() == &Token::LParen {
                self.advance();
                let r = self.parse_call_args()?;
                self.expect(&Token::RParen)?;
                r
            } else {
                (vec![], vec![])
            };
            expr = Expr::Field {
                obj: Box::new(expr),
                field,
                args: fargs,
                opts: fopts,
            };
        }
        Ok(expr)
    }

    fn is_kw_bare_arg(&mut self) -> bool {
        // Keywords that CANNOT be bare identifiers in
        // expressions (help(if), help(for), etc.). Others like count/load/return
        // are already handled as Expr::Var by parse_primary.
        let is_kw = matches!(
            self.peek(),
            Token::If
                | Token::Else
                | Token::For
                | Token::Parallel
                | Token::While
                | Token::Fn
                | Token::Let
                | Token::Tsset
                | Token::Quietly
        );
        let next_is_terminator = self
            .tokens
            .get(self.pos + 1)
            .map(|(t, _)| matches!(t, Token::RParen | Token::Comma))
            .unwrap_or(false);
        is_kw && next_is_terminator
    }

    fn parse_call_args(&mut self) -> Result<(Vec<Expr>, Vec<Opt>)> {
        let mut args = Vec::new();
        let mut opts = Vec::new();

        while !matches!(self.peek(), Token::RParen | Token::Eof | Token::Newline) {
            self.parse_call_arg(&mut args, &mut opts)?;
            if self.peek() == &Token::Comma {
                self.advance();
            }
        }
        Ok((args, opts))
    }

    fn parse_call_arg(&mut self, args: &mut Vec<Expr>, opts: &mut Vec<Opt>) -> Result<()> {
        // opt=value or normal expr
        // Special case: keyword `if` used as option key (e.g. mean(df, y, if=x==1))
        let is_kw_opt = matches!(
            self.peek(),
            Token::If
                | Token::Else
                | Token::Generate
                | Token::For
                | Token::Parallel
                | Token::In
                | Token::Return
                | Token::Break
                | Token::Continue
                | Token::Count
                | Token::Replace
                | Token::Load
                | Token::Export
                | Token::Print
                | Token::Predict
        ) && self
            .tokens
            .get(self.pos + 1)
            .map(|(t, _)| t == &Token::Eq)
            .unwrap_or(false);
        if is_kw_opt {
            let kw_name = match self.peek() {
                Token::If => "if",
                Token::Else => "else",
                Token::Generate => "gen",
                Token::For => "for",
                Token::Parallel => "parallel",
                Token::In => "in",
                Token::Return => "return",
                Token::Break => "break",
                Token::Continue => "continue",
                Token::Count => "count",
                Token::Replace => "replace",
                Token::Load => "load",
                Token::Export => "export",
                Token::Print => "print",
                Token::Predict => "predict",
                _ => "?",
            }
            .to_string();
            self.advance(); // keyword
            self.advance(); // =
            let val = self.parse_expr()?;
            opts.push(Opt {
                name: kw_name,
                value: val,
            });
        } else if self.is_kw_bare_arg() {
            // Keyword used as bare argument (e.g. help(if), help(for))
            let kw_name = match self.peek() {
                Token::If => "if",
                Token::Else => "else",
                Token::For => "for",
                Token::While => "while",
                Token::Fn => "fn",
                Token::Let => "let",
                Token::Tsset => "tsset",
                Token::Quietly => "quietly",
                _ => "?",
            }
            .to_string();
            self.advance();
            args.push(Expr::Str(kw_name));
        } else if let Token::Ident(name) = self.peek().clone() {
            // lookahead: is it opt=val?
            if self
                .tokens
                .get(self.pos + 1)
                .map(|(t, _)| t == &Token::Eq)
                .unwrap_or(false)
            {
                self.advance(); // name
                self.advance(); // =
                let val = self.parse_expr()?;
                opts.push(Opt { name, value: val });
            } else {
                args.push(self.parse_expr()?);
            }
        } else {
            args.push(self.parse_expr()?);
        }
        Ok(())
    }

    // ── Bloco { stmt* } ───────────────────────────────────────────────────────

    fn parse_block(&mut self) -> Result<Vec<Spanned>> {
        let (_, stmts) = self.parse_block_with_doc()?;
        Ok(stmts)
    }

    fn parse_block_with_doc(&mut self) -> Result<(Option<String>, Vec<Spanned>)> {
        self.expect(&Token::LBrace)?;
        self.skip_newlines();
        let mut doc = None;
        while let Token::DocString(s) = self.peek() {
            let s = s.clone();
            self.advance();
            self.skip_newlines();
            doc = Some(match doc {
                Some(prev) => format!("{}\n{}", prev, s),
                None => s,
            });
        }
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Token::RBrace | Token::Eof) {
            let line = self.line();
            if let Some(s) = self.parse_stmt()? {
                stmts.push((s, line));
            }
            self.skip_newlines();
        }
        self.expect(&Token::RBrace)?;
        Ok((doc, stmts))
    }

    // ── Expression block: { stmt; ...; expr } ───────────────────────────────────

    fn is_dict_literal(&mut self) -> bool {
        // Looks ahead of the current LBrace, skipping newlines and docstrings.
        // {} is empty dict. {"key": ...} or {\n  "key": ...} is dict literal.
        let mut i = self.pos + 1;
        while let Some((tok, _)) = self.tokens.get(i) {
            match tok {
                Token::Newline | Token::DocString(_) => i += 1,
                Token::RBrace => return true, // {} ou { /* docstrings */ }
                Token::StringLit(_) => {
                    if let Some((Token::Colon, _)) = self.tokens.get(i + 1) {
                        return true;
                    }
                    // If there is a newline between StringLit and Colon, advances further.
                    let mut j = i + 1;
                    while let Some((tok_j, _)) = self.tokens.get(j) {
                        match tok_j {
                            Token::Newline => j += 1,
                            Token::Colon => return true,
                            _ => break,
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    fn parse_block_expr(&mut self) -> Result<Expr> {
        self.expect(&Token::LBrace)?;
        self.brace_depth += 1;
        self.skip_newlines();
        let mut stmts: Vec<Spanned> = Vec::new();
        while !matches!(self.peek(), Token::RBrace | Token::Eof) {
            let line = self.line();
            if let Some(s) = self.parse_stmt()? {
                stmts.push((s, line));
            }
            self.skip_newlines();
        }
        self.brace_depth -= 1;
        self.expect(&Token::RBrace)?;
        // If the last statement is an expression, it is the return value of the block.
        let final_expr = if let Some((Stmt::Expr(e), line)) = stmts.last() {
            let e = e.clone();
            let line = *line;
            stmts.pop();
            Some(Box::new((e, line)))
        } else {
            None
        };
        Ok(Expr::Block(stmts, final_expr))
    }

    // ── for iterator ────────────────────────────────────────────────────────
    // Accepts:  start..end   (Range)   or   expr   (Items — list/var)

    fn parse_for_iter(&mut self) -> Result<ForIter> {
        match self.parse_expr()? {
            Expr::Range(start, end) => Ok(ForIter::Range(*start, *end)),
            Expr::RangeInclusive(start, end) => Ok(ForIter::RangeInclusive(*start, *end)),
            other => Ok(ForIter::Items(other)),
        }
    }

    /// Parses `parallel for var [, var2] in iter [, threads=N] { body }`
    /// and returns the components. Called from both `parse_stmt` (statement
    /// form) and `parse_primary` (expression form).
    #[allow(clippy::type_complexity)]
    fn parse_parallel_for(
        &mut self,
        line: usize,
    ) -> Result<(String, Option<String>, ForIter, Vec<Spanned>, Option<Expr>)> {
        self.advance(); // consume 'parallel'
        match self.advance().clone() {
            Token::For => {}
            t => {
                return Err(HayashiError::Parse {
                    line,
                    msg: format!("expected 'for' after 'parallel', got {t:?}"),
                })
            }
        }
        let var = self.expect_ident()?;
        let var2 = if self.peek() == &Token::Comma {
            self.advance();
            Some(self.expect_ident()?)
        } else {
            None
        };
        match self.advance().clone() {
            Token::In => {}
            t => {
                return Err(HayashiError::Parse {
                    line,
                    msg: format!("expected 'in' after for variable, got {t:?}"),
                })
            }
        }
        let iter = self.parse_for_iter()?;
        let threads = if self.peek() == &Token::Comma {
            self.advance();
            let opt_name = self.expect_ident()?;
            if opt_name != "threads" {
                return Err(HayashiError::Parse {
                    line,
                    msg: format!("expected 'threads' after ',' in parallel for, got '{opt_name}'"),
                });
            }
            self.expect(&Token::Eq)?;
            Some(self.parse_expr()?)
        } else {
            None
        };
        let body = self.parse_block()?;
        Ok((var, var2, iter, body, threads))
    }

    // ── Statement ────────────────────────────────────────────────────────────

    fn parse_stmt(&mut self) -> Result<Option<Stmt>> {
        self.skip_newlines();
        let line = self.line();

        match self.peek().clone() {
            Token::Eof => Ok(None),

            Token::Let => self.parse_let_stmt(),

            Token::Ident(ref s) if s == "const" => self.parse_const_stmt(),

            Token::Load => self.parse_load_stmt(),

            Token::Print => self.parse_print_stmt(),

            Token::Export => self.parse_export_stmt(),

            Token::Generate => self.parse_generate_stmt(),

            Token::Predict => self.parse_predict_stmt(),

            Token::Count => self.parse_count_stmt(),

            Token::Replace => self.parse_replace_stmt(),

            Token::Tsset => self.parse_tsset_stmt(),

            // ── if cond { ... } [else [if cond] { ... }] ─────────────────────
            Token::If => self.parse_if_stmt(line),

            // ── for var in iter { ... } ───────────────────────────────────────
            Token::For => self.parse_for_stmt(line),

            // ── parallel for var in iter { ... } ─────────────────────────────
            // Like `for`, but iterations run concurrently.
            // As a statement: result is stored in the iteration variable.
            // As an expression (via parse_primary): result is returned.
            Token::Parallel => self.parse_parallel_for_stmt(line),

            // ── fn name(p1, p2) { body } ─────────────────────────────────────
            Token::Fn => self.parse_fn_stmt(),

            // ── return [expr] ─────────────────────────────────────────────────
            Token::Return => self.parse_return_stmt(),

            Token::Break => self.parse_break_stmt(),
            Token::Continue => self.parse_continue_stmt(),

            // ── while cond { ... } ────────────────────────────────────────────
            Token::While => self.parse_while_stmt(),

            // ── input df \n header_row \n data_rows \n end ────────────────────
            Token::Ident(ref s) if s == "input" => self.parse_input_stmt(line),

            // ── try { ... } catch e { ... } [finally { ... }] ────────────────
            Token::Ident(ref s) if s == "try" => self.parse_try_catch_stmt(line),

            // ── display expr (without parentheses) ───────────────────────────────
            Token::Ident(ref s) if s == "display" || s == "di" => self.parse_display_stmt(),

            // ── scalar name = expr  (alias de let) ───────────────────────────
            Token::Ident(ref s) if s == "scalar" => self.parse_scalar_stmt(),

            // rename df old new  (command form; also available as rename(df, old, new))
            Token::Ident(ref s)
                if s == "rename" && matches!(self.peek_raw_at(1), Some(Token::Ident(_))) =>
            {
                self.parse_rename_command()
            }

            // dropna df [cols...]  (command form; also available as dropna(df, ...))
            Token::Ident(ref s)
                if s == "dropna" && matches!(self.peek_raw_at(1), Some(Token::Ident(_))) =>
            {
                self.parse_dropna_command()
            }

            // using namespace <namespace>
            Token::Ident(ref s)
                if s == "using"
                    && matches!(self.peek_raw_at(1), Some(Token::Ident(k)) if k == "namespace") =>
            {
                let line = self.line();
                self.advance(); // using
                self.advance(); // namespace
                let namespace = match self.advance().clone() {
                    Token::Ident(name) => name,
                    Token::StringLit(name) => name,
                    other => {
                        return Err(HayashiError::Parse {
                            line,
                            msg: format!("using namespace expects a namespace name, got {other:?}"),
                        })
                    }
                };
                if namespace.is_empty() {
                    return Err(HayashiError::Parse {
                        line,
                        msg: "using namespace expects a non-empty namespace name".into(),
                    });
                }
                Ok(Some(Stmt::UsingNamespace { namespace }))
            }

            // name = expr (assignment without let — modifies existing variable)
            Token::Ident(name)
                if self
                    .tokens
                    .get(self.pos + 1)
                    .map(|(t, _)| t == &Token::Eq)
                    .unwrap_or(false) =>
            {
                self.parse_assign_stmt(name)
            }

            // increment/decrement: x++  x--
            Token::Ident(name)
                if self
                    .tokens
                    .get(self.pos + 1)
                    .map(|(t, _)| matches!(t, Token::PlusPlus | Token::MinusMinus))
                    .unwrap_or(false) =>
            {
                self.parse_incdec_stmt(name)
            }

            // compound assignment: +=  -=  *=  /=  %=
            Token::Ident(name)
                if self
                    .tokens
                    .get(self.pos + 1)
                    .map(|(t, _)| {
                        matches!(
                            t,
                            Token::PlusEq
                                | Token::MinusEq
                                | Token::StarEq
                                | Token::SlashEq
                                | Token::PercentEq
                        )
                    })
                    .unwrap_or(false) =>
            {
                self.parse_compound_assign_stmt(name)
            }

            Token::Quietly => self.parse_quietly_stmt(line),

            Token::Ident(_) => {
                let expr = self.parse_expr()?;
                Ok(Some(Stmt::Expr(expr)))
            }

            Token::LBrace => {
                let body = self.parse_block()?;
                Ok(Some(Stmt::Block(body)))
            }

            Token::Int(_)
            | Token::Float(_)
            | Token::Bool(_)
            | Token::StringLit(_)
            | Token::FStringLit(_)
            | Token::TemplateLit(_)
            | Token::LBracket
            | Token::LParen
            | Token::Minus
            | Token::Bang
            | Token::Pipe => {
                let expr = self.parse_expr()?;
                Ok(Some(Stmt::Expr(expr)))
            }

            t => Err(HayashiError::Parse {
                line,
                msg: format!("unexpected token at statement level: {t:?}"),
            }),
        }
    }

    fn parse_rename_command(&mut self) -> Result<Option<Stmt>> {
        self.advance(); // rename
        let df = self.expect_ident()?;
        let old = self.expect_ident()?;
        let new = self.expect_ident()?;
        Ok(Some(Stmt::Assign {
            name: df.clone(),
            value: Expr::Call {
                func: "rename".into(),
                args: vec![Expr::Var(df), Expr::Var(old), Expr::Var(new)],
                opts: Vec::new(),
            },
        }))
    }

    fn parse_dropna_command(&mut self) -> Result<Option<Stmt>> {
        self.advance(); // dropna
        let df = self.expect_ident()?;
        let mut args = vec![Expr::Var(df.clone())];
        while let Token::Ident(col) = self.peek().clone() {
            self.advance();
            args.push(Expr::Var(col));
        }
        Ok(Some(Stmt::Assign {
            name: df,
            value: Expr::Call {
                func: "dropna".into(),
                args,
                opts: Vec::new(),
            },
        }))
    }

    fn parse_input_stmt(&mut self, line: usize) -> Result<Option<Stmt>> {
        self.advance();
        let alias = self.expect_ident()?;
        self.skip_newlines();

        // Header: variable names until newline
        let mut headers: Vec<String> = Vec::new();
        loop {
            match self.peek().clone() {
                Token::Newline | Token::Eof => break,
                Token::Ident(h) => {
                    let h = h.clone();
                    self.advance();
                    headers.push(h);
                }
                _ => break,
            }
        }
        self.skip_newlines();

        // Data lines until "end"
        let mut rows: Vec<Vec<f64>> = Vec::new();
        'outer: loop {
            self.skip_newlines();
            // Detect "end"
            if let Token::Ident(ref s) = self.peek().clone() {
                if s == "end" {
                    self.advance();
                    break 'outer;
                }
            }
            if self.peek() == &Token::Eof {
                break;
            }

            let mut row: Vec<f64> = Vec::new();
            loop {
                match self.peek().clone() {
                    Token::Newline | Token::Eof => break,
                    Token::Float(v) => {
                        self.advance();
                        row.push(v);
                    }
                    Token::Int(v) => {
                        let v = v as f64;
                        self.advance();
                        row.push(v);
                    }
                    Token::Minus => {
                        self.advance();
                        let v = match self.peek().clone() {
                            Token::Float(v) => {
                                self.advance();
                                -v
                            }
                            Token::Int(v) => {
                                self.advance();
                                -(v as f64)
                            }
                            _ => {
                                return Err(HayashiError::Parse {
                                    line,
                                    msg: "expected number after '-'".into(),
                                })
                            }
                        };
                        row.push(v);
                    }
                    Token::Dot => {
                        self.advance();
                        row.push(f64::NAN);
                    } // . = missing
                    Token::Ident(ref s) | Token::StringLit(ref s) => {
                        let s = s.clone();
                        return Err(HayashiError::Parse {
                            line,
                            msg: format!(
                                "input block only accepts numeric values — \
                                 '{s}' is not a number. \
                                 Use '.' for missing, or load for files with text columns."
                            ),
                        });
                    }
                    _ => {
                        // skip unknown tokens until end of line
                        while !matches!(self.peek(), Token::Newline | Token::Eof) {
                            self.advance();
                        }
                        break;
                    }
                }
            }
            if !row.is_empty() {
                rows.push(row);
            }
        }
        Ok(Some(Stmt::Input {
            alias,
            headers,
            rows,
        }))
    }

    fn parse_try_catch_stmt(&mut self, line: usize) -> Result<Option<Stmt>> {
        self.advance();
        let try_body = self.parse_block()?;
        let catch_kw = match self.peek().clone() {
            Token::Ident(s) if s == "catch" => {
                self.advance();
                true
            }
            _ => false,
        };
        if !catch_kw {
            return Err(HayashiError::Parse {
                line,
                msg: "expected 'catch' after try block".into(),
            });
        }
        let error_var = self.expect_ident()?;
        let catch_body = self.parse_block()?;
        let finally_body = if matches!(self.peek(), Token::Ident(ref s) if s == "finally") {
            self.advance();
            self.parse_block()?
        } else {
            Vec::new()
        };
        Ok(Some(Stmt::TryCatch {
            try_body,
            error_var,
            catch_body,
            finally_body,
        }))
    }

    fn parse_quietly_stmt(&mut self, line: usize) -> Result<Option<Stmt>> {
        if self
            .tokens
            .get(self.pos + 1)
            .map(|(t, _)| t == &Token::LParen)
            .unwrap_or(false)
        {
            // Obsolete functional form at statement level: quietly(expr)
            let expr = self.parse_expr()?;
            return Ok(Some(Stmt::Expr(expr)));
        }
        self.advance(); // consumes quietly
        match self.peek() {
            Token::Ident(s) if s == "on" => {
                self.advance();
                Ok(Some(Stmt::QuietlyOn))
            }
            Token::Ident(s) if s == "off" => {
                self.advance();
                Ok(Some(Stmt::QuietlyOff))
            }
            other => Err(HayashiError::Parse {
                line,
                msg: format!("expected 'on' or 'off' after quietly, got {other:?}"),
            }),
        }
    }

    fn parse_assign_stmt(&mut self, name: String) -> Result<Option<Stmt>> {
        self.advance(); // ident
        self.advance(); // =
        let value = self.parse_expr()?;
        Ok(Some(Stmt::Assign { name, value }))
    }

    fn parse_incdec_stmt(&mut self, name: String) -> Result<Option<Stmt>> {
        self.advance(); // ident
        let op = match self.peek() {
            Token::PlusPlus => BinOp::Add,
            Token::MinusMinus => BinOp::Sub,
            _ => unreachable!(),
        };
        self.advance(); // ++ or --
        let value = Expr::BinOp {
            op,
            lhs: Box::new(Expr::Var(name.clone())),
            rhs: Box::new(Expr::Int(1)),
        };
        Ok(Some(Stmt::Assign { name, value }))
    }

    fn parse_compound_assign_stmt(&mut self, name: String) -> Result<Option<Stmt>> {
        self.advance(); // ident
        let op = match self.peek() {
            Token::PlusEq => BinOp::Add,
            Token::MinusEq => BinOp::Sub,
            Token::StarEq => BinOp::Mul,
            Token::SlashEq => BinOp::Div,
            Token::PercentEq => BinOp::Mod,
            _ => unreachable!(),
        };
        self.advance(); // op=
        let rhs = self.parse_expr()?;
        let value = Expr::BinOp {
            op,
            lhs: Box::new(Expr::Var(name.clone())),
            rhs: Box::new(rhs),
        };
        Ok(Some(Stmt::Assign { name, value }))
    }

    fn parse_fn_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let name = self.expect_ident()?;
        self.expect(&Token::LParen)?;
        let mut params = Vec::new();
        let mut defaults = Vec::new();
        while !matches!(self.peek(), Token::RParen | Token::Eof) {
            let param = self.expect_ident()?;
            let default = if self.peek() == &Token::Eq {
                self.advance();
                Some(self.parse_expr()?)
            } else {
                None
            };
            params.push(param);
            defaults.push(default);
            if self.peek() == &Token::Comma {
                self.advance();
            }
        }
        self.expect(&Token::RParen)?;
        let (doc, body) = self.parse_block_with_doc()?;
        Ok(Some(Stmt::Fn {
            name,
            params,
            defaults,
            doc,
            body,
        }))
    }

    fn parse_if_stmt(&mut self, line: usize) -> Result<Option<Stmt>> {
        self.advance();
        let cond = self.parse_expr()?;
        let then_body = self.parse_block()?;
        // else [if ...]
        let else_body = if self.peek() == &Token::Else {
            self.advance();
            if self.peek() == &Token::If {
                let inner_line = self.line();
                let inner = self.parse_stmt()?.ok_or_else(|| HayashiError::Parse {
                    line,
                    msg: "expected statement after 'else if'".into(),
                })?;
                Some(vec![(inner, inner_line)])
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };
        Ok(Some(Stmt::If {
            cond,
            then_body,
            else_body,
        }))
    }

    fn parse_for_stmt(&mut self, line: usize) -> Result<Option<Stmt>> {
        // Also supports: for k, v in dict { ... } and for i, v in list { ... }
        self.advance();
        let var = self.expect_ident()?;
        let var2 = if self.peek() == &Token::Comma {
            self.advance();
            Some(self.expect_ident()?)
        } else {
            None
        };
        // expects "in"
        match self.advance().clone() {
            Token::In => {}
            t => {
                return Err(HayashiError::Parse {
                    line,
                    msg: format!("expected 'in' after for variable, got {t:?}"),
                })
            }
        }
        let iter = self.parse_for_iter()?;
        let body = self.parse_block()?;
        Ok(Some(Stmt::For {
            var,
            var2,
            iter,
            body,
        }))
    }

    fn parse_replace_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let df = self.expect_ident()?;
        let varname = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        let expr = self.parse_expr()?;
        // opcional: if cond_expr
        let cond = if self.peek() == &Token::If {
            self.advance();
            Some(self.parse_expr()?)
        } else {
            None
        };
        Ok(Some(Stmt::Replace {
            df,
            varname,
            expr,
            cond,
        }))
    }

    fn parse_tsset_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let df = self.expect_ident()?;
        let t_var = self.expect_ident()?;
        Ok(Some(Stmt::Tsset { df, t_var }))
    }

    fn parse_generate_stmt(&mut self) -> Result<Option<Stmt>> {
        if self.peek_raw_at(1) == Some(&Token::LParen) {
            // generate(df, col = expr) — function call form
            let expr = self.parse_expr()?;
            Ok(Some(Stmt::Expr(expr)))
        } else {
            // generate df var = expr — Stata statement form
            // var may be an identifier or an f-string (dynamic column name)
            self.advance();
            let df = self.expect_ident()?;
            let varname = match self.peek().clone() {
                Token::Ident(n) => {
                    self.advance();
                    Expr::Str(n)
                }
                Token::FStringLit(s) => {
                    let s = s.clone();
                    self.advance();
                    let parts = self.parse_fstring_parts(&s)?;
                    Expr::FString(parts)
                }
                Token::TemplateLit(s) => {
                    let s = s.clone();
                    self.advance();
                    let parts = self.parse_template_parts(&s)?;
                    Expr::Template(parts)
                }
                _ => {
                    return Err(HayashiError::Parse {
                        line: self.line(),
                        msg: "generate: expected column name (identifier, f-string or t-string)"
                            .into(),
                    })
                }
            };
            self.expect(&Token::Eq)?;
            let expr = self.parse_expr()?;
            Ok(Some(Stmt::Generate { df, varname, expr }))
        }
    }

    fn parse_predict_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let df = self.expect_ident()?;
        let varname = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        let model = self.parse_primary()?;
        let kind = if self.peek() == &Token::Comma {
            self.advance();
            self.parse_expr()?
        } else {
            Expr::Str("xb".to_string())
        };
        Ok(Some(Stmt::Predict {
            df,
            varname,
            model,
            kind,
        }))
    }

    fn parse_print_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        self.expect(&Token::LParen)?;
        let mut exprs = Vec::new();
        let mut opts = Vec::new();
        if self.peek() != &Token::RParen {
            loop {
                if let Some(Token::Ident(name)) = self.peek_raw_at(0).cloned() {
                    if self.peek_raw_at(1) == Some(&Token::Eq) {
                        self.advance();
                        self.advance();
                        let val = self.parse_expr()?;
                        opts.push(Opt { name, value: val });
                        if self.peek() == &Token::Comma {
                            self.advance();
                            continue;
                        }
                        break;
                    }
                }
                exprs.push(self.parse_expr()?);
                if self.peek() == &Token::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        self.expect(&Token::RParen)?;
        Ok(Some(Stmt::Print(exprs, opts)))
    }

    fn parse_load_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let path = self.parse_expr()?;
        // as nome (opcional)
        let alias = if let Token::Ident(kw) = self.peek().clone() {
            if kw == "as" {
                self.advance();
                self.expect_ident()?
            } else {
                "df".to_string()
            }
        } else {
            "df".to_string()
        };
        // options: , key=value, ...
        let mut opts = Vec::new();
        while *self.peek() == Token::Comma {
            self.advance();
            let key = self.expect_ident()?;
            self.expect(&Token::Eq)?;
            let val = match key.as_str() {
                "sheet" | "table" => {
                    if let Token::Ident(s) = self.peek().clone() {
                        self.advance();
                        Expr::Str(s)
                    } else {
                        self.parse_expr()?
                    }
                }
                _ => self.parse_expr()?,
            };
            opts.push(Opt {
                name: key,
                value: val,
            });
        }
        Ok(Some(Stmt::Load { path, alias, opts }))
    }

    fn parse_let_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let name = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Some(Stmt::Let { name, value }))
    }

    fn parse_const_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let name = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Some(Stmt::Const { name, value }))
    }

    fn parse_export_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        self.expect(&Token::LParen)?;
        let value = self.parse_expr()?;
        self.expect(&Token::Comma)?;
        let fmt = self.parse_expr()?;
        self.expect(&Token::Comma)?;
        let path = self.parse_expr()?;

        // Parâmetro opcional append
        let append = if self.peek() == &Token::Comma {
            self.advance();
            self.parse_expr()?
        } else {
            Expr::Bool(false)
        };

        self.expect(&Token::RParen)?;
        Ok(Some(Stmt::Export {
            value,
            fmt,
            path,
            append,
        }))
    }

    fn parse_count_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let df = self.expect_ident()?;
        let cond = if self.peek() == &Token::If {
            self.advance();
            Some(self.parse_expr()?)
        } else {
            None
        };
        Ok(Some(Stmt::Count { df, cond }))
    }

    fn parse_return_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let expr = if matches!(self.peek(), Token::Newline | Token::RBrace | Token::Eof) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        Ok(Some(Stmt::Return(expr)))
    }

    fn parse_break_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        Ok(Some(Stmt::Break))
    }

    fn parse_continue_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        Ok(Some(Stmt::Continue))
    }

    fn parse_while_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let cond = self.parse_expr()?;
        let body = self.parse_block()?;
        Ok(Some(Stmt::While { cond, body }))
    }

    fn parse_parallel_for_stmt(&mut self, line: usize) -> Result<Option<Stmt>> {
        let (var, var2, iter, body, threads) = self.parse_parallel_for(line)?;
        Ok(Some(Stmt::ParallelFor {
            var,
            var2,
            iter,
            body,
            threads,
        }))
    }

    fn parse_display_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let expr = self.parse_expr()?;
        Ok(Some(Stmt::Display(expr)))
    }

    fn parse_scalar_stmt(&mut self) -> Result<Option<Stmt>> {
        self.advance();
        let name = self.expect_ident()?;
        self.expect(&Token::Eq)?;
        let value = self.parse_expr()?;
        Ok(Some(Stmt::Let { name, value }))
    }

    pub fn parse_program(&mut self) -> Result<Vec<Spanned>> {
        let mut stmts = Vec::new();
        loop {
            self.skip_newlines();
            let line = self.line();
            match self.parse_stmt()? {
                None => break,
                Some(s) => stmts.push((s, line)),
            }
        }
        Ok(stmts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::lexer::Lexer;

    fn parse_formula(source: &str) -> Result<Formula> {
        let mut lexer = Lexer::new(source);
        let tokens = lexer.tokenize()?;
        let mut parser = Parser::new(tokens);
        match parser.parse_expr()? {
            Expr::Formula(formula) => Ok(formula),
            _ => panic!("expected formula expression"),
        }
    }

    fn rhs_names(formula: &Formula) -> Vec<String> {
        formula.rhs.iter().map(RhsTerm::display_name).collect()
    }

    #[test]
    fn intercept_controls_do_not_become_rhs_terms() {
        let default = parse_formula("y ~ x").unwrap();
        assert!(default.intercept);

        let minus_one = parse_formula("y ~ x - 1").unwrap();
        assert!(!minus_one.intercept);
        assert_eq!(rhs_names(&minus_one), ["x"]);

        let zero = parse_formula("y ~ 0 + x").unwrap();
        assert!(!zero.intercept);
        assert_eq!(rhs_names(&zero), ["x"]);

        let zero_then_one = parse_formula("y ~ 0 + x + 1").unwrap();
        assert!(zero_then_one.intercept);
        assert_eq!(rhs_names(&zero_then_one), ["x"]);

        let explicit_one = parse_formula("y ~ 1 + x").unwrap();
        assert!(explicit_one.intercept);
        assert_eq!(rhs_names(&explicit_one), ["x"]);

        let one_then_minus_one = parse_formula("y ~ x + 1 - 1").unwrap();
        assert!(!one_then_minus_one.intercept);
        assert_eq!(rhs_names(&one_then_minus_one), ["x"]);

        let intercept_only = parse_formula("y ~ 1").unwrap();
        assert!(intercept_only.intercept);
        assert!(intercept_only.rhs.is_empty());

        let instruments = parse_formula("~ z - 1").unwrap();
        assert!(!instruments.intercept);
        assert_eq!(rhs_names(&instruments), ["z"]);

        let fixed_effects = parse_formula("y ~ x - 1 | id").unwrap();
        assert!(!fixed_effects.intercept);
        assert_eq!(rhs_names(&fixed_effects), ["x"]);
        assert_eq!(fixed_effects.fe, ["id"]);
    }

    #[test]
    fn nested_one_remains_a_formula_expression() {
        assert_eq!(rhs_names(&parse_formula("y ~ I(1)").unwrap()), ["I(1)"]);
    }

    #[test]
    fn unsupported_formula_subtraction_is_rejected() {
        let err = parse_formula("y ~ x1 - x2").unwrap_err();
        assert!(
            err.to_string().contains("only '- 1' is supported"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn runtime_formula_parser_requires_complete_input() {
        let formula = parse_formula_text("y ~ x - 1\n").unwrap();
        assert!(!formula.intercept);
        assert_eq!(rhs_names(&formula), ["x"]);

        let instruments = parse_formula_text("~ z - 1").unwrap();
        assert!(!instruments.intercept);
        assert_eq!(rhs_names(&instruments), ["z"]);

        for source in ["y ~ x, z", "y ~ x)"] {
            let err = parse_formula_text(source).unwrap_err();
            assert!(
                err.to_string().contains("unexpected token after formula"),
                "'{source}' produced unexpected error: {err}"
            );
        }

        assert!(
            parse_formula_text("y ~ x\ny").is_err(),
            "a second expression without a separator unexpectedly parsed"
        );
    }

    #[test]
    fn runtime_formula_parser_accepts_surrounding_whitespace() {
        let formula = parse_formula_text(" \n\t y ~ x - 1 \n ").unwrap();
        assert_eq!(formula.lhs, "y");
        assert_eq!(rhs_names(&formula), ["x"]);
        assert!(!formula.intercept);
    }

    #[test]
    fn runtime_formula_parser_matches_multiline_literal_in_call() {
        let mut lexer = Lexer::new("ols(y ~ x +\n z - 1, df)");
        let tokens = lexer.tokenize().unwrap();
        let mut parser = Parser::new(tokens);
        let literal = match parser.parse_expr().unwrap() {
            Expr::Call { args, .. } => match &args[0] {
                Expr::Formula(formula) => formula.clone(),
                other => panic!("expected formula argument, got {other:?}"),
            },
            other => panic!("expected estimator call, got {other:?}"),
        };

        let runtime = parse_formula_text("y ~ x +\n z - 1").unwrap();
        assert_eq!(runtime.lhs, literal.lhs);
        assert_eq!(rhs_names(&runtime), rhs_names(&literal));
        assert_eq!(runtime.fe, literal.fe);
        assert_eq!(runtime.intercept, literal.intercept);
        assert_eq!(rhs_names(&runtime), ["x", "z"]);
        assert!(!runtime.intercept);
    }

    #[test]
    fn formula_parser_rejects_empty_terms_and_fixed_effects() {
        for source in [
            "y ~",
            "y ~ + x",
            "y ~ x +",
            "y ~ x + + z",
            "y ~ x - 1 +",
            "y ~ x |",
            "y ~ x | + id",
            "y ~ x | id +",
            "y ~ x | id + + time",
        ] {
            assert!(
                parse_formula_text(source).is_err(),
                "malformed formula unexpectedly parsed: {source}"
            );
        }
    }
}
