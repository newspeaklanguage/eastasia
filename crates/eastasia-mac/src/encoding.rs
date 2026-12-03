// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Objective-C type encodings: the one signature language of the FFI
//! (design, section 4), for methods (from the runtime) and, later, for C
//! functions (from BridgeSupport or declarations).

use std::fmt;

/// A type, as an encoding describes it.
#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    /// `v`.
    Void,
    /// `B`: C's `bool`, which is also `BOOL` on arm64.
    Bool,
    /// `c`.
    Char,
    /// `C`.
    UChar,
    /// `s`.
    Short,
    /// `S`.
    UShort,
    /// `i`.
    Int,
    /// `I`.
    UInt,
    /// `l`: 32 bits in an encoding, whatever `long` is.
    Long,
    /// `L`.
    ULong,
    /// `q`.
    LongLong,
    /// `Q`.
    ULongLong,
    /// `f`.
    Float,
    /// `d`.
    Double,
    /// `@`, with the class name some encodings give.
    Object,
    /// `@?`: a block.
    Block,
    /// `#`.
    Class,
    /// `:`.
    Selector,
    /// `*`: a C string.
    CString,
    /// `^type`.
    Pointer(Box<Type>),
    /// `{name=fields}`; no fields when the encoding leaves them out.
    Struct(String, Vec<Type>),
    /// `[count type]`.
    Array(usize, Box<Type>),
    /// `(name=members)`.
    Union(String),
    /// `bN`.
    Bitfield(u32),
    /// `?`, or something this parser does not know.
    Unknown,
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Pointer(t) => write!(f, "pointer to {t}"),
            Type::Struct(name, _) => write!(f, "structure {name}"),
            Type::Array(n, t) => write!(f, "array of {n} {t}"),
            Type::Union(name) => write!(f, "union {name}"),
            other => write!(f, "{other:?}"),
        }
    }
}

impl Type {
    /// The type's encoding, canonical: no qualifiers, names or offsets, and
    /// a structure's fields only when they are known.
    pub fn encoding(&self) -> String {
        match self {
            Type::Void => "v".into(),
            Type::Bool => "B".into(),
            Type::Char => "c".into(),
            Type::UChar => "C".into(),
            Type::Short => "s".into(),
            Type::UShort => "S".into(),
            Type::Int => "i".into(),
            Type::UInt => "I".into(),
            Type::Long => "l".into(),
            Type::ULong => "L".into(),
            Type::LongLong => "q".into(),
            Type::ULongLong => "Q".into(),
            Type::Float => "f".into(),
            Type::Double => "d".into(),
            Type::Object => "@".into(),
            Type::Block => "@?".into(),
            Type::Class => "#".into(),
            Type::Selector => ":".into(),
            Type::CString => "*".into(),
            Type::Pointer(t) => format!("^{}", t.encoding()),
            Type::Struct(name, fields) if fields.is_empty() => format!("{{{name}}}"),
            Type::Struct(name, fields) => {
                let fields: String = fields.iter().map(Type::encoding).collect();
                format!("{{{name}={fields}}}")
            }
            Type::Array(n, t) => format!("[{n}{}]", t.encoding()),
            Type::Union(name) => format!("({name})"),
            Type::Bitfield(n) => format!("b{n}"),
            Type::Unknown => "?".into(),
        }
    }
}

/// A structure's declaration as BridgeSupport gives it, with its fields'
/// names: `{CGRect="origin"{CGPoint}"size"{CGSize}}` is `CGRect`, with
/// the fields `origin` and `size` (whose layouts are declared apart).
/// A field without a name is named by its index.
pub fn parse_struct_declaration(encoding: &str) -> Option<(String, Vec<(String, Type)>)> {
    let mut p = Parser {
        s: encoding.as_bytes(),
        i: 0,
    };
    (p.take()? == b'{').then_some(())?;
    let name = p.name(b"=}");
    let mut fields = Vec::new();
    if p.peek() == Some(b'=') {
        p.i += 1;
        while p.peek()? != b'}' {
            let field = p.quoted().unwrap_or_else(|| fields.len().to_string());
            fields.push((field, p.next()?));
        }
    }
    (p.take()? == b'}' && p.i == p.s.len()).then_some((name, fields))
}

/// A function's signature in a declaration: its result's encoding, then
/// its parameters', with no offsets (`dd` is `double f(double)`).
pub fn parse_signature(encoding: &str) -> Option<(Type, Vec<Type>)> {
    parse_method(encoding)
}

/// A method's encoding (`method_getTypeEncoding`): its result and its
/// parameters, `self` and `_cmd` included. The stack offsets after each
/// type are skipped.
pub fn parse_method(encoding: &str) -> Option<(Type, Vec<Type>)> {
    let mut p = Parser {
        s: encoding.as_bytes(),
        i: 0,
    };
    let result = p.next()?;
    p.offset();
    let mut params = Vec::new();
    while p.i < p.s.len() {
        params.push(p.next()?);
        p.offset();
    }
    Some((result, params))
}

/// One type's encoding, which must be the whole of `encoding`.
pub fn parse_type(encoding: &str) -> Option<Type> {
    let mut p = Parser {
        s: encoding.as_bytes(),
        i: 0,
    };
    let t = p.next()?;
    (p.i == p.s.len()).then_some(t)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn take(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.i += 1;
        Some(c)
    }

    /// A stack offset (digits, perhaps negative), if one comes next.
    fn offset(&mut self) {
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
    }

    fn number(&mut self) -> usize {
        let mut n = 0usize;
        while let Some(c) = self.peek().filter(u8::is_ascii_digit) {
            n = n.saturating_mul(10).saturating_add(usize::from(c - b'0'));
            self.i += 1;
        }
        n
    }

    /// A quoted name, as in `@"NSString"` or a field's `"x"`, if one comes next.
    fn quoted(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.i += 1;
        let start = self.i;
        while self.peek().is_some_and(|c| c != b'"') {
            self.i += 1;
        }
        let name = String::from_utf8_lossy(&self.s[start..self.i]).into_owned();
        self.i += 1;
        Some(name)
    }

    /// Text up to (not including) any of `stops`, at depth 0.
    fn name(&mut self, stops: &[u8]) -> String {
        let start = self.i;
        while self.peek().is_some_and(|c| !stops.contains(&c)) {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.s[start..self.i]).into_owned()
    }

    fn next(&mut self) -> Option<Type> {
        // Qualifiers: const, in, inout, out, bycopy, byref, oneway, atomic.
        while matches!(
            self.peek(),
            Some(b'r' | b'n' | b'N' | b'o' | b'O' | b'R' | b'V' | b'A')
        ) {
            self.i += 1;
        }
        let t = match self.take()? {
            b'v' => Type::Void,
            b'B' => Type::Bool,
            b'c' => Type::Char,
            b'C' => Type::UChar,
            b's' => Type::Short,
            b'S' => Type::UShort,
            b'i' => Type::Int,
            b'I' => Type::UInt,
            b'l' => Type::Long,
            b'L' => Type::ULong,
            b'q' => Type::LongLong,
            b'Q' => Type::ULongLong,
            b'f' => Type::Float,
            b'd' => Type::Double,
            b'#' => Type::Class,
            b':' => Type::Selector,
            b'*' => Type::CString,
            b'?' => Type::Unknown,
            b'@' => match self.peek() {
                Some(b'?') => {
                    self.i += 1;
                    // Newer encodings follow a block with its signature.
                    if self.peek() == Some(b'<') {
                        let mut depth = 0;
                        while let Some(c) = self.take() {
                            match c {
                                b'<' => depth += 1,
                                b'>' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Type::Block
                }
                Some(b'"') => {
                    self.quoted();
                    Type::Object
                }
                _ => Type::Object,
            },
            b'^' => Type::Pointer(Box::new(self.next()?)),
            b'b' => Type::Bitfield(self.number() as u32),
            b'[' => {
                let n = self.number();
                let t = self.next()?;
                (self.take()? == b']').then_some(())?;
                Type::Array(n, Box::new(t))
            }
            b'{' => {
                let name = self.name(b"=}");
                let mut fields = Vec::new();
                if self.peek() == Some(b'=') {
                    self.i += 1;
                    while self.peek()? != b'}' {
                        self.quoted();
                        fields.push(self.next()?);
                    }
                }
                (self.take()? == b'}').then_some(())?;
                Type::Struct(name, fields)
            }
            b'(' => {
                let name = self.name(b"=)");
                let mut depth = 1;
                while depth > 0 {
                    match self.take()? {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                }
                Type::Union(name)
            }
            _ => Type::Unknown,
        };
        Some(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_method_encoding_gives_its_result_and_parameters() {
        let (r, ps) = parse_method("v24@0:8@16").unwrap();
        assert_eq!(r, Type::Void);
        assert_eq!(ps, [Type::Object, Type::Selector, Type::Object]);
        let (r, ps) = parse_method("Q16@0:8").unwrap();
        assert_eq!(r, Type::ULongLong);
        assert_eq!(ps.len(), 2);
    }

    #[test]
    fn qualifiers_and_class_names_are_skipped() {
        let (r, ps) = parse_method("r*16@0:8").unwrap();
        assert_eq!(r, Type::CString);
        assert_eq!(ps.len(), 2);
        assert_eq!(parse_type("@\"NSString\""), Some(Type::Object));
        assert_eq!(parse_type("Vv"), Some(Type::Void));
    }

    #[test]
    fn structures_pointers_and_blocks() {
        let rect = parse_type("{CGRect={CGPoint=dd}{CGSize=dd}}").unwrap();
        let point = Type::Struct("CGPoint".into(), vec![Type::Double, Type::Double]);
        let size = Type::Struct("CGSize".into(), vec![Type::Double, Type::Double]);
        assert_eq!(rect, Type::Struct("CGRect".into(), vec![point, size]));
        assert_eq!(
            parse_type("^{CGContext=}"),
            Some(Type::Pointer(Box::new(Type::Struct(
                "CGContext".into(),
                vec![]
            ))))
        );
        assert_eq!(
            parse_type("{CGPoint=\"x\"d\"y\"d}"),
            Some(Type::Struct(
                "CGPoint".into(),
                vec![Type::Double, Type::Double]
            ))
        );
        assert_eq!(parse_type("@?<v@?@>"), Some(Type::Block));
        assert_eq!(
            parse_type("[4i]"),
            Some(Type::Array(4, Box::new(Type::Int)))
        );
        let (_, ps) = parse_method("v40@0:8{CGRect={CGPoint=dd}{CGSize=dd}}16").unwrap();
        assert_eq!(ps.len(), 3);
    }

    #[test]
    fn encodings_print_canonically() {
        for e in [
            "{CGRect={CGPoint=dd}{CGSize=dd}}",
            "^{CGContext}",
            "[4i]",
            "@?",
            "^^@",
            "{_NSRange=QQ}",
        ] {
            assert_eq!(parse_type(e).unwrap().encoding(), e);
        }
        assert_eq!(
            parse_type("r^{CGContext=}").unwrap().encoding(),
            "^{CGContext}"
        );
    }

    #[test]
    fn a_declaration_names_its_fields() {
        let (name, fields) =
            parse_struct_declaration("{CGRect=\"origin\"{CGPoint}\"size\"{CGSize}}").unwrap();
        assert_eq!(name, "CGRect");
        assert_eq!(fields[0].0, "origin");
        assert_eq!(
            fields[1],
            ("size".into(), Type::Struct("CGSize".into(), vec![]))
        );
        let (_, fields) = parse_struct_declaration("{p=id}").unwrap();
        assert_eq!(fields[1], ("1".into(), Type::Double));
        assert_eq!(
            parse_signature("dd"),
            Some((Type::Double, vec![Type::Double]))
        );
    }

    #[test]
    fn a_broken_encoding_is_refused() {
        assert_eq!(parse_type("{CGRect=dd"), None);
        assert_eq!(parse_type("dd"), None);
    }
}
