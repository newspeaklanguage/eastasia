// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! BridgeSupport (FFI design, section 4): the signatures of C functions, and
//! constants, enums and structure layouts, read from the files macOS ships
//! in each framework (`Resources/BridgeSupport/<Name>.bridgesupport`).
//! Only what the FFI needs is read; the XML is regular enough that a small
//! scanner does, and the FFI takes no dependency for it.

use std::collections::HashMap;

use crate::encoding::{Type, parse_signature, parse_struct_declaration, parse_type};

/// A C function's signature.
#[derive(Clone, Debug, PartialEq)]
pub struct Signature {
    /// The result's type.
    pub result: Type,
    /// The parameters' types.
    pub params: Vec<Type>,
    /// Whether it takes a variable number of arguments after `params`.
    pub variadic: bool,
}

impl Signature {
    /// A signature in the type-encoding language (`parse_signature`).
    pub fn parse(encoding: &str) -> Option<Signature> {
        let (result, params) = parse_signature(encoding)?;
        Some(Signature {
            result,
            params,
            variadic: false,
        })
    }
}

/// An enum's value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    /// An integral value.
    Integer(i64),
    /// A value with a fraction (a few enums are floating point).
    Float(f64),
}

/// A global name, as the loaded frameworks declare it.
#[derive(Clone, Debug, PartialEq)]
pub enum Declared {
    /// A C function.
    Function(Signature),
    /// A variable, whose value is read from its symbol.
    Constant(Type),
    /// A named number.
    Enum(Value),
    /// A string constant, given in the declaration itself.
    String(String),
    /// A structure type, by the tag its encodings use (`NSRange` is
    /// `_NSRange`).
    Struct(String),
}

/// What the loaded BridgeSupport files declare.
#[derive(Default)]
pub struct Bridge {
    names: HashMap<String, Declared>,
    /// Structures by tag: their fields' names and types (whose own
    /// structures may be known only by tag).
    structs: HashMap<String, (Vec<String>, Vec<Type>)>,
}

impl Bridge {
    /// What `name` is declared as, if anything.
    pub fn declared(&self, name: &str) -> Option<&Declared> {
        self.names.get(name)
    }

    /// The names of the fields of the structure tagged `tag`, if declared.
    pub fn field_names(&self, tag: &str) -> Option<&[String]> {
        self.structs.get(tag).map(|(names, _)| names.as_slice())
    }

    /// `t` with every structure's fields filled in from the declarations,
    /// where its encoding left them out (`{CGRect="origin"{CGPoint}...}`,
    /// or a method's `^{CGRect}`). Pointees are left as they are: their
    /// layout matters only when one is read.
    pub fn resolve(&self, t: &Type) -> Result<Type, String> {
        self.resolve_at(t, 0)
    }

    fn resolve_at(&self, t: &Type, depth: usize) -> Result<Type, String> {
        if depth > 32 {
            return Err(format!("the structure {t} contains itself"));
        }
        Ok(match t {
            Type::Struct(tag, fields) => {
                let fields = if fields.is_empty() {
                    match self.structs.get(tag) {
                        Some((_, fields)) => fields.clone(),
                        None => return Err(format!("the layout of structure {tag} is not known")),
                    }
                } else {
                    fields.clone()
                };
                let fields = fields
                    .iter()
                    .map(|f| self.resolve_at(f, depth + 1))
                    .collect::<Result<_, _>>()?;
                Type::Struct(tag.clone(), fields)
            }
            Type::Array(n, e) => Type::Array(*n, Box::new(self.resolve_at(e, depth + 1)?)),
            other => other.clone(),
        })
    }

    /// Reads one BridgeSupport file's declarations. A later declaration of
    /// a name replaces an earlier one.
    pub fn load(&mut self, xml: &str) {
        // The function being read, and the depth of its element.
        let mut function: Option<(String, Signature, usize)> = None;
        let mut stack: Vec<String> = Vec::new();
        for tag in Tags::new(xml) {
            match tag {
                Tag::Close(name) => {
                    if stack.last() == Some(&name) {
                        stack.pop();
                    }
                    if name == "function"
                        && let Some((f, sig, depth)) = function.take()
                    {
                        if depth == stack.len() {
                            self.names.insert(f, Declared::Function(sig));
                        } else {
                            function = Some((f, sig, depth));
                        }
                    }
                }
                Tag::Open {
                    name,
                    attributes,
                    closed,
                } => {
                    let at = |key: &str| {
                        attributes
                            .iter()
                            .find(|(k, _)| k == key)
                            .map(|(_, v)| v.as_str())
                    };
                    let encoding = at("type64").or_else(|| at("type"));
                    let ignored = at("ignore") == Some("true");
                    // The function's element is open just above.
                    let parent_is_function = function
                        .as_ref()
                        .is_some_and(|(_, _, depth)| *depth + 1 == stack.len());
                    match name.as_str() {
                        "function" if !ignored => {
                            if let Some(f) = at("name") {
                                let sig = Signature {
                                    result: Type::Void,
                                    params: Vec::new(),
                                    variadic: at("variadic") == Some("true"),
                                };
                                if closed {
                                    self.names.insert(f.into(), Declared::Function(sig));
                                } else {
                                    function = Some((f.into(), sig, stack.len()));
                                }
                            }
                        }
                        "arg" | "retval" if parent_is_function => {
                            let t = encoding.and_then(parse_type).unwrap_or(Type::Unknown);
                            if let Some((_, sig, _)) = function.as_mut() {
                                if name == "arg" {
                                    sig.params.push(t);
                                } else {
                                    sig.result = t;
                                }
                            }
                        }
                        "constant" if !ignored => {
                            if let (Some(n), Some(t)) = (at("name"), encoding.and_then(parse_type))
                            {
                                self.names.insert(n.into(), Declared::Constant(t));
                            }
                        }
                        "string_constant" if !ignored => {
                            if let (Some(n), Some(v)) = (at("name"), at("value")) {
                                self.names.insert(n.into(), Declared::String(v.into()));
                            }
                        }
                        "enum" if !ignored => {
                            let value = at("value64").or_else(|| at("value"));
                            if let (Some(n), Some(v)) = (at("name"), value) {
                                let v = v.trim();
                                let value = v
                                    .parse::<i64>()
                                    .ok()
                                    .map(Value::Integer)
                                    .or_else(|| v.parse::<f64>().ok().map(Value::Float));
                                if let Some(value) = value {
                                    self.names.insert(n.into(), Declared::Enum(value));
                                }
                            }
                        }
                        "struct" if !ignored => {
                            if let (Some(n), Some((tag, fields))) =
                                (at("name"), encoding.and_then(parse_struct_declaration))
                            {
                                if !fields.is_empty() {
                                    let (names, types) = fields.into_iter().unzip();
                                    self.structs.insert(tag.clone(), (names, types));
                                }
                                self.names.insert(n.into(), Declared::Struct(tag.clone()));
                                self.names
                                    .entry(tag.clone())
                                    .or_insert(Declared::Struct(tag));
                            }
                        }
                        _ => {}
                    }
                    if !closed {
                        stack.push(name);
                    }
                }
            }
        }
    }
}

enum Tag {
    Open {
        name: String,
        attributes: Vec<(String, String)>,
        closed: bool,
    },
    Close(String),
}

/// The elements of an XML text, in order; declarations, processing
/// instructions and comments are skipped, and text is ignored.
struct Tags<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Tags<'a> {
    fn new(s: &'a str) -> Tags<'a> {
        Tags { s, i: 0 }
    }
}

fn unescape(v: &str) -> String {
    if !v.contains('&') {
        return v.into();
    }
    v.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

impl Iterator for Tags<'_> {
    type Item = Tag;

    fn next(&mut self) -> Option<Tag> {
        loop {
            let start = self.i + self.s[self.i..].find('<')?;
            let rest = &self.s[start..];
            if rest.starts_with("<!--") {
                self.i = start + rest.find("-->")? + 3;
                continue;
            }
            if rest.starts_with("<?") || rest.starts_with("<!") {
                self.i = start + rest.find('>')? + 1;
                continue;
            }
            // Attribute values never hold '>' unescaped in these files,
            // but quotes are honoured anyway.
            let b = rest.as_bytes();
            let mut j = 1;
            let mut quote = 0u8;
            while j < b.len() {
                match b[j] {
                    q @ (b'\'' | b'"') if quote == 0 => quote = q,
                    q if q == quote => quote = 0,
                    b'>' if quote == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            if j >= b.len() {
                return None;
            }
            self.i = start + j + 1;
            let inner = &rest[1..j];
            if let Some(name) = inner.strip_prefix('/') {
                return Some(Tag::Close(name.trim().into()));
            }
            let (inner, closed) = match inner.strip_suffix('/') {
                Some(inner) => (inner, true),
                None => (inner, false),
            };
            let name_end = inner
                .find(|c: char| c.is_ascii_whitespace())
                .unwrap_or(inner.len());
            let name = inner[..name_end].to_string();
            let mut attributes = Vec::new();
            let mut a = &inner[name_end..];
            loop {
                a = a.trim_start();
                let Some(eq) = a.find('=') else { break };
                let key = a[..eq].trim().to_string();
                let v = a[eq + 1..].trim_start();
                let Some(q) = v.chars().next().filter(|c| *c == '\'' || *c == '"') else {
                    break;
                };
                let Some(end) = v[1..].find(q) else { break };
                attributes.push((key, unescape(&v[1..1 + end])));
                a = &v[end + 2..];
            }
            return Some(Tag::Open {
                name,
                attributes,
                closed,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<?xml version='1.0'?>
<!DOCTYPE signatures SYSTEM "file://localhost/System/Library/DTDs/BridgeSupport.dtd">
<signatures version='1.0'>
<!-- a comment -->
<struct name='CGPoint' type64='{CGPoint=&quot;x&quot;d&quot;y&quot;d}'/>
<struct name='CGSize' type64='{CGSize=&quot;width&quot;d&quot;height&quot;d}'/>
<struct name='CGRect' type64='{CGRect=&quot;origin&quot;{CGPoint}&quot;size&quot;{CGSize}}'/>
<struct name='NSRange' type64='{_NSRange=&quot;location&quot;Q&quot;length&quot;Q}'/>
<constant name='kCGColorSpaceSRGB' type64='^{__CFString=}'/>
<string_constant name='kCGDisplayBitsPerPixel' value='BitsPerPixel'/>
<enum name='kCGImageAlphaPremultipliedLast' value64='1'/>
<enum name='kHalf' value='0.5'/>
<enum ignore='true' name='kGone' suggestion='No.'/>
<function name='CGContextFillRect'>
<arg type64='^{CGContext=}'/>
<arg type64='{CGRect={CGPoint=dd}{CGSize=dd}}'/>
<retval type64='v'/>
</function>
<function name='CGPathApply'>
<arg type64='^{CGPath=}'/>
<arg type64='^v'/>
<arg function_pointer='true' type64='^?'>
<arg type64='^v'/>
<arg type64='^{CGPathElement=}'/>
<retval type64='v'/>
</arg>
<retval type64='v'/>
</function>
<function name='NSLog' variadic='true'>
<arg printf_format='true' type64='@'/>
</function>
<function name='CGMainDisplayID'/>
</signatures>
"#;

    #[test]
    fn declarations_are_read() {
        let mut b = Bridge::default();
        b.load(SAMPLE);
        assert_eq!(
            b.declared("CGContextFillRect"),
            Some(&Declared::Function(Signature {
                result: Type::Void,
                params: vec![
                    Type::Pointer(Box::new(Type::Struct("CGContext".into(), vec![]))),
                    parse_type("{CGRect={CGPoint=dd}{CGSize=dd}}").unwrap(),
                ],
                variadic: false,
            }))
        );
        // A callback's own arguments are not the function's.
        let Some(Declared::Function(apply)) = b.declared("CGPathApply") else {
            panic!()
        };
        assert_eq!(apply.params.len(), 3);
        assert_eq!(apply.result, Type::Void);
        let Some(Declared::Function(log)) = b.declared("NSLog") else {
            panic!()
        };
        assert!(log.variadic);
        assert!(matches!(
            b.declared("CGMainDisplayID"),
            Some(Declared::Function(_))
        ));
        assert_eq!(
            b.declared("kCGImageAlphaPremultipliedLast"),
            Some(&Declared::Enum(Value::Integer(1)))
        );
        assert_eq!(
            b.declared("kHalf"),
            Some(&Declared::Enum(Value::Float(0.5)))
        );
        assert_eq!(b.declared("kGone"), None);
        assert_eq!(
            b.declared("kCGDisplayBitsPerPixel"),
            Some(&Declared::String("BitsPerPixel".into()))
        );
        assert!(matches!(
            b.declared("kCGColorSpaceSRGB"),
            Some(Declared::Constant(_))
        ));
        assert_eq!(
            b.declared("NSRange"),
            Some(&Declared::Struct("_NSRange".into()))
        );
        assert_eq!(b.field_names("_NSRange").unwrap(), ["location", "length"]);
    }

    #[test]
    fn structures_resolve_by_tag() {
        let mut b = Bridge::default();
        b.load(SAMPLE);
        let rect = b.resolve(&Type::Struct("CGRect".into(), vec![])).unwrap();
        assert_eq!(
            rect,
            parse_type("{CGRect={CGPoint=dd}{CGSize=dd}}").unwrap()
        );
        assert_eq!(b.field_names("CGRect").unwrap(), ["origin", "size"]);
        assert!(
            b.resolve(&Type::Struct("CGContext".into(), vec![]))
                .is_err()
        );
        // A pointee is left alone.
        let p = Type::Pointer(Box::new(Type::Struct("CGContext".into(), vec![])));
        assert_eq!(b.resolve(&p), Ok(p));
    }

    #[test]
    fn the_system_files_read() {
        let path = "/System/Library/Frameworks/CoreGraphics.framework/Resources/BridgeSupport/CoreGraphics.bridgesupport";
        let Ok(xml) = std::fs::read_to_string(path) else {
            return;
        };
        let mut b = Bridge::default();
        b.load(&xml);
        let Some(Declared::Function(create)) = b.declared("CGBitmapContextCreate") else {
            panic!("CGBitmapContextCreate is not declared")
        };
        assert_eq!(create.params.len(), 7);
        let functions = b
            .names
            .values()
            .filter(|d| matches!(d, Declared::Function(_)))
            .count();
        assert!(functions > 700, "{functions}");
    }
}
