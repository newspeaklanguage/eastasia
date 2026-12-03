// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Where values sit in memory (FFI design, section 4): the size and
//! alignment of each type C's arm64 ABI gives it, the offsets of a
//! structure's fields, and libffi's description of each type.

use std::collections::HashMap;

use crate::encoding::Type;
use crate::runtime::*;

/// The size and alignment of a (resolved) type, in bytes.
pub fn size_and_align(t: &Type) -> Result<(usize, usize), String> {
    Ok(match t {
        Type::Bool | Type::Char | Type::UChar => (1, 1),
        Type::Short | Type::UShort => (2, 2),
        Type::Int | Type::UInt | Type::Long | Type::ULong | Type::Float => (4, 4),
        Type::LongLong | Type::ULongLong | Type::Double => (8, 8),
        Type::Object
        | Type::Block
        | Type::Class
        | Type::Selector
        | Type::CString
        | Type::Pointer(_) => (8, 8),
        Type::Struct(name, fields) => {
            if fields.is_empty() {
                return Err(format!("the layout of structure {name} is not known"));
            }
            let (_, size, align) = offsets(fields)?;
            (size, align)
        }
        Type::Array(n, e) => {
            let (size, align) = size_and_align(e)?;
            (size * n, align)
        }
        other => return Err(format!("{other} has no layout the FFI knows")),
    })
}

/// The offsets of `fields` in a structure, and the structure's size and
/// alignment.
pub fn offsets(fields: &[Type]) -> Result<(Vec<usize>, usize, usize), String> {
    let mut at = 0usize;
    let mut align = 1usize;
    let mut offsets = Vec::with_capacity(fields.len());
    for f in fields {
        let (size, a) = size_and_align(f)?;
        at = at.next_multiple_of(a);
        offsets.push(at);
        at += size;
        align = align.max(a);
    }
    Ok((offsets, at.next_multiple_of(align), align))
}

/// A structure's description for libffi, which must not move while a call
/// uses it.
struct StructType {
    t: ffi_type,
    elements: Vec<*mut ffi_type>,
}

/// libffi's descriptions of the structures seen so far, by encoding. They
/// live as long as the host: there are as many as there are structure
/// types the program uses.
#[derive(Default)]
pub struct FfiTypes {
    structs: HashMap<String, Box<StructType>>,
}

impl FfiTypes {
    /// libffi's type for a (resolved) `t`; `void` only as a result.
    pub fn of(&mut self, t: &Type, result: bool) -> Result<*mut ffi_type, String> {
        Ok(match t {
            Type::Void if result => &raw mut ffi_type_void,
            Type::Bool | Type::UChar => &raw mut ffi_type_uint8,
            Type::Char => &raw mut ffi_type_sint8,
            Type::Short => &raw mut ffi_type_sint16,
            Type::UShort => &raw mut ffi_type_uint16,
            Type::Int | Type::Long => &raw mut ffi_type_sint32,
            Type::UInt | Type::ULong => &raw mut ffi_type_uint32,
            Type::LongLong => &raw mut ffi_type_sint64,
            Type::ULongLong => &raw mut ffi_type_uint64,
            Type::Float => &raw mut ffi_type_float,
            Type::Double => &raw mut ffi_type_double,
            Type::Object
            | Type::Block
            | Type::Class
            | Type::Selector
            | Type::CString
            | Type::Pointer(_) => &raw mut ffi_type_pointer,
            Type::Struct(_, fields) => {
                size_and_align(t)?;
                let key = t.encoding();
                if let Some(s) = self.structs.get_mut(&key) {
                    return Ok(&raw mut s.t);
                }
                let mut elements = Vec::new();
                for f in fields {
                    self.push_elements(f, &mut elements)?;
                }
                elements.push(core::ptr::null_mut());
                let mut s = Box::new(StructType {
                    // libffi works out the size and alignment.
                    t: ffi_type {
                        size: 0,
                        alignment: 0,
                        type_: FFI_TYPE_STRUCT,
                        elements: core::ptr::null_mut(),
                    },
                    elements,
                });
                s.t.elements = s.elements.as_mut_ptr();
                let p = &raw mut s.t;
                self.structs.insert(key, s);
                p
            }
            other => {
                return Err(format!(
                    "cannot {} a {other} yet",
                    if result { "answer" } else { "pass" }
                ));
            }
        })
    }

    /// A field's elements: an array in a structure is its elements, one
    /// by one, which is how libffi lays it out.
    fn push_elements(&mut self, t: &Type, out: &mut Vec<*mut ffi_type>) -> Result<(), String> {
        if let Type::Array(n, e) = t {
            for _ in 0..*n {
                self.push_elements(e, out)?;
            }
            Ok(())
        } else {
            out.push(self.of(t, false)?);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::parse_type;

    fn layout(e: &str) -> (usize, usize) {
        size_and_align(&parse_type(e).unwrap()).unwrap()
    }

    #[test]
    fn c_layouts() {
        assert_eq!(layout("{CGRect={CGPoint=dd}{CGSize=dd}}"), (32, 8));
        assert_eq!(layout("{x=cid}"), (16, 8));
        assert_eq!(layout("{x=dc}"), (16, 8));
        assert_eq!(layout("{x=sc}"), (4, 2));
        assert_eq!(layout("{x=[3c]}"), (3, 1));
        assert_eq!(layout("{_NSRange=QQ}"), (16, 8));
        let (offsets, _, _) = offsets(&[Type::Char, Type::Int, Type::Short, Type::Double]).unwrap();
        assert_eq!(offsets, [0, 4, 8, 16]);
        assert!(size_and_align(&parse_type("{CGContext=}").unwrap()).is_err());
    }

    #[test]
    fn a_structure_type_is_made_once() {
        let mut types = FfiTypes::default();
        let rect = parse_type("{CGRect={CGPoint=dd}{CGSize=dd}}").unwrap();
        let a = types.of(&rect, false).unwrap();
        let b = types.of(&rect, false).unwrap();
        assert_eq!(a, b);
        // CGRect, CGPoint and CGSize.
        assert_eq!(types.structs.len(), 3);
    }
}
