// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Host objects on macOS (FFI design, sections 3 and 4): the host's table
//! of objects and the host operations on them.
//!
//! Reference 0 is the host's undefined value and 1 its global object, the
//! namespace in which classes, C functions, constants, enums and structure
//! types are found by name. Every other reference is one of:
//!
//! - an Objective-C object (classes included), which the table retains. An
//!   object has one reference for as long as the table holds it (design,
//!   section 9, question 5), so the kernel can tell two Aliens for the same
//!   object by their references;
//! - a pointer, with the type it points to; one reference per address and
//!   type;
//! - a structure value, a copy the table holds: a new reference each time
//!   one crosses;
//! - a structure type, which makes structures (`New`);
//! - a C function, with its signature.
//!
//! A block made from a closure is such an object too; when nothing holds
//! it any more, it is freed with its libffi closure.

use core::cell::{Cell, RefCell};
use core::ffi::{CStr, c_char, c_void};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::rc::Rc;

use eastasia_core::host::{Host, HostCallbacks, HostError, HostOp, HostValue};

use crate::bridge::{Bridge, Declared, Signature, Value};
use crate::encoding::{Type, parse_method, parse_type};
use crate::layout::{FfiTypes, offsets, size_and_align};
use crate::runtime::*;

#[derive(Clone)]
enum Entry {
    Undefined,
    Global,
    Object(Id),
    /// `owner`: the allocation (`allocate:count:`) it points into, which
    /// lives while a pointer into it does.
    Pointer {
        address: usize,
        pointee: Type,
        owner: Option<usize>,
    },
    Structure {
        t: Type,
        bytes: Box<[u64]>,
    },
    StructType(Type),
    Function {
        name: String,
        address: usize,
        signature: Signature,
    },
    /// A reference the VM released (step 4), to be given out again.
    Free,
}

/// What the host made for memory that outlives an operation (a C string or
/// an NSString written into a structure or an allocation, an object an out
/// parameter answered), freed with that memory.
#[derive(Default)]
struct Owned {
    objects: Vec<Id>,
    strings: Vec<CString>,
}

impl Owned {
    fn release(self) {
        for o in self.objects {
            // SAFETY: owned by this memory.
            unsafe { objc_release(o) };
        }
    }
}

/// Memory `allocate:count:` made: freed when no pointer into it is held.
struct Allocation {
    pointers: usize,
    owned: Owned,
}

/// The selector's method family, as ARC names them: what the result's
/// ownership is, and whether the receiver's is consumed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Family {
    /// Answers an object the caller owns, not yet initialized.
    Alloc,
    /// `new`, `copy`, `mutableCopy`: answers an object the caller owns.
    Owned,
    /// `init`: consumes the receiver and answers an object the caller owns.
    Init,
    /// Anything else: the caller owns nothing.
    None,
}

fn family(selector: &str) -> Family {
    let s = selector.trim_start_matches('_');
    let starts = |word: &str| {
        s.starts_with(word) && !s[word.len()..].starts_with(|c: char| c.is_ascii_lowercase())
    };
    if starts("alloc") {
        Family::Alloc
    } else if starts("init") {
        Family::Init
    } else if starts("new") || starts("copy") || starts("mutableCopy") {
        Family::Owned
    } else {
        Family::None
    }
}

/// Why an argument that is the undefined Alien is refused: it is what
/// `global at:` answers for a name it does not know, as for a framework's
/// constant whose BridgeSupport is not loaded. Passed on as nil it was a
/// crash in the framework rather than an error at the call.
const UNDEFINED_ARGUMENT: &str = "undefined is passed where an object or a pointer is needed: a name that is not defined? (frameworks other than CoreFoundation and Foundation, AppKit's included, need global framework: first)";

fn raised<T>(text: impl Into<String>) -> Result<T, HostError> {
    Err(HostError::Raised(text.into()))
}

fn c_string(text: &str, what: &str) -> Result<CString, HostError> {
    CString::new(text).or_else(|_| raised(format!("{what} cannot hold a NUL character")))
}

/// Prefixes a refusal with what it concerns.
fn about(what: impl std::fmt::Display) -> impl FnOnce(HostError) -> HostError {
    move |e| match e {
        HostError::Raised(text) => HostError::Raised(format!("{what}: {text}")),
        other => other,
    }
}

/// The selector named `name`.
fn selector(name: &str) -> Result<Sel, HostError> {
    let c = c_string(name, "a selector")?;
    // SAFETY: a NUL-terminated string.
    Ok(unsafe { sel_registerName(c.as_ptr()) })
}

/// `objc_msgSend` at the signature `F`.
///
/// # Safety
/// `F` must be an `unsafe extern "C" fn` type whose parameters begin with
/// `Id, Sel` and that matches the method the send reaches.
unsafe fn msg_send<F: Copy>() -> F {
    let f: unsafe extern "C" fn() = objc_msgSend;
    assert_eq!(size_of::<F>(), size_of::<unsafe extern "C" fn()>());
    // SAFETY: both are function pointers; the caller vouches for the type.
    unsafe { core::mem::transmute_copy(&f) }
}

fn class_name(object: Id) -> String {
    // SAFETY: `object` is a live object; class_getName answers a C string.
    unsafe {
        let class = object_getClass(object);
        let name = CStr::from_ptr(class_getName(class)).to_string_lossy();
        if class_isMetaClass(class) {
            format!("{name} class")
        } else {
            name.into_owned()
        }
    }
}

fn last_dl_error() -> String {
    // SAFETY: dlerror answers NULL or a C string.
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown".into()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

/// The host's table of objects, and the host operations.
pub struct ObjcHost {
    table: Vec<Entry>,
    /// Objective-C objects' references, by address.
    references: HashMap<usize, u32>,
    /// Pointers' references, by address and pointee's encoding.
    pointers: HashMap<(usize, String), u32>,
    /// Functions' and structure types' references, by what declared them.
    names: HashMap<String, u32>,
    ns_string: Id,
    trace: bool,
    /// The block descriptor (its address) of each signature.
    descriptors: HashMap<String, usize>,
    bridge: Bridge,
    frameworks: HashSet<String>,
    ffi: FfiTypes,
    /// The classes Newspeak defined, and those of them registered.
    defined: HashSet<usize>,
    defined_names: HashSet<String>,
    registered: HashSet<usize>,
    /// How to send each selector to instances of each class, and to call
    /// each function (step 6).
    sends: HashMap<String, SelectorPlans>,
    function_plans: HashMap<u32, Rc<CallPlan>>,
    /// Finished pending calls, whose buffers the next calls reuse. Boxed,
    /// as a step carries them, so that none is boxed again.
    #[allow(clippy::vec_box)]
    spare: Vec<Box<Pending>>,
    /// Global names, as found (step 6).
    globals: HashMap<String, Global>,
    /// Whether instances of a class are NSStrings, by class.
    string_classes: HashMap<usize, bool>,
    /// Released references, to be given out again.
    free: Vec<u32>,
    releases: usize,
    allocations: HashMap<usize, Allocation>,
    /// What structures own, by reference.
    owned: HashMap<u32, Owned>,
}

impl Default for ObjcHost {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjcHost {
    /// A table holding only the undefined value and the global namespace.
    pub fn new() -> ObjcHost {
        // SAFETY: a NUL-terminated name; Foundation is linked.
        let ns_string = unsafe { objc_getClass(c"NSString".as_ptr()) };
        assert!(!ns_string.is_null(), "Foundation is not loaded");
        ObjcHost {
            table: vec![Entry::Undefined, Entry::Global],
            references: HashMap::new(),
            pointers: HashMap::new(),
            names: HashMap::new(),
            ns_string,
            trace: std::env::var_os("EASTASIA_FFI_TRACE").is_some(),
            descriptors: HashMap::new(),
            bridge: Bridge::default(),
            frameworks: HashSet::new(),
            ffi: FfiTypes::default(),
            defined: HashSet::new(),
            defined_names: HashSet::new(),
            registered: HashSet::new(),
            sends: HashMap::new(),
            function_plans: HashMap::new(),
            string_classes: HashMap::new(),
            globals: HashMap::new(),
            spare: Vec::new(),
            free: Vec::new(),
            releases: 0,
            allocations: HashMap::new(),
            owned: HashMap::new(),
        }
    }

    /// How many references the table has handed out (the undefined value
    /// and the global included).
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether the table holds only the undefined value and the global.
    pub fn is_empty(&self) -> bool {
        self.table.len() == 2
    }

    /// A host operation (operation list, section 10) on the object
    /// `receiver` refers to, inside an autorelease pool of its own.
    /// With `EASTASIA_FFI_TRACE` in the environment, each operation and
    /// its result is printed on stderr.
    pub fn operation(
        &mut self,
        op: HostOp,
        receiver: u32,
        args: &[HostValue],
    ) -> Result<HostValue, HostError> {
        // SAFETY: pushes and pops are paired.
        let pool = unsafe { objc_autoreleasePoolPush() };
        let step = self.dispatch(op, receiver, args);
        let result = self.complete(step);
        // SAFETY: the pool pushed above.
        unsafe { objc_autoreleasePoolPop(pool) };
        if self.trace {
            eprintln!("ffi: {op:?} {receiver} {args:?} -> {result:?}");
        }
        result
    }

    /// An operation, up to the foreign call it makes, if it makes one.
    fn dispatch(
        &mut self,
        op: HostOp,
        receiver: u32,
        args: &[HostValue],
    ) -> Result<Step, HostError> {
        let entry = self.table.get(receiver as usize).ok_or(HostError::Dead)?;
        let done = match entry {
            Entry::Undefined => raised("undefined is not an object"),
            Entry::Global => {
                if op == HostOp::Call && key(args, 0).as_deref() == Ok("rawSend") {
                    // The opt-out of section 4: results that are objects
                    // arrive as Aliens, NSStrings included.
                    let receiver = self.object_of(args.get(1))?;
                    let name = key(args, 2)?;
                    return Ok(Step::call(self.send(receiver, &name, &args[3..], true)?));
                }
                self.global(op, args)
            }
            Entry::Object(o) => {
                let o = *o;
                return self.object(o, op, args);
            }
            Entry::Pointer {
                address,
                pointee,
                owner,
            } => {
                let (address, pointee, owner) = (*address, pointee.clone(), *owner);
                self.pointer(address, &pointee, owner, op, args)
            }
            Entry::Free => Err(HostError::Dead),
            Entry::Structure { .. } => self.structure(receiver, op, args),
            Entry::StructType(t) => {
                let t = t.clone();
                self.struct_type(&t, op, args)
            }
            Entry::Function {
                name,
                address,
                signature,
            } => {
                if op == HostOp::Apply
                    && let Some(plan) = self.function_plans.get(&receiver)
                    && plan.params.len() == args.len()
                {
                    let plan = plan.clone();
                    return self
                        .start(plan, &[], args, None, Then::Function)
                        .map(Step::call);
                }
                let (name, address, signature) = (name.clone(), *address, signature.clone());
                return self.function(receiver, &name, address, &signature, op, args);
            }
        };
        done.map(Step::Done)
    }

    /// An operation on the global namespace.
    fn global(&mut self, op: HostOp, args: &[HostValue]) -> Result<HostValue, HostError> {
        match op {
            HostOp::Get => {
                let name = key_str(args, 0)?;
                match self.globals.get(name) {
                    Some(Global::Class(class)) => {
                        let class = *class;
                        return Ok(HostValue::Ref(self.intern(class)));
                    }
                    Some(Global::Value(v)) => return Ok(v.clone()),
                    None => {}
                }
                let c = c_string(name, "a name")?;
                // SAFETY: a NUL-terminated name.
                let class = unsafe { objc_getClass(c.as_ptr()) };
                if !class.is_null() {
                    self.globals.insert(name.into(), Global::Class(class));
                    return Ok(HostValue::Ref(self.intern(class)));
                }
                let name = name.to_string();
                let value = self.declared(&name)?;
                // A constant is read each time: its variable may change.
                if !matches!(
                    self.bridge.declared(&name),
                    None | Some(Declared::Constant(_))
                ) {
                    self.globals.insert(name, Global::Value(value.clone()));
                }
                Ok(value)
            }
            HostOp::Has => {
                let name = key(args, 0)?;
                let c = c_string(&name, "a name")?;
                self.load_defaults();
                // SAFETY: NUL-terminated names.
                let found = unsafe {
                    !objc_getClass(c.as_ptr()).is_null()
                        || self.bridge.declared(&name).is_some()
                        || !dlsym(RTLD_DEFAULT, c.as_ptr()).is_null()
                };
                Ok(HostValue::Bool(found))
            }
            HostOp::Call => match key(args, 0)?.as_str() {
                "subclassOf:named:" => {
                    let superclass = self.object_of(args.get(1))?;
                    self.subclass(superclass, &key(args, 2)?)
                }
                "block:signature:" | "callback:signature:" => {
                    let Some(HostValue::Expat(expat)) = args.get(1) else {
                        return raised("a block or a callback is made from a closure");
                    };
                    let encoding = key(args, 2)?;
                    if key(args, 0)? == "block:signature:" {
                        self.block(*expat, &encoding)
                    } else {
                        self.callback(*expat, &encoding)
                    }
                }
                "framework:" => {
                    self.load_framework(&key(args, 1)?)?;
                    Ok(HostValue::Bool(true))
                }
                "function:library:signature:" => {
                    let name = key(args, 1)?;
                    let library = match args.get(2) {
                        Some(HostValue::String(s)) => Some(s.clone()),
                        Some(HostValue::Null) | None => None,
                        Some(HostValue::Undefined) => return raised(UNDEFINED_ARGUMENT),
                        _ => return raised("a library is named by its path, or nil"),
                    };
                    let encoding = key(args, 3)?;
                    self.declare_function(&name, library.as_deref(), &encoding)
                }
                "allocate:count:" => {
                    let t = self.type_named(&key(args, 1)?)?;
                    let count = index(args.get(2))?;
                    self.allocate(t, count)
                }
                "description" => Ok(HostValue::String("the global namespace".into())),
                other => raised(format!("the global namespace has no function {other}")),
            },
            _ => raised(format!("{op:?} is not defined on the global namespace")),
        }
    }

    /// Loads Foundation's and CoreFoundation's declarations, on first need.
    fn load_defaults(&mut self) {
        if self.frameworks.is_empty() {
            let _ = self.load_framework("CoreFoundation");
            let _ = self.load_framework("Foundation");
        }
    }

    /// Loads a framework (by name, from `/System/Library/Frameworks`, or by
    /// the path of its `.framework` directory), and its BridgeSupport
    /// declarations and inline functions, if it has them.
    fn load_framework(&mut self, name: &str) -> Result<(), HostError> {
        if self.frameworks.contains(name) {
            return Ok(());
        }
        let directory = if name.starts_with('/') {
            name.trim_end_matches('/').to_string()
        } else {
            format!("/System/Library/Frameworks/{name}.framework")
        };
        let base = std::path::Path::new(&directory)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name)
            .to_string();
        let binary = c_string(&format!("{directory}/{base}"), "a path")?;
        // SAFETY: a NUL-terminated path.
        if unsafe { dlopen(binary.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) }.is_null() {
            return raised(format!(
                "cannot load the framework {name}: {}",
                last_dl_error()
            ));
        }
        // The default frameworks first, so a framework's declarations win.
        if name != "CoreFoundation" && name != "Foundation" {
            self.load_defaults();
        }
        self.frameworks.insert(name.into());
        let support = format!("{directory}/Resources/BridgeSupport/{base}");
        if let Ok(xml) = std::fs::read_to_string(format!("{support}.bridgesupport")) {
            self.bridge.load(&xml);
            // Its declarations win over what names meant before.
            self.globals.clear();
        }
        let inline = c_string(&format!("{support}.dylib"), "a path")?;
        if std::path::Path::new(&format!("{support}.dylib")).exists() {
            // SAFETY: a NUL-terminated path. The inline functions are
            // optional: a failure leaves them undefined.
            unsafe { dlopen(inline.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
        }
        Ok(())
    }

    /// What a loaded framework declares `name` to be, as a host value.
    fn declared(&mut self, name: &str) -> Result<HostValue, HostError> {
        self.load_defaults();
        let Some(declared) = self.bridge.declared(name).cloned() else {
            return Ok(HostValue::Undefined);
        };
        match declared {
            Declared::Function(signature) => {
                let address = symbol(name, None)?;
                Ok(HostValue::Ref(self.intern_function(
                    format!("function {name}"),
                    name,
                    address,
                    signature,
                )))
            }
            Declared::Constant(t) => {
                let Ok(address) = symbol(name, None) else {
                    return Ok(HostValue::Undefined);
                };
                let t = self.resolve(&t)?;
                // SAFETY: the symbol is a variable of type `t`.
                unsafe { self.read(&t, address as *const u8, false, false) }
            }
            Declared::Enum(Value::Integer(n)) => Ok(integral(i128::from(n))),
            Declared::Enum(Value::Float(x)) => Ok(HostValue::Number(x)),
            Declared::String(s) => Ok(HostValue::String(s)),
            Declared::Struct(tag) => {
                let t = self.resolve(&Type::Struct(tag.clone(), vec![]))?;
                let key = format!("struct {tag}");
                if let Some(&r) = self.names.get(&key) {
                    return Ok(HostValue::Ref(r));
                }
                Ok(HostValue::Ref(self.push_named(key, Entry::StructType(t))))
            }
        }
    }

    /// A function declared from Newspeak: its name, the library that has it
    /// (none: any loaded one), and its signature in the encoding language.
    fn declare_function(
        &mut self,
        name: &str,
        library: Option<&str>,
        encoding: &str,
    ) -> Result<HostValue, HostError> {
        let Some(signature) = Signature::parse(encoding) else {
            return raised(format!("cannot read the signature {encoding}"));
        };
        let address = symbol(name, library)?;
        let key = format!("declared {name} {} {encoding}", library.unwrap_or(""));
        Ok(HostValue::Ref(
            self.intern_function(key, name, address, signature),
        ))
    }

    fn intern_function(
        &mut self,
        key: String,
        name: &str,
        address: usize,
        signature: Signature,
    ) -> u32 {
        if let Some(&r) = self.names.get(&key) {
            return r;
        }
        self.push_named(
            key,
            Entry::Function {
                name: name.into(),
                address,
                signature,
            },
        )
    }

    fn push_named(&mut self, key: String, entry: Entry) -> u32 {
        let r = self.slot(entry);
        self.names.insert(key, r);
        r
    }

    /// A reference for `entry`: a released one, or a new one.
    fn slot(&mut self, entry: Entry) -> u32 {
        match self.free.pop() {
            Some(r) => {
                self.table[r as usize] = entry;
                r
            }
            None => {
                self.table.push(entry);
                (self.table.len() - 1) as u32
            }
        }
    }

    /// Frees what the VM released (FFI design, section 6): an object is
    /// released, a structure's copy and what was written into it freed, and
    /// an allocation freed once no pointer into it is held. Functions and
    /// structure types, of which there are as many as the program names,
    /// stay. The references are given out again.
    pub fn released(&mut self, references: &[u32]) {
        for &r in references {
            let Some(entry) = self.table.get(r as usize) else {
                continue;
            };
            match entry {
                Entry::Undefined
                | Entry::Global
                | Entry::Free
                | Entry::Function { .. }
                | Entry::StructType(_) => continue,
                Entry::Object(o) => {
                    let o = *o;
                    self.references.remove(&(o as usize));
                    // SAFETY: the table's own reference.
                    unsafe { objc_release(o) };
                }
                Entry::Pointer {
                    address,
                    pointee,
                    owner,
                } => {
                    let owner = *owner;
                    self.pointers.remove(&(*address, pointee.encoding()));
                    if let Some(base) = owner
                        && let Some(a) = self.allocations.get_mut(&base)
                    {
                        a.pointers -= 1;
                        if a.pointers == 0 {
                            let a = self.allocations.remove(&base).expect("present");
                            a.owned.release();
                            // SAFETY: calloc'ed by allocate, and no pointer
                            // into it is held.
                            unsafe { free(base as *mut c_void) };
                        }
                    }
                }
                Entry::Structure { .. } => {
                    if let Some(owned) = self.owned.remove(&r) {
                        owned.release();
                    }
                }
            }
            self.table[r as usize] = Entry::Free;
            self.free.push(r);
            self.releases += 1;
        }
        if self.trace {
            eprintln!("ffi: released {references:?}");
        }
    }

    /// How many references have been released, all told.
    pub fn releases(&self) -> usize {
        self.releases
    }

    /// How many references are held: handed out and not released (the
    /// undefined value and the global included).
    pub fn held(&self) -> usize {
        self.table.len() - self.free.len()
    }

    /// `count` zeroed values of type `t`, as a pointer to the first. The
    /// memory is not freed yet (step 4).
    fn allocate(&mut self, t: Type, count: i64) -> Result<HostValue, HostError> {
        let (size, _) = size_and_align(&t).map_err(HostError::Raised)?;
        let Ok(count) = usize::try_from(count) else {
            return raised("a count cannot be negative");
        };
        // SAFETY: calloc of a positive size.
        let p = unsafe { calloc(count.max(1), size.max(1)) };
        if p.is_null() {
            return raised("out of memory");
        }
        self.allocations.insert(
            p as usize,
            Allocation {
                pointers: 0,
                owned: Owned::default(),
            },
        );
        Ok(HostValue::Ref(self.intern_pointer(
            p as usize,
            t,
            Some(p as usize),
        )))
    }

    /// A type named by its encoding, its structures' layouts filled in.
    fn type_named(&mut self, encoding: &str) -> Result<Type, HostError> {
        let Some(t) = parse_type(encoding) else {
            return raised(format!("cannot read the type {encoding}"));
        };
        self.resolve(&t)
    }

    fn resolve(&mut self, t: &Type) -> Result<Type, HostError> {
        match self.bridge.resolve(t) {
            Ok(t) => Ok(t),
            Err(_) if self.frameworks.is_empty() => {
                self.load_defaults();
                self.bridge.resolve(t).map_err(HostError::Raised)
            }
            Err(e) => raised(e),
        }
    }

    /// An operation on an Objective-C object or class.
    fn object(&mut self, o: Id, op: HostOp, args: &[HostValue]) -> Result<Step, HostError> {
        let call = |p: Result<Box<Pending>, HostError>| p.map(Step::call);
        let done = match op {
            HostOp::Call => {
                let name = key_str(args, 0)?;
                if self.defined.contains(&(o as usize))
                    && let Some(done) = self.define(o, name, &args[1..])
                {
                    return done.map(Step::Done);
                }
                return call(self.send(o, name, &args[1..], false));
            }
            HostOp::Get => return call(self.send(o, key_str(args, 0)?, &[], false)),
            HostOp::Set => {
                let name = key(args, 0)?;
                let mut chars = name.chars();
                let Some(first) = chars.next() else {
                    return raised("a property needs a name");
                };
                let setter = format!("set{}{}:", first.to_ascii_uppercase(), chars.as_str());
                let Some(value) = args.get(1) else {
                    return raised("a property needs a value to be set to");
                };
                let mut p = self.send(o, &setter, core::slice::from_ref(value), false)?;
                p.then = Then::Ignore;
                return Ok(Step::call(p));
            }
            HostOp::Has => {
                let sel = selector(&key(args, 0)?)?;
                // SAFETY: a live object and a registered selector.
                let responds = unsafe { class_respondsToSelector(object_getClass(o), sel) };
                Ok(HostValue::Bool(responds))
            }
            HostOp::New => {
                // SAFETY: a live object.
                if !unsafe { class_isMetaClass(object_getClass(o)) } {
                    return raised(format!("{} is not a class", class_name(o)));
                }
                if !args.is_empty() {
                    return raised(
                        "an Objective-C class is made with new and no arguments; send an initializer instead",
                    );
                }
                return call(self.send(o, "new", &[], false));
            }
            HostOp::InstanceOf => {
                let class = self.object_of(args.first())?;
                Ok(HostValue::Bool(self.is_kind_of(o, class)))
            }
            HostOp::Bytes => {
                // SAFETY: a NUL-terminated name.
                let data = unsafe { objc_getClass(c"NSData".as_ptr()) };
                if !self.is_kind_of(o, data) {
                    return raised(format!("{} holds no bytes", class_name(o)));
                }
                // SAFETY: `bytes` and `length` of an NSData, whose bytes
                // are copied before anything else runs.
                let bytes = unsafe {
                    let bytes: unsafe extern "C" fn(Id, Sel) -> *const u8 = msg_send();
                    let length: unsafe extern "C" fn(Id, Sel) -> usize = msg_send();
                    let n = length(o, sel_registerName(c"length".as_ptr()));
                    let p = bytes(o, sel_registerName(c"bytes".as_ptr()));
                    if n == 0 || p.is_null() {
                        Vec::new()
                    } else {
                        core::slice::from_raw_parts(p, n).to_vec()
                    }
                };
                Ok(HostValue::Bytes(bytes))
            }
            HostOp::Delete | HostOp::Apply => raised(format!(
                "{op:?} is not defined on Objective-C objects ({})",
                class_name(o)
            )),
        };
        done.map(Step::Done)
    }

    /// A new class, `name`, subclass of `superclass`, which Newspeak
    /// defines: its methods are closures (design, section 5). It can be
    /// sent `addMethod:implementation:`, `addMethod:implementation:types:`,
    /// `addProtocol:` and `register`; it is instantiated once registered.
    fn subclass(&mut self, superclass: Id, name: &str) -> Result<HostValue, HostError> {
        // SAFETY: a live object.
        if !unsafe { class_isMetaClass(object_getClass(superclass)) } {
            return raised(format!("{} is not a class", class_name(superclass)));
        }
        let c = c_string(name, "a class name")?;
        if self.defined_names.contains(name) {
            return raised(format!("a class named {name} exists"));
        }
        // SAFETY: a class and a NUL-terminated name.
        let class = unsafe { objc_allocateClassPair(superclass, c.as_ptr(), 0) };
        if class.is_null() {
            return raised(format!("a class named {name} exists"));
        }
        self.defined.insert(class as usize);
        self.defined_names.insert(name.into());
        Ok(HostValue::Ref(self.intern(class)))
    }

    /// The operations on a class Newspeak defines; `None` for any other
    /// message, which is sent to the class.
    fn define(
        &mut self,
        class: Id,
        name: &str,
        args: &[HostValue],
    ) -> Option<Result<HostValue, HostError>> {
        Some(match name {
            "addMethod:implementation:" => self.add_method(class, args, None),
            "addMethod:implementation:types:" => match args.get(2) {
                Some(HostValue::String(types)) => {
                    let types = types.clone();
                    self.add_method(class, args, Some(&types))
                }
                _ => raised("types: is a type encoding"),
            },
            "addProtocol:" => (|| {
                let protocol = key(args, 0)?;
                let c = c_string(&protocol, "a protocol name")?;
                // SAFETY: a NUL-terminated name.
                let p = unsafe { objc_getProtocol(c.as_ptr()) };
                if p.is_null() {
                    return raised(format!("no protocol {protocol} is loaded"));
                }
                // SAFETY: a class and a protocol.
                unsafe { class_addProtocol(class, p) };
                Ok(HostValue::Null)
            })(),
            "register" => {
                if self.registered.insert(class as usize) {
                    // SAFETY: a class made by objc_allocateClassPair, once.
                    unsafe { objc_registerClassPair(class) };
                }
                Ok(HostValue::Null)
            }
            _ => return None,
        })
    }

    /// Gives `class` the method `args[0]`, whose implementation is the
    /// closure `args[1]` (an expat), of the type encoding `types`, or else
    /// of the superclass's method or a protocol's of that name.
    fn add_method(
        &mut self,
        class: Id,
        args: &[HostValue],
        types: Option<&str>,
    ) -> Result<HostValue, HostError> {
        let name = key(args, 0)?;
        if name == "dealloc" {
            // Deallocation runs inside the host's own bookkeeping.
            return raised("dealloc cannot be defined in Newspeak");
        }
        let Some(HostValue::Expat(expat)) = args.get(1) else {
            return raised("an implementation is a closure");
        };
        let sel = selector(&name)?;
        let types = match types {
            Some(t) => t.to_string(),
            None => match method_types(class, sel) {
                Some(t) => t,
                None => {
                    return raised(format!(
                        "the types of {name} are not known: give them (addMethod:implementation:types:)"
                    ));
                }
            },
        };
        let Some((result, params)) = parse_method(&types) else {
            return raised(format!("cannot read the types {types}"));
        };
        if params.len() < 2 || params.len() != name.matches(':').count() + 2 {
            return raised(format!("{types} are not the types of {name}"));
        }
        let (code, _) = self.closure(*expat, &name, &result, &params, Callee::Method)?;
        let c_types = c_string(&types, "types")?;
        // SAFETY: a class, a selector, an IMP of the types given; the
        // runtime copies the types.
        unsafe { class_replaceMethod(class, sel, code, c_types.as_ptr()) };
        // A method may now answer differently typed: work it out again.
        self.sends.clear();
        Ok(HostValue::Null)
    }

    /// A libffi closure of the signature `result` and `params` (`self` and
    /// `_cmd`, or the block, included) that runs expat `expat`: the code
    /// address, and the Imp behind it. A block's are freed with the block
    /// ([`dispose_block`]); a method's and a callback's never.
    fn closure(
        &mut self,
        expat: u32,
        what: &str,
        result: &Type,
        params: &[Type],
        callee: Callee,
    ) -> Result<(*const c_void, *mut Imp), HostError> {
        let result = self.resolve(result)?;
        let params = params
            .iter()
            .map(|t| self.resolve(t))
            .collect::<Result<Vec<_>, _>>()?;
        let rtype = self.ffi.of(&result, true).map_err(HostError::Raised)?;
        let ffi_types = params
            .iter()
            .map(|t| self.ffi.of(t, false))
            .collect::<Result<Vec<_>, _>>()
            .map_err(HostError::Raised)?;
        let imp = Box::leak(Box::new(Imp {
            closure: core::ptr::null_mut(),
            expat,
            selector: what.into(),
            result,
            params,
            callee,
            thread: std::thread::current().id(),
            cif: ffi_cif {
                abi: 0,
                nargs: 0,
                arg_types: core::ptr::null_mut(),
                rtype: core::ptr::null_mut(),
                bytes: 0,
                flags: 0,
                nfixedargs: 0,
            },
            types: ffi_types,
        }));
        // SAFETY: the Imp is freed only after its closure, so its cif and
        // types outlive the closure.
        let code = unsafe {
            if ffi_prep_cif(
                &mut imp.cif,
                FFI_DEFAULT_ABI,
                imp.types.len() as u32,
                rtype,
                imp.types.as_mut_ptr(),
            ) != FFI_OK
            {
                drop(Box::from_raw(imp as *mut Imp));
                return raised(format!("libffi cannot describe {what}"));
            }
            let user = imp as *mut Imp as *mut c_void;
            eastasia_closure(&mut imp.cif, imp_entry, user, &mut imp.closure)
        };
        if code.is_null() {
            // SAFETY: made above, and no closure refers to it.
            drop(unsafe { Box::from_raw(imp as *mut Imp) });
            return raised("libffi cannot make a closure");
        }
        CALLERS.lock().expect("not poisoned").made(expat);
        Ok((code, imp))
    }

    /// A closure as an Objective-C block of the signature `encoding`
    /// (result first, then the parameters after the block itself): a heap
    /// block, which the table holds while the VM has its Alien and
    /// Objective-C holds for as long as it likes. When the last of them
    /// lets go, the block, its libffi closure and its Imp are freed
    /// ([`dispose_block`]), and once no block of its expat is left the VM
    /// is told the expat is dropped ([`dropped_expats`]; expat lifetime
    /// design, sections 4 and 7).
    fn block(&mut self, expat: u32, encoding: &str) -> Result<HostValue, HostError> {
        let Some((result, mut params)) = parse_method(encoding) else {
            return raised(format!("cannot read the signature {encoding}"));
        };
        params.insert(0, Type::Block);
        let signature: String = core::iter::once(&result)
            .chain(&params)
            .map(Type::encoding)
            .collect();
        // One descriptor for all the blocks of a signature, never freed.
        let descriptor = match self.descriptors.get(&signature) {
            Some(&d) => d,
            None => {
                let d = Box::leak(Box::new(BlockDescriptor {
                    reserved: 0,
                    size: size_of::<BlockLiteral>(),
                    copy: copy_block,
                    dispose: dispose_block,
                    signature: CString::new(signature.clone()).expect("no NUL").into_raw(),
                })) as *const BlockDescriptor as usize;
                self.descriptors.insert(signature, d);
                d
            }
        };
        // SAFETY: the runtime's class of stack blocks.
        let isa = unsafe { dlsym(RTLD_DEFAULT, c"_NSConcreteStackBlock".as_ptr()) };
        if isa.is_null() {
            return raised("the blocks runtime is not loaded");
        }
        let (invoke, imp) = self.closure(expat, "a block", &result, &params, Callee::Block)?;
        let literal = BlockLiteral {
            isa,
            flags: BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE,
            reserved: 0,
            invoke,
            descriptor: descriptor as *const BlockDescriptor,
            imp,
        };
        // SAFETY: a stack block of clang's layout, which the runtime copies
        // to the heap, counted once. The table then holds it (intern
        // retains), so the count made here is given back.
        let r = unsafe {
            let block = _Block_copy(&literal as *const BlockLiteral as *const c_void);
            let r = self.intern(block as Id);
            _Block_release(block);
            r
        };
        Ok(HostValue::Ref(r))
    }

    /// A closure as a C function of the signature `encoding` (result
    /// first), to pass where a function pointer is wanted; it can be
    /// called from Newspeak too.
    fn callback(&mut self, expat: u32, encoding: &str) -> Result<HostValue, HostError> {
        let Some(signature) = Signature::parse(encoding) else {
            return raised(format!("cannot read the signature {encoding}"));
        };
        let (code, _) = self.closure(
            expat,
            "a callback",
            &signature.result,
            &signature.params,
            Callee::Function,
        )?;
        let r = self.slot(Entry::Function {
            name: format!("a callback ({encoding})"),
            address: code as usize,
            signature,
        });
        Ok(HostValue::Ref(r))
    }

    /// An operation on a pointer: `Get`/`Set` read and write the value at
    /// an index; `cast:` answers the same address as a pointer to another
    /// type.
    fn pointer(
        &mut self,
        address: usize,
        pointee: &Type,
        owner: Option<usize>,
        op: HostOp,
        args: &[HostValue],
    ) -> Result<HostValue, HostError> {
        let element =
            |host: &mut Self, i: Option<&HostValue>| -> Result<(Type, *mut u8), HostError> {
                let i = index(i)?;
                if matches!(pointee, Type::Void | Type::Unknown) {
                    return raised(format!(
                        "a pointer to {pointee} cannot be read or written; cast: it first"
                    ));
                }
                let t = host.resolve(pointee)?;
                let (size, _) = size_and_align(&t).map_err(HostError::Raised)?;
                let at = (address as isize).wrapping_add((i as isize).wrapping_mul(size as isize));
                Ok((t, at as *mut u8))
            };
        match op {
            HostOp::Get => {
                let (t, p) = element(self, args.first())?;
                // SAFETY: the program vouches that the pointer and index
                // reach a `t`; as in C, nothing checks it.
                unsafe { self.read(&t, p, false, false) }
            }
            HostOp::Set => {
                let (t, p) = element(self, args.first())?;
                let Some(v) = args.get(1) else {
                    return raised("a value to write is needed");
                };
                let mut keep = Keep::default();
                // SAFETY: as for Get.
                unsafe { self.write(&t, v, p, &mut keep) }?;
                match owner.and_then(|a| self.allocations.get_mut(&a)) {
                    Some(a) => keep.give(&mut a.owned),
                    None => keep.leak(),
                }
                Ok(HostValue::Null)
            }
            HostOp::Call => match key(args, 0)?.as_str() {
                "cast:" => {
                    let t = parse_type(&key(args, 1)?)
                        .ok_or_else(|| HostError::Raised("cannot read the type".into()))?;
                    Ok(HostValue::Ref(self.intern_pointer(address, t, owner)))
                }
                "description" => Ok(HostValue::String(format!(
                    "a pointer to {pointee} at {address:#x}"
                ))),
                // Bytes in bulk, whatever the pointee: the offset and the
                // count are in bytes.
                "bytesFrom:count:" => {
                    let at = byte_address(address, args.get(1))?;
                    let Ok(count) = usize::try_from(index(args.get(2))?) else {
                        return raised("a count cannot be negative");
                    };
                    if count == 0 {
                        return Ok(HostValue::Bytes(Vec::new()));
                    }
                    // SAFETY: the program vouches that `count` bytes can be
                    // read there; as in C, nothing checks it.
                    Ok(HostValue::Bytes(unsafe {
                        core::slice::from_raw_parts(at, count).to_vec()
                    }))
                }
                "putBytes:at:" => {
                    let Some(HostValue::Bytes(bytes)) = args.get(1) else {
                        return raised("putBytes:at: needs a ByteArray");
                    };
                    let at = byte_address(address, args.get(2))?;
                    // SAFETY: the program vouches that the bytes fit there;
                    // the copy the host was given overlaps nothing.
                    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
                    Ok(HostValue::Null)
                }
                other => raised(format!("a pointer does not understand {other}")),
            },
            HostOp::Bytes => {
                raised("a pointer does not know how many bytes it reaches; send bytesFrom:count:")
            }
            HostOp::Has | HostOp::InstanceOf => Ok(HostValue::Bool(false)),
            HostOp::Delete | HostOp::Apply | HostOp::New => {
                raised(format!("{op:?} is not defined on a pointer"))
            }
        }
    }

    /// The fields of the structure tagged `tag`: their names (indices when
    /// no declaration names them), and from the type, their types.
    fn field_names(&mut self, tag: &str, count: usize) -> Vec<String> {
        self.load_defaults();
        match self.bridge.field_names(tag) {
            Some(names) if names.len() == count => names.to_vec(),
            _ => (0..count).map(|i| i.to_string()).collect(),
        }
    }

    /// Which field of a structure of type `t` a key names, by name or index:
    /// its type and offset.
    fn field(&mut self, t: &Type, key: Option<&HostValue>) -> Result<(Type, usize), HostError> {
        let Type::Struct(tag, fields) = t else {
            unreachable!("a structure's type")
        };
        let (offsets, _, _) = offsets(fields).map_err(HostError::Raised)?;
        let names = self.field_names(tag, fields.len());
        let i = match key {
            Some(HostValue::String(s)) => match names.iter().position(|n| n == s) {
                Some(i) => i,
                None => s
                    .parse::<usize>()
                    .ok()
                    .filter(|i| *i < fields.len())
                    .ok_or_else(|| HostError::Raised(format!("{tag} has no field {s}")))?,
            },
            other => {
                let i = index(other)?;
                usize::try_from(i)
                    .ok()
                    .filter(|i| *i < fields.len())
                    .ok_or_else(|| HostError::Raised(format!("{tag} has no field {i}")))?
            }
        };
        Ok((fields[i].clone(), offsets[i]))
    }

    /// An operation on a structure value: `Get`/`Set` read and write a
    /// field. A field that is itself a structure is read as a copy.
    fn structure(
        &mut self,
        r: u32,
        op: HostOp,
        args: &[HostValue],
    ) -> Result<HostValue, HostError> {
        let Some(Entry::Structure { t, bytes }) = self.table.get(r as usize).cloned() else {
            unreachable!("a structure")
        };
        let base = bytes.as_ptr() as *const u8;
        match op {
            HostOp::Get => {
                let (ft, offset) = self.field(&t, args.first())?;
                // SAFETY: the field lies inside the copy.
                unsafe { self.read(&ft, base.add(offset), false, false) }
            }
            HostOp::Set => {
                let (ft, offset) = self.field(&t, args.first())?;
                let Some(v) = args.get(1) else {
                    return raised("a value to set the field to is needed");
                };
                let mut bytes = bytes;
                let mut keep = Keep::default();
                // SAFETY: the field lies inside the bytes.
                unsafe {
                    self.write(
                        &ft,
                        v,
                        (bytes.as_mut_ptr() as *mut u8).add(offset),
                        &mut keep,
                    )
                }?;
                keep.give(self.owned.entry(r).or_default());
                self.table[r as usize] = Entry::Structure { t, bytes };
                Ok(HostValue::Null)
            }
            HostOp::Has => Ok(HostValue::Bool(self.field(&t, args.first()).is_ok())),
            HostOp::InstanceOf => {
                let same = match args.first() {
                    Some(HostValue::Ref(c)) => match self.table.get(*c as usize) {
                        Some(Entry::StructType(Type::Struct(tag, _))) => {
                            matches!(&t, Type::Struct(mine, _) if mine == tag)
                        }
                        _ => false,
                    },
                    _ => false,
                };
                Ok(HostValue::Bool(same))
            }
            HostOp::Call => match key(args, 0)?.as_str() {
                // SAFETY: the bytes hold a `t`.
                "description" => Ok(HostValue::String(unsafe { self.describe(&t, base) })),
                other => raised(format!("a structure does not understand {other}")),
            },
            HostOp::Delete | HostOp::Apply | HostOp::New | HostOp::Bytes => {
                raised(format!("{op:?} is not defined on a structure"))
            }
        }
    }

    /// An operation on a structure type: `New` makes a structure, from its
    /// fields' values, or from its fields' fields' values, flattened in
    /// order (a `CGRect` from x, y, width and height); with no values,
    /// zeroed.
    fn struct_type(
        &mut self,
        t: &Type,
        op: HostOp,
        args: &[HostValue],
    ) -> Result<HostValue, HostError> {
        let Type::Struct(tag, fields) = t else {
            unreachable!("a structure type")
        };
        match op {
            HostOp::New => {
                let (size, _) = size_and_align(t).map_err(HostError::Raised)?;
                let mut bytes = vec![0u64; size.div_ceil(8)].into_boxed_slice();
                let base = bytes.as_mut_ptr() as *mut u8;
                let mut leaves = Vec::new();
                leaves_of(t, 0, &mut leaves).map_err(HostError::Raised)?;
                let (offsets, _, _) = offsets(fields).map_err(HostError::Raised)?;
                let places: Vec<(Type, usize)> = if args.is_empty() {
                    vec![]
                } else if args.len() == leaves.len() {
                    leaves
                } else if args.len() == fields.len() {
                    fields.iter().cloned().zip(offsets).collect()
                } else {
                    return raised(format!(
                        "{tag} is made from {} fields, or {} values in order, not {}",
                        fields.len(),
                        leaves.len(),
                        args.len()
                    ));
                };
                let mut keep = Keep::default();
                for (i, ((ft, offset), v)) in places.iter().zip(args).enumerate() {
                    // SAFETY: each place lies inside the bytes.
                    unsafe { self.write(ft, v, base.add(*offset), &mut keep) }
                        .map_err(about(format!("value {} of {tag}", i + 1)))?;
                }
                let r = self.slot(Entry::Structure {
                    t: t.clone(),
                    bytes,
                });
                keep.give(self.owned.entry(r).or_default());
                Ok(HostValue::Ref(r))
            }
            HostOp::Has => {
                let names = self.field_names(tag, fields.len());
                Ok(HostValue::Bool(
                    matches!(args.first(), Some(HostValue::String(s)) if names.contains(s)),
                ))
            }
            HostOp::Call => match key(args, 0)?.as_str() {
                "description" => Ok(HostValue::String(format!("the structure type {tag}"))),
                other => raised(format!("a structure type does not understand {other}")),
            },
            HostOp::InstanceOf => Ok(HostValue::Bool(false)),
            _ => raised(format!("{op:?} is not defined on a structure type")),
        }
    }

    /// An operation on a C function: `Apply` calls it.
    fn function(
        &mut self,
        reference: u32,
        name: &str,
        address: usize,
        signature: &Signature,
        op: HostOp,
        args: &[HostValue],
    ) -> Result<Step, HostError> {
        let done = match op {
            HostOp::Apply => {
                if signature.variadic {
                    return raised(format!(
                        "{name} takes variable arguments, which cannot be passed yet"
                    ));
                }
                if signature.params.len() != args.len() {
                    return raised(format!(
                        "{name} takes {} arguments, not {}",
                        signature.params.len(),
                        args.len()
                    ));
                }
                let plan = match self.function_plans.get(&reference) {
                    Some(p) => p.clone(),
                    None => {
                        // SAFETY: a function's address, of the signature
                        // declared.
                        let f: unsafe extern "C" fn() = unsafe { core::mem::transmute(address) };
                        let p =
                            Rc::new(self.plan(name, f, &signature.result, &signature.params, 0)?);
                        self.function_plans.insert(reference, p.clone());
                        p
                    }
                };
                return self
                    .start(plan, &[], args, None, Then::Function)
                    .map(Step::call);
            }
            HostOp::Call => match key(args, 0)?.as_str() {
                "description" => Ok(HostValue::String(format!("the C function {name}"))),
                other => raised(format!("a C function does not understand {other}")),
            },
            HostOp::Has | HostOp::InstanceOf => Ok(HostValue::Bool(false)),
            _ => raised(format!("{op:?} is not defined on a C function ({name})")),
        };
        done.map(Step::Done)
    }

    /// The Objective-C object an argument refers to.
    fn object_of(&self, v: Option<&HostValue>) -> Result<Id, HostError> {
        match v {
            Some(HostValue::Ref(r)) => match self.table.get(*r as usize) {
                Some(Entry::Object(o)) => Ok(*o),
                Some(Entry::Free) => Err(HostError::Dead),
                Some(_) => raised("not an Objective-C object"),
                None => Err(HostError::Dead),
            },
            _ => raised("an Objective-C object is needed"),
        }
    }

    /// The reference of `o`, made (and `o` retained) if it has none.
    fn intern(&mut self, o: Id) -> u32 {
        if let Some(&r) = self.references.get(&(o as usize)) {
            return r;
        }
        // SAFETY: a live object.
        unsafe { objc_retain(o) };
        let r = self.slot(Entry::Object(o));
        self.references.insert(o as usize, r);
        r
    }

    /// The reference of the pointer to a `pointee` at `address`.
    fn intern_pointer(&mut self, address: usize, pointee: Type, owner: Option<usize>) -> u32 {
        let key = (address, pointee.encoding());
        if let Some(&r) = self.pointers.get(&key) {
            return r;
        }
        if let Some(a) = owner.and_then(|a| self.allocations.get_mut(&a)) {
            a.pointers += 1;
        }
        let r = self.slot(Entry::Pointer {
            address,
            pointee,
            owner,
        });
        self.pointers.insert(key, r);
        r
    }

    /// Whether `o` is an NSString, asked once per class.
    fn is_string(&mut self, o: Id) -> bool {
        // SAFETY: a live object.
        let class = unsafe { object_getClass(o) } as usize;
        if let Some(&answer) = self.string_classes.get(&class) {
            return answer;
        }
        let answer = self.is_kind_of(o, self.ns_string);
        self.string_classes.insert(class, answer);
        answer
    }

    fn is_kind_of(&self, o: Id, class: Id) -> bool {
        // SAFETY: `isKindOfClass:` is (Id, Sel, Class) -> BOOL on every object.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel, Id) -> bool = msg_send();
            f(o, sel_registerName(c"isKindOfClass:".as_ptr()), class)
        }
    }

    /// A new NSData with a copy of `bytes`, owned by the caller.
    fn new_ns_data(&self, bytes: &[u8]) -> Id {
        // SAFETY: alloc then initWithBytes:length:, which copies.
        unsafe {
            let alloc: unsafe extern "C" fn(Id, Sel) -> Id = msg_send();
            let init: unsafe extern "C" fn(Id, Sel, *const u8, usize) -> Id = msg_send();
            let a = alloc(
                objc_getClass(c"NSData".as_ptr()),
                sel_registerName(c"alloc".as_ptr()),
            );
            init(
                a,
                sel_registerName(c"initWithBytes:length:".as_ptr()),
                bytes.as_ptr(),
                bytes.len(),
            )
        }
    }

    /// A new NSString with `s`'s characters, owned by the caller.
    fn new_ns_string(&self, s: &str) -> Id {
        // SAFETY: alloc then initWithBytes:length:encoding: (4 is UTF-8).
        unsafe {
            let alloc: unsafe extern "C" fn(Id, Sel) -> Id = msg_send();
            let init: unsafe extern "C" fn(Id, Sel, *const u8, usize, usize) -> Id = msg_send();
            let a = alloc(self.ns_string, sel_registerName(c"alloc".as_ptr()));
            init(
                a,
                sel_registerName(c"initWithBytes:length:encoding:".as_ptr()),
                s.as_ptr(),
                s.len(),
                4,
            )
        }
    }

    /// The characters of the NSString `o`.
    fn string_of(&self, o: Id) -> String {
        // SAFETY: `UTF8String` is (Id, Sel) -> const char * on an NSString.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel) -> *const c_char = msg_send();
            let p = f(o, sel_registerName(c"UTF8String".as_ptr()));
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    /// Prepares the send of the message `name` to `o` with `args`, by the
    /// signature the runtime gives, which is worked out once per class and
    /// selector (step 6). With `raw`, an object result is never turned into
    /// a String.
    fn send(
        &mut self,
        o: Id,
        name: &str,
        args: &[HostValue],
        raw: bool,
    ) -> Result<Box<Pending>, HostError> {
        if name == "setActivationPolicy:" {
            POLICY_CHOSEN.set(true);
        }
        // SAFETY: a live object.
        let class = unsafe { object_getClass(o) } as usize;
        let cached = self
            .sends
            .get(name)
            .and_then(|s| s.by_class.get(&class).map(|p| (s.sel, s.family, p.clone())));
        let (sel, family, plan) = match cached {
            Some(c) => c,
            None => self.send_plan(o, class, name, args.len())?,
        };
        if plan.params.len() != args.len() {
            return raised(format!(
                "{name} takes {} arguments, not {}",
                plan.params.len(),
                args.len()
            ));
        }
        // An initializer consumes its receiver; the table keeps its own.
        let consumed = (family == Family::Init).then_some(o);
        self.start(
            plan,
            &[o, sel as *mut c_void],
            args,
            consumed,
            Then::Send { raw, family },
        )
    }

    /// Works out how to send `name` to an instance of `class` (`o`), and
    /// keeps it.
    fn send_plan(
        &mut self,
        o: Id,
        class: usize,
        name: &str,
        arity: usize,
    ) -> Result<(Sel, Family, Rc<CallPlan>), HostError> {
        let sel = selector(name)?;
        let colons = name.bytes().filter(|&c| c == b':').count();
        if colons != arity {
            return raised(format!("{name} takes {colons} arguments, not {arity}"));
        }
        // SAFETY: a live object and a registered selector.
        let method = unsafe { class_getInstanceMethod(object_getClass(o), sel) };
        if method.is_null() {
            return raised(format!("{} does not understand {name}", class_name(o)));
        }
        // SAFETY: the runtime answers a C string for a method.
        let encoding = unsafe { CStr::from_ptr(method_getTypeEncoding(method)) }.to_string_lossy();
        let Some((result, params)) = parse_method(&encoding) else {
            return raised(format!("cannot read the signature of {name}: {encoding}"));
        };
        if params.len() != colons + 2 {
            return raised(format!(
                "the signature of {name} ({encoding}) does not have {colons} arguments"
            ));
        }
        let plan = Rc::new(self.plan(name, objc_msgSend, &result, &params[2..], 2)?);
        let family = family(name);
        self.sends
            .entry(name.to_string())
            .or_insert_with(|| SelectorPlans {
                sel,
                family,
                by_class: HashMap::new(),
            })
            .by_class
            .insert(class, plan.clone());
        Ok((sel, family, plan))
    }

    /// How to call `f`: `fixed` pointers first (a send's receiver and
    /// selector), then `params`; the result `result`. Their layouts are
    /// resolved, and libffi's description made, once.
    fn plan(
        &mut self,
        what: &str,
        f: unsafe extern "C" fn(),
        result: &Type,
        params: &[Type],
        fixed: usize,
    ) -> Result<CallPlan, HostError> {
        let result = self
            .resolve(result)
            .map_err(about(format!("the result of {what}")))?;
        let rtype = self
            .ffi
            .of(&result, true)
            .map_err(|e| HostError::Raised(format!("the result of {what}: {e}")))?;
        let mut types: Vec<*mut ffi_type> = (0..fixed).map(|_| &raw mut ffi_type_pointer).collect();
        let mut resolved = Vec::with_capacity(params.len());
        let mut words = Vec::with_capacity(params.len());
        for (i, t) in params.iter().enumerate() {
            let t = self
                .resolve(t)
                .map_err(about(format!("argument {} of {what}", i + 1)))?;
            types.push(
                self.ffi
                    .of(&t, false)
                    .map_err(|e| HostError::Raised(format!("argument {} of {what}: {e}", i + 1)))?,
            );
            let (size, _) = size_and_align(&t).map_err(HostError::Raised)?;
            words.push(size.div_ceil(8).max(1));
            resolved.push(t);
        }
        let answer_words = match result {
            Type::Void => 1,
            ref t => size_and_align(t).map_err(HostError::Raised)?.0.div_ceil(8),
        } + 1;
        let out_objects = resolved
            .iter()
            .any(|t| matches!(t, Type::Pointer(p) if **p == Type::Object));
        let mut plan = CallPlan {
            what: what.into(),
            f,
            result,
            params: resolved,
            words,
            fixed,
            types,
            cif: Box::new(ffi_cif {
                abi: 0,
                nargs: 0,
                arg_types: core::ptr::null_mut(),
                rtype: core::ptr::null_mut(),
                bytes: 0,
                flags: 0,
                nfixedargs: 0,
            }),
            answer_words,
            out_objects,
        };
        // SAFETY: the cif and the types live in the plan, which is never
        // changed after.
        let status = unsafe {
            ffi_prep_cif(
                &mut *plan.cif,
                FFI_DEFAULT_ABI,
                plan.types.len() as u32,
                rtype,
                plan.types.as_mut_ptr(),
            )
        };
        if status != FFI_OK {
            return raised(format!("libffi cannot call {what}"));
        }
        Ok(plan)
    }

    /// Prepares a call by `plan`: its fixed pointers, then `args`
    /// marshalled. `consumed`, if any, is retained just before the call,
    /// which takes it over. The call itself is made apart
    /// ([`Pending::call`]), with no borrow of the host held, since it may
    /// call back into Newspeak, which may operate on the host;
    /// [`ObjcHost::finish`] then makes the result.
    fn start(
        &mut self,
        plan: Rc<CallPlan>,
        fixed: &[*mut c_void],
        args: &[HostValue],
        consumed: Option<Id>,
        then: Then,
    ) -> Result<Box<Pending>, HostError> {
        // A pending call made before and finished, whose buffers are reused:
        // allocation was most of a call's cost.
        let mut p = self.spare.pop().unwrap_or_else(|| {
            Box::new(Pending {
                plan: None,
                buffer: Vec::new(),
                values: Vec::new(),
                keep: Keep::default(),
                answer: Vec::new(),
                consumed: None,
                args: Vec::new(),
                then: Then::Ignore,
            })
        });
        let total: usize = fixed.len() + plan.words.iter().sum::<usize>();
        p.buffer.clear();
        p.buffer.resize(total, 0);
        p.values.clear();
        p.answer.clear();
        p.answer.resize(plan.answer_words, 0);
        for (i, f) in fixed.iter().enumerate() {
            p.buffer[i] = *f as u64;
        }
        let base = p.buffer.as_mut_ptr();
        for i in 0..fixed.len() {
            // SAFETY: inside the buffer, which is not resized.
            p.values.push(unsafe { base.add(i) } as *mut c_void);
        }
        let mut at = fixed.len();
        for (i, (t, v)) in plan.params.iter().zip(args).enumerate() {
            // SAFETY: inside the buffer, with room for a `t`.
            let slot = unsafe { base.add(at) };
            if let Err(e) = unsafe { self.write(t, v, slot as *mut u8, &mut p.keep) } {
                p.keep.release();
                self.spare.push(p);
                return Err(about(format!("argument {} of {}", i + 1, plan.what))(e));
            }
            p.values.push(slot as *mut c_void);
            at += plan.words[i];
        }
        if plan.out_objects {
            p.args.extend_from_slice(args);
        }
        p.plan = Some(plan);
        p.consumed = consumed;
        p.then = then;
        Ok(p)
    }

    /// The result of a call made: the host exception it raised, or its
    /// result, made as `then` says.
    fn finish(
        &mut self,
        mut p: Box<Pending>,
        error: Option<String>,
    ) -> Result<HostValue, HostError> {
        p.keep.release();
        let plan = p.plan.take().expect("a plan");
        let result = match error {
            Some(text) => raised(text),
            None => {
                if plan.out_objects {
                    self.keep_out_objects(&plan.params, &p.args);
                }
                let a = p.answer.as_ptr() as *const u8;
                // SAFETY: libffi wrote a value of the result's type at the
                // start of the buffer (small integers widened, which on
                // little-endian leaves the narrow value at the start).
                unsafe {
                    match p.then {
                        Then::Ignore => Ok(HostValue::Null),
                        Then::Send { raw, family } => {
                            if matches!(plan.result, Type::Object | Type::Class) {
                                let r = *(a as *const Id);
                                let owned = family != Family::None;
                                Ok(self.object_result(r, raw || family == Family::Alloc, owned))
                            } else {
                                self.read(&plan.result, a, raw, false)
                            }
                        }
                        Then::Function => self.read(&plan.result, a, false, false),
                    }
                }
            }
        };
        p.args.clear();
        p.consumed = None;
        if self.spare.len() < 16 {
            self.spare.push(p);
        }
        result
    }

    /// Runs `step` to its result here, with the host borrowed throughout:
    /// a callback during the call finds no host to call back into, and
    /// fails.
    fn complete(&mut self, step: Result<Step, HostError>) -> Result<HostValue, HostError> {
        match step? {
            Step::Done(v) => Ok(v),
            Step::Call(mut p) => {
                let error = p.call();
                self.finish(p, error)
            }
        }
    }

    /// An object a callee writes through an out parameter (`NSError **`)
    /// is autoreleased, and would die when the operation's pool is popped:
    /// it is retained now, for as long as the allocation it was written
    /// into lives (for ever, if it was not written into one).
    fn keep_out_objects(&mut self, params: &[Type], args: &[HostValue]) {
        for (t, v) in params.iter().zip(args) {
            let (Type::Pointer(pointee), HostValue::Ref(r)) = (t, v) else {
                continue;
            };
            if !matches!(**pointee, Type::Object) {
                continue;
            }
            if let Some(Entry::Pointer { address, owner, .. }) = self.table.get(*r as usize) {
                let owner = *owner;
                // SAFETY: the callee was given room for one object there.
                let o = unsafe { (*address as *const Id).read() };
                if !o.is_null() {
                    // SAFETY: a live object, autoreleased in this pool.
                    unsafe { objc_retain(o) };
                    if let Some(a) = owner.and_then(|a| self.allocations.get_mut(&a)) {
                        a.owned.objects.push(o);
                    }
                }
            }
        }
    }

    /// An object answered by a send: nil, a String (an NSString, unless
    /// `keep`), or an Alien. `owned`: the send gave the caller ownership.
    fn object_result(&mut self, o: Id, keep: bool, owned: bool) -> HostValue {
        if o.is_null() {
            return HostValue::Null;
        }
        let value = if !keep && self.is_string(o) {
            HostValue::String(self.string_of(o))
        } else {
            HostValue::Ref(self.intern(o))
        };
        if owned {
            // SAFETY: the send handed over one reference; the table took its own.
            unsafe { objc_release(o) };
        }
        value
    }

    /// The value of the (resolved) type `t` at `p`. With `raw`, an object
    /// is never turned into a String; `owned`, the caller owns it.
    ///
    /// # Safety
    /// `p` points to a `t`.
    unsafe fn read(
        &mut self,
        t: &Type,
        p: *const u8,
        raw: bool,
        owned: bool,
    ) -> Result<HostValue, HostError> {
        // SAFETY: the caller vouches for `p`; reads are unaligned, since a
        // pointer's element need not be aligned.
        unsafe {
            Ok(match t {
                Type::Void => HostValue::Null,
                Type::Bool => HostValue::Bool(*p != 0),
                Type::Char => HostValue::Number(f64::from(*(p as *const i8))),
                Type::UChar => HostValue::Number(f64::from(*p)),
                Type::Short => HostValue::Number(f64::from((p as *const i16).read_unaligned())),
                Type::UShort => HostValue::Number(f64::from((p as *const u16).read_unaligned())),
                Type::Int | Type::Long => {
                    HostValue::Number(f64::from((p as *const i32).read_unaligned()))
                }
                Type::UInt | Type::ULong => {
                    HostValue::Number(f64::from((p as *const u32).read_unaligned()))
                }
                Type::LongLong => integral(i128::from((p as *const i64).read_unaligned())),
                Type::ULongLong => integral(i128::from((p as *const u64).read_unaligned())),
                Type::Float => HostValue::Number(f64::from((p as *const f32).read_unaligned())),
                Type::Double => HostValue::Number((p as *const f64).read_unaligned()),
                Type::Object | Type::Class | Type::Block => {
                    let o = (p as *const Id).read_unaligned();
                    self.object_result(o, raw || *t != Type::Object, owned)
                }
                Type::Selector => {
                    let s = (p as *const Sel).read_unaligned();
                    if s.is_null() {
                        HostValue::Null
                    } else {
                        HostValue::String(
                            CStr::from_ptr(sel_getName(s))
                                .to_string_lossy()
                                .into_owned(),
                        )
                    }
                }
                Type::CString => {
                    let s = (p as *const *const c_char).read_unaligned();
                    if s.is_null() {
                        HostValue::Null
                    } else {
                        HostValue::String(CStr::from_ptr(s).to_string_lossy().into_owned())
                    }
                }
                Type::Pointer(pointee) => {
                    let address = (p as *const usize).read_unaligned();
                    if address == 0 {
                        HostValue::Null
                    } else {
                        HostValue::Ref(self.intern_pointer(address, (**pointee).clone(), None))
                    }
                }
                Type::Struct(..) => {
                    let (size, _) = size_and_align(t).map_err(HostError::Raised)?;
                    let mut bytes = vec![0u64; size.div_ceil(8)].into_boxed_slice();
                    core::ptr::copy_nonoverlapping(p, bytes.as_mut_ptr() as *mut u8, size);
                    HostValue::Ref(self.slot(Entry::Structure {
                        t: t.clone(),
                        bytes,
                    }))
                }
                other => return raised(format!("cannot read a {other} yet")),
            })
        }
    }

    /// Writes `v` at `p` as a (resolved) `t`. What must outlive the write
    /// (a C string, an NSString made from a String) goes in `keep`.
    ///
    /// # Safety
    /// `p` has room for a `t`.
    unsafe fn write(
        &mut self,
        t: &Type,
        v: &HostValue,
        p: *mut u8,
        keep: &mut Keep,
    ) -> Result<(), HostError> {
        // SAFETY: the caller vouches for `p`.
        unsafe {
            match t {
                Type::Bool => *p = u8::from(integer(v, 0, 1)? != 0),
                Type::Char => *p = integer(v, i8::MIN.into(), i8::MAX.into())? as i8 as u8,
                Type::UChar => *p = integer(v, 0, u8::MAX.into())? as u8,
                Type::Short => {
                    (p as *mut i16)
                        .write_unaligned(integer(v, i16::MIN.into(), i16::MAX.into())? as i16)
                }
                Type::UShort => {
                    (p as *mut u16).write_unaligned(integer(v, 0, u16::MAX.into())? as u16)
                }
                Type::Int | Type::Long => {
                    (p as *mut i32)
                        .write_unaligned(integer(v, i32::MIN.into(), i32::MAX.into())? as i32)
                }
                Type::UInt | Type::ULong => {
                    (p as *mut u32).write_unaligned(integer(v, 0, u32::MAX.into())? as u32)
                }
                Type::LongLong => {
                    (p as *mut i64)
                        .write_unaligned(integer(v, i64::MIN.into(), i64::MAX.into())? as i64)
                }
                Type::ULongLong => {
                    (p as *mut u64).write_unaligned(integer(v, 0, u64::MAX.into())? as u64)
                }
                Type::Float => (p as *mut f32).write_unaligned(float(v)? as f32),
                Type::Double => (p as *mut f64).write_unaligned(float(v)?),
                Type::Object | Type::Class | Type::Block => {
                    let o: Id = match v {
                        HostValue::Null => core::ptr::null_mut(),
                        // Not nil: undefined is a name that is not defined,
                        // and nil where an object is needed can stop the
                        // process in a framework (CFEqual(NULL) halts).
                        HostValue::Undefined => return raised(UNDEFINED_ARGUMENT),
                        HostValue::Ref(r) => match self.table.get(*r as usize) {
                            Some(Entry::Object(o)) => *o,
                            // A CoreFoundation object, by its pointer.
                            Some(Entry::Pointer { address, .. }) => *address as Id,
                            Some(Entry::Free) => return Err(HostError::Dead),
                            Some(_) => return raised("cannot pass this host object as an object"),
                            None => return Err(HostError::Dead),
                        },
                        HostValue::String(s) if *t == Type::Object => {
                            let o = self.new_ns_string(s);
                            keep.objects.push(o);
                            o
                        }
                        // A ByteArray, as a new NSData with a copy of it.
                        HostValue::Bytes(b) if *t == Type::Object => {
                            let o = self.new_ns_data(b);
                            keep.objects.push(o);
                            o
                        }
                        HostValue::Expat(_) => {
                            return raised(
                                "a closure is passed as a block made with block:signature:",
                            );
                        }
                        _ => return raised(format!("cannot pass {v:?} as an object")),
                    };
                    (p as *mut Id).write_unaligned(o);
                }
                Type::Selector => {
                    let s = match v {
                        HostValue::Null => core::ptr::null(),
                        HostValue::String(s) => selector(s)?,
                        _ => return raised("a selector is passed as a String"),
                    };
                    (p as *mut Sel).write_unaligned(s);
                }
                Type::CString => {
                    let s = match v {
                        HostValue::Null => core::ptr::null(),
                        HostValue::String(s) => {
                            let c = c_string(s, "a C string")?;
                            let s = c.as_ptr();
                            keep.strings.push(c);
                            s
                        }
                        _ => return raised("a C string is passed as a String"),
                    };
                    (p as *mut *const c_char).write_unaligned(s);
                }
                Type::Pointer(pointee) => {
                    let address: usize = match v {
                        HostValue::Null => 0,
                        HostValue::Undefined => return raised(UNDEFINED_ARGUMENT),
                        HostValue::Ref(r) => match self.table.get(*r as usize) {
                            Some(Entry::Pointer { address, .. }) => *address,
                            Some(Entry::Object(o)) => *o as usize,
                            Some(Entry::Function { address, .. }) => *address,
                            // A pointer to the table's copy.
                            Some(Entry::Structure { bytes, .. }) => bytes.as_ptr() as usize,
                            Some(Entry::Free) => return Err(HostError::Dead),
                            Some(_) => return raised("cannot pass this host object as a pointer"),
                            None => return Err(HostError::Dead),
                        },
                        HostValue::String(s)
                            if matches!(**pointee, Type::Char | Type::UChar | Type::Void) =>
                        {
                            let c = c_string(s, "a C string")?;
                            let s = c.as_ptr() as usize;
                            keep.strings.push(c);
                            s
                        }
                        HostValue::Expat(_) => {
                            return raised(
                                "a closure is passed as a function made with callback:signature:",
                            );
                        }
                        _ => return raised(format!("cannot pass {v:?} as a pointer to {pointee}")),
                    };
                    (p as *mut usize).write_unaligned(address);
                }
                Type::Struct(tag, _) => {
                    let (size, _) = size_and_align(t).map_err(HostError::Raised)?;
                    let bytes = match v {
                        HostValue::Ref(r) => match self.table.get(*r as usize) {
                            Some(Entry::Structure {
                                t: Type::Struct(theirs, _),
                                bytes,
                            }) if theirs == tag => bytes.as_ptr() as *const u8,
                            Some(Entry::Structure {
                                t: Type::Struct(theirs, _),
                                ..
                            }) => return raised(format!("a {tag} is needed, not a {theirs}")),
                            _ => return raised(format!("a {tag} is needed")),
                        },
                        _ => return raised(format!("a {tag} is needed, not {v:?}")),
                    };
                    core::ptr::copy_nonoverlapping(bytes, p, size);
                }
                other => return raised(format!("cannot pass a {other} yet")),
            }
        }
        Ok(())
    }

    /// A description of the (resolved) `t` at `p`, for printing.
    ///
    /// # Safety
    /// `p` points to a `t`.
    unsafe fn describe(&mut self, t: &Type, p: *const u8) -> String {
        match t {
            Type::Struct(tag, fields) => {
                let Ok((offsets, _, _)) = offsets(fields) else {
                    return tag.clone();
                };
                let names = self.field_names(tag, fields.len());
                let parts: Vec<String> = fields
                    .iter()
                    .zip(offsets)
                    .zip(names)
                    // SAFETY: each field lies inside the structure.
                    .map(|((f, o), n)| format!("{n}: {}", unsafe { self.describe(f, p.add(o)) }))
                    .collect();
                format!("{tag} {{{}}}", parts.join(", "))
            }
            Type::Object | Type::Class | Type::Block => {
                // SAFETY: an object pointer.
                let o = unsafe { (p as *const Id).read_unaligned() };
                if o.is_null() {
                    "nil".into()
                } else {
                    format!("a {} at {o:p}", class_name(o))
                }
            }
            Type::Pointer(_) | Type::CString | Type::Selector => {
                // SAFETY: a pointer.
                let a = unsafe { (p as *const usize).read_unaligned() };
                format!("{a:#x}")
            }
            Type::Array(..) => "an array".into(),
            // SAFETY: a scalar, which reading neither interns nor converts.
            _ => match unsafe { self.read(t, p, true, false) } {
                Ok(HostValue::Number(x)) => format!("{x}"),
                Ok(HostValue::Integer(n)) => format!("{n}"),
                Ok(HostValue::Bool(b)) => format!("{b}"),
                _ => "?".into(),
            },
        }
    }
}

/// The scalar places in a (resolved) structure, flattened in order:
/// their types and offsets.
fn leaves_of(t: &Type, at: usize, out: &mut Vec<(Type, usize)>) -> Result<(), String> {
    match t {
        Type::Struct(_, fields) => {
            let (offsets, _, _) = offsets(fields)?;
            for (f, o) in fields.iter().zip(offsets) {
                leaves_of(f, at + o, out)?;
            }
        }
        Type::Array(n, e) => {
            let (size, _) = size_and_align(e)?;
            for i in 0..*n {
                leaves_of(e, at + i * size, out)?;
            }
        }
        other => out.push((other.clone(), at)),
    }
    Ok(())
}

/// The address of the symbol `name`, in `library` (a path) or in any
/// loaded image.
fn symbol(name: &str, library: Option<&str>) -> Result<usize, HostError> {
    let handle = match library {
        None => RTLD_DEFAULT,
        Some(path) => {
            let c = c_string(path, "a path")?;
            // SAFETY: a NUL-terminated path.
            let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
            if h.is_null() {
                return raised(format!("cannot load {path}: {}", last_dl_error()));
            }
            h
        }
    };
    let c = c_string(name, "a name")?;
    // SAFETY: a handle and a NUL-terminated name.
    let address = unsafe { dlsym(handle, c.as_ptr()) };
    if address.is_null() {
        return raised(format!("no symbol {name} is loaded"));
    }
    Ok(address as usize)
}

/// What must live until a call returns, and be released after it.
#[derive(Default)]
struct Keep {
    strings: Vec<CString>,
    objects: Vec<Id>,
}

impl Keep {
    fn release(&mut self) {
        for o in self.objects.drain(..) {
            // SAFETY: objects made for the call, owned by it.
            unsafe { objc_release(o) };
        }
        self.strings.clear();
    }

    /// Hands what was made to the memory it was written into, to be freed
    /// with it.
    fn give(&mut self, owned: &mut Owned) {
        owned.objects.append(&mut self.objects);
        owned.strings.append(&mut self.strings);
    }

    /// Hands what was made to the caller of a method Newspeak defined: an
    /// object it answers is autoreleased, as a method's result is.
    fn autorelease(&mut self) {
        for o in self.objects.drain(..) {
            // SAFETY: an object made for the result, owned by it.
            unsafe { objc_autorelease(o) };
        }
        self.leak();
    }

    /// Leaves what was made alive: it was written to memory that outlives
    /// the operation (a structure's field, a pointer's element). Step 4
    /// will account for it.
    fn leak(&mut self) {
        self.objects.clear();
        for s in self.strings.drain(..) {
            let _ = s.into_raw();
        }
    }
}

/// An operation's progress: done, or a foreign call to make.
enum Step {
    Done(HostValue),
    Call(Box<Pending>),
}

impl Step {
    fn call(p: Box<Pending>) -> Step {
        Step::Call(p)
    }
}

/// How a call's result is made.
enum Then {
    /// A message's: an object is a String (an NSString, unless `raw`) or an
    /// Alien, owned as the method family says.
    Send { raw: bool, family: Family },
    /// A C function's.
    Function,
    /// None: nil (a property set).
    Ignore,
}

/// A foreign call, prepared: everything it reads lives here, so it can be
/// made with no borrow of the host held.
struct Pending {
    /// None while it is spare.
    plan: Option<Rc<CallPlan>>,
    // The values point into it.
    #[allow(dead_code)]
    buffer: Vec<u64>,
    values: Vec<*mut c_void>,
    keep: Keep,
    answer: Vec<u64>,
    consumed: Option<Id>,
    /// The arguments, when the call may answer objects through them.
    args: Vec<HostValue>,
    then: Then,
}

/// What does not change from one call of a function, or one send of a
/// selector to instances of a class, to the next (step 6).
struct CallPlan {
    what: String,
    f: unsafe extern "C" fn(),
    /// The result's and the marshalled parameters' types, their layouts
    /// resolved, and each parameter's words.
    result: Type,
    params: Vec<Type>,
    words: Vec<usize>,
    /// How many pointers come first (a send's receiver and selector).
    #[allow(dead_code)]
    fixed: usize,
    // The cif points into it.
    types: Vec<*mut ffi_type>,
    cif: Box<ffi_cif>,
    answer_words: usize,
    /// Whether a parameter is a pointer to an object (an out parameter).
    out_objects: bool,
}

/// What a global name was found to be: a class, or a value that does not
/// change (a function or a structure type, which are never released, an
/// enum, a string constant).
enum Global {
    Class(Id),
    Value(HostValue),
}

/// A selector's plans, one per class sent it.
struct SelectorPlans {
    sel: Sel,
    family: Family,
    by_class: HashMap<usize, Rc<CallPlan>>,
}

impl Pending {
    /// Makes the call; the description of the Objective-C exception it
    /// raised, if it did.
    fn call(&mut self) -> Option<String> {
        let plan = self.plan.clone().expect("a plan");
        if let Some(o) = self.consumed {
            // SAFETY: a live object.
            unsafe { objc_retain(o) };
        }
        // SAFETY: the cif describes the function's signature, the values
        // match it, and the answer buffer is larger than the result.
        let error = unsafe {
            eastasia_ffi_call(
                &*plan.cif as *const ffi_cif as *mut ffi_cif,
                plan.f,
                self.answer.as_mut_ptr() as *mut c_void,
                self.values.as_mut_ptr(),
            )
        };
        if error.is_null() {
            return None;
        }
        // SAFETY: strdup'ed by try.m.
        let text = unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned();
        unsafe { free(error as *mut c_void) };
        Some(text)
    }
}

/// A method Newspeak defined: the closure that implements it, and its
/// signature (`self` and `_cmd` included), for the libffi closure that is
/// its IMP.
struct Imp {
    /// The libffi closure whose user data this is, to free it by.
    closure: *mut c_void,
    expat: u32,
    selector: String,
    result: Type,
    params: Vec<Type>,
    callee: Callee,
    /// The thread that runs the VM: a call from another is refused.
    thread: std::thread::ThreadId,
    cif: ffi_cif,
    types: Vec<*mut ffi_type>,
}

/// What a closure is called as, which says which of its arguments the
/// Newspeak closure gets.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Callee {
    /// A method: `self`, then the arguments after `_cmd`.
    Method,
    /// A block: the arguments after the block.
    Block,
    /// A C function: all its arguments.
    Function,
}

/// The layout of a block (clang's block ABI).
#[repr(C)]
struct BlockLiteral {
    isa: *mut c_void,
    flags: i32,
    reserved: i32,
    invoke: *const c_void,
    descriptor: *const BlockDescriptor,
    /// What a block made here captures: the Imp behind `invoke`.
    imp: *mut Imp,
}

/// A block's descriptor, with the helpers the runtime calls when it
/// copies a stack block to the heap and when it frees the copy.
#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
    copy: unsafe extern "C" fn(*mut BlockLiteral, *const BlockLiteral),
    dispose: unsafe extern "C" fn(*mut BlockLiteral),
    signature: *const c_char,
}

const BLOCK_HAS_COPY_DISPOSE: i32 = 1 << 25;
const BLOCK_HAS_SIGNATURE: i32 = 1 << 30;

/// How many blocks made here have been freed, on whatever thread.
static BLOCKS_DISPOSED: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// How many blocks made from closures have been freed, all told.
pub fn blocks_disposed() -> usize {
    BLOCKS_DISPOSED.load(core::sync::atomic::Ordering::Relaxed)
}

/// What can still call each expat, and the expats nothing can call any
/// more (expat lifetime design, section 4): the VM frees those and gives
/// their numbers out again. A block is freed on whatever thread lets go
/// of it last, so this is shared and locked.
struct Callers {
    /// How many closures made here (blocks, methods, C callbacks) run
    /// each expat. A method's and a callback's are never freed, so an
    /// expat that has one is never dropped.
    live: std::collections::BTreeMap<u32, usize>,
    /// The expats whose last caller was freed, not yet told to the VM.
    dropped: std::collections::BTreeSet<u32>,
}

impl Callers {
    /// A closure was made for `expat`. If the expat was about to be
    /// reported as dropped (the VM had not been told yet, so the number
    /// still names the same object), it no longer is.
    fn made(&mut self, expat: u32) {
        *self.live.entry(expat).or_insert(0) += 1;
        self.dropped.remove(&expat);
    }

    /// A block of `expat` was freed.
    fn freed(&mut self, expat: u32) {
        if let Some(n) = self.live.get_mut(&expat) {
            *n -= 1;
            if *n == 0 {
                self.live.remove(&expat);
                self.dropped.insert(expat);
            }
        }
    }
}

static CALLERS: std::sync::Mutex<Callers> = std::sync::Mutex::new(Callers {
    live: std::collections::BTreeMap::new(),
    dropped: std::collections::BTreeSet::new(),
});

/// The expats that nothing made here can call any more, each reported
/// once (`Host::dropped_expats`): the VM frees them and may give their
/// numbers out again.
pub fn dropped_expats() -> Vec<u32> {
    let mut callers = CALLERS.lock().expect("not poisoned");
    core::mem::take(&mut callers.dropped).into_iter().collect()
}

/// The copy to the heap moved the Imp's pointer with the rest; nothing
/// more to do.
unsafe extern "C" fn copy_block(_to: *mut BlockLiteral, _from: *const BlockLiteral) {}

/// The runtime frees a block made here, which nothing holds any more, so
/// it is not running: its libffi closure and its Imp go with it. This may
/// be on any thread, so it touches nothing of the host's.
unsafe extern "C" fn dispose_block(block: *mut BlockLiteral) {
    // SAFETY: a block made by `ObjcHost::block`, disposed of once; its Imp
    // was leaked there and its closure made by eastasia_closure.
    unsafe {
        let imp = Box::from_raw((*block).imp);
        eastasia_closure_free(imp.closure);
        if std::env::var_os("EASTASIA_FFI_TRACE").is_some() {
            eprintln!("ffi: a block of expat {} freed", imp.expat);
        }
        CALLERS.lock().expect("not poisoned").freed(imp.expat);
    }
    BLOCKS_DISPOSED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}

/// The type encoding of the method `sel` that `class` inherits, or that
/// one of its protocols declares.
fn method_types(class: Id, sel: Sel) -> Option<String> {
    // SAFETY: runtime queries on a live class; the protocol list is freed.
    unsafe {
        let superclass = class_getSuperclass(class);
        if !superclass.is_null() {
            let m = class_getInstanceMethod(superclass, sel);
            if !m.is_null() {
                return Some(
                    CStr::from_ptr(method_getTypeEncoding(m))
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
        let mut count = 0u32;
        let list = class_copyProtocolList(class, &mut count);
        let mut found = None;
        for i in 0..count as usize {
            for required in [true, false] {
                let d = protocol_getMethodDescription(*list.add(i), sel, required, true);
                if found.is_none() && !d.types.is_null() {
                    found = Some(CStr::from_ptr(d.types).to_string_lossy().into_owned());
                }
            }
        }
        if !list.is_null() {
            free(list as *mut c_void);
        }
        found
    }
}

type MakeHost = fn() -> Box<dyn Host>;
type IdleHandler = Box<dyn FnMut(u32, &[HostValue]) -> Result<HostValue, HostError>>;

thread_local! {
    /// The host of the thread-wide entry ([`host_operation`]), borrowed
    /// only while an operation is prepared or finished, never across a
    /// foreign call.
    static STATE: RefCell<Option<ObjcHost>> = const { RefCell::new(None) };
    /// The VM's callback interface for each host operation now running,
    /// innermost last: a method Newspeak defined, called during one,
    /// re-enters the VM through it (a sub-step of the turn).
    static CALLBACKS: RefCell<Vec<*mut (dyn HostCallbacks + 'static)>> =
        const { RefCell::new(Vec::new()) };
    /// Makes the host a callback during an operation runs with.
    static NESTED: Cell<Option<MakeHost>> = const { Cell::new(None) };
    /// Calls the VM while it is idle (no operation running): a method
    /// Newspeak defined, called from the run loop, starts a turn.
    static IDLE: RefCell<Option<IdleHandler>> = const { RefCell::new(None) };
}

/// Sets how the host a callback runs with is made: callbacks during an
/// operation may operate on the host themselves, so they get a host of
/// their own, which reaches the same state ([`host_operation`]).
pub fn set_nested_host(make: MakeHost) {
    NESTED.set(Some(make));
}

/// Sets how a method Newspeak defined is run when the run loop calls it
/// while the VM is idle: as an idle callback of its expat
/// ([`eastasia_core::Vm::callback`], recorded or not).
pub fn set_idle_handler(handler: IdleHandler) {
    IDLE.set(Some(handler));
}

/// A host operation on the thread's host (made on first use), which, unlike
/// [`ObjcHost::operation`], lets the foreign call call back into Newspeak:
/// through `callbacks`, for methods Newspeak defined.
pub fn host_operation(
    op: HostOp,
    receiver: u32,
    args: &[HostValue],
    callbacks: &mut dyn HostCallbacks,
) -> Result<HostValue, HostError> {
    let with = |f: &mut dyn FnMut(&mut ObjcHost) -> Result<HostValue, HostError>| {
        STATE.with_borrow_mut(|s| f(s.get_or_insert_with(ObjcHost::new)))
    };
    // SAFETY: pushes and pops are paired.
    let pool = unsafe { objc_autoreleasePoolPush() };
    let mut step = None;
    let mut trace = false;
    let early = with(&mut |h| {
        trace = h.trace;
        match h.dispatch(op, receiver, args) {
            Ok(Step::Done(v)) => Ok(v),
            Ok(Step::Call(p)) => {
                step = Some(p);
                Ok(HostValue::Null)
            }
            Err(e) => Err(e),
        }
    });
    let result = match step {
        None => early,
        Some(mut p) => {
            let callbacks: *mut (dyn HostCallbacks + '_) = callbacks;
            // SAFETY: only the lifetime is erased; the pointer is popped
            // right after the call, before `callbacks` goes out of scope.
            let callbacks: *mut (dyn HostCallbacks + 'static) =
                unsafe { core::mem::transmute(callbacks) };
            CALLBACKS.with_borrow_mut(|c| c.push(callbacks));
            let error = p.call();
            CALLBACKS.with_borrow_mut(|c| c.pop());
            let mut p = Some(p);
            let mut error = Some(error);
            with(&mut |h| h.finish(p.take().expect("once"), error.take().expect("once")))
        }
    };
    // SAFETY: the pool pushed above.
    unsafe { objc_autoreleasePoolPop(pool) };
    if trace {
        eprintln!("ffi: {op:?} {receiver} {args:?} -> {result:?}");
    }
    result
}

thread_local! {
    static POLICY_CHOSEN: Cell<bool> = const { Cell::new(false) };
}

/// Whether the program sent `setActivationPolicy:` (to anything): then the
/// host leaves the policy to it (FFI design, section 11.3).
pub fn activation_policy_chosen() -> bool {
    POLICY_CHOSEN.get()
}

/// Frees what the VM released ([`ObjcHost::released`]) in the thread's
/// host.
pub fn released(references: &[u32]) {
    STATE.with(|s| match s.try_borrow_mut() {
        Ok(mut s) => {
            if let Some(h) = s.as_mut() {
                h.released(references);
            }
        }
        // Never while an operation is being prepared or finished, which run
        // no Newspeak; if it were, the references would stay held.
        Err(_) => eprintln!("eastasia: references released while the host was busy"),
    });
}

/// The thread's host's counts: references released all told, and held.
pub fn reference_counts() -> (usize, usize) {
    STATE.with_borrow(|s| s.as_ref().map_or((0, 2), |h| (h.releases(), h.held())))
}

/// Runs expat `expat`: through the innermost running operation's
/// callbacks, or, with none running, as an idle callback.
fn call_expat(expat: u32, args: &[HostValue]) -> Result<HostValue, HostError> {
    if let Some(callbacks) = CALLBACKS.with_borrow(|c| c.last().copied()) {
        let Some(make) = NESTED.get() else {
            return Err(HostError::Raised("no host for callbacks".into()));
        };
        let mut host = make();
        // SAFETY: the VM's callback interface for the operation running
        // further up this stack; it is popped when that operation ends.
        return unsafe { (*callbacks).callback(&mut *host, expat, args) };
    }
    let Some(mut handler) = IDLE.with_borrow_mut(Option::take) else {
        return Err(HostError::Raised("the VM is not running".into()));
    };
    let result = crate::app::entered(|| handler(expat, args));
    IDLE.with_borrow_mut(|h| {
        if h.is_none() {
            *h = Some(handler);
        }
    });
    result
}

/// The IMP of every method Newspeak defined, through its libffi closure:
/// marshals the arguments (`self`, then all but `_cmd`), runs the closure,
/// and writes its result. A failure is reported on stderr and the result
/// is zero; nothing unwinds into Objective-C.
unsafe extern "C" fn imp_entry(
    _cif: *mut ffi_cif,
    ret: *mut c_void,
    args: *mut *mut c_void,
    user: *mut c_void,
) {
    // SAFETY: `user` is the closure's Imp, which lives as long as it.
    let imp = unsafe { &*(user as *const Imp) };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: libffi passes a pointer to each argument, of the types the
        // cif was made from, and a result buffer of the result's size (at
        // least a word).
        unsafe { run_imp(imp, ret, args) }
    }));
    let failure = match outcome {
        Ok(Ok(())) => return,
        Ok(Err(e)) => format!("{e:?}"),
        Err(_) => "a panic".to_string(),
    };
    eprintln!(
        "eastasia: the Newspeak method {} failed: {failure}",
        imp.selector
    );
}

/// # Safety
/// As for [`imp_entry`].
unsafe fn run_imp(imp: &Imp, ret: *mut c_void, args: *mut *mut c_void) -> Result<(), HostError> {
    let size = match imp.result {
        Type::Void => 0,
        ref t => size_and_align(t).map_err(HostError::Raised)?.0.max(8),
    };
    // SAFETY: the result buffer has room for the result, widened to a word.
    unsafe { core::ptr::write_bytes(ret as *mut u8, 0, size) };
    let state = |f: &mut dyn FnMut(&mut ObjcHost) -> Result<(), HostError>| {
        STATE.with(|s| match s.try_borrow_mut() {
            Ok(mut s) => match s.as_mut() {
                Some(h) => f(h),
                None => raised("no host"),
            },
            Err(_) => raised("called back while the host was busy"),
        })
    };
    if std::thread::current().id() != imp.thread {
        // SAFETY: as for this function.
        return unsafe { move_to_main(imp, args) };
    }
    let mut values = Vec::with_capacity(imp.params.len());
    state(&mut |h| {
        // SAFETY: each argument is a pointer to a value of its parameter's
        // type; a method's first is `self`.
        unsafe {
            let first = match imp.callee {
                Callee::Method => {
                    let receiver = (*(*args as *const Id)).cast::<c_void>();
                    values.push(HostValue::Ref(h.intern(receiver)));
                    2
                }
                Callee::Block => 1,
                Callee::Function => 0,
            };
            for (i, t) in imp.params.iter().enumerate().skip(first) {
                values.push(h.read(t, *args.add(i) as *const u8, false, false)?);
            }
        }
        Ok(())
    })?;
    let result = call_expat(imp.expat, &values)?;
    if imp.result == Type::Void {
        return Ok(());
    }
    state(&mut |h| {
        let mut keep = Keep::default();
        // SAFETY: the result buffer holds a value of the result's type.
        unsafe { h.write(&imp.result, &result, ret as *mut u8, &mut keep) }?;
        keep.autorelease();
        Ok(())
    })
}

/// A call of a method, block or callback Newspeak defined, made on another
/// thread than the VM's and moved to the VM's (FFI design, section 11.2):
/// its arguments as they were, objects retained and C strings copied, to be
/// marshalled there.
struct Moved {
    imp: &'static Imp,
    receiver: Option<Id>,
    values: Vec<Vec<u64>>,
    retained: Vec<Id>,
    #[allow(dead_code)]
    strings: Vec<CString>,
}

// SAFETY: what it holds is retained or owned, and read on the main thread
// only.
unsafe impl Send for Moved {}

thread_local! {
    /// Calls moved from other threads, in the order they arrived, to run
    /// when the VM is idle ([`run_moved`]).
    static MOVED: RefCell<std::collections::VecDeque<Moved>> =
        const { RefCell::new(std::collections::VecDeque::new()) };
}

/// Captures a call made on another thread and moves it to the main queue;
/// it returns at once. Only a call whose result is void can be moved: one
/// with a result would have to wait for the main thread, which may be
/// waiting for this one.
///
/// # Safety
/// As for [`imp_entry`].
unsafe fn move_to_main(imp: &Imp, args: *mut *mut c_void) -> Result<(), HostError> {
    if imp.result != Type::Void {
        return raised(
            "called on a thread that does not run the VM, with a result that thread cannot wait for",
        );
    }
    // SAFETY: Imps are never freed.
    let imp: &'static Imp = unsafe { &*(imp as *const Imp) };
    let mut moved = Moved {
        imp,
        receiver: None,
        values: Vec::new(),
        retained: Vec::new(),
        strings: Vec::new(),
    };
    // SAFETY: each argument is a pointer to a value of its parameter's
    // type; objects are retained, so that they outlive the call.
    unsafe {
        let first = match imp.callee {
            Callee::Method => {
                let receiver = *(*args as *const Id);
                objc_retain(receiver);
                moved.receiver = Some(receiver);
                2
            }
            Callee::Block => 1,
            Callee::Function => 0,
        };
        for (i, t) in imp.params.iter().enumerate().skip(first) {
            let (size, _) = size_and_align(t).map_err(HostError::Raised)?;
            let mut value = vec![0u64; size.div_ceil(8).max(1)];
            core::ptr::copy_nonoverlapping(
                *args.add(i) as *const u8,
                value.as_mut_ptr() as *mut u8,
                size,
            );
            match t {
                Type::Object | Type::Class | Type::Block => {
                    let o = value[0] as Id;
                    if !o.is_null() {
                        objc_retain(o);
                        moved.retained.push(o);
                    }
                }
                Type::CString => {
                    let p = value[0] as *const c_char;
                    if !p.is_null() {
                        let copy = CStr::from_ptr(p).to_owned();
                        value[0] = copy.as_ptr() as u64;
                        moved.strings.push(copy);
                    }
                }
                _ => {}
            }
            moved.values.push(value);
        }
        let context = Box::into_raw(Box::new(moved));
        dispatch_async_f(
            &raw const _dispatch_main_q as *mut c_void,
            context as *mut c_void,
            arrived,
        );
    }
    Ok(())
}

/// On the main thread: a moved call arrived. It waits for the VM to be
/// idle.
extern "C" fn arrived(context: *mut c_void) {
    // SAFETY: made by move_to_main, once.
    let moved = unsafe { Box::from_raw(context as *mut Moved) };
    MOVED.with_borrow_mut(|q| q.push_back(*moved));
    crate::app::wake();
}

/// Runs the calls moved from other threads, as idle callbacks; the run
/// loop does so when the VM is idle (`app`).
pub(crate) fn run_moved() {
    while let Some(moved) = MOVED.with_borrow_mut(|q| q.pop_front()) {
        let mut values = Vec::with_capacity(moved.values.len() + 1);
        let marshalled = STATE.with(|s| match s.try_borrow_mut() {
            Ok(mut s) => match s.as_mut() {
                Some(h) => {
                    if let Some(r) = moved.receiver {
                        values.push(HostValue::Ref(h.intern(r)));
                    }
                    let first = moved.imp.params.len() - moved.values.len();
                    for (t, v) in moved.imp.params[first..].iter().zip(&moved.values) {
                        // SAFETY: the bytes of a value of type `t`.
                        values.push(unsafe { h.read(t, v.as_ptr() as *const u8, false, false) }?);
                    }
                    Ok(())
                }
                None => raised("no host"),
            },
            Err(_) => raised("the host was busy"),
        });
        for o in moved.receiver.iter().chain(&moved.retained) {
            // SAFETY: retained by move_to_main; the table keeps its own.
            unsafe { objc_release(*o) };
        }
        let outcome = marshalled.and_then(|()| call_expat(moved.imp.expat, &values));
        if let Err(e) = outcome {
            eprintln!(
                "eastasia: the Newspeak {} called from another thread failed: {e:?}",
                moved.imp.selector
            );
        }
    }
}

/// The key of a host operation: a String, borrowed.
fn key_str(args: &[HostValue], i: usize) -> Result<&str, HostError> {
    match args.get(i) {
        Some(HostValue::String(s)) => Ok(s),
        _ => raised("the key must be a String"),
    }
}

/// The key of a host operation: a String.
fn key(args: &[HostValue], i: usize) -> Result<String, HostError> {
    match args.get(i) {
        Some(HostValue::String(s)) => Ok(s.clone()),
        _ => raised("the key must be a String"),
    }
}

/// The address `offset` bytes from `address`; a null pointer is refused.
fn byte_address(address: usize, offset: Option<&HostValue>) -> Result<*mut u8, HostError> {
    if address == 0 {
        return raised("a null pointer reaches no bytes");
    }
    Ok((address as isize).wrapping_add(index(offset)? as isize) as *mut u8)
}

/// An index or count: an integer, or a String of digits.
fn index(v: Option<&HostValue>) -> Result<i64, HostError> {
    match v {
        Some(HostValue::String(s)) => s
            .parse::<i64>()
            .or_else(|_| raised(format!("{s} is not an index"))),
        Some(v) => Ok(integer(v, i64::MIN.into(), i64::MAX.into())? as i64),
        None => raised("an index is needed"),
    }
}

/// An integral number in `[min, max]` (Booleans are 0 and 1).
fn integer(v: &HostValue, min: i128, max: i128) -> Result<i128, HostError> {
    let n = match v {
        HostValue::Bool(b) => i128::from(*b),
        HostValue::Number(x) if x.is_finite() && x.trunc() == *x => *x as i128,
        HostValue::Integer(n) => i128::from(*n),
        _ => return raised(format!("an integer is needed, not {v:?}")),
    };
    if n < min || n > max {
        return raised(format!("{n} is out of range"));
    }
    Ok(n)
}

/// An integral result: a Number within 2^53, an Integer beyond it, and a
/// Number (rounded) beyond 64 bits signed, which only an unsigned 64-bit
/// result above 2^63 reaches.
fn integral(n: i128) -> HostValue {
    if n.abs() <= 1 << 53 {
        HostValue::Number(n as f64)
    } else {
        i64::try_from(n).map_or(HostValue::Number(n as f64), HostValue::Integer)
    }
}

fn float(v: &HostValue) -> Result<f64, HostError> {
    match v {
        HostValue::Number(x) => Ok(*x),
        HostValue::Integer(n) => Ok(*n as f64),
        _ => raised(format!("a number is needed, not {v:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eastasia_core::host::HOST_GLOBAL;

    fn s(text: &str) -> HostValue {
        HostValue::String(text.into())
    }

    fn reference(v: HostValue) -> u32 {
        match v {
            HostValue::Ref(r) => r,
            other => panic!("not a reference: {other:?}"),
        }
    }

    fn class(h: &mut ObjcHost, name: &str) -> u32 {
        reference(h.operation(HostOp::Get, HOST_GLOBAL, &[s(name)]).unwrap())
    }

    #[test]
    fn method_families_follow_arc() {
        assert_eq!(family("alloc"), Family::Alloc);
        assert_eq!(family("allocWithZone:"), Family::Alloc);
        assert_eq!(family("init"), Family::Init);
        assert_eq!(family("initWithFrame:"), Family::Init);
        assert_eq!(family("initialize"), Family::None);
        assert_eq!(family("new"), Family::Owned);
        assert_eq!(family("newsletter"), Family::None);
        assert_eq!(family("copy"), Family::Owned);
        assert_eq!(family("mutableCopyWithZone:"), Family::Owned);
        assert_eq!(family("_copyThing"), Family::Owned);
        assert_eq!(family("count"), Family::None);
    }

    #[test]
    fn classes_by_name_and_class_methods() {
        let mut h = ObjcHost::new();
        let info = class(&mut h, "NSProcessInfo");
        let process = reference(h.operation(HostOp::Get, info, &[s("processInfo")]).unwrap());
        let name = h
            .operation(HostOp::Get, process, &[s("processName")])
            .unwrap();
        assert!(matches!(name, HostValue::String(n) if !n.is_empty()));
        assert_eq!(
            h.operation(HostOp::Get, HOST_GLOBAL, &[s("NoSuchClassAnywhere")]),
            Ok(HostValue::Undefined)
        );
        assert_eq!(
            h.operation(HostOp::Has, HOST_GLOBAL, &[s("objc_msgSend")]),
            Ok(HostValue::Bool(true))
        );
        assert_eq!(
            h.operation(HostOp::Has, HOST_GLOBAL, &[s("NoSuchClassAnywhere")]),
            Ok(HostValue::Bool(false))
        );
    }

    #[test]
    fn a_mutable_array_holds_strings_and_numbers_cross() {
        let mut h = ObjcHost::new();
        let a_class = class(&mut h, "NSMutableArray");
        let a = reference(h.operation(HostOp::New, a_class, &[]).unwrap());
        assert_eq!(
            h.operation(HostOp::Call, a, &[s("addObject:"), s("héllo")]),
            Ok(HostValue::Null)
        );
        assert_eq!(
            h.operation(HostOp::Get, a, &[s("count")]),
            Ok(HostValue::Number(1.0))
        );
        assert_eq!(
            h.operation(
                HostOp::Call,
                a,
                &[s("objectAtIndex:"), HostValue::Number(0.0)]
            ),
            Ok(s("héllo"))
        );
        // The opt-out: the same element as an object.
        let raw = h
            .operation(
                HostOp::Call,
                HOST_GLOBAL,
                &[
                    s("rawSend"),
                    HostValue::Ref(a),
                    s("objectAtIndex:"),
                    HostValue::Number(0.0),
                ],
            )
            .unwrap();
        let string = reference(raw);
        assert_eq!(
            h.operation(HostOp::Get, string, &[s("length")]),
            Ok(HostValue::Number(5.0))
        );
    }

    #[test]
    fn an_object_keeps_one_reference() {
        let mut h = ObjcHost::new();
        let info = class(&mut h, "NSProcessInfo");
        let a = h.operation(HostOp::Get, info, &[s("processInfo")]).unwrap();
        let b = h.operation(HostOp::Get, info, &[s("processInfo")]).unwrap();
        assert_eq!(a, b);
        assert_eq!(class(&mut h, "NSProcessInfo"), info);
    }

    #[test]
    fn properties_membership_and_instances() {
        let mut h = ObjcHost::new();
        let d_class = class(&mut h, "NSMutableDictionary");
        let d = reference(h.operation(HostOp::New, d_class, &[]).unwrap());
        assert_eq!(
            h.operation(HostOp::Call, d, &[s("setObject:forKey:"), s("v"), s("k")]),
            Ok(HostValue::Null)
        );
        assert_eq!(
            h.operation(HostOp::Call, d, &[s("objectForKey:"), s("k")]),
            Ok(s("v"))
        );
        assert_eq!(
            h.operation(HostOp::Call, d, &[s("objectForKey:"), s("x")]),
            Ok(HostValue::Null)
        );
        assert_eq!(
            h.operation(HostOp::Has, d, &[s("count")]),
            Ok(HostValue::Bool(true))
        );
        assert_eq!(
            h.operation(HostOp::Has, d, &[s("frobnicate")]),
            Ok(HostValue::Bool(false))
        );
        let dict = class(&mut h, "NSDictionary");
        let array = class(&mut h, "NSArray");
        assert_eq!(
            h.operation(HostOp::InstanceOf, d, &[HostValue::Ref(dict)]),
            Ok(HostValue::Bool(true))
        );
        assert_eq!(
            h.operation(HostOp::InstanceOf, d, &[HostValue::Ref(array)]),
            Ok(HostValue::Bool(false))
        );
        // A property set through its setter.
        let r_class = class(&mut h, "NSMutableURLRequest");
        let r = reference(h.operation(HostOp::New, r_class, &[]).unwrap());
        assert_eq!(
            h.operation(
                HostOp::Set,
                r,
                &[s("timeoutInterval"), HostValue::Number(3.5)]
            ),
            Ok(HostValue::Null)
        );
        assert_eq!(
            h.operation(HostOp::Get, r, &[s("timeoutInterval")]),
            Ok(HostValue::Number(3.5))
        );
    }

    #[test]
    fn alloc_and_init_are_sent_apart() {
        let mut h = ObjcHost::new();
        let string_class = class(&mut h, "NSString");
        let a = reference(
            h.operation(HostOp::Get, string_class, &[s("alloc")])
                .unwrap(),
        );
        assert_eq!(
            h.operation(HostOp::Call, a, &[s("initWithString:"), s("abc")]),
            Ok(s("abc"))
        );
        let n_class = class(&mut h, "NSNumber");
        let n = reference(
            h.operation(
                HostOp::Call,
                n_class,
                &[s("numberWithDouble:"), HostValue::Number(2.5)],
            )
            .unwrap(),
        );
        assert_eq!(
            h.operation(HostOp::Get, n, &[s("doubleValue")]),
            Ok(HostValue::Number(2.5))
        );
        assert_eq!(
            h.operation(HostOp::Get, n, &[s("intValue")]),
            Ok(HostValue::Number(2.0))
        );
        assert_eq!(
            h.operation(HostOp::Get, n, &[s("boolValue")]),
            Ok(HostValue::Bool(true))
        );
    }

    #[test]
    fn integers_beyond_2_to_the_53_cross_exactly() {
        let mut h = ObjcHost::new();
        let n_class = class(&mut h, "NSNumber");
        for big in [(1i64 << 53) + 1, i64::MAX, i64::MIN, -(1i64 << 60) - 7] {
            let n = reference(
                h.operation(
                    HostOp::Call,
                    n_class,
                    &[s("numberWithLongLong:"), HostValue::Integer(big)],
                )
                .unwrap(),
            );
            assert_eq!(
                h.operation(HostOp::Get, n, &[s("longLongValue")]),
                Ok(HostValue::Integer(big))
            );
        }
        // NSNotFound, from the runtime.
        let a_class = class(&mut h, "NSArray");
        let a = reference(h.operation(HostOp::New, a_class, &[]).unwrap());
        assert_eq!(
            h.operation(HostOp::Call, a, &[s("indexOfObject:"), s("x")]),
            Ok(HostValue::Integer(i64::MAX))
        );
        // Small ones stay Numbers, as they always crossed.
        let n = reference(
            h.operation(
                HostOp::Call,
                n_class,
                &[s("numberWithLongLong:"), HostValue::Number(7.0)],
            )
            .unwrap(),
        );
        assert_eq!(
            h.operation(HostOp::Get, n, &[s("longLongValue")]),
            Ok(HostValue::Number(7.0))
        );
    }

    #[test]
    fn failures_are_host_exceptions_not_crashes() {
        let mut h = ObjcHost::new();
        let a_class = class(&mut h, "NSMutableArray");
        let a = reference(h.operation(HostOp::New, a_class, &[]).unwrap());
        // An Objective-C exception, caught.
        let e = h.operation(
            HostOp::Call,
            a,
            &[s("objectAtIndex:"), HostValue::Number(5.0)],
        );
        assert!(
            matches!(&e, Err(HostError::Raised(t)) if t.starts_with("NSRangeException")),
            "{e:?}"
        );
        // Not understood.
        let e = h.operation(HostOp::Get, a, &[s("frobnicate")]);
        assert_eq!(
            e,
            Err(HostError::Raised(
                "__NSArrayM does not understand frobnicate".into()
            ))
        );
        // Wrong arity, wrong kinds.
        assert!(h.operation(HostOp::Call, a, &[s("addObject:")]).is_err());
        assert!(
            h.operation(HostOp::Call, a, &[s("objectAtIndex:"), s("x")])
                .is_err()
        );
        assert!(
            h.operation(
                HostOp::Call,
                a,
                &[s("objectAtIndex:"), HostValue::Number(-1.0)]
            )
            .is_err()
        );
        assert_eq!(
            h.operation(HostOp::Get, 999, &[s("x")]),
            Err(HostError::Dead)
        );
        assert!(h.operation(HostOp::Get, 0, &[s("x")]).is_err());
        // The array is still usable.
        assert_eq!(
            h.operation(HostOp::Get, a, &[s("count")]),
            Ok(HostValue::Number(0.0))
        );
    }

    #[test]
    fn selectors_and_c_strings_cross_as_strings() {
        let mut h = ObjcHost::new();
        let o_class = class(&mut h, "NSObject");
        assert_eq!(
            h.operation(
                HostOp::Call,
                o_class,
                &[s("respondsToSelector:"), s("description")]
            ),
            Ok(HostValue::Bool(true))
        );
        let string_class = class(&mut h, "NSString");
        assert_eq!(
            h.operation(
                HostOp::Call,
                string_class,
                &[s("stringWithUTF8String:"), s("xyz")]
            ),
            Ok(s("xyz"))
        );
    }

    fn global(h: &mut ObjcHost, name: &str) -> HostValue {
        h.operation(HostOp::Get, HOST_GLOBAL, &[s(name)]).unwrap()
    }

    fn call(h: &mut ObjcHost, name: &str, args: &[HostValue]) -> HostValue {
        let f = reference(global(h, name));
        h.operation(HostOp::Apply, f, args).unwrap()
    }

    fn n(x: f64) -> HostValue {
        HostValue::Number(x)
    }

    #[test]
    fn structures_cross_by_value() {
        let mut h = ObjcHost::new();
        let rect_type = reference(global(&mut h, "NSRect"));
        assert_eq!(reference(global(&mut h, "CGRect")), rect_type);
        let rect = h
            .operation(HostOp::New, rect_type, &[n(1.0), n(2.0), n(3.0), n(4.0)])
            .unwrap();
        // Through a method, both ways.
        let v_class = class(&mut h, "NSValue");
        let v = reference(
            h.operation(HostOp::Call, v_class, &[s("valueWithRect:"), rect.clone()])
                .unwrap(),
        );
        let back = reference(h.operation(HostOp::Get, v, &[s("rectValue")]).unwrap());
        let size = reference(h.operation(HostOp::Get, back, &[s("size")]).unwrap());
        assert_eq!(h.operation(HostOp::Get, size, &[s("width")]), Ok(n(3.0)));
        assert_eq!(h.operation(HostOp::Get, size, &[n(1.0)]), Ok(n(4.0)));
        assert_eq!(
            h.operation(HostOp::Call, back, &[s("description")]),
            Ok(s(
                "CGRect {origin: CGPoint {x: 1, y: 2}, size: CGSize {width: 3, height: 4}}"
            ))
        );
        assert_eq!(
            h.operation(HostOp::InstanceOf, back, &[HostValue::Ref(rect_type)]),
            Ok(HostValue::Bool(true))
        );
        // A field set; a field that is a structure is a copy.
        h.operation(HostOp::Set, size, &[s("height"), n(10.0)])
            .unwrap();
        h.operation(HostOp::Set, back, &[s("size"), HostValue::Ref(size)])
            .unwrap();
        // Through C functions.
        assert_eq!(
            call(&mut h, "NSStringFromRect", &[HostValue::Ref(back)]),
            s("{{1, 2}, {3, 10}}")
        );
        let other = h
            .operation(HostOp::New, rect_type, &[n(2.0), n(0.0), n(10.0), n(10.0)])
            .unwrap();
        let meet = call(&mut h, "NSIntersectionRect", &[HostValue::Ref(back), other]);
        assert_eq!(
            call(&mut h, "NSStringFromRect", &[meet]),
            s("{{2, 2}, {2, 8}}")
        );
        // Made from its fields.
        let point_type = reference(global(&mut h, "CGPoint"));
        let size_type = reference(global(&mut h, "CGSize"));
        let p = h
            .operation(HostOp::New, point_type, &[n(5.0), n(6.0)])
            .unwrap();
        let z = h
            .operation(HostOp::New, size_type, &[n(7.0), n(8.0)])
            .unwrap();
        let r = h.operation(HostOp::New, rect_type, &[p, z]).unwrap();
        assert_eq!(
            call(&mut h, "NSStringFromRect", &[r]),
            s("{{5, 6}, {7, 8}}")
        );
        // The wrong structure, or too few values, is refused.
        let p = h
            .operation(HostOp::New, point_type, &[n(5.0), n(6.0)])
            .unwrap();
        let to_string = reference(global(&mut h, "NSStringFromRect"));
        assert!(h.operation(HostOp::Apply, to_string, &[p]).is_err());
        assert!(h.operation(HostOp::New, rect_type, &[n(1.0)]).is_err());
    }

    #[test]
    fn core_graphics_draws_into_a_bitmap() {
        let mut h = ObjcHost::new();
        h.operation(
            HostOp::Call,
            HOST_GLOBAL,
            &[s("framework:"), s("CoreGraphics")],
        )
        .unwrap();
        let srgb = global(&mut h, "kCGColorSpaceSRGB");
        let space = call(&mut h, "CGColorSpaceCreateWithName", &[srgb]);
        let alpha = global(&mut h, "kCGImageAlphaPremultipliedLast");
        assert_eq!(alpha, n(1.0));
        let context = call(
            &mut h,
            "CGBitmapContextCreate",
            &[
                HostValue::Null,
                n(4.0),
                n(4.0),
                n(8.0),
                n(16.0),
                space,
                alpha,
            ],
        );
        call(
            &mut h,
            "CGContextSetRGBFillColor",
            &[context.clone(), n(1.0), n(0.0), n(0.0), n(1.0)],
        );
        let rect_type = reference(global(&mut h, "CGRect"));
        let rect = h
            .operation(HostOp::New, rect_type, &[n(0.0), n(0.0), n(2.0), n(4.0)])
            .unwrap();
        call(
            &mut h,
            "CGContextFillRect",
            &[context.clone(), rect.clone()],
        );
        assert_eq!(call(&mut h, "CGRectGetMaxX", &[rect]), n(2.0));
        let data = reference(call(&mut h, "CGBitmapContextGetData", &[context]));
        // A void pointer is cast before it is read.
        assert!(h.operation(HostOp::Get, data, &[n(0.0)]).is_err());
        let bytes = reference(
            h.operation(HostOp::Call, data, &[s("cast:"), s("C")])
                .unwrap(),
        );
        let pixel = |h: &mut ObjcHost, i: usize| -> Vec<HostValue> {
            (0..4)
                .map(|k| {
                    h.operation(HostOp::Get, bytes, &[n((i * 4 + k) as f64)])
                        .unwrap()
                })
                .collect()
        };
        // Columns 0 and 1 are red, 2 and 3 untouched, in every row.
        for row in 0..4 {
            assert_eq!(pixel(&mut h, row * 4), [n(255.0), n(0.0), n(0.0), n(255.0)]);
            assert_eq!(
                pixel(&mut h, row * 4 + 1),
                [n(255.0), n(0.0), n(0.0), n(255.0)]
            );
            assert_eq!(pixel(&mut h, row * 4 + 3), [n(0.0), n(0.0), n(0.0), n(0.0)]);
        }
    }

    #[test]
    fn pointers_memory_and_declared_functions() {
        let mut h = ObjcHost::new();
        let cos = reference(
            h.operation(
                HostOp::Call,
                HOST_GLOBAL,
                &[
                    s("function:library:signature:"),
                    s("cos"),
                    HostValue::Null,
                    s("dd"),
                ],
            )
            .unwrap(),
        );
        assert_eq!(h.operation(HostOp::Apply, cos, &[n(0.0)]), Ok(n(1.0)));
        assert!(
            h.operation(
                HostOp::Call,
                HOST_GLOBAL,
                &[
                    s("function:library:signature:"),
                    s("noSuchFunctionAnywhere"),
                    HostValue::Null,
                    s("v")
                ],
            )
            .is_err()
        );
        // Memory, written and read, through two types.
        let ints = reference(
            h.operation(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("allocate:count:"), s("i"), n(4.0)],
            )
            .unwrap(),
        );
        h.operation(HostOp::Set, ints, &[n(2.0), n(-7.0)]).unwrap();
        assert_eq!(h.operation(HostOp::Get, ints, &[n(2.0)]), Ok(n(-7.0)));
        assert_eq!(h.operation(HostOp::Get, ints, &[n(1.0)]), Ok(n(0.0)));
        let bytes = reference(
            h.operation(HostOp::Call, ints, &[s("cast:"), s("C")])
                .unwrap(),
        );
        assert_eq!(h.operation(HostOp::Get, bytes, &[n(8.0)]), Ok(n(249.0)));
        // Bytes in bulk: into memory, out of it, and through an NSData.
        let sent = vec![0u8, 255, 7, 0, 42];
        assert_eq!(
            h.operation(
                HostOp::Call,
                bytes,
                &[s("putBytes:at:"), HostValue::Bytes(sent.clone()), n(3.0)],
            ),
            Ok(HostValue::Null)
        );
        assert_eq!(h.operation(HostOp::Get, bytes, &[n(4.0)]), Ok(n(255.0)));
        assert_eq!(
            h.operation(
                HostOp::Call,
                bytes,
                &[s("bytesFrom:count:"), n(3.0), n(5.0)]
            ),
            Ok(HostValue::Bytes(sent.clone()))
        );
        assert_eq!(
            h.operation(
                HostOp::Call,
                bytes,
                &[s("bytesFrom:count:"), n(0.0), n(0.0)]
            ),
            Ok(HostValue::Bytes(vec![]))
        );
        assert!(
            h.operation(HostOp::Call, bytes, &[s("putBytes:at:"), s("x"), n(0.0)])
                .is_err()
        );
        assert!(h.operation(HostOp::Bytes, bytes, &[]).is_err());
        let data_class = class(&mut h, "NSData");
        let data = reference(
            h.operation(
                HostOp::Call,
                data_class,
                &[s("dataWithData:"), HostValue::Bytes(sent.clone())],
            )
            .unwrap(),
        );
        assert_eq!(h.operation(HostOp::Get, data, &[s("length")]), Ok(n(5.0)));
        assert_eq!(
            h.operation(HostOp::Bytes, data, &[]),
            Ok(HostValue::Bytes(sent))
        );
        assert!(h.operation(HostOp::Bytes, data_class, &[]).is_err());
        // An out parameter.
        let error = reference(
            h.operation(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("allocate:count:"), s("@"), n(1.0)],
            )
            .unwrap(),
        );
        let string_class = class(&mut h, "NSString");
        assert_eq!(
            h.operation(
                HostOp::Call,
                string_class,
                &[
                    s("stringWithContentsOfFile:encoding:error:"),
                    s("/no/such/file/anywhere"),
                    n(4.0),
                    HostValue::Ref(error),
                ],
            ),
            Ok(HostValue::Null)
        );
        let e = reference(h.operation(HostOp::Get, error, &[n(0.0)]).unwrap());
        let domain = h.operation(HostOp::Get, e, &[s("domain")]).unwrap();
        // A constant, read from its symbol.
        assert_eq!(global(&mut h, "NSCocoaErrorDomain"), domain);
        assert_eq!(domain, s("NSCocoaErrorDomain"));
        assert_eq!(
            h.operation(HostOp::Has, HOST_GLOBAL, &[s("NSStringFromRect")]),
            Ok(HostValue::Bool(true))
        );
        // A variadic function is refused, not called wrongly.
        let log = reference(global(&mut h, "NSLog"));
        assert!(h.operation(HostOp::Apply, log, &[s("x")]).is_err());
    }

    /// The VM's side of callbacks, for tests: expat 1 answers a String
    /// made from its arguments; expat 2 reads a field of its structure.
    struct FakeVm {
        calls: Vec<(u32, Vec<HostValue>)>,
    }

    impl HostCallbacks for FakeVm {
        fn callback(
            &mut self,
            host: &mut dyn Host,
            expat: u32,
            args: &[HostValue],
        ) -> Result<HostValue, HostError> {
            self.calls.push((expat, args.to_vec()));
            match expat {
                1 => Ok(s("from Newspeak")),
                // A nested operation: the structure's width.
                2 => host
                    .host_operation(HostOp::Get, reference(args[1].clone()), &[s("size")], self)
                    .and_then(|size| {
                        host.host_operation(HostOp::Get, reference(size), &[s("width")], self)
                    }),
                // A block for enumerateObjectsUsingBlock: (object, index,
                // stop): stops after the second.
                3 => {
                    if args[1] == n(1.0) {
                        let stop = reference(args[2].clone());
                        host.host_operation(
                            HostOp::Set,
                            stop,
                            &[n(0.0), HostValue::Bool(true)],
                            self,
                        )?;
                    }
                    Ok(HostValue::Null)
                }
                // A comparator block: Strings by their length, longest first.
                4 => {
                    let len = |v: &HostValue| match v {
                        HostValue::String(t) => t.len() as f64,
                        _ => -1.0,
                    };
                    Ok(n((len(&args[1]) - len(&args[0])).signum()))
                }
                // qsort's comparison: two pointers to ints, read back
                // through the host.
                5 => {
                    let mut at = |v: &HostValue| -> Result<f64, HostError> {
                        let p = reference(v.clone());
                        let ints = reference(host.host_operation(
                            HostOp::Call,
                            p,
                            &[s("cast:"), s("i")],
                            self,
                        )?);
                        match host.host_operation(HostOp::Get, ints, &[n(0.0)], self)? {
                            HostValue::Number(x) => Ok(x),
                            other => Err(HostError::Raised(format!("{other:?}"))),
                        }
                    };
                    let (a, b) = (at(&args[0])?, at(&args[1])?);
                    Ok(n((a - b).signum()))
                }
                _ => Err(HostError::Raised("no such expat".into())),
            }
        }
    }

    struct NestedHost;

    impl Host for NestedHost {
        fn print(&mut self, _: &str) {}
        fn monotonic_nanos(&mut self) -> u64 {
            0
        }
        fn utc_nanos(&mut self) -> i64 {
            0
        }
        fn random_bytes(&mut self, _: &mut [u8]) {}
        fn description(&self) -> &str {
            "test"
        }
        fn host_operation(
            &mut self,
            op: HostOp,
            receiver: u32,
            args: &[HostValue],
            callbacks: &mut dyn HostCallbacks,
        ) -> Result<HostValue, HostError> {
            host_operation(op, receiver, args, callbacks)
        }
    }

    #[test]
    fn classes_defined_with_closures_call_back() {
        set_nested_host(|| Box::new(NestedHost));
        let mut vm = FakeVm { calls: vec![] };
        let op = |op: HostOp, r: u32, args: &[HostValue], vm: &mut FakeVm| {
            host_operation(op, r, args, vm)
        };
        let object = reference(op(HostOp::Get, HOST_GLOBAL, &[s("NSObject")], &mut vm).unwrap());
        let class = reference(
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[
                    s("subclassOf:named:"),
                    HostValue::Ref(object),
                    s("EastasiaTestThing"),
                ],
                &mut vm,
            )
            .unwrap(),
        );
        // A second class of the same name is refused.
        assert!(
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[
                    s("subclassOf:named:"),
                    HostValue::Ref(object),
                    s("EastasiaTestThing")
                ],
                &mut vm,
            )
            .is_err()
        );
        op(
            HostOp::Call,
            class,
            &[
                s("addMethod:implementation:"),
                s("description"),
                HostValue::Expat(1),
            ],
            &mut vm,
        )
        .unwrap();
        let rect = "{CGRect={CGPoint=dd}{CGSize=dd}}";
        op(
            HostOp::Call,
            class,
            &[
                s("addMethod:implementation:types:"),
                s("widthOf:"),
                HostValue::Expat(2),
                s(&format!("d@:{rect}")),
            ],
            &mut vm,
        )
        .unwrap();
        // Types neither inherited nor given are refused.
        assert!(
            op(
                HostOp::Call,
                class,
                &[
                    s("addMethod:implementation:"),
                    s("frobnicate:"),
                    HostValue::Expat(1)
                ],
                &mut vm,
            )
            .is_err()
        );
        op(HostOp::Call, class, &[s("register")], &mut vm).unwrap();
        let thing = reference(op(HostOp::New, class, &[], &mut vm).unwrap());
        // During an operation: through the callbacks.
        assert_eq!(
            op(HostOp::Call, thing, &[s("description")], &mut vm),
            Ok(s("from Newspeak"))
        );
        assert_eq!(vm.calls, [(1, vec![HostValue::Ref(thing)])]);
        let rect_type = reference(op(HostOp::Get, HOST_GLOBAL, &[s("CGRect")], &mut vm).unwrap());
        let r = op(
            HostOp::New,
            rect_type,
            &[n(0.0), n(0.0), n(6.5), n(1.0)],
            &mut vm,
        )
        .unwrap();
        assert_eq!(
            op(HostOp::Call, thing, &[s("widthOf:"), r], &mut vm),
            Ok(n(6.5))
        );
        // While idle: through the idle handler.
        let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
        let log = seen.clone();
        set_idle_handler(Box::new(move |expat, args| {
            log.borrow_mut().push((expat, args.to_vec()));
            Ok(s("idle"))
        }));
        let id = STATE.with_borrow(|st| match st.as_ref().unwrap().table[thing as usize] {
            Entry::Object(o) => o,
            _ => unreachable!(),
        });
        // SAFETY: description is (Id, Sel) -> Id.
        let answer = unsafe {
            let f: unsafe extern "C" fn(Id, Sel) -> Id = msg_send();
            f(id, sel_registerName(c"description".as_ptr()))
        };
        let text = STATE.with_borrow(|st| st.as_ref().unwrap().string_of(answer));
        assert_eq!(text, "idle");
        assert_eq!(seen.borrow().as_slice(), [(1, vec![HostValue::Ref(thing)])]);
    }

    #[test]
    fn released_references_free_their_objects_and_memory() {
        let mut h = ObjcHost::new();
        let table_class = class(&mut h, "NSHashTable");
        let table = reference(
            h.operation(HostOp::Get, table_class, &[s("weakObjectsHashTable")])
                .unwrap(),
        );
        let object = class(&mut h, "NSObject");
        let kept = reference(h.operation(HostOp::New, object, &[]).unwrap());
        let dropped = reference(h.operation(HostOp::New, object, &[]).unwrap());
        for r in [kept, dropped] {
            h.operation(HostOp::Call, table, &[s("addObject:"), HostValue::Ref(r)])
                .unwrap();
        }
        let live = |h: &mut ObjcHost| {
            // The array holds what it lists: it is released after.
            let all = reference(h.operation(HostOp::Get, table, &[s("allObjects")]).unwrap());
            let count = h.operation(HostOp::Get, all, &[s("count")]).unwrap();
            h.released(&[all]);
            count
        };
        assert_eq!(live(&mut h), n(2.0));
        let held = h.held();
        h.released(&[dropped]);
        // The released object is gone; the one still held is not (the
        // negative control).
        assert_eq!(live(&mut h), n(1.0));
        assert_eq!(
            h.operation(HostOp::Get, dropped, &[s("description")]),
            Err(HostError::Dead)
        );
        // Its number is given out again.
        let again = reference(h.operation(HostOp::New, object, &[]).unwrap());
        assert_eq!(again, dropped);
        assert!(h.held() <= held + 2);
        // Undefined, the global, functions and structure types stay.
        let rect_type = reference(global(&mut h, "CGRect"));
        h.released(&[0, 1, rect_type]);
        assert!(h.operation(HostOp::New, rect_type, &[]).is_ok());

        // Memory lives while a pointer into it does, and what was written
        // into it with it.
        let ints = reference(
            h.operation(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("allocate:count:"), s("@"), n(1.0)],
            )
            .unwrap(),
        );
        let bytes = reference(
            h.operation(HostOp::Call, ints, &[s("cast:"), s("C")])
                .unwrap(),
        );
        h.operation(HostOp::Set, ints, &[n(0.0), HostValue::Ref(again)])
            .unwrap();
        let base = match h.table[ints as usize] {
            Entry::Pointer { address, .. } => address,
            _ => unreachable!(),
        };
        h.released(&[ints]);
        assert!(h.allocations.contains_key(&base));
        assert!(h.operation(HostOp::Get, bytes, &[n(0.0)]).is_ok());
        h.released(&[bytes]);
        assert!(!h.allocations.contains_key(&base));
        // A structure's String field is freed with it.
        let r = reference(h.operation(HostOp::New, rect_type, &[]).unwrap());
        h.released(&[r]);
        assert!(!h.owned.contains_key(&r));
    }

    #[test]
    fn blocks_and_callbacks_are_closures() {
        set_nested_host(|| Box::new(NestedHost));
        let mut vm = FakeVm { calls: vec![] };
        let op = |op: HostOp, r: u32, args: &[HostValue], vm: &mut FakeVm| {
            host_operation(op, r, args, vm)
        };
        let array_class =
            reference(op(HostOp::Get, HOST_GLOBAL, &[s("NSMutableArray")], &mut vm).unwrap());
        let array = reference(op(HostOp::New, array_class, &[], &mut vm).unwrap());
        for t in ["a", "ccc", "bb"] {
            op(HostOp::Call, array, &[s("addObject:"), s(t)], &mut vm).unwrap();
        }
        // A block called during the send, which stops it through its
        // pointer argument.
        let each = op(
            HostOp::Call,
            HOST_GLOBAL,
            &[s("block:signature:"), HostValue::Expat(3), s("v@Q^B")],
            &mut vm,
        )
        .unwrap();
        op(
            HostOp::Call,
            array,
            &[s("enumerateObjectsUsingBlock:"), each.clone()],
            &mut vm,
        )
        .unwrap();
        let seen: Vec<HostValue> = vm.calls.iter().map(|(_, a)| a[0].clone()).collect();
        assert_eq!(seen, [s("a"), s("ccc")]);
        // A block with a result.
        let longest = op(
            HostOp::Call,
            HOST_GLOBAL,
            &[s("block:signature:"), HostValue::Expat(4), s("q@@")],
            &mut vm,
        )
        .unwrap();
        let sorted = reference(
            op(
                HostOp::Call,
                array,
                &[s("sortedArrayUsingComparator:"), longest.clone()],
                &mut vm,
            )
            .unwrap(),
        );
        assert_eq!(
            op(
                HostOp::Call,
                sorted,
                &[s("componentsJoinedByString:"), s(",")],
                &mut vm
            ),
            Ok(s("ccc,bb,a"))
        );
        // A block nothing holds any more is freed, with its closure: these
        // two when the VM lets go of them, since the array kept neither.
        let freed = blocks_disposed();
        released(&[reference(each), reference(longest)]);
        assert!(blocks_disposed() >= freed + 2);
        // An expat is dropped when the last of its blocks is freed, and
        // not before; one made a block again before the VM hears of it
        // is not dropped.
        let block = |vm: &mut FakeVm| {
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("block:signature:"), HostValue::Expat(770_001), s("v")],
                vm,
            )
            .unwrap()
        };
        let (one, two) = (block(&mut vm), block(&mut vm));
        released(&[reference(one)]);
        assert!(!dropped_expats().contains(&770_001));
        released(&[reference(two)]);
        let again = block(&mut vm);
        assert!(!dropped_expats().contains(&770_001));
        released(&[reference(again)]);
        assert!(dropped_expats().contains(&770_001));
        assert!(!dropped_expats().contains(&770_001));
        // One that Objective-C still holds is not, and can still be called.
        let kept = op(
            HostOp::Call,
            HOST_GLOBAL,
            &[s("block:signature:"), HostValue::Expat(3), s("v@Q^B")],
            &mut vm,
        )
        .unwrap();
        let holder = reference(op(HostOp::New, array_class, &[], &mut vm).unwrap());
        op(
            HostOp::Call,
            holder,
            &[s("addObject:"), kept.clone()],
            &mut vm,
        )
        .unwrap();
        let freed = blocks_disposed();
        released(&[reference(kept)]);
        assert_eq!(blocks_disposed(), freed);
        let kept = op(HostOp::Call, holder, &[s("firstObject")], &mut vm).unwrap();
        let calls = vm.calls.len();
        op(
            HostOp::Call,
            array,
            &[s("enumerateObjectsUsingBlock:"), kept],
            &mut vm,
        )
        .unwrap();
        assert!(vm.calls.len() > calls);
        // A closure itself is refused, with the way to make a block.
        let e = op(
            HostOp::Call,
            array,
            &[s("enumerateObjectsUsingBlock:"), HostValue::Expat(3)],
            &mut vm,
        );
        assert!(
            matches!(&e, Err(HostError::Raised(t)) if t.contains("block:signature:")),
            "{e:?}"
        );
        // A C callback: qsort's comparison.
        let qsort = reference(
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[
                    s("function:library:signature:"),
                    s("qsort"),
                    HostValue::Null,
                    s("v^vQQ^?"),
                ],
                &mut vm,
            )
            .unwrap(),
        );
        let compare = op(
            HostOp::Call,
            HOST_GLOBAL,
            &[s("callback:signature:"), HostValue::Expat(5), s("i^v^v")],
            &mut vm,
        )
        .unwrap();
        let ints = reference(
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("allocate:count:"), s("i"), n(4.0)],
                &mut vm,
            )
            .unwrap(),
        );
        for (i, x) in [3.0, -1.0, 7.0, 2.0].into_iter().enumerate() {
            op(HostOp::Set, ints, &[n(i as f64), n(x)], &mut vm).unwrap();
        }
        op(
            HostOp::Apply,
            qsort,
            &[HostValue::Ref(ints), n(4.0), n(4.0), compare.clone()],
            &mut vm,
        )
        .unwrap();
        let sorted: Vec<HostValue> = (0..4)
            .map(|i| op(HostOp::Get, ints, &[n(i as f64)], &mut vm).unwrap())
            .collect();
        assert_eq!(sorted, [n(-1.0), n(2.0), n(3.0), n(7.0)]);
        // The callback is a function Newspeak can call too.
        let two = reference(
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("allocate:count:"), s("i"), n(2.0)],
                &mut vm,
            )
            .unwrap(),
        );
        op(HostOp::Set, two, &[n(0.0), n(5.0)], &mut vm).unwrap();
        let second = reference(
            op(
                HostOp::Call,
                HOST_GLOBAL,
                &[s("allocate:count:"), s("i"), n(1.0)],
                &mut vm,
            )
            .unwrap(),
        );
        op(HostOp::Set, second, &[n(0.0), n(9.0)], &mut vm).unwrap();
        assert_eq!(
            op(
                HostOp::Apply,
                reference(compare),
                &[HostValue::Ref(two), HostValue::Ref(second)],
                &mut vm
            ),
            Ok(n(-1.0))
        );
    }
}
