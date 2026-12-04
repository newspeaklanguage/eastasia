// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The parts of the Objective-C runtime, libffi and libSystem the FFI uses,
//! declared by hand (design, section 8): a dozen functions are not worth a
//! dependency.

#![allow(non_camel_case_types, non_upper_case_globals, missing_docs)]

use core::ffi::{c_char, c_int, c_void};

/// An Objective-C object (or class): `id`.
pub type Id = *mut c_void;
/// A selector: `SEL`.
pub type Sel = *const c_void;
/// A method: `Method`.
pub type Method = *const c_void;

unsafe extern "C" {
    pub fn objc_getClass(name: *const c_char) -> Id;
    pub fn sel_registerName(name: *const c_char) -> Sel;
    pub fn sel_getName(sel: Sel) -> *const c_char;
    pub fn object_getClass(object: Id) -> Id;
    pub fn class_getName(class: Id) -> *const c_char;
    pub fn class_isMetaClass(class: Id) -> bool;
    pub fn class_getInstanceMethod(class: Id, sel: Sel) -> Method;
    pub fn class_respondsToSelector(class: Id, sel: Sel) -> bool;
    pub fn method_getTypeEncoding(method: Method) -> *const c_char;
    pub fn objc_retain(object: Id) -> Id;
    pub fn objc_autorelease(object: Id) -> Id;
    pub fn objc_allocateClassPair(superclass: Id, name: *const c_char, extra: usize) -> Id;
    pub fn objc_registerClassPair(class: Id);
    pub fn class_getSuperclass(class: Id) -> Id;
    pub fn class_replaceMethod(
        class: Id,
        sel: Sel,
        imp: *const c_void,
        types: *const c_char,
    ) -> *const c_void;
    pub fn objc_getProtocol(name: *const c_char) -> *mut c_void;
    pub fn class_addProtocol(class: Id, protocol: *mut c_void) -> bool;
    pub fn class_copyProtocolList(class: Id, count: *mut u32) -> *mut *mut c_void;
    pub fn protocol_getMethodDescription(
        protocol: *mut c_void,
        sel: Sel,
        required: bool,
        instance: bool,
    ) -> objc_method_description;
    pub fn objc_release(object: Id);
    pub fn objc_autoreleasePoolPush() -> *mut c_void;
    pub fn objc_autoreleasePoolPop(pool: *mut c_void);
    /// Never called by this signature: its address is cast to the
    /// signature of each send (on arm64 one entry serves every result).
    pub fn objc_msgSend();

    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    pub fn dlerror() -> *const c_char;
    pub fn calloc(count: usize, size: usize) -> *mut c_void;
    pub fn free(p: *mut c_void);
}

/// Core Foundation's run loop (FFI design, section 11.1).
#[repr(C)]
pub struct CFRunLoopTimerContext {
    pub version: isize,
    pub info: *mut c_void,
    pub retain: Option<unsafe extern "C" fn(*const c_void) -> *const c_void>,
    pub release: Option<unsafe extern "C" fn(*const c_void)>,
    pub copy_description: Option<unsafe extern "C" fn(*const c_void) -> *const c_void>,
}

#[repr(C)]
pub struct CFRunLoopSourceContext {
    pub version: isize,
    pub info: *mut c_void,
    pub retain: Option<unsafe extern "C" fn(*const c_void) -> *const c_void>,
    pub release: Option<unsafe extern "C" fn(*const c_void)>,
    pub copy_description: Option<unsafe extern "C" fn(*const c_void) -> *const c_void>,
    pub equal: Option<unsafe extern "C" fn(*const c_void, *const c_void) -> bool>,
    pub hash: Option<unsafe extern "C" fn(*const c_void) -> usize>,
    pub schedule: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void)>,
    pub cancel: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void)>,
    pub perform: Option<extern "C" fn(*mut c_void)>,
}

unsafe extern "C" {
    pub static kCFRunLoopCommonModes: *const c_void;
    pub fn CFRunLoopGetMain() -> *mut c_void;
    pub fn CFRunLoopWakeUp(run_loop: *mut c_void);
    pub fn CFAbsoluteTimeGetCurrent() -> f64;
    pub fn CFRunLoopTimerCreate(
        allocator: *const c_void,
        fire_date: f64,
        interval: f64,
        flags: u64,
        order: isize,
        callout: extern "C" fn(*mut c_void, *mut c_void),
        context: *mut CFRunLoopTimerContext,
    ) -> *mut c_void;
    pub fn CFRunLoopTimerSetNextFireDate(timer: *mut c_void, date: f64);
    pub fn CFRunLoopAddTimer(run_loop: *mut c_void, timer: *mut c_void, mode: *const c_void);
    pub fn CFRunLoopRemoveTimer(run_loop: *mut c_void, timer: *mut c_void, mode: *const c_void);
    pub fn CFRunLoopSourceCreate(
        allocator: *const c_void,
        order: isize,
        context: *mut CFRunLoopSourceContext,
    ) -> *mut c_void;
    pub fn CFRunLoopSourceSignal(source: *mut c_void);
    pub fn CFRunLoopAddSource(run_loop: *mut c_void, source: *mut c_void, mode: *const c_void);
    pub fn CFRunLoopRemoveSource(run_loop: *mut c_void, source: *mut c_void, mode: *const c_void);
}

unsafe extern "C" {
    /// The main dispatch queue (`dispatch_get_main_queue()`).
    pub static _dispatch_main_q: u8;
    pub fn dispatch_async_f(
        queue: *mut c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
}

/// `RTLD_LAZY` on macOS.
pub const RTLD_LAZY: c_int = 1;
/// `RTLD_GLOBAL` on macOS.
pub const RTLD_GLOBAL: c_int = 8;

/// `struct objc_method_description`.
#[repr(C)]
pub struct objc_method_description {
    pub name: Sel,
    pub types: *const c_char,
}

/// `RTLD_DEFAULT` on macOS.
pub const RTLD_DEFAULT: *mut c_void = -2isize as *mut c_void;

/// libffi's `ffi_type`.
#[repr(C)]
pub struct ffi_type {
    pub size: usize,
    pub alignment: u16,
    pub type_: u16,
    pub elements: *mut *mut ffi_type,
}

/// libffi's `ffi_cif` on Apple's arm64 (`FFI_EXTRA_CIF_FIELDS` is
/// `aarch64_nfixedargs`).
#[repr(C)]
pub struct ffi_cif {
    pub abi: u32,
    pub nargs: u32,
    pub arg_types: *mut *mut ffi_type,
    pub rtype: *mut ffi_type,
    pub bytes: u32,
    pub flags: u32,
    pub nfixedargs: u32,
}

/// `FFI_DEFAULT_ABI` (`FFI_SYSV`) on arm64.
pub const FFI_DEFAULT_ABI: u32 = 1;
/// `FFI_TYPE_STRUCT`.
pub const FFI_TYPE_STRUCT: u16 = 13;
/// `FFI_OK`.
pub const FFI_OK: c_int = 0;

unsafe extern "C" {
    pub static mut ffi_type_void: ffi_type;
    pub static mut ffi_type_uint8: ffi_type;
    pub static mut ffi_type_sint8: ffi_type;
    pub static mut ffi_type_uint16: ffi_type;
    pub static mut ffi_type_sint16: ffi_type;
    pub static mut ffi_type_uint32: ffi_type;
    pub static mut ffi_type_sint32: ffi_type;
    pub static mut ffi_type_uint64: ffi_type;
    pub static mut ffi_type_sint64: ffi_type;
    pub static mut ffi_type_float: ffi_type;
    pub static mut ffi_type_double: ffi_type;
    pub static mut ffi_type_pointer: ffi_type;

    pub fn ffi_prep_cif(
        cif: *mut ffi_cif,
        abi: u32,
        nargs: u32,
        rtype: *mut ffi_type,
        atypes: *mut *mut ffi_type,
    ) -> c_int;

    /// `src/try.m`: a libffi closure calling `fun` with `user`; its code
    /// address, or NULL. `handle` gets what `eastasia_closure_free` takes.
    pub fn eastasia_closure(
        cif: *mut ffi_cif,
        fun: unsafe extern "C" fn(*mut ffi_cif, *mut c_void, *mut *mut c_void, *mut c_void),
        user: *mut c_void,
        handle: *mut *mut c_void,
    ) -> *const c_void;

    /// `src/try.m`: frees a closure that is not running.
    pub fn eastasia_closure_free(handle: *mut c_void);

    /// The blocks runtime: a stack block's copy on the heap, counted once.
    pub fn _Block_copy(block: *const c_void) -> *mut c_void;
    pub fn _Block_release(block: *const c_void);

    /// `src/try.m`: `ffi_call` inside `@try`; NULL, or a description of
    /// the exception to free.
    pub fn eastasia_ffi_call(
        cif: *mut ffi_cif,
        function: unsafe extern "C" fn(),
        rvalue: *mut c_void,
        avalue: *mut *mut c_void,
    ) -> *mut c_char;
}
