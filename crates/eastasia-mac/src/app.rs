// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The run loop (FFI design, section 7): in app mode the VM runs on the
//! main thread between AppKit's events, as it runs between the browser's.
//! Between turns the host takes events from `NSApp` until the VM's next
//! timer, or until a method Newspeak defined was called while the VM was
//! idle ([`wake`]): that call ran a turn, and the VM is resumed at once so
//! that what it queued runs, as the browser's loader does.

use core::cell::Cell;
use std::time::{Duration, Instant};

use crate::runtime::*;

thread_local! {
    static WOKEN: Cell<bool> = const { Cell::new(false) };
    static LAUNCHED: Cell<bool> = const { Cell::new(false) };
}

/// Says that the VM ran while idle, and should be resumed.
pub fn wake() {
    WOKEN.set(true);
}

fn send0(o: Id, name: &core::ffi::CStr) -> Id {
    // SAFETY: a message of (Id, Sel) -> Id, to a live object.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(o, sel_registerName(name.as_ptr()))
    }
}

fn class(name: &core::ffi::CStr) -> Id {
    // SAFETY: a NUL-terminated name.
    unsafe { objc_getClass(name.as_ptr()) }
}

/// Loads AppKit and makes the shared application, `NSApp`. A program run
/// in app mode then finds it as `NSApplication sharedApplication`.
pub fn start() -> Result<(), String> {
    let path = c"/System/Library/Frameworks/AppKit.framework/AppKit";
    // SAFETY: a NUL-terminated path.
    if unsafe { dlopen(path.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) }.is_null() {
        return Err("cannot load AppKit".into());
    }
    let app = class(c"NSApplication");
    if app.is_null() {
        return Err("AppKit has no NSApplication".into());
    }
    send0(app, c"sharedApplication");
    Ok(())
}

fn ns_app() -> Id {
    send0(class(c"NSApplication"), c"sharedApplication")
}

/// Whether the application has a visible window: a program whose run
/// returned keeps running while it has one.
pub fn has_visible_window() -> bool {
    // SAFETY: an autorelease pool around sends of the right signatures.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let windows = send0(ns_app(), c"windows");
        let count: unsafe extern "C" fn(Id, Sel) -> usize =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let at: unsafe extern "C" fn(Id, Sel, usize) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let visible: unsafe extern "C" fn(Id, Sel) -> bool =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let n = count(windows, sel_registerName(c"count".as_ptr()));
        let mut any = false;
        for i in 0..n {
            let w = at(windows, sel_registerName(c"objectAtIndex:".as_ptr()), i);
            any |= visible(w, sel_registerName(c"isVisible".as_ptr()));
        }
        objc_autoreleasePoolPop(pool);
        any
    }
}

/// Takes and dispatches events until `deadline` (forever, with none), or
/// until [`wake`] was called. Answers whether it was woken.
pub fn run_until(deadline: Option<Instant>) -> bool {
    // SAFETY: sends of the right signatures, on the main thread, each
    // round in an autorelease pool.
    unsafe {
        let app = ns_app();
        if !LAUNCHED.replace(true) {
            send0(app, c"finishLaunching");
        }
        let mode_symbol = dlsym(RTLD_DEFAULT, c"NSDefaultRunLoopMode".as_ptr()) as *const Id;
        let mode = if mode_symbol.is_null() {
            core::ptr::null_mut()
        } else {
            *mode_symbol
        };
        let date: unsafe extern "C" fn(Id, Sel, f64) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let next: unsafe extern "C" fn(Id, Sel, u64, Id, Id, bool) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let send_event: unsafe extern "C" fn(Id, Sel, Id) =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let ns_date = class(c"NSDate");
        loop {
            if WOKEN.replace(false) {
                return true;
            }
            // At most a slice at a time, so that a wake during a display
            // cycle (with no event after it) is seen soon.
            let mut slice = Duration::from_millis(10);
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return false;
                }
                slice = slice.min(d - now);
            }
            let pool = objc_autoreleasePoolPush();
            let until = date(
                ns_date,
                sel_registerName(c"dateWithTimeIntervalSinceNow:".as_ptr()),
                slice.as_secs_f64(),
            );
            let event = next(
                app,
                sel_registerName(c"nextEventMatchingMask:untilDate:inMode:dequeue:".as_ptr()),
                u64::MAX,
                until,
                mode,
                true,
            );
            if !event.is_null() {
                send_event(app, sel_registerName(c"sendEvent:".as_ptr()), event);
            }
            objc_autoreleasePoolPop(pool);
        }
    }
}
