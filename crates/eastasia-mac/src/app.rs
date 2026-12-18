// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The run loop (FFI design, sections 7 and 11.1): in app mode AppKit owns
//! the loop (`[NSApp run]`), and the VM runs from it on the main thread, as
//! it runs from the browser's. A run-loop timer fires at the VM's next
//! wakeup, and a run-loop source fires after a method Newspeak defined was
//! called while the VM was idle ([`wake`]): that call ran a turn, and the VM
//! is resumed at once so that what it queued runs, as the browser's loader
//! does. Both are in the common modes, so the VM runs during menu tracking,
//! a live resize or a modal panel too. Between them the process sleeps.

use core::cell::{Cell, RefCell};
use core::ffi::c_void;
use std::time::Instant;

use crate::runtime::*;

/// What the host does after the VM ran.
pub enum Next {
    /// Wait for the VM's next wakeup (none: wait for events only).
    Wait(Option<Instant>),
    /// End the application's run loop.
    Stop,
}

type Resume = Box<dyn FnMut() -> Next>;

thread_local! {
    /// Resumes the VM. Taken out while it runs: a timer or wake that fires
    /// meanwhile (in a run loop nested in a host operation, such as a menu
    /// opened from Newspeak) cannot enter the VM, which is mid-turn; it is
    /// deferred to when the VM returns.
    static RESUME: RefCell<Option<Resume>> = const { RefCell::new(None) };
    static DEFERRED: Cell<bool> = const { Cell::new(false) };
    static TIMER: Cell<*mut c_void> = const { Cell::new(core::ptr::null_mut()) };
    /// Quit was chosen (section 11.3): the loop ends once the VM is idle.
    static QUITTING: Cell<bool> = const { Cell::new(false) };
    static SOURCE: Cell<*mut c_void> = const { Cell::new(core::ptr::null_mut()) };
}

/// Says that the VM ran while idle, and should be resumed: signals the wake
/// source.
pub fn wake() {
    let source = SOURCE.get();
    if !source.is_null() {
        // SAFETY: the source made by run, on the main run loop.
        unsafe {
            CFRunLoopSourceSignal(source);
            CFRunLoopWakeUp(CFRunLoopGetMain());
        }
    }
}

/// Runs the application: `first` says what to wait for after the VM's first
/// run, and `resume` resumes the VM when its timer fires or it was woken,
/// and says what to wait for next. Returns when one of them said
/// [`Next::Stop`].
pub fn run(first: Next, resume: Resume) {
    RESUME.set(Some(resume));
    // SAFETY: Core Foundation's run-loop calls, on the main thread; the
    // timer and the source live until the run loop ends.
    unsafe {
        let run_loop = CFRunLoopGetMain();
        let mut timer_context = CFRunLoopTimerContext {
            version: 0,
            info: core::ptr::null_mut(),
            retain: None,
            release: None,
            copy_description: None,
        };
        let timer = CFRunLoopTimerCreate(
            core::ptr::null(),
            CFAbsoluteTimeGetCurrent() + FAR,
            FAR,
            0,
            0,
            fired,
            &mut timer_context,
        );
        CFRunLoopAddTimer(run_loop, timer, kCFRunLoopCommonModes);
        TIMER.set(timer);
        let mut source_context = CFRunLoopSourceContext {
            version: 0,
            info: core::ptr::null_mut(),
            retain: None,
            release: None,
            copy_description: None,
            equal: None,
            hash: None,
            schedule: None,
            cancel: None,
            perform: Some(woken),
        };
        let source = CFRunLoopSourceCreate(core::ptr::null(), 0, &mut source_context);
        CFRunLoopAddSource(run_loop, source, kCFRunLoopCommonModes);
        SOURCE.set(source);
        // Calls moved from other threads before the loop ran wait for it.
        wake();
        install_defaults();
        if apply(first) {
            send0(ns_app(), c"run");
        }
        CFRunLoopRemoveTimer(run_loop, timer, kCFRunLoopCommonModes);
        CFRunLoopRemoveSource(run_loop, source, kCFRunLoopCommonModes);
        TIMER.set(core::ptr::null_mut());
        SOURCE.set(core::ptr::null_mut());
    }
    RESUME.set(None);
}

/// Far in the future, in seconds: the timer's date when the VM waits for
/// no timer.
const FAR: f64 = 1.0e9;

/// Does what `next` says; whether the loop goes on.
fn apply(next: Next) -> bool {
    let timer = TIMER.get();
    // SAFETY: the timer made by run.
    unsafe {
        match next {
            Next::Wait(deadline) => {
                let seconds = match deadline {
                    Some(d) => d.saturating_duration_since(Instant::now()).as_secs_f64(),
                    None => FAR,
                };
                CFRunLoopTimerSetNextFireDate(timer, CFAbsoluteTimeGetCurrent() + seconds);
                true
            }
            Next::Stop => {
                CFRunLoopTimerSetNextFireDate(timer, CFAbsoluteTimeGetCurrent() + FAR);
                stop_application();
                false
            }
        }
    }
}

/// Runs `call`, which enters the VM while it is idle (a method Newspeak
/// defined, called from the run loop): the VM is running meanwhile, so
/// a timer or wake that fires during it (the method opened a menu, which
/// AppKit tracks in a run loop of its own) waits for it to return, as
/// one does that fires while the VM is resumed.
pub(crate) fn entered<R>(call: impl FnOnce() -> R) -> R {
    let Some(resume) = RESUME.with_borrow_mut(Option::take) else {
        // Within a resume already, or with no application running.
        return call();
    };
    let result = call();
    RESUME.with_borrow_mut(|r| {
        if r.is_none() {
            *r = Some(resume);
        }
    });
    if QUITTING.get() {
        apply(Next::Stop);
    } else if DEFERRED.replace(false) {
        wake();
    }
    result
}

/// Resumes the VM, unless it is running: then once it returns.
fn resume_vm() {
    let Some(mut resume) = RESUME.with_borrow_mut(Option::take) else {
        DEFERRED.set(true);
        return;
    };
    // Calls moved from other threads first, each an idle callback (FFI
    // design, section 11.2).
    crate::objc::run_moved();
    let next = resume();
    RESUME.with_borrow_mut(|r| {
        if r.is_none() {
            *r = Some(resume);
        }
    });
    let next = if QUITTING.get() { Next::Stop } else { next };
    let goes_on = apply(next);
    if goes_on && DEFERRED.replace(false) {
        wake();
    }
}

extern "C" fn fired(_timer: *mut c_void, _info: *mut c_void) {
    resume_vm();
}

extern "C" fn woken(_info: *mut c_void) {
    resume_vm();
}

/// Whether the run ended because Quit was chosen: it ends as `vm exit: 0`
/// does.
pub fn quit_chosen() -> bool {
    QUITTING.get()
}

/// The application's lifecycle (FFI design, section 11.3), as the host
/// gives it to a program that has not set its own by the time it first
/// waits: an application menu (About, Hide, Hide Others, Show All, Quit),
/// a regular activation policy, and a delegate that makes Quit end the run
/// as `vm exit: 0` does, the
/// log written, instead of AppKit's `exit()`. A program decides about
/// quitting itself by setting its own delegate
/// (`applicationShouldTerminate:`).
fn install_defaults() {
    // SAFETY: sends of the right signatures, on the main thread, in an
    // autorelease pool; the delegate is never freed.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let app = ns_app();
        if send0(app, c"mainMenu").is_null() {
            let menu = application_menu();
            send1(app, c"setMainMenu:", menu);
        }
        // A regular application, with a Dock icon and the menu bar, unless
        // the program chose a policy: a process not in a bundle starts
        // prohibited, which no user could type into. Set now, not before
        // the program ran: one that goes from regular to prohibited no
        // longer gets the events posted to it.
        if !crate::objc::activation_policy_chosen() {
            let set: unsafe extern "C" fn(Id, Sel, isize) -> bool =
                core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            set(app, sel_registerName(c"setActivationPolicy:".as_ptr()), 0);
        }
        if send0(app, c"delegate").is_null() {
            let delegate = send0(delegate_class(), c"new");
            send1(app, c"setDelegate:", delegate);
        }
        objc_autoreleasePoolPop(pool);
    }
}

/// An NSString, autoreleased.
fn ns_string(text: &str) -> Id {
    let c = std::ffi::CString::new(text).expect("no NUL");
    // SAFETY: stringWithUTF8String: is (Id, Sel, const char *) -> Id.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, *const core::ffi::c_char) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(
            class(c"NSString"),
            sel_registerName(c"stringWithUTF8String:".as_ptr()),
            c.as_ptr(),
        )
    }
}

fn send1(o: Id, name: &core::ffi::CStr, a: Id) -> Id {
    // SAFETY: a message of (Id, Sel, Id) -> Id, to a live object.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(o, sel_registerName(name.as_ptr()), a)
    }
}

/// The menu bar with the application menu alone.
///
/// # Safety
/// On the main thread, in an autorelease pool.
unsafe fn application_menu() -> Id {
    // SAFETY: as the caller says; the sends' signatures are AppKit's.
    unsafe {
        let item: unsafe extern "C" fn(Id, Sel, Id, Sel, Id) -> Id =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let mask: unsafe extern "C" fn(Id, Sel, u64) =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let name = {
            let info = send0(class(c"NSProcessInfo"), c"processInfo");
            send0(info, c"processName")
        };
        let titled = |prefix: &str| send1(ns_string(prefix), c"stringByAppendingString:", name);
        let new_menu =
            |title: Id| send1(send0(class(c"NSMenu"), c"alloc"), c"initWithTitle:", title);
        let bar = new_menu(ns_string(""));
        let menu = new_menu(name);
        let add = |title: Id, action: &core::ffi::CStr, key: &str| {
            let i = item(
                send0(class(c"NSMenuItem"), c"alloc"),
                sel_registerName(c"initWithTitle:action:keyEquivalent:".as_ptr()),
                title,
                sel_registerName(action.as_ptr()),
                ns_string(key),
            );
            send1(menu, c"addItem:", i);
            i
        };
        let separator = || {
            send1(
                menu,
                c"addItem:",
                send0(class(c"NSMenuItem"), c"separatorItem"),
            );
        };
        add(titled("About "), c"orderFrontStandardAboutPanel:", "");
        separator();
        add(titled("Hide "), c"hide:", "h");
        let others = add(ns_string("Hide Others"), c"hideOtherApplications:", "h");
        // Option and command.
        mask(
            others,
            sel_registerName(c"setKeyEquivalentModifierMask:".as_ptr()),
            (1 << 19) | (1 << 20),
        );
        add(ns_string("Show All"), c"unhideAllApplications:", "");
        separator();
        add(titled("Quit "), c"terminate:", "q");
        let top = item(
            send0(class(c"NSMenuItem"), c"alloc"),
            sel_registerName(c"initWithTitle:action:keyEquivalent:".as_ptr()),
            name,
            core::ptr::null(),
            ns_string(""),
        );
        send1(top, c"setSubmenu:", menu);
        send1(bar, c"addItem:", top);
        bar
    }
}

/// The host's application delegate class, made once.
fn delegate_class() -> Id {
    thread_local! {
        static CLASS: Cell<Id> = const { Cell::new(core::ptr::null_mut()) };
    }
    let made = CLASS.get();
    if !made.is_null() {
        return made;
    }
    // SAFETY: a class made, given its one method and registered once.
    unsafe {
        let class = objc_allocateClassPair(
            class(c"NSObject"),
            c"EastasiaApplicationDelegate".as_ptr(),
            0,
        );
        let imp: unsafe extern "C" fn(Id, Sel, Id) -> u64 = should_terminate;
        class_replaceMethod(
            class,
            sel_registerName(c"applicationShouldTerminate:".as_ptr()),
            imp as *const c_void,
            c"Q@:@".as_ptr(),
        );
        objc_registerClassPair(class);
        CLASS.set(class);
        class
    }
}

/// `applicationShouldTerminate:`: the run ends, once the VM is idle, as
/// `vm exit: 0` ends it; AppKit is told to cancel, so that the host, not
/// AppKit's `exit()`, ends the process.
unsafe extern "C" fn should_terminate(_self: Id, _cmd: Sel, _app: Id) -> u64 {
    QUITTING.set(true);
    // The VM is idle unless a VM entry is on the stack; then it stops when
    // that entry returns (`resume_vm`).
    if RESUME.with_borrow(Option::is_some) {
        apply(Next::Stop);
    }
    0 // NSTerminateCancel
}

/// `[NSApp stop:]`, and an event, since `run` only notices the stop after
/// one.
fn stop_application() {
    // SAFETY: sends of the right signatures to NSApp and NSEvent.
    unsafe {
        let app = ns_app();
        let stop: unsafe extern "C" fn(Id, Sel, Id) =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        stop(
            app,
            sel_registerName(c"stop:".as_ptr()),
            core::ptr::null_mut(),
        );
        #[allow(clippy::type_complexity)]
        let other: unsafe extern "C" fn(
            Id,
            Sel,
            u64,
            f64,
            f64,
            u64,
            f64,
            isize,
            Id,
            i16,
            isize,
            isize,
        ) -> Id = core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let event = other(
            class(c"NSEvent"),
            sel_registerName(
                c"otherEventWithType:location:modifierFlags:timestamp:windowNumber:context:subtype:data1:data2:"
                    .as_ptr(),
            ),
            15, // NSEventTypeApplicationDefined
            0.0,
            0.0,
            0,
            0.0,
            0,
            core::ptr::null_mut(),
            0,
            0,
            0,
        );
        let post: unsafe extern "C" fn(Id, Sel, Id, bool) =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        post(
            app,
            sel_registerName(c"postEvent:atStart:".as_ptr()),
            event,
            true,
        );
    }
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

/// Whether the application has a visible window that can be main (not a
/// menu's or a panel's): a program whose run returned keeps running while
/// it has one.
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
            // A menu's window stays visible after it closes, and is no
            // window of the program's: only those that can be main count.
            any |= visible(w, sel_registerName(c"isVisible".as_ptr()))
                && visible(w, sel_registerName(c"canBecomeMainWindow".as_ptr()));
        }
        objc_autoreleasePoolPop(pool);
        any
    }
}
