// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

// A foreign call inside @try: an Objective-C exception must not unwind
// through Rust's frames (Eastasia's FFI design, section 3).

#import <Foundation/Foundation.h>
#include <ffi/ffi.h>
#include <string.h>

// Calls `fn` through libffi. Answers NULL, or, when the call raised an
// Objective-C exception, a description of it made with strdup, which the
// caller frees.
char *eastasia_ffi_call(ffi_cif *cif, void (*fn)(void), void *rvalue, void **avalue) {
    @try {
        ffi_call(cif, fn, rvalue, avalue);
        return NULL;
    } @catch (NSException *e) {
        NSString *text = [NSString stringWithFormat:@"%@: %@", [e name], [e reason]];
        return strdup([text UTF8String]);
    } @catch (id e) {
        return strdup("an Objective-C exception that is not an NSException");
    }
}

// A libffi closure for `cif` that calls `fun` with `user`: the code
// address, which is an Objective-C method's IMP; NULL when libffi cannot
// make one. On arm64 macOS libffi's static trampolines need no writable
// and executable memory. `*handle` is what eastasia_closure_free takes; a
// method's is never freed, since methods live as long as their class.
void *eastasia_closure(ffi_cif *cif, void (*fun)(ffi_cif *, void *, void **, void *), void *user, void **handle) {
    void *code = NULL;
    ffi_closure *closure = ffi_closure_alloc(sizeof(ffi_closure), &code);
    if (closure == NULL) {
        return NULL;
    }
    if (ffi_prep_closure_loc(closure, cif, fun, user, code) != FFI_OK) {
        ffi_closure_free(closure);
        return NULL;
    }
    *handle = closure;
    return code;
}

// Frees a closure eastasia_closure made, which must not be running.
void eastasia_closure_free(void *handle) {
    ffi_closure_free(handle);
}
