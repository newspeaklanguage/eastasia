// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! The cost of a host operation on the Mac host alone, without the VM (FFI
//! design, step 6): `cargo run --release -p eastasia-mac --example
//! ffi_cost`. Each line is nanoseconds per operation, the best of five runs.

use std::time::Instant;

use eastasia_core::host::{HOST_GLOBAL, HostOp, HostValue};
use eastasia_mac::ObjcHost;

fn s(t: &str) -> HostValue {
    HostValue::String(t.into())
}

fn r(v: HostValue) -> u32 {
    match v {
        HostValue::Ref(r) => r,
        other => panic!("{other:?}"),
    }
}

fn time(name: &str, n: u32, mut f: impl FnMut()) {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..n {
            f();
        }
        best = best.min(start.elapsed().as_nanos() as f64 / f64::from(n));
    }
    println!("{best:8.0} ns  {name}");
}

fn main() {
    let mut h = ObjcHost::new();
    let array_class = r(h
        .operation(HostOp::Get, HOST_GLOBAL, &[s("NSMutableArray")])
        .unwrap());
    let array = r(h.operation(HostOp::New, array_class, &[]).unwrap());
    h.operation(HostOp::Call, array, &[s("addObject:"), s("x")])
        .unwrap();
    let number_class = r(h
        .operation(HostOp::Get, HOST_GLOBAL, &[s("NSNumber")])
        .unwrap());
    let number = r(h
        .operation(
            HostOp::Call,
            number_class,
            &[s("numberWithDouble:"), HostValue::Number(2.0)],
        )
        .unwrap());
    let rect_type = r(h
        .operation(HostOp::Get, HOST_GLOBAL, &[s("CGRect")])
        .unwrap());
    let rect = h
        .operation(
            HostOp::New,
            rect_type,
            &[1.0, 2.0, 3.0, 4.0].map(HostValue::Number),
        )
        .unwrap();
    let value_class = r(h
        .operation(HostOp::Get, HOST_GLOBAL, &[s("NSValue")])
        .unwrap());
    let value = r(h
        .operation(
            HostOp::Call,
            value_class,
            &[s("valueWithRect:"), rect.clone()],
        )
        .unwrap());
    let cos = r(h
        .operation(
            HostOp::Call,
            HOST_GLOBAL,
            &[
                s("function:library:signature:"),
                s("cos"),
                HostValue::Null,
                s("dd"),
            ],
        )
        .unwrap());
    let to_string = r(h
        .operation(HostOp::Get, HOST_GLOBAL, &[s("NSStringFromRect")])
        .unwrap());
    let n = 200_000;
    time("Get count (unary send, integer result)", n, || {
        h.operation(HostOp::Get, array, &[s("count")]).unwrap();
    });
    time("Get doubleValue (unary send, float result)", n, || {
        h.operation(HostOp::Get, number, &[s("doubleValue")])
            .unwrap();
    });
    time(
        "Call objectAtIndex: (keyword send, NSString to String)",
        n,
        || {
            h.operation(
                HostOp::Call,
                array,
                &[s("objectAtIndex:"), HostValue::Number(0.0)],
            )
            .unwrap();
        },
    );
    time(
        "Get rectValue (structure result, a new reference)",
        n,
        || {
            h.operation(HostOp::Get, value, &[s("rectValue")]).unwrap();
        },
    );
    time("Apply cos (declared C function)", n, || {
        h.operation(HostOp::Apply, cos, &[HostValue::Number(0.5)])
            .unwrap();
    });
    time("Apply NSStringFromRect (structure argument)", n, || {
        h.operation(HostOp::Apply, to_string, core::slice::from_ref(&rect))
            .unwrap();
    });
    time("Get NSRect (a global name)", n, || {
        h.operation(HostOp::Get, HOST_GLOBAL, &[s("NSRect")])
            .unwrap();
    });
}
