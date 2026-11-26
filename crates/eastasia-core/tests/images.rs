// Copyright (c) 2026-2027, Gilad Bracha. All rights reserved. Use of this source
// code is governed by a BSD-style license that can be found in the LICENSE file.

//! Images cross between the two VMs unchanged: what Eurasia wrote, Eastasia
//! loads into its own object model and saves byte for byte.

use std::path::PathBuf;

use eastasia_core::image;
use eurasia_core::builder::first_light_image;
use eurasia_core::roles::Role;
use eurasia_snapshot::write_image;

#[test]
fn the_first_light_image_round_trips_byte_for_byte() {
    let (heap, roles) = first_light_image();
    let bytes = write_image(&heap, &roles, None);
    let (loaded, loaded_roles) = image::load(&bytes).expect("loads");
    assert_eq!(loaded.len(), heap.len());
    assert_eq!(image::save(&loaded, &loaded_roles), bytes);
}

#[test]
fn objects_carry_their_class_and_lineage() {
    let (heap, roles) = first_light_image();
    let (heap, roles) = image::from_eurasia(&heap, &roles);
    // nil's class is not the class of true, but both have lineages, and a
    // lineage starts with the class's own mixin.
    let (nil, t) = (roles.get(Role::Nil), roles.get(Role::True));
    assert_ne!(heap.class(nil), heap.class(t));
    for v in [nil, t] {
        let lineage = heap.lineage(v).unwrap();
        assert_ne!(lineage, 0);
        let class = heap.class(v).unwrap();
        let mixin = heap.behavior(class).unwrap().mixin();
        assert_eq!(heap.lineage_chain(lineage)[0], mixin);
    }
    let (classes, lineages) = heap.class_and_lineage_counts();
    assert!(lineages <= classes);
}

/// Images Eurasia's scripts built (genesis.sh, kernel-tests.sh), if they
/// are there: real programs, with nested classes.
#[test]
fn images_built_by_eurasia_round_trip_byte_for_byte() {
    let eurasia =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../eurasia-contract/target");
    let mut seen = 0;
    for name in [
        "genesis/base.eus",
        "kerneltests/base.eus",
        "reflection/debugger/base.eus",
        "web/counter/base.eus",
    ] {
        let Ok(bytes) = std::fs::read(eurasia.join(name)) else {
            continue;
        };
        // Eurasia's own canonical form of the file (the file itself may be
        // older than format version 9).
        let (heap, roles) = eurasia_snapshot::read_image(&bytes).expect("Eurasia loads it");
        let canonical = write_image(&heap, &roles, None);
        let (loaded, loaded_roles) = image::load(&bytes).expect("Eastasia loads it");
        assert_eq!(loaded.len(), heap.len(), "{name}");
        assert!(
            image::save(&loaded, &loaded_roles) == canonical,
            "{name} differs after a round trip"
        );
        let (classes, lineages) = loaded.class_and_lineage_counts();
        println!(
            "{name}: {} objects, {classes} classes with instances, {lineages} lineages",
            loaded.len()
        );
        seen += 1;
    }
    println!("{seen} images found");
}
