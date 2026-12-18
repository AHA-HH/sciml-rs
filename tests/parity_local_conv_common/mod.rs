//! Library CM2.3a: main's `FiniteDifferenceConvolution` and `EquidistantDiscreteContinuousConv2d`
//! against their fixtures (`tools/parity/generate_local_conv.py`). Each case builds the layer as
//! the generator does, loads the fixture's parameters and compares the output (and DISCO's
//! filter) within D3; the error is printed for the record.

use burn::prelude::*;
use sciml_rs::neural_operators::layers::{
    differential_conv::{ConvPadding, FiniteDiffConv},
    disco::EquidistantDiscoConv2d,
};

use crate::parity_common::{Fixture, Precision, Take, assert_parity, check_d3, load_into};

/// The generator's `GRID_WIDTH`.
const GRID_WIDTH: f64 = 0.1;

/// Every case, in the generator's order.
pub fn run_all(p: Precision, device: &Device) {
    use ConvPadding::*;
    diff::<3>("diff_conv1d_periodic", p, device, (3, 4, 3, 1, Periodic));
    diff::<4>("diff_conv2d_periodic", p, device, (2, 3, 3, 1, Periodic));
    diff::<4>(
        "diff_conv2d_reflect_groups",
        p,
        device,
        (4, 4, 5, 4, Reflect),
    );
    diff::<4>("diff_conv2d_zeros", p, device, (2, 3, 3, 1, Zeros));
    diff::<5>("diff_conv3d_replicate", p, device, (2, 2, 3, 2, Replicate));
    let disco_case = |name, c_in, c_out, in_shape, out_shape, kernel, domain, rc, groups, bias| {
        let layer = EquidistantDiscoConv2d::new(
            c_in, c_out, in_shape, out_shape, kernel, domain, rc, groups, bias, device,
        );
        disco(name, p, device, layer);
    };
    disco_case(
        "disco_conv_aniso_even",
        3,
        4,
        [16, 16],
        [16, 16],
        [2, 4],
        [2.0, 2.0],
        None,
        1,
        true,
    );
    disco_case(
        "disco_conv_aniso_odd_groups_stride",
        4,
        6,
        [16, 20],
        [8, 10],
        [3, 4],
        [2.0, 5.0],
        Some(0.3),
        2,
        false,
    );
    disco_case(
        "disco_conv_iso_odd",
        2,
        3,
        [12, 12],
        [12, 12],
        [3, 1],
        [2.0, 2.0],
        Some(0.4),
        1,
        true,
    );
    disco_case(
        "disco_conv_iso_even",
        2,
        2,
        [10, 14],
        [10, 14],
        [4, 1],
        [1.0, 1.4],
        Some(0.5),
        1,
        true,
    );
}

/// `(in, out, kernel_size, groups, padding)` as the generator's kwargs.
fn diff<const R: usize>(
    name: &str,
    p: Precision,
    device: &Device,
    (c_in, c_out, k, groups, padding): (usize, usize, usize, usize, ConvPadding),
) {
    let mut layer = FiniteDiffConv::<R>::new(c_in, c_out, k, groups, padding, device);
    let mut fixture = Fixture::open_as(name, p);
    load_into(
        &mut layer,
        &mut fixture,
        &[("weight", "weight", Take::Whole)],
        &[],
    );
    check_d3(
        layer.forward(fixture.input::<R>(device), GRID_WIDTH),
        &mut fixture,
    );
}

fn disco(name: &str, p: Precision, device: &Device, mut layer: EquidistantDiscoConv2d) {
    let mut fixture = Fixture::open_as(name, p);
    let map: &[_] = if layer.bias.is_some() {
        &[
            ("weight", "weight", Take::Whole),
            ("bias", "bias", Take::Whole),
        ]
    } else {
        &[("weight", "weight", Take::Whole)]
    };
    load_into(&mut layer, &mut fixture, map, &[]);
    let filter = fixture.array("filter");
    let err = assert_parity(
        layer.filter(device),
        &filter,
        p.d3(),
        &format!("{name} filter"),
    );
    println!("{name} filter: relative max error {err:.3e}");
    check_d3(layer.forward(fixture.input::<4>(device)), &mut fixture);
}
