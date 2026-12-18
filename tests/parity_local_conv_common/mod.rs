//! Library CM2.3a: main's `FiniteDifferenceConvolution` and `EquidistantDiscreteContinuousConv2d`
//! against their fixtures (`tools/parity/generate_local_conv.py`). Each case builds the layer as
//! the generator does, loads the fixture's parameters and compares the output (and DISCO's
//! filter) within D3; the error is printed for the record.

use burn::prelude::*;
use sciml_rs::neural_operators::layers::{
    differential_conv::{ConvPadding, FiniteDiffConvConfig},
    disco::{EquidistantDiscoConv2d, EquidistantDiscoConv2dConfig as Disco},
};

use crate::parity_common::{Fixture, Precision, Take, assert_parity, check_d3, load_into};

/// The generator's `GRID_WIDTH`.
const GRID_WIDTH: f64 = 0.1;

/// Every case, in the generator's order, configured as the generator's kwargs.
pub fn run_all(p: Precision, device: &Device) {
    use ConvPadding::*;
    let fd = FiniteDiffConvConfig::new;
    diff::<3>("diff_conv1d_periodic", p, device, fd(3, 4));
    diff::<4>("diff_conv2d_periodic", p, device, fd(2, 3));
    let reflect = fd(4, 4)
        .with_kernel_size(5)
        .with_groups(4)
        .with_padding(Reflect);
    diff::<4>("diff_conv2d_reflect_groups", p, device, reflect);
    diff::<4>("diff_conv2d_zeros", p, device, fd(2, 3).with_padding(Zeros));
    let replicate = fd(2, 2).with_groups(2).with_padding(Replicate);
    diff::<5>("diff_conv3d_replicate", p, device, replicate);

    let aniso_even = Disco::new(3, 4, [16, 16], [16, 16]);
    disco("disco_conv_aniso_even", p, device, aniso_even.init(device));
    let aniso_odd = Disco::new(4, 6, [16, 20], [8, 10])
        .with_kernel_shape([3, 4])
        .with_domain_length([2.0, 5.0])
        .with_radius_cutoff(Some(0.3))
        .with_groups(2)
        .with_bias(false);
    disco(
        "disco_conv_aniso_odd_groups_stride",
        p,
        device,
        aniso_odd.init(device),
    );
    let iso_odd = Disco::new(2, 3, [12, 12], [12, 12])
        .with_kernel_shape([3, 1])
        .with_radius_cutoff(Some(0.4));
    disco("disco_conv_iso_odd", p, device, iso_odd.init(device));
    let iso_even = Disco::new(2, 2, [10, 14], [10, 14])
        .with_kernel_shape([4, 1])
        .with_domain_length([1.0, 1.4])
        .with_radius_cutoff(Some(0.5));
    disco("disco_conv_iso_even", p, device, iso_even.init(device));
}

fn diff<const R: usize>(name: &str, p: Precision, device: &Device, config: FiniteDiffConvConfig) {
    let mut layer = config.init::<R>(device);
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
