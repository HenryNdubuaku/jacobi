use jacobi::prelude::*;

mod autodiff;
mod block_scaled;
mod core;
mod domains;
mod linalg;
mod nn;

pub(crate) fn init_cpu() {
    let _ = use_backend(Backend::Cpu);
}

pub(crate) fn approx_eq(a: f32, b: f32, tol: f32) {
    assert!(
        (a - b).abs() <= tol,
        "expected {} ~= {} (tol {}), diff {}",
        a,
        b,
        tol,
        (a - b).abs()
    );
}

pub(crate) fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at index {}: got {}, expected {} (tol {})",
            i,
            a,
            e,
            tol
        );
    }
}
