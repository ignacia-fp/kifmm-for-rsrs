use green_kernels::{traits::Kernel, types::GreenKernelEvalType};
use kifmm::fmm::types::PinvMode;
use kifmm::modified_helmholtz::ModifiedHelmholtz3dComplexKernel;
use kifmm::traits::tree::{SingleFmmTree, SingleTree};
use kifmm::tree::helpers::points_fixture;
use kifmm::{DataAccess, Evaluate, FftFieldTranslation, SingleNodeBuilder};
use rlst::{c64, rlst_dynamic_array2, RawAccess, RawAccessMut};

fn main() {
    let n_sources = 1000;
    let n_targets = 800;
    let sources = points_fixture::<f64>(n_sources, None, None, Some(0));
    let targets = points_fixture::<f64>(n_targets, None, None, Some(1));
    let omega = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(2.5);
    let pinv_rtol = std::env::args()
        .nth(3)
        .and_then(|value| value.parse().ok())
        .unwrap_or(1e-10);
    let expansion_order = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let kernel = ModifiedHelmholtz3dComplexKernel::new(omega);

    let mut charges = rlst_dynamic_array2!(c64, [n_sources, 1]);
    for (index, charge) in charges.data_mut().iter_mut().enumerate() {
        *charge = c64::new(1.0 + index as f64 / n_sources as f64, -0.25);
    }

    let mut fmm = SingleNodeBuilder::new(false)
        .tree(sources.data(), targets.data(), Some(100), None, true)
        .unwrap()
        .parameters(
            charges.data(),
            &[expansion_order],
            kernel.clone(),
            GreenKernelEvalType::Value,
            FftFieldTranslation::new(None),
            Some(PinvMode::svd(None, Some(pinv_rtol))),
        )
        .unwrap()
        .build()
        .unwrap();
    fmm.evaluate().unwrap();

    let mut direct = vec![c64::new(0.0, 0.0); n_targets];
    kernel.evaluate_st(
        GreenKernelEvalType::Value,
        sources.data(),
        targets.data(),
        charges.data(),
        &mut direct,
    );

    let actual_tree_order = fmm.potentials().unwrap();
    let target_indices = fmm.tree().target_tree().all_global_indices().unwrap();
    let mut actual = vec![c64::new(0.0, 0.0); n_targets];
    for (tree_index, global_index) in target_indices.iter().enumerate() {
        actual[*global_index] = actual_tree_order[tree_index];
    }
    let error_sq: f64 = actual
        .iter()
        .zip(&direct)
        .map(|(lhs, rhs)| (*lhs - *rhs).norm_sqr())
        .sum();
    let direct_sq: f64 = direct.iter().map(|value| value.norm_sqr()).sum();
    let relative_error = (error_sq / direct_sq).sqrt();

    println!("modified Helmholtz FFT FMM relative error: {relative_error:.6e}");
    assert!(relative_error < 5e-4);
}
