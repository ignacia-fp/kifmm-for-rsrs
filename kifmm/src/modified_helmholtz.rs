//! Complex-valued modified Helmholtz kernel in three dimensions.

use green_kernels::traits::Kernel;
use green_kernels::types::GreenKernelEvalType;
use num::traits::{FloatConst, One, Zero};
use rayon::prelude::*;
use rlst::RlstScalar;

fn check_dimensions_evaluate<K, T>(
    kernel: &K,
    eval_type: GreenKernelEvalType,
    sources: &[T::Real],
    targets: &[T::Real],
    charges: &[T],
    result: &[T],
) where
    K: Kernel<T = T>,
    T: RlstScalar,
{
    let dimension = kernel.space_dimension();
    assert_eq!(sources.len() % dimension, 0);
    assert_eq!(targets.len() % dimension, 0);
    let nsources = sources.len() / dimension;
    let ntargets = targets.len() / dimension;
    assert_eq!(charges.len(), nsources);
    assert_eq!(
        result.len(),
        kernel.range_component_count(eval_type) * ntargets
    );
}

fn check_dimensions_assemble<K, T>(
    kernel: &K,
    eval_type: GreenKernelEvalType,
    sources: &[T::Real],
    targets: &[T::Real],
    result: &[T],
) where
    K: Kernel<T = T>,
    T: RlstScalar,
{
    let dimension = kernel.space_dimension();
    assert_eq!(sources.len() % dimension, 0);
    assert_eq!(targets.len() % dimension, 0);
    let nsources = sources.len() / dimension;
    let ntargets = targets.len() / dimension;
    assert_eq!(
        result.len(),
        kernel.range_component_count(eval_type) * nsources * ntargets
    );
}

fn check_dimensions_assemble_diagonal<K, T>(
    kernel: &K,
    eval_type: GreenKernelEvalType,
    sources: &[T::Real],
    targets: &[T::Real],
    result: &[T],
) where
    K: Kernel<T = T>,
    T: RlstScalar,
{
    let dimension = kernel.space_dimension();
    assert_eq!(sources.len() % dimension, 0);
    assert_eq!(targets.len() % dimension, 0);
    let nsources = sources.len() / dimension;
    assert_eq!(targets.len() / dimension, nsources);
    assert_eq!(
        result.len(),
        kernel.range_component_count(eval_type) * nsources
    );
}

/// The kernel `exp(-omega r) / (4 pi r)` acting on complex-valued charges.
#[derive(Clone, Copy)]
pub struct ModifiedHelmholtz3dComplexKernel<T: RlstScalar<Complex = T>> {
    omega: T::Real,
}

impl<T: RlstScalar<Complex = T>> ModifiedHelmholtz3dComplexKernel<T> {
    /// Create a modified Helmholtz kernel with nonnegative parameter `omega`.
    pub fn new(omega: T::Real) -> Self {
        Self { omega }
    }
}

impl<T: RlstScalar<Complex = T>> Default for ModifiedHelmholtz3dComplexKernel<T> {
    fn default() -> Self {
        Self::new(T::Real::zero())
    }
}

impl<T> Kernel for ModifiedHelmholtz3dComplexKernel<T>
where
    T: RlstScalar<Complex = T> + Send + Sync,
    T::Real: Send + Sync,
{
    type T = T;

    fn greens_fct(
        &self,
        eval_type: GreenKernelEvalType,
        source: &[T::Real],
        target: &[T::Real],
        result: &mut [T],
    ) {
        assert_eq!(source.len(), 3);
        assert_eq!(target.len(), 3);
        let mut values = [T::zero(); 4];
        kernel_values(eval_type, source, target, self.omega, &mut values);
        result.copy_from_slice(&values[..component_count(eval_type)]);
    }

    fn evaluate_st(
        &self,
        eval_type: GreenKernelEvalType,
        sources: &[T::Real],
        targets: &[T::Real],
        charges: &[T],
        result: &mut [T],
    ) {
        check_dimensions_evaluate(self, eval_type, sources, targets, charges, result);
        evaluate_targets(
            eval_type, sources, targets, charges, self.omega, result, false,
        );
    }

    fn evaluate_mt(
        &self,
        eval_type: GreenKernelEvalType,
        sources: &[T::Real],
        targets: &[T::Real],
        charges: &[T],
        result: &mut [T],
    ) {
        check_dimensions_evaluate(self, eval_type, sources, targets, charges, result);
        evaluate_targets(
            eval_type, sources, targets, charges, self.omega, result, true,
        );
    }

    fn assemble_st(
        &self,
        eval_type: GreenKernelEvalType,
        sources: &[T::Real],
        targets: &[T::Real],
        result: &mut [T],
    ) {
        check_dimensions_assemble(self, eval_type, sources, targets, result);
        assemble_targets(eval_type, sources, targets, self.omega, result, false);
    }

    fn assemble_mt(
        &self,
        eval_type: GreenKernelEvalType,
        sources: &[T::Real],
        targets: &[T::Real],
        result: &mut [T],
    ) {
        check_dimensions_assemble(self, eval_type, sources, targets, result);
        assemble_targets(eval_type, sources, targets, self.omega, result, true);
    }

    fn assemble_pairwise_st(
        &self,
        eval_type: GreenKernelEvalType,
        sources: &[T::Real],
        targets: &[T::Real],
        result: &mut [T],
    ) {
        check_dimensions_assemble_diagonal(self, eval_type, sources, targets, result);
        let range_dim = component_count(eval_type);
        for index in 0..sources.len() / 3 {
            kernel_values(
                eval_type,
                &sources[3 * index..3 * index + 3],
                &targets[3 * index..3 * index + 3],
                self.omega,
                &mut result[range_dim * index..range_dim * (index + 1)],
            );
        }
    }

    fn domain_component_count(&self) -> usize {
        1
    }

    fn space_dimension(&self) -> usize {
        3
    }

    fn range_component_count(&self, eval_type: GreenKernelEvalType) -> usize {
        component_count(eval_type)
    }
}

fn component_count(eval_type: GreenKernelEvalType) -> usize {
    match eval_type {
        GreenKernelEvalType::Value => 1,
        GreenKernelEvalType::ValueDeriv => 4,
    }
}

fn kernel_values<T: RlstScalar<Complex = T>>(
    eval_type: GreenKernelEvalType,
    source: &[T::Real],
    target: &[T::Real],
    omega: T::Real,
    result: &mut [T],
) {
    let dx = target[0] - source[0];
    let dy = target[1] - source[1];
    let dz = target[2] - source[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 == T::Real::zero() {
        result.fill(T::zero());
        return;
    }

    let r = RlstScalar::sqrt(r2);
    let inv_r = T::Real::one() / r;
    let inv_4pi = num::cast::<f64, T::Real>(0.25 * f64::FRAC_1_PI()).unwrap();
    let value: T::Real = RlstScalar::exp(-omega * r) * inv_r * inv_4pi;
    result[0] = T::complex(value, T::Real::zero());

    if let GreenKernelEvalType::ValueDeriv = eval_type {
        let factor: T::Real = -value * (omega + inv_r) * inv_r;
        result[1] = T::complex(factor * dx, T::Real::zero());
        result[2] = T::complex(factor * dy, T::Real::zero());
        result[3] = T::complex(factor * dz, T::Real::zero());
    }
}

fn evaluate_targets<T>(
    eval_type: GreenKernelEvalType,
    sources: &[T::Real],
    targets: &[T::Real],
    charges: &[T],
    omega: T::Real,
    result: &mut [T],
    multithreaded: bool,
) where
    T: RlstScalar<Complex = T> + Send + Sync,
    T::Real: Send + Sync,
{
    let range_dim = component_count(eval_type);
    let evaluate = |(target_index, output): (usize, &mut [T])| {
        let target = &targets[3 * target_index..3 * target_index + 3];
        let mut values = [T::zero(); 4];
        for (source, charge) in sources.chunks_exact(3).zip(charges) {
            kernel_values(eval_type, source, target, omega, &mut values);
            for component in 0..range_dim {
                output[component] += values[component] * *charge;
            }
        }
    };
    if multithreaded {
        result
            .par_chunks_exact_mut(range_dim)
            .enumerate()
            .for_each(evaluate);
    } else {
        result
            .chunks_exact_mut(range_dim)
            .enumerate()
            .for_each(evaluate);
    }
}

fn assemble_targets<T>(
    eval_type: GreenKernelEvalType,
    sources: &[T::Real],
    targets: &[T::Real],
    omega: T::Real,
    result: &mut [T],
    multithreaded: bool,
) where
    T: RlstScalar<Complex = T> + Send + Sync,
    T::Real: Send + Sync,
{
    let range_dim = component_count(eval_type);
    let target_stride = range_dim * sources.len() / 3;
    let assemble = |(target_index, output): (usize, &mut [T])| {
        let target = &targets[3 * target_index..3 * target_index + 3];
        for (source_index, source) in sources.chunks_exact(3).enumerate() {
            kernel_values(
                eval_type,
                source,
                target,
                omega,
                &mut output[range_dim * source_index..range_dim * (source_index + 1)],
            );
        }
    };
    if multithreaded {
        result
            .par_chunks_exact_mut(target_stride)
            .enumerate()
            .for_each(assemble);
    } else {
        result
            .chunks_exact_mut(target_stride)
            .enumerate()
            .for_each(assemble);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rlst::c64;

    #[test]
    fn complex_value_and_derivative_match_theory() {
        let omega = 2.0;
        let source = [0.0, 0.0, 0.0];
        let target = [2.0, 0.0, 0.0];
        let expected = (-4.0_f64).exp() / (8.0 * std::f64::consts::PI);
        let expected_dx = -expected * (omega + 0.5);
        let mut result = [c64::new(0.0, 0.0); 4];

        ModifiedHelmholtz3dComplexKernel::<c64>::new(omega).greens_fct(
            GreenKernelEvalType::ValueDeriv,
            &source,
            &target,
            &mut result,
        );

        assert_relative_eq!(result[0].re, expected, epsilon = 1e-14);
        assert_relative_eq!(result[0].im, 0.0, epsilon = 1e-14);
        assert_relative_eq!(result[1].re, expected_dx, epsilon = 1e-14);
        assert_relative_eq!(result[2].re, 0.0, epsilon = 1e-14);
        assert_relative_eq!(result[3].re, 0.0, epsilon = 1e-14);
    }

    #[test]
    fn complex_charges_are_preserved() {
        let kernel = ModifiedHelmholtz3dComplexKernel::<c64>::new(1.5);
        let sources = [0.0, 0.0, 0.0];
        let targets = [1.0, 0.0, 0.0];
        let charge = c64::new(2.0, -3.0);
        let mut result = [c64::new(0.0, 0.0)];
        kernel.evaluate_st(
            GreenKernelEvalType::Value,
            &sources,
            &targets,
            &[charge],
            &mut result,
        );

        let value = (-1.5_f64).exp() / (4.0 * std::f64::consts::PI);
        assert_relative_eq!(result[0].re, 2.0 * value, epsilon = 1e-14);
        assert_relative_eq!(result[0].im, -3.0 * value, epsilon = 1e-14);
    }
}
