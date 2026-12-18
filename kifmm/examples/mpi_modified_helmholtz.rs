use green_kernels::{traits::Kernel, types::GreenKernelEvalType};
use kifmm::modified_helmholtz::{distributed_evaluator, ModifiedHelmholtz3dComplexKernel};
use kifmm::traits::{
    field::TargetTranslation,
    fmm::{ChargeHandler, DataAccessMulti, EvaluateMulti},
    tree::{MultiFmmTree, SingleFmmTree, SingleTree},
};
use kifmm::tree::types::MortonKey;
use kifmm::tree::helpers::points_fixture;
use kifmm::{DataAccess, Evaluate, FftFieldTranslation, SingleNodeBuilder};
use mpi::collective::SystemOperation;
use mpi::traits::{Communicator, CommunicatorCollectives};
use rlst::{c64, RawAccess};
use std::io::{Read, Write};

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;
    let baseline = std::env::args().nth(1).expect("supply a baseline file");
    let n = 1024;
    let omega = 4.0;
    let sources = points_fixture::<f64>(n, None, None, Some(10));
    let targets = points_fixture::<f64>(n, None, None, Some(10));
    let charges: Vec<_> = (0..n)
        .map(|j| c64::new(1.0 + j as f64 / n as f64, (j as f64).sin()))
        .collect();
    if size == 1 {
        let mut serial = SingleNodeBuilder::new(false)
            .tree(sources.data(), targets.data(), None, Some(3), true)
            .unwrap()
            .parameters(
                &charges,
                &[10],
                ModifiedHelmholtz3dComplexKernel::new(omega),
                GreenKernelEvalType::Value,
                FftFieldTranslation::new(None),
                None,
            )
            .unwrap()
            .build()
            .unwrap();
        for factor in [1.0, -0.5] {
            let scaled: Vec<_> = charges.iter().map(|&q| q * factor).collect();
            serial.clear().unwrap();
            serial.attach_charges_unordered(&scaled).unwrap();
            serial.evaluate().unwrap();
            let mut values = vec![0.0_f64; 2 * n];
            for (&index, value) in serial
                .tree()
                .target_tree()
                .all_global_indices()
                .unwrap()
                .iter()
                .zip(serial.potentials().unwrap())
            {
                values[2 * index] = value.re;
                values[2 * index + 1] = value.im;
            }
            let mut file = std::fs::File::create(format!("{baseline}.{factor}")).unwrap();
            for value in values {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
            println!("ranks=1 charge_scale={factor} baseline saved");
        }
        return;
    }
    let start = rank * n / size;
    let end = (rank + 1) * n / size;
    let mut evaluator = distributed_evaluator(
        &world,
        &sources.data()[3 * start..3 * end],
        &targets.data()[3 * start..3 * end],
        &charges[start..end],
        omega,
        10,
        1,
        2,
    )
    .unwrap();
    let domain = MultiFmmTree::domain(evaluator.tree());
    let leaf = |p: &[f64]| MortonKey::from_point(p.try_into().unwrap(), domain, 3);
    let source_keys: Vec<_> = sources.data().chunks_exact(3).map(leaf).collect();
    let target_keys: Vec<_> = targets.data().chunks_exact(3).map(leaf).collect();
    for factor in [1.0, -0.5] {
        let scaled: Vec<_> = charges.iter().map(|&q| q * factor).collect();
        evaluator.clear().unwrap();
        evaluator
            .attach_charges_unordered(&scaled[start..end])
            .unwrap();
        evaluator.p2p().unwrap();
        let local_near = evaluator.potentials().unwrap().clone();
        evaluator
            .attach_charges_unordered(&scaled[start..end])
            .unwrap();
        evaluator.evaluate().unwrap();
        let indices = &evaluator.tree().target_tree().global_indices;
        let potentials = evaluator.potentials().unwrap();
        assert_eq!(indices.len(), potentials.len());
        let mut owned = vec![0i32; n];
        let mut values = vec![0.0; 2 * n];
        let mut near_values = vec![0.0; 2 * n];
        for ((&index, value), near) in indices.iter().zip(potentials).zip(&local_near) {
            owned[index] += 1;
            values[2 * index] = value.re;
            values[2 * index + 1] = value.im;
            near_values[2 * index] = near.re;
            near_values[2 * index + 1] = near.im;
        }
        let mut ownership = vec![0i32; n];
        world.all_reduce_into(&owned[..], &mut ownership[..], SystemOperation::sum());
        assert!(ownership.iter().all(|&count| count == 1));
        let mut computed = vec![0.0; 2 * n];
        world.all_reduce_into(&values[..], &mut computed[..], SystemOperation::sum());
        let mut computed_near = vec![0.0; 2 * n];
        world.all_reduce_into(&near_values[..], &mut computed_near[..], SystemOperation::sum());
        let mut direct = vec![c64::new(0.0, 0.0); n];
        ModifiedHelmholtz3dComplexKernel::new(omega).evaluate_st(
            GreenKernelEvalType::Value,
            sources.data(),
            targets.data(),
            &scaled,
            &mut direct,
        );
        let exact: Vec<_> = direct.iter().flat_map(|z| [z.re, z.im]).collect();
        let kernel = ModifiedHelmholtz3dComplexKernel::<c64>::new(omega);
        let exact_near: Vec<_> = targets.data().chunks_exact(3).zip(&target_keys)
            .flat_map(|(target, key)| {
                let mut neighbors = key.neighbors();
                neighbors.push(*key);
                let mut sum = c64::new(0.0, 0.0);
                for ((source, source_key), &charge) in
                    sources.data().chunks_exact(3).zip(&source_keys).zip(&scaled)
                {
                    if neighbors.contains(source_key) {
                        let mut value = [c64::new(0.0, 0.0)];
                        kernel.greens_fct(GreenKernelEvalType::Value, source, target, &mut value);
                        sum += value[0] * charge;
                    }
                }
                [sum.re, sum.im]
            }).collect();
        let far = subtract(&computed, &computed_near);
        let exact_far = subtract(&exact, &exact_near);
        if rank == 0 {
            println!("near_error={:.6e} far_error={:.6e}",
                relative_error(&computed_near, &exact_near), relative_error(&far, &exact_far));
        }
        let error = relative_error(&computed, &exact);
        let path = format!("{baseline}.{factor}");
        {
            let mut bytes = Vec::new();
            std::fs::File::open(path)
                .unwrap()
                .read_to_end(&mut bytes)
                .unwrap();
            assert_eq!(bytes.len(), 8 * computed.len());
            let serial: Vec<_> = bytes
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            let difference = relative_error(&computed, &serial);
            if rank == 0 {
                println!(
                    "ranks={size} charge_scale={factor} versus_one_rank={difference:.3e} versus_direct={error:.3e}"
                );
            }
            assert!(
                difference < 1e-7 && error < 1e-4,
                "rank-count relative difference {difference}, direct relative error {error}"
            );
        }
    }
}

fn subtract(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn relative_error(actual: &[f64], reference: &[f64]) -> f64 {
    let error: f64 = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let norm: f64 = reference.iter().map(|x| x.powi(2)).sum();
    (error / norm).sqrt()
}
