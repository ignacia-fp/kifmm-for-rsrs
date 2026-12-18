"""Patch the isolated KiFMM source, retaining a runtime baseline switch."""
from pathlib import Path

p = Path('kifmm/src/fmm/field_translation/source_to_target/fft/single_node.rs')
s = p.read_text()


def replace(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError(f'Expected one occurrence of {old[:100]!r}')
    s = s.replace(old, new, 1)


replace('                let nzeros = 8; // pad amount', '''                // Keep the old path for an A/B benchmark in the same executable.
                let optimise = std::env::var_os("KIFMM_M2L_BASELINE").is_none();
                let profile = std::env::var_os("KIFMM_M2L_PROFILE").is_some();
                let phase_start = std::time::Instant::now();
                let nzeros = 8; // pad amount''')
replace('                let chunk_size_pre_proc = chunk_size(nsources_parents, max_chunk_size);', '''                // With one large chunk per level, Rayon has no FFT parallelism.
                let fft_chunk_limit = if optimise {
                    max_chunk_size.min(nsources_parents.div_ceil(rayon::current_num_threads()).max(1))
                } else { max_chunk_size };
                let chunk_size_pre_proc = chunk_size(nsources_parents, fft_chunk_limit);''')
replace('                // 1. Compute FFT of all multipoles in source boxes at this level', '''                // Read the immutable displacement lists once, outside frequency loops.
                let displacements = all_displacements.iter()
                    .map(|list| list.read().unwrap()).collect::<Vec<_>>();
                let active_pairs = if optimise {
                    displacements.iter().map(|list| list.iter().enumerate()
                        .filter_map(|(j, &d)| (d < n_sources).then_some((j, d)))
                        .collect::<Vec<_>>()).collect::<Vec<_>>()
                } else { Vec::new() };
                let preparation_seconds = phase_start.elapsed().as_secs_f64();
                let phase_start = std::time::Instant::now();
                // 1. Compute FFT of all multipoles in source boxes at this level''')
replace('''                            // Re-order the temporary buffer into frequency order before flushing to main memory
                            let signal_hat_chunk_f_buffer =''', '''                            if optimise {
                                // Each Rayon task owns disjoint source siblings at every frequency.
                                // Scatter directly from the FFT output instead of staging a transpose.
                                let sibling_offset = i * NSIBLINGS * chunk_size_pre_proc;
                                unsafe {
                                    let ptr = signals_hat_f_ptr;
                                    for frequency in 0..size_out {
                                        let head = ptr.raw.add(frequency * (n_sources + nzeros) + sibling_offset);
                                        let dst = std::slice::from_raw_parts_mut(head, NSIBLINGS * chunk_size_pre_proc);
                                        for (j, value) in dst.iter_mut().enumerate() {
                                            *value = signal_hat_chunk_c[size_out * j + frequency];
                                        }
                                    }
                                }
                                return;
                            }

                            // Re-order the temporary buffer into frequency order before flushing to main memory
                            let signal_hat_chunk_f_buffer =''')
replace('                // 2. Compute the Hadamard product', '''                let forward_seconds = phase_start.elapsed().as_secs_f64();
                let phase_start = std::time::Instant::now();
                // 2. Compute the Hadamard product''')
replace('''                            (0..ntargets_parents).step_by(chunk_size_kernel).for_each(''', '''                            if optimise {
                                // Each frequency owns its entire target slice. Skip missing
                                // source parents, which otherwise multiply an all-zero vector.
                                for (halo, pairs) in active_pairs.iter().enumerate() {
                                    let kernel = &kernel_data_ft[freq * NHALO + halo];
                                    let kernel: &[<Scalar as AsComplex>::ComplexType; NSIBLINGS_SQUARED] =
                                        kernel.as_slice().try_into().unwrap();
                                    for &(target, displacement) in pairs {
                                        let src: &[<Scalar as AsComplex>::ComplexType; NSIBLINGS] =
                                            signal_hat_f[displacement..displacement+NSIBLINGS].try_into().unwrap();
                                        let dst: &mut [<Scalar as AsComplex>::ComplexType; NSIBLINGS] =
                                            (&mut check_potential_hat_f[target*NSIBLINGS..(target+1)*NSIBLINGS]).try_into().unwrap();
                                        <Scalar as AsComplex>::ComplexType::hadamard8x8(
                                            self.isa, kernel, src, dst, scale);
                                    }
                                }
                                return;
                            }
                            (0..ntargets_parents).step_by(chunk_size_kernel).for_each(''')
replace('''let displacements = &all_displacements[i].read().unwrap()
                                            [chunk_start..chunk_end];''', '''let displacements = &displacements[i][chunk_start..chunk_end];''')
replace('                // 3. Post process to find local expansions at target boxes', '''                let hadamard_seconds = phase_start.elapsed().as_secs_f64();
                let phase_start = std::time::Instant::now();
                // 3. Post process to find local expansions at target boxes''')
replace('''                    check_potential
                        .par_chunks_exact(NSIBLINGS * size_in)''', '''                    if profile {
                        eprintln!("M2L_FFT level={level} optimise={optimise} forward={forward_seconds:.6} hadamard={hadamard_seconds:.6} inverse={:.6}", phase_start.elapsed().as_secs_f64());
                    }
                    check_potential
                        .par_chunks_exact(NSIBLINGS * size_in)''')
replace('''                Ok(())
            }
            FmmEvalType::Matrix''', '''                if profile {
                    eprintln!("M2L_PROFILE level={level} optimise={optimise} source_parents={nsources_parents} target_parents={ntargets_parents} fft_chunk={chunk_size_pre_proc} active_parent_pairs={} padded_parent_pairs={} preparation={preparation_seconds:.6} forward={forward_seconds:.6} hadamard={hadamard_seconds:.6} postprocess={:.6}",
                        displacements.iter().map(|list| list.iter().filter(|&&d| d < n_sources).count()).sum::<usize>(),
                        NHALO * ntargets_parents, phase_start.elapsed().as_secs_f64());
                }
                Ok(())
            }
            FmmEvalType::Matrix''')
p.write_text(s)
print(f'Applied M2L optimisation and phase profiling to {p}')
