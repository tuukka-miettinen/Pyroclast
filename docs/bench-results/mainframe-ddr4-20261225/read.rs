// Linux, Ryzen 7 5700X. Read a private 1 GiB array. No hardware counters.
use std::sync::atomic::{AtomicBool, Ordering};
use std::{hint::black_box, sync::Barrier, thread, time::Instant};

#[inline(never)]
fn scan(block: &[u64]) -> u64 {
    block.iter().copied().fold(0u64, u64::wrapping_add)
}
fn main() {
    const N: usize = 1 << 27;
    let data: Vec<u64> = (0..N as u64).map(|i| i.wrapping_mul(123456789)).collect();
    let expected = (N as u64 / 2)
        .wrapping_mul(N as u64 - 1)
        .wrapping_mul(123456789);
    for workers in [1, 4, 8] {
        let start = Barrier::new(workers + 1);
        let done = Barrier::new(workers + 1);
        let mut times = Vec::new();
        let failed = AtomicBool::new(false);
        thread::scope(|s| {
            let (go, end, failed) = (&start, &done, &failed);
            for block in data.chunks_exact(N / workers) {
                s.spawn(move || {
                    for _ in 0..8 {
                        go.wait();
                        let sum = black_box(scan(black_box(block)));
                        end.wait();
                        let first = block[0] / 123456789;
                        let n = block.len() as u64;
                        let check = (n / 2)
                            .wrapping_mul(2 * first + n - 1)
                            .wrapping_mul(123456789);
                        // All workers must reach the next barrier even on a bad sum.
                        if sum != check {
                            failed.store(true, Ordering::Relaxed);
                        }
                    }
                });
            }
            for round in 0..8 {
                let t = Instant::now();
                start.wait();
                done.wait();
                let elapsed = t.elapsed().as_secs_f64();
                if round > 0 {
                    times.push((N * 8) as f64 / elapsed / 1e9);
                }
            }
        });
        assert!(!failed.load(Ordering::Relaxed), "read checksum mismatch");
        times.sort_by(f64::total_cmp);
        println!(
            "{} worker(s) median {:.2} GB/s, sorted trials {:.2?}",
            workers, times[3], times
        );
    }
    assert_eq!(scan(black_box(&data)), expected);
}
