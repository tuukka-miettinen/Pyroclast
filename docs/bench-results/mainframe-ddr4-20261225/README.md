# Testing faster DDR4 on Mainframe

**December 26 update.** All four DIMMs now report 3200 MT/s.
The [new measurements](../mainframe-ddr4-3200-20261226/README.md)
compare memory speeds on the same binary and then compare builds at 3200.
Benchmark success alone cannot establish memory stability.

**Original test plan.** Test the existing 96 GiB at **2400**, then
**2666 MT/s**. Keep a change only if NemoChonk improves consistently
and the memory tests are clean. The [CPU comparison](#would-a-5950x-help)
explains where more cores could help. Allow time for reboots and several
hours for memory testing. You will need physical access.

| Step | Where | Pass condition |
| --- | --- | --- |
| [Record a baseline](#1-record-a-baseline) | Ubuntu | Verify 2133 MT/s and an idle server |
| [Prepare a recovery path](#2-prepare-a-recovery-path) | At the machine | Memtest86+ boots at the original settings and reports zero errors |
| [Test one speed](#3-test-one-speed) | ASUS UEFI | Memory training completes and the intended rate is retained |
| [Check stability](#4-check-stability) | Before normal use | Zero memory errors, clean cold boots and no new hardware errors |
| [Compare results](#5-compare-results) | Ubuntu | Faster real requests across repeat runs with the same server settings |

## 1. Record a baseline

Mainframe uses an ASUS ROG Strix X570-E Gaming, BIOS 5044, Ryzen 7 5700X
and Radeon RX 7900 XTX 24 GiB. Each memory channel has 48 GiB. Leave
the modules in these slots. These are the stored profiles and the
firmware’s configured rate on 25 December 2026.

| Slots | Pair | Ranks per stick | Standard rate | XMP profiles | Configured |
| --- | --- | ---: | ---: | --- | ---: |
| A1 + B1 | 2 × 32 GiB Kingston `KF3200C16D4/32GX` | 2 | 2400 | 3200 and 3000 | 2133 |
| A2 + B2 | 2 × 16 GiB G.Skill `F4-3600C16-16GTZN` | 2 | 2133 | 3600 | 2133 |

Rates are in MT/s. Both pairs store 1.35 V XMP profiles. Each profile
describes one kit. The 3200 label is accurate for the Kingston pair.
The combined set needs one stable configuration. [AMD lists DDR4-2667 for four dual-rank modules and DDR4-3200 for two](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-7-5700x.html).
Even 2400 exceeds the G.Skill pair’s base profile. The CPU specification
alone cannot guarantee stability with these mixed kits.

On Mainframe, read the firmware records and check the service.
Look for four matching
`CONFIGURED_SPEED_MTS` values.

```bash
cd ~/opt/pyroclast-combined
udevadm info -q property -p /sys/devices/virtual/dmi/id |
  grep -E '^MEMORY_DEVICE_[0-9]+_(LOCATOR|SIZE|PART_NUMBER|RANK|CONFIGURED_SPEED_MTS)='
python3 -B docs/bench-results/mainframe-ddr4-20261225/measure.py
```

Pause agent traffic and let queued work finish. Take a fresh 2133
baseline with [step 5](#5-compare-results). The [earlier measurements](#mainframe-baseline-at-2133-mts)
used a different prefill workload and no pauses.
Reserve downtime for the next steps. Reboots disconnect SSH.

## 2. Prepare a recovery path

1. Back up important data and keep any disk recovery key handy. Connect
   a keyboard to Mainframe and a display to the **Radeon**. Have physical access
   before changing firmware settings.
2. Prepare a spare USB stick. Mainframe has Memtest86+ 8.00 installed,
   including a bootable x64 ISO. Its GRUB menu is hidden with a zero
   timeout. On a Mac, use the existing ISO or copy the installed image
   into a new folder. Replace `mainframe-ai` with your SSH alias as needed.

   ```bash
   image_dir=$(mktemp -d ~/Downloads/mainframe-memory.XXXXXX) &&
     scp 'mainframe-ai:/usr/lib/memtest86+/memtest86+x64.iso' "$image_dir/" &&
     open "$image_dir"
   ```

3. Use [Etcher](https://etcher.balena.io/) to flash the ISO to the
   spare USB stick. **This erases the selected drive.** Confirm the
   device and capacity before flashing. [Memtest86+ requires writing
   the disk image](https://www.memtest.org/readme). Dragging the ISO
   onto a formatted drive leaves it unbootable.
4. Insert the USB stick in Mainframe. Reboot and tap **F8** at the
   ASUS logo. Choose the UEFI entry for that stick. Use the standard
   full-memory tests. Confirm that roughly 96 GiB is present. Complete
   one pass at 2133 before experimenting. If the original settings
   already produce errors, stop here and diagnose the hardware.
5. Press **Esc** to restart, then **Delete** or **F2** to enter setup.
   Press **F7** for Advanced Mode. Under **Tool → ASUS User Profile**,
   save the working settings to an unused slot, for example
   `stable-2133`. Photograph boot, storage, fan and memory settings
   so you can restore them even after a reset.

See the ASUS manual for [boot selection](https://dlcdnets.asus.com/pub/ASUS/mb/SocketAM4/ROG_STRIX_X570-E_GAMING/E15826_ROG_STRIX_X570-E_GAMING_UM_v2_WEB.pdf#page=73)
and [profile storage](https://dlcdnets.asus.com/pub/ASUS/mb/SocketAM4/ROG_STRIX_X570-E_GAMING/E15826_ROG_STRIX_X570-E_GAMING_UM_v2_WEB.pdf#page=75).

## 3. Test one speed

Open [**Ai Tweaker → Memory Frequency**](https://dlcdnets.asus.com/pub/ASUS/mb/SocketAM4/ROG_STRIX_X570-E_GAMING/E15826_ROG_STRIX_X570-E_GAMING_UM_v2_WEB.pdf#page=66).
Firmware may label the entries “DDR4-2400MHz” and “DDR4-2666MHz”.

1. Use **Ai Overclock Tuner → Auto** and leave **D.O.C.P. off**.
   Leave timings, DRAM and SoC voltages, FCLK and UCLK on Auto.
   Keep CPU settings unchanged. If you have existing manual tuning,
   record it first. Either kit’s XMP profile can be unstable with the
   other pair installed.
2. Change only **Memory Frequency** to **DDR4-2400**. Press **F10**,
   review the list of changes, then save. Let training finish. Several
   restarts or a blank screen for a few minutes can occur.
3. At the next ASUS logo press **F8** and boot Memtest86+ again.
   Complete [step 4](#4-check-stability) before starting Ubuntu for normal use.
4. Repeat for **2666** or **2667**, whichever the BIOS offers. They
   represent the same setting. This is my first target for daily use.
5. **Optional overclocking.** After a clean 2666 trial, try **2933**,
   then **3000**, then **3200** individually. Each is beyond AMD’s
   rating for four dual-rank DIMMs. Skip this stage if uninterrupted agent
   service matters more than a possible speed gain. If a step fails,
   return to the last stable setting. Leave voltage tuning out of this test.

## 4. Check stability

- **Test each speed.** Run at least one complete [Memtest86+](https://www.memtest.org/)
  pass using all default tests. The acceptable error count is **zero**.
  Intermittent faults can take longer to surface.
- **Retest the setting you intend to keep.** I would run at least four
  complete passes, preferably overnight, then test
  two cold starts. Verify that memory training succeeds both times.
  After a clean result, press **Esc** to restart, remove the USB
  stick and boot Ubuntu.
- **Check the actual rate and capacity.** Repeat the firmware check after
  every boot. A board can recover silently at 2133. A1 and B1 should still have 32 GiB each and A2 and B2
  should have 16 GiB each. A 1600 MHz memory
  clock corresponds to 3200 MT/s with DDR.
- **Check the kernel log** after boot and again after the model
  benchmark. Inspect new machine-check or corrected memory errors.
  A line announcing a driver alone is normal. A clean log cannot prove
  stability. If normal log access is restricted, use an administrator
  account to inspect the messages.

```bash
journalctl -k -b --no-pager | grep -Ei 'hardware error|machine check|mce:|edac|corrected error'
```

### If a test fails or the screen stays black

Stop on the first memory error, freeze, spontaneous reset or new
hardware fault. Avoid writing important data at that setting. If setup
opens, load the saved profile or restore the last known-good frequency
and test it again. A successful boot alone is insufficient.

If the board still will not enter setup after allowing time for training,
follow [ASUS section 1.1.7, Clear RTC RAM](https://dlcdnets.asus.com/pub/ASUS/mb/SocketAM4/ROG_STRIX_X570-E_GAMING/E15826_ROG_STRIX_X570-E_GAMING_UM_v2_WEB.pdf#page=24).
Shut the machine down, switch the PSU off and **unplug the power cord**.
Only after identifying the exact two **CLRTC** pins from the manual,
bridge those two pins briefly as illustrated. Remove the tool **before**
restoring power. If you cannot identify the pins confidently, stop.
A reset clears firmware settings. Recheck storage mode, boot order,
security and fan settings against your photos before starting Ubuntu.

<details>
<summary>Optional check of the Kingston pair’s 3200 rating</summary>

If 3200 fails with four sticks, that alone does not identify a faulty
module. To isolate the Kingston kit, restore Auto, shut down, disconnect
power and follow the [ASUS DIMM diagram](https://dlcdnets.asus.com/pub/ASUS/mb/SocketAM4/ROG_STRIX_X570-E_GAMING/E15826_ROG_STRIX_X570-E_GAMING_UM_v2_WEB.pdf#page=19).
Fit only the matching Kingston pair in **A2 and B2**. Test at the default
speed first, then select the Kingston 3200 profile in D.O.C.P. if the
BIOS lists it. Check the displayed rate before saving. Use Memtest86+
for this check and restore Auto before reinstalling all four sticks
with the power disconnected.

This leaves 64 GiB and changes the number of ranks per channel. A pass
here says nothing conclusive about the mixed 96 GiB setup. The benchmark
below expects four sticks. Leave the [82 GiB DeepSeek profile](../../../LINUX.md#using-deepseek-as-an-alternate-model)
off during the two-stick test.

</details>

## 5. Compare results

Wait for the usual NemoChonk service to be ready and idle. Leave
Hermes and other clients paused during each trial. Use the same
executable, model, profile, thread count, GPU temperature target and
warm-up routine at every speed. Run from the fork root on Mainframe.

```bash
python3 -B docs/bench-results/mainframe-ddr4-20261225/measure.py --run
```

You can run the same test from a Mac with a configured SSH alias.

```bash
ssh mainframe-ai 'cd ~/opt/pyroclast-combined && python3 -B docs/bench-results/mainframe-ddr4-20261225/measure.py --run'
```

The [test client](measure.py) uses the running server on port 8083.
It sends three rounds each of [uncached code](../../../tools/bench_prefill.py),
[standard prompts](../../../tools/bench.py) and [eight simultaneous
requests](../../../tools/bench_agents.py), plus 12 sanity checks.
Fresh prompt markers limit cache reuse.
It starts below 75 °C on all three GPU sensors. If a sensor fails or
reports 90 °C, the script stops the **benchmark client**. The service keeps
its own temperature target. Sampling cannot guarantee a hard ceiling.

An early version of the test sent eight simultaneous 4K code prompts.
One trial hit 90 °C there and a later trial reached 90 °C during
sanity checks. I excluded both. A separate trial stopped when another client
arrived. The final procedure uses one 1K client, a warm-up,
four-second pauses between standard requests (`--pause-seconds 4`)
and a five-second pause before the eight-client test. The timer
excludes those pauses. The eight clients each request up to 128 tokens.

Allow about three minutes per trial on this system. Successful runs write
`~/.local/state/pyroclast/ram-tests/ddr4-*/summary.json` with the
configured rate, temperatures and medians. A partial directory without
a summary is an invalid trial. Check the console for other traffic,
a failed sanity check, cached input or a thermal stop. Let the machine
cool before repeating. These performance tests cannot replace Memtest86+.

### Mainframe baseline at 2133 MT/s

The [original 2133 trial](reference/summary.json) on 25 December 2026
ran the full [code prefill sweep](reference/prefill.json), followed
by the [standard benchmark](reference/standard/2026-12-25-pyroclast-xtx-164034/results.json)
and [eight clients](reference/agents.json), all without cooling pauses.
It passed all 12 sanity checks and peaked at 88 °C on the GPU junction.
This first trial covered only 2133 MT/s. Treat these numbers as a reference.
Use the final, paced test on both sides of any speed comparison.

| Metric | Median of three rounds |
| --- | ---: |
| 1K code, time to first token | 606 ms |
| Short generation | 121.0 tok/s |
| 4K prefill | 4,170 tok/s |
| 16K prefill | 4,823 tok/s |
| Eight clients combined | 223.2 tok/s |

The three eight-client results ranged from 153.6 to 240.2 tok/s at
the same memory speed. One fast run is weak evidence.

The 1K result measures time from submission to first output for one
uncached code prompt. Lower is better. Short decode measures generation
after the first token. Prefill counts freshly read tokens per second.
The eight-client figure includes queueing and prompt processing.
Higher is better for these rates. The standard test checks 12 synthetic
answers. It can count a generation capped at 512 tokens for timing.

The live [v0.5.5 build](https://github.com/tuukka-miettinen/Pyroclast/commit/28b074bc6114411f11d4ee32fe8d7e95b515f6aa)
used NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE, MTP,
FP16 KV, AVX2, eight CPU threads, eight slots, 524,288 tokens,
64 checkpoints, 32 swaps, 2 GiB reserved, huge pages and the existing
agent expert profile on Ubuntu 26.04, ROCm 7.1. The live GPU hotspot
target was **81 °C**. Other [v0.5.11 tests](../mainframe-upstream-0511-20261225/README.md)
used 77 °C. Their rates are unsuitable as controls for this RAM test.

<details>
<summary>Exact server settings for this trial</summary>

```text
PYROCLAST_HOTSPOT_C=81 PYROCLAST_HUGEPAGES=1
Expert profile SHA-256 7c94a4bd7f8da054c6e3a4b3b2288bcbd2f645feba3fa0e34b7af9d91f417c40
Binary SHA-256 9ba8b94fa2bc8bf76eb4f6677eb9b5b732ce9ef872c34cf7d9dd85b297787b76
serve --ctx 524288 --checkpoints 64 --threads 8 --reserve 2
      --prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --swaps 32
      --memory 320 --belt 3 --prefill-flush-events 32 --prefill-stage-parts 32
      --prefill-ahead on --tail-checkpoint on --port 8083,8082 --tailscale on
```

</details>

Run at least twice at 2133 and twice at the candidate speed. Return to
2133 for a final check. Treat a difference within the spread of repeated
runs as inconclusive. If the results are close, prefer the lower stable
rate. For interactive use, prioritize time to first token. For batch
jobs, compare total eight-client throughput.

### Optional memory read check

Run separately when the machine is idle. On Mainframe the test is
already built locally. The command allocates 1 GiB for a few seconds.

```bash
nice -n 16 taskset -c 0-7 ~/.local/state/pyroclast/ram-tests/read-1g
```

To rebuild [read.rs](read.rs) outside Git, put the [Linux toolchain](../../../LINUX.md#build-and-run-on-linux)
on the path. Logical CPUs 0–7 on this 5700X cover the eight physical cores. Check with
`lscpu -p=cpu,core` before using that mask elsewhere.

```bash
source tools/env-mainframe.sh
work=$(mktemp -d)
rustc --edition 2021 -O -C target-cpu=x86-64-v3 \
  -C linker="${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER:-cc}" \
  docs/bench-results/mainframe-ddr4-20261225/read.rs -o "$work/read" &&
  nice -n 16 taskset -c 0-7 "$work/read"
```

The probe sums a private 1 GiB array and checks the result. It measures
sequential reads in decimal GB/s. With Rust 1.99.1, the idle service
and DDR4-2133, two runs gave the following medians of seven reads after
one warm-up. [Raw timings](read-2133.txt) show each sample.

| Readers | Trial 1, GB/s | Trial 2, GB/s |
| ---: | ---: | ---: |
| 1 | 27.03 | 26.66 |
| 4 | 28.64 | 28.68 |
| 8 | 27.16 | 27.12 |

Two 64-bit channels have a theoretical ceiling of 34.1 GB/s at 2133,
42.7 GB/s at 2667 and 51.2 GB/s at 3200. These are arithmetic limits
(rate × 16 bytes). Neither the ceiling nor this simple read test
predicts model throughput.

## Would a 5950X help?

**Possibly for short requests and CPU work running alongside the model.**
The extra cores can accelerate computation, but the memory controller
still has to drive four dual-rank modules. A swap cannot guarantee
stable DDR4-3200 or a specific increase in tokens per second.

- In an earlier [instrumented run on this 5700X](../mainframe-agent-20261224/README.md#standard-benchmark-and-profiling),
  a 1,027-token prompt took 808 ms. The GPU waited 306 ms for CPU
  experts. That includes compute and memory access. More CPU throughput
  could reduce part of that delay. At roughly 4K, 8K and 16K the
  measured CPU wait was just 0.2 ms per prompt. CPU work overlapped
  GPU work there. These figures describe prompt processing only.
- The [Ryzen 9 5950X](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-9-5950x.html)
  has 16 cores and a 105 W default TDP. The [5700X](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-7-5700x.html)
  has eight cores and a 65 W default TDP. Both use [dual-channel DDR4](https://www.kitguru.net/components/cpu/luke-hill/amd-ryzen-9-5950x-zen-3-cpu-review/).
  Doubling cores leaves the memory channel count unchanged. Four
  readers already reached the best rate in this particular read test.
- The service explicitly sets `--threads 8`. A CPU swap alone leaves
  that worker limit in place. If testing a 5950X, keep the same stable
  RAM settings, compare eight threads first, then try 12 and 16 in
  separate starts. Keep `--parallel 8` fixed. [CPU threads](../../../LINUX.md#implementation)
  and simultaneous request slots control different things. Verify CPU
  cooling and board support before upgrading. No 5950X was tested here.
- Adding capacity addresses a different constraint. More RAM can help
  if data has to come from storage. [DeepSeek](../mainframe-deepseek-20261225/README.md#day-to-day-128k-profile)
  has SSD-backed experts and a separate RAM budget. Use a separate
  experiment for it. Keep the full 96 GiB for these comparisons.
