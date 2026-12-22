// Rows of a table that stays on the SSD, for PCs whose RAM cannot hold it. Qwen4's n-gram table takes 10.7 to 20.3 GiB, and a token
// needs 16 rows of about 100 bytes from it. Many pages are read at the same time, which is what an SSD is good at; rows that were
// read lately stay in a small cache. The bytes are those of the file, so nothing changes but the time.
//
// Nothing here makes the GPU wait: the engine launches what needs the rows only once they are there. A kernel that waits for a drive
// which takes seconds to answer would be killed by Windows, and the driver with it.
use crate::gguf::{open_raw, Aligned};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

const SHARDS: usize = 64;
pub const CACHE: usize = 128 << 20; // bytes of rows
const SLOWEST: f64 = 2000.0; // reads per second: SSDs manage 50,000 and more, hard disks a few hundred
/// Measuring only: tables opened from now on leave the drive alone between requests.
#[cfg(not(windows))]
static AWAKE_OFF: AtomicBool = AtomicBool::new(false);

/// Where the table is: the file, where in it, bytes per row, rows.
#[derive(Clone)]
pub struct Place { pub path: PathBuf, pub off: u64, pub row: usize, pub rows: usize }

struct Shard { tags: Vec<u32>, data: Vec<u8> }
struct Shared { place: Place, queue: Mutex<VecDeque<Arc<Batch>>>, wake: Condvar, ready: AtomicUsize, shards: Vec<Mutex<Shard>>, per: usize,
    /// when the rows of a token were last asked for, in ms since `born` and one more; 0: never
    token: AtomicUsize, born: std::time::Instant }
pub struct Rows { s: Arc<Shared>, /// random reads per second, measured at the start
    pub speed: f64 }

struct Job { row: u32, from: u32, n: u32 }
/// Rows on their way. Whoever drops it early loses nothing but the rows.
pub struct Batch { jobs: Vec<Job>, to: Vec<usize>, own: Vec<u8>, next: AtomicUsize, left: AtomicUsize, bad: AtomicBool }
impl Batch {
    /// Waits until all rows are there.
    pub fn wait(&self) {
        let mut n = 0u32;
        while self.left.load(Acquire) > 0 { n += 1; if n > 20_000 { std::thread::sleep(std::time::Duration::from_micros(50)); } else { std::hint::spin_loop(); } }
        if self.bad.load(Acquire) { panic!("reading the model file failed: is the drive still there?"); }
    }
    /// The rows, if they were not to go anywhere else.
    pub fn own(&self) -> &[u8] { self.wait(); &self.own }
}

impl Shared {
    /// Copies the row if the cache has it.
    fn cached(&self, row: u32, to: *mut u8) -> bool {
        let (s, i) = (row as usize % SHARDS, row as usize / SHARDS % self.per);
        let g = self.shards[s].lock().unwrap();
        if g.tags[i] != row { return false; }
        unsafe { std::ptr::copy_nonoverlapping(g.data.as_ptr().add(i * self.place.row), to, self.place.row) };
        true
    }
    fn keep(&self, row: u32, x: &[u8]) {
        let (s, i) = (row as usize % SHARDS, row as usize / SHARDS % self.per);
        let mut g = self.shards[s].lock().unwrap();
        g.tags[i] = row;
        let n = self.place.row;
        g.data[i * n..][..n].copy_from_slice(x);
    }
    /// The whole pages a row lies in, and where in them it begins.
    fn pages(&self, row: u32) -> (u64, usize, usize) {
        let off = self.place.off + row as u64 * self.place.row as u64;
        let skip = (off & 4095) as usize;
        (off & !4095, skip, (skip + self.place.row).next_multiple_of(4096))
    }
    /// The next row to read, from the oldest batch that has one left. Without `wait`, None if there is nothing to do.
    fn job(&self, wait: bool) -> Option<(Arc<Batch>, usize)> {
        let mut q = self.queue.lock().unwrap();
        loop {
            while let Some(b) = q.front() {
                let i = b.next.fetch_add(1, Relaxed);
                if i < b.jobs.len() { return Some((b.clone(), i)); }
                q.pop_front();
            }
            if !wait { return None; }
            q = self.wake.wait(q).unwrap();
        }
    }
    /// `x` is the row of job `i`, or None if the drive did not give it.
    fn over(&self, b: &Batch, i: usize, x: Option<&[u8]>) {
        let j = &b.jobs[i];
        match x {
            Some(x) => { for &t in &b.to[j.from as usize..][..j.n as usize] { unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), t as *mut u8, x.len()) }; } self.keep(j.row, x); }
            None => b.bad.store(true, Release),
        }
        b.left.fetch_sub(1, AcqRel);
    }
}

/// Windows: a few threads with many reads in flight each. A thread for every read cost a third of the speed.
#[cfg(windows)]
mod drive {
    use super::*;
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    pub const THREADS: usize = 8;
    const DEPTH: usize = 64;
    #[repr(C)] #[derive(Clone, Copy)] struct Over { internal: usize, high: usize, off: u32, off_high: u32, event: isize }
    #[repr(C)] #[derive(Clone, Copy)] struct Entry { key: usize, over: *mut Over, internal: usize, bytes: u32 }
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateIoCompletionPort(file: isize, port: isize, key: usize, threads: u32) -> isize;
        fn ReadFile(file: isize, to: *mut u8, n: u32, got: *mut u32, over: *mut Over) -> i32;
        fn GetQueuedCompletionStatusEx(port: isize, e: *mut Entry, most: u32, n: *mut u32, ms: u32, alert: i32) -> i32;
        fn GetLastError() -> u32;
    }
    impl Shared {
        pub fn work(&self) {
            // FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING
            let f = std::fs::OpenOptions::new().read(true).custom_flags(0x6000_0000).open(&self.place.path);
            let port = f.as_ref().map_or(0, |f| unsafe { CreateIoCompletionPort(f.as_raw_handle() as isize, 0, 0, 1) });
            self.ready.fetch_add(1, AcqRel);
            let h = match &f { Ok(f) if port != 0 => f.as_raw_handle() as isize, _ => { while let Some((b, i)) = self.job(true) { self.over(&b, i, None); } return } };
            let mut buf = Aligned::new();
            buf.reserve(DEPTH * 8192);
            let base = buf.slice().as_mut_ptr();
            let mut over = vec![Over { internal: 0, high: 0, off: 0, off_high: 0, event: 0 }; DEPTH];
            let over = over.as_mut_ptr(); // the kernel writes here: from now on only through this pointer
            let mut doing: Vec<Option<(Arc<Batch>, usize, usize)>> = vec![None; DEPTH]; // batch, job, tries
            let mut free: Vec<usize> = (0..DEPTH).collect();
            let mut e = [Entry { key: 0, over: std::ptr::null_mut(), internal: 0, bytes: 0 }; 64];
            // begins the read of slot `s`; false: the drive refused
            let begin = |s: usize, row: u32| unsafe {
                let (at, _, n) = self.pages(row);
                *over.add(s) = Over { internal: 0, high: 0, off: at as u32, off_high: (at >> 32) as u32, event: 0 };
                ReadFile(h, base.add(s * 8192), n as u32, std::ptr::null_mut(), over.add(s)) != 0 || GetLastError() == 997 // ERROR_IO_PENDING
            };
            // tries again a little later, or gives up
            let again = |s: usize, doing: &mut Vec<Option<(Arc<Batch>, usize, usize)>>, free: &mut Vec<usize>| {
                loop {
                    let (b, i, tries) = doing[s].as_mut().unwrap();
                    if *tries == 3 { self.over(b, *i, None); doing[s] = None; free.push(s); return; }
                    *tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    if begin(s, b.jobs[*i].row) { return; }
                }
            };
            loop {
                while let Some(&s) = free.last() {
                    let Some((b, i)) = self.job(free.len() == DEPTH) else { break };
                    free.pop();
                    let row = b.jobs[i].row;
                    doing[s] = Some((b, i, 0));
                    if !begin(s, row) { again(s, &mut doing, &mut free); }
                }
                let mut n = 0;
                if unsafe { GetQueuedCompletionStatusEx(port, e.as_mut_ptr(), e.len() as u32, &mut n, u32::MAX, 0) } == 0 { continue; }
                for x in &e[..n as usize] {
                    let s = unsafe { x.over.offset_from(over) } as usize;
                    let (b, i, _) = doing[s].as_ref().unwrap();
                    let (_, skip, _) = self.pages(b.jobs[*i].row);
                    // `internal` is the status, 0 = success; only the end of the file cuts a read short
                    if unsafe { (*over.add(s)).internal } == 0 && x.bytes as usize >= skip + self.place.row {
                        self.over(b, *i, Some(unsafe { std::slice::from_raw_parts(base.add(s * 8192 + skip), self.place.row) }));
                        doing[s] = None;
                        free.push(s);
                    } else { again(s, &mut doing, &mut free); }
                }
            }
        }
    }
}

/// Elsewhere: a thread for every read in flight; they sleep almost all the time. How they read was measured on one drive (Crucial
/// T500, Linux, docs/bench-results/2026-12-22-iquants-on-main): `tests::drive` says what another one does.
#[cfg(not(windows))]
mod drive {
    use super::*;
    use crate::gguf::{open_raw, pread};
    use std::time::{Duration, Instant};
    pub const THREADS: usize = 128;
    /// The rows of a batch are sorted, and a drive answers far fewer of them when those it is asked for at the same time lie side by
    /// side. So the threads take them in long strides through the list: job `k` of `n` is this one.
    fn far(k: usize, n: usize) -> usize { k * if n % 4099 == 0 { 65537 } else { 4099 } % n }
    impl Shared {
        /// A row across two pages is two reads of one page: one read of both slows the drive's other answers down.
        fn read<'a>(&self, f: &std::fs::File, row: u32, buf: &'a mut Aligned) -> std::io::Result<&'a [u8]> {
            let (at, skip, n) = self.pages(row);
            let (b, end) = (&mut buf.slice()[..n], skip + self.place.row);
            for page in (0..end).step_by(4096) {
                let (mut got, need) = (0, (end - page).min(4096));
                while got < need { let n = pread(f, &mut b[page + got..page + 4096], at + (page + got) as u64)?; if n == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); } got += n; }
            }
            Ok(&b[skip..end])
        }
        /// Keeps the drive from resting: one that has not been asked for 10 ms takes four times as long for the 16 rows of a token,
        /// and one that has rested for three seconds reads its next 65,536 rows at less than half the speed. So a row every 0.5 ms
        /// while an answer is written, and one a second at all other times.
        pub fn awake(&self) {
            let Ok(f) = open_raw(&self.place.path, true) else { return };
            let mut buf = Aligned::new();
            buf.reserve(8192);
            let (mut x, mut last) = (0x9E3779B97F4A7C15u64, Instant::now());
            loop {
                let (t, now) = (self.token.load(Relaxed), self.born.elapsed().as_millis() as usize + 1);
                let writing = t != 0 && now - t.min(now) < 50;
                if writing || last.elapsed() >= Duration::from_secs(1) {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    let _ = self.read(&f, (x % self.place.rows as u64) as u32, &mut buf);
                    last = Instant::now();
                }
                std::thread::sleep(if writing { Duration::from_micros(500) } else { Duration::from_millis(20) });
            }
        }
        pub fn work(&self) {
            let f = open_raw(&self.place.path, true);
            self.ready.fetch_add(1, AcqRel);
            let mut buf = Aligned::new();
            buf.reserve(8192);
            while let Some((b, k)) = self.job(true) {
                let i = far(k, b.jobs.len());
                let mut tries = 0;
                loop {
                    match f.as_ref().ok().and_then(|f| self.read(f, b.jobs[i].row, &mut buf).ok()) {
                        Some(x) => { self.over(&b, i, Some(x)); break; }
                        None if tries < 3 => { tries += 1; std::thread::sleep(std::time::Duration::from_millis(20)); }
                        None => { self.over(&b, i, None); break; }
                    }
                }
            }
        }
    }
}
use drive::THREADS;

impl Rows {
    /// Opens the table and measures the drive.
    pub fn open(place: Place) -> Result<Rows, String> {
        open_raw(&place.path, true).map_err(|e| format!("{}: {e}", place.path.display()))?;
        let per = (CACHE / SHARDS / place.row).max(1);
        let shards = (0..SHARDS).map(|_| Mutex::new(Shard { tags: vec![u32::MAX; per], data: vec![0; per * place.row] })).collect();
        let s = Arc::new(Shared { place, queue: Mutex::new(VecDeque::new()), wake: Condvar::new(), ready: AtomicUsize::new(0), shards, per, token: AtomicUsize::new(0), born: std::time::Instant::now() });
        for i in 0..THREADS {
            let s = s.clone();
            std::thread::Builder::new().name(format!("table {i}")).stack_size(256 << 10).spawn(move || s.work()).map_err(|e| e.to_string())?;
        }
        while s.ready.load(Acquire) < THREADS { std::thread::sleep(std::time::Duration::from_millis(1)); }
        #[cfg(not(windows))]
        if !AWAKE_OFF.load(Relaxed) { let s = s.clone(); std::thread::Builder::new().name("table awake".into()).stack_size(256 << 10).spawn(move || s.awake()).map_err(|e| e.to_string())?; }
        let mut r = Rows { s, speed: 0.0 };
        let mut x = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
        let any: Vec<u32> = (0..4096 + 256).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % r.s.place.rows as u64) as u32 }).collect();
        r.fetch(&any[..64], None).wait(); // wakes the threads, and a sleeping drive
        let timed = |x: &[u32]| { let t = std::time::Instant::now(); r.fetch(x, None).wait(); x.len() as f64 / t.elapsed().as_secs_f64() };
        let mut speed = timed(&any[64..256]);
        if speed > 300.0 { speed = timed(&any[256..]); } // few reads time the threads rather than an SSD; a hard disk is spared the many
        r.speed = speed;
        // A drive that has rested needs many reads until it is fast again: they are done now, while the model is loaded, and `awake`
        // keeps it fast from then on. Whoever asks first does not wait for them: a model takes seconds to load.
        #[cfg(not(windows))]
        if r.fast() && !AWAKE_OFF.load(Relaxed) { let warm: Vec<u32> = (0..65536).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % r.s.place.rows as u64) as u32 }).collect(); r.fetch(&warm, None); }
        Ok(r)
    }
    pub fn fast(&self) -> bool { self.speed > SLOWEST }
    /// Bytes per row.
    pub fn row(&self) -> usize { self.s.place.row }
    /// Begins to read these rows, one after another to `to` or into the batch itself. The memory at `to` must last until the batch is done.
    pub fn fetch(&self, rows: &[u32], to: Option<*mut u8>) -> Arc<Batch> {
        let n = self.row();
        if rows.len() <= 16 { self.s.token.store(self.s.born.elapsed().as_millis() as usize + 1, Relaxed); }
        let mut own = if to.is_none() { vec![0u8; rows.len() * n] } else { vec![] };
        let base = to.unwrap_or(own.as_mut_ptr()) as usize;
        let mut miss: Vec<(u32, u32)> = rows.iter().enumerate().filter(|&(i, &r)| !self.s.cached(r, (base + i * n) as *mut u8)).map(|(i, &r)| (r, i as u32)).collect();
        miss.sort_unstable(); // a row that is needed several times is read once
        let to: Vec<usize> = miss.iter().map(|m| base + m.1 as usize * n).collect();
        let mut jobs: Vec<Job> = vec![];
        for (i, m) in miss.iter().enumerate() { match jobs.last_mut() { Some(j) if j.row == m.0 => j.n += 1, _ => jobs.push(Job { row: m.0, from: i as u32, n: 1 }) } }
        let k = jobs.len();
        let b = Arc::new(Batch { left: AtomicUsize::new(k), jobs, to, own, next: AtomicUsize::new(0), bad: AtomicBool::new(false) });
        if k > 0 {
            self.s.queue.lock().unwrap().push_back(b.clone());
            for _ in 0..k.min(THREADS) { self.s.wake.notify_one(); }
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_the_bytes_of_the_file() {
        let path = std::env::temp_dir().join(format!("pyroclast-rows-{}.bin", std::process::id()));
        let (row, rows, off) = (72, 5000, 4000 + 32); // rows across page borders, up to the very end of the file
        let file: Vec<u8> = (0..off + row * rows).map(|i| (i * 7919 >> 5) as u8).collect();
        std::fs::write(&path, &file).unwrap();
        let r = Rows::open(Place { path: path.clone(), off: off as u64, row, rows }).unwrap();
        for round in 0..3 { // read, then from the cache
            let want: Vec<u32> = (0..6000u32).map(|i| (i * 7 + round) % 5000).collect(); // some twice
            let b = r.fetch(&want, None);
            for (i, &w) in want.iter().enumerate() { assert!(b.own()[i * row..][..row] == file[off + w as usize * row..][..row], "row {w}"); }
            let mut to = vec![0u8; 16 * row];
            r.fetch(&[0, 1, 2, 4999, 4999, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4998], Some(to.as_mut_ptr())).wait();
            assert!(to[3 * row..4 * row] == file[file.len() - row..] && to[4 * row..5 * row] == file[file.len() - row..] && to[..row] == file[off..off + row]);
        }
        let _ = std::fs::remove_file(path);
    }
    /// What a drive does with the n-gram table of a Qwen4 file. Run it before and after changing how rows are read:
    /// PYROCLAST_TABLE=FILE cargo test --release rows::tests::drive -- --ignored --nocapture
    #[test]
    #[ignore]
    fn drive() {
        let Ok(file) = std::env::var("PYROCLAST_TABLE") else { println!("PYROCLAST_TABLE is not set: nothing measured"); return };
        let g = crate::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let mut x = 0x2545F4914F6CDD1Du64;
        let mut any = |r: &Rows, n: usize| -> Vec<u32> { (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % r.s.place.rows as u64) as u32 }).collect() };
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let rest = |s: u64| std::thread::sleep(std::time::Duration::from_millis(s));
        for awake in [false, true] {
            #[cfg(not(windows))]
            AWAKE_OFF.store(!awake, Relaxed);
            if cfg!(windows) && awake { break; }
            let r = crate::qwen4::model::Model::table(&g).unwrap();
            println!("{}rows of {} bytes, {THREADS} threads, {:.0} reads per second at the start", if awake { "with a row now and then: " } else { "" }, r.row(), r.speed);
            if !awake {
                let w = any(&r, 65536);
                r.fetch(&w, None).wait();
                for n in [65536, 262144] {
                    let w = any(&r, n);
                    let t = std::time::Instant::now();
                    r.fetch(&w, None).wait();
                    println!("  {n} rows in {:.0} ms: {:.0} a second", ms(t), n as f64 / t.elapsed().as_secs_f64());
                }
            }
            for _ in 0..2 {
                let w = any(&r, 65536);
                rest(4000);
                let t = std::time::Instant::now();
                r.fetch(&w, None).wait();
                println!("  65536 rows after 4 s of rest in {:.0} ms: {:.0} a second", ms(t), 65536.0 / t.elapsed().as_secs_f64());
            }
            for gap in [7, 15] { // a pass takes 7 ms with all experts on the card, and longer with fewer
                let (mut sum, mut worst) = (0.0, 0f64);
                for _ in 0..300 {
                    let w = any(&r, 16);
                    rest(gap);
                    let t = std::time::Instant::now();
                    r.fetch(&w, None).wait();
                    sum += ms(t);
                    worst = worst.max(ms(t));
                }
                println!("  the 16 rows of a token, every {gap} ms: {:.0} us on average, {:.0} at worst", sum / 300.0 * 1e3, worst * 1e3);
            }
        }
    }
}
