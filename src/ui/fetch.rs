// Downloads through the system's own `curl`, which Windows has had since 2018 and nearly every Linux has: Pyroclast needs no code of its own
// for encrypted connections that way. A large file comes in pieces, several at a time, each through a curl of its own that writes to us.
// Which pieces are there is written down beside the file, so a download goes on where it was, even after a crash or a restart of the PC.
use super::pc;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::Mutex;
use std::time::Duration;

const PIECE: u64 = 128 << 20;
/// Pieces at the same time.
const LINES: usize = 4;
/// Failures in a row, without a single byte between them, after which a download gives up: about two minutes without a connection.
const TRIES: u32 = 8;
/// The folder for what is not complete, in the folder of the file. The search for models passes over names that begin with a dot.
const HALF: &str = ".pyroclast";

/// One file. `sha`: its SHA-256 as the site names it, or empty.
#[derive(Clone, Debug, PartialEq)]
pub struct Item { pub url: String, pub to: PathBuf, pub bytes: u64, pub sha: String }
#[derive(Debug, PartialEq)]
pub enum End { Stopped, Failed(String) }

/// Windows' own curl and no other one that happens to be in the PATH.
fn curl() -> Command {
    let own = std::env::var_os("SystemRoot").map(|r| Path::new(&r).join("System32").join("curl.exe")).filter(|p| cfg!(windows) && p.is_file());
    let mut c = Command::new(own.unwrap_or_else(|| "curl".into()));
    pc::prepare(&mut c);
    // no settings of the user's own (-q has to be first), nothing but HTTPS, also after being sent on to another address
    let kinds = if super::hub::site().starts_with("http://127.0.0.1:") { "=http" } else { "=https" };
    c.args(["-q", "-sS", "-L", "--fail", "--proto", kinds, "--proto-redir", kinds, "--max-redirs", "6", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30", "-A", &format!("pyroclast/{}", crate::VERSION)]);
    c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    c
}
pub fn there() -> bool { curl().arg("--version").output().is_ok_and(|o| o.status.success()) }

fn spawn(mut c: Command) -> Result<Child, String> {
    let k = c.spawn().map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { "Downloads need the program curl, which is not installed.".to_string() } else { format!("curl could not be started: {e}") })?;
    pc::leash(&k);
    Ok(k)
}
/// What went wrong, in plain words. The bool: whether another try could help.
fn explain(code: Option<i32>, said: &str) -> (String, bool) {
    let http = said.split("error: ").nth(1).and_then(|s| s.trim().get(..3)).and_then(|s| s.parse::<u32>().ok());
    match (code, http) {
        (_, Some(401 | 403)) => ("The site wants a login for this file: its makers ask everybody to accept their terms first. Download it in the browser.".into(), false),
        (_, Some(404)) => ("The file is no longer there.".into(), false),
        (_, Some(429)) => ("The site asks for a pause: too many questions in a short time.".into(), true),
        (Some(5 | 6 | 7), _) => ("There is no connection to huggingface.co.".into(), true),
        _ => { let line = said.lines().last().unwrap_or("").trim(); (if line.is_empty() { format!("The connection ended ({}).", code.unwrap_or(-1)) } else { format!("The download failed: {line}") }, true) }
    }
}

/// A small text, such as a list of files.
pub fn text(url: &str) -> Result<String, String> {
    const MOST: u64 = 32 << 20;
    let mut c = curl();
    c.args(["--max-time", "40", "--", url]);
    let b = run(c, MOST)?;
    if b.len() as u64 >= MOST { return Err("The answer is too long.".into()); }
    String::from_utf8(b).map_err(|_| "The answer is not a text.".into())
}
/// The first `n` bytes of a file, or all if it is shorter.
pub fn beginning(url: &str, n: u64) -> Result<Vec<u8>, String> {
    let mut c = curl();
    c.args(["--max-time", "120", "-r", &format!("0-{}", n - 1), "--", url]);
    run(c, n)
}
/// Reads at most `most` bytes of what curl gets.
fn run(c: Command, most: u64) -> Result<Vec<u8>, String> {
    let mut k = spawn(c)?;
    let mut b = vec![];
    let read = k.stdout.take().unwrap().take(most).read_to_end(&mut b);
    if b.len() as u64 >= most { let _ = k.kill(); let _ = k.wait(); return Ok(b); }
    let mut said = String::new();
    let _ = k.stderr.take().unwrap().read_to_string(&mut said);
    let end = k.wait().map_err(|e| e.to_string())?;
    if !end.success() || read.is_err() { return Err(explain(end.code(), &said).0); }
    Ok(b)
}

fn half(to: &Path) -> (PathBuf, PathBuf) {
    let d = to.parent().unwrap_or(Path::new(".")).join(HALF);
    let n = to.file_name().unwrap_or_default().to_string_lossy();
    (d.join(format!("{n}.part")), d.join(format!("{n}.have")))
}
fn first_line(i: &Item) -> String { format!("{} {}", i.bytes, i.sha) }
/// Which pieces of a file are here: from the list beside it, if that belongs to the same version of the file.
fn have(i: &Item) -> Vec<bool> {
    let (part, list) = half(&i.to);
    let mut v = vec![false; i.bytes.div_ceil(PIECE) as usize];
    let Ok(t) = std::fs::read_to_string(list) else { return v };
    if t.lines().next() != Some(&first_line(i)) || std::fs::metadata(part).map_or(0, |m| m.len()) != i.bytes { return v; }
    // a line without its end was being written when the PC stopped
    for l in t.split_inclusive('\n').skip(1).filter(|l| l.ends_with('\n')) { if let Some(x) = l.trim().parse::<usize>().ok().and_then(|n| v.get_mut(n)) { *x = true; } }
    v
}
fn length(i: &Item, n: usize) -> u64 { PIECE.min(i.bytes - n as u64 * PIECE) }
/// Bytes of a file that are here already.
pub fn done(i: &Item) -> u64 {
    if complete(i) { return i.bytes; }
    have(i).iter().enumerate().filter(|x| *x.1).map(|x| length(i, x.0)).sum()
}
pub fn complete(i: &Item) -> bool { std::fs::metadata(&i.to).is_ok_and(|m| m.is_file() && m.len() == i.bytes) }
/// Deletes what is there of a file that is not complete.
pub fn forget(i: &Item) {
    let (part, list) = half(&i.to);
    let _ = (std::fs::remove_file(part), std::fs::remove_file(&list));
    let d = list.parent().unwrap();
    let _ = std::fs::remove_dir(d); // only if it is empty
    let _ = std::fs::remove_dir(d.parent().unwrap());
}

/// Gets one file. `got` counts the bytes that are here. `checking` is set while the whole file is compared with its checksum.
pub fn file(i: &Item, stop: &AtomicBool, got: &AtomicU64, checking: &AtomicBool) -> Result<(), End> {
    let failed = |what: &Path, e: std::io::Error| End::Failed(match e.kind() { std::io::ErrorKind::StorageFull => "The drive is full.".into(), _ => format!("{}: {e}", what.display()) });
    if complete(i) { got.fetch_add(i.bytes, SeqCst); return Ok(()); }
    let (part, list) = half(&i.to);
    std::fs::create_dir_all(part.parent().unwrap()).map_err(|e| failed(&part, e))?;
    let there = have(i);
    if !there.contains(&true) { std::fs::write(&list, first_line(i) + "\n").map_err(|e| failed(&list, e))?; }
    let f = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&part).map_err(|e| failed(&part, e))?;
    if f.metadata().map_err(|e| failed(&part, e))?.len() != i.bytes { f.set_len(i.bytes).map_err(|e| failed(&part, e))?; }
    let log = Mutex::new(OpenOptions::new().append(true).open(&list).map_err(|e| failed(&list, e))?);
    got.fetch_add(there.iter().enumerate().filter(|x| *x.1).map(|x| length(i, x.0)).sum(), SeqCst);

    let todo = Mutex::new(there.iter().enumerate().filter(|x| !*x.1).map(|x| x.0).collect::<std::collections::VecDeque<usize>>());
    let trouble: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|s| for _ in 0..LINES.min(todo.lock().unwrap().len()) {
        s.spawn(|| loop {
            let Some(n) = todo.lock().unwrap().pop_front() else { return };
            if trouble.lock().unwrap().is_some() || stop.load(SeqCst) { return; }
            let r = piece(i, n, &f, &|| stop.load(SeqCst) || trouble.lock().unwrap().is_some(), got);
            // the piece is on the drive before the list says so
            let r = r.and_then(|ok| { if ok { use std::io::Write; f.sync_data().and_then(|_| log.lock().unwrap().write_all(format!("{n}\n").as_bytes())).map_err(|e| format!("{}: {e}", list.display()))?; } Ok(()) });
            if let Err(e) = r { trouble.lock().unwrap().get_or_insert(e); return; }
        });
    });
    if let Some(e) = trouble.into_inner().unwrap() { return Err(End::Failed(e)); }
    if stop.load(SeqCst) { return Err(End::Stopped); }
    drop((f, log));
    if !i.sha.is_empty() {
        checking.store(true, SeqCst);
        let r = sha256(&part, stop);
        checking.store(false, SeqCst);
        match r.map_err(|e| failed(&part, e))? {
            None => return Err(End::Stopped),
            Some(x) if x != i.sha => { forget(i); return Err(End::Failed("What arrived is not what the site has: the checksum is another one. It was deleted. Try it again.".into())); }
            _ => {}
        }
    }
    std::fs::rename(&part, &i.to).map_err(|e| failed(&i.to, e))?;
    let _ = std::fs::remove_file(&list);
    let _ = std::fs::remove_dir(list.parent().unwrap()); // only if it is empty
    Ok(())
}

/// Gets one piece and tries again where the connection ended. False: it was stopped.
fn piece(i: &Item, n: usize, f: &File, stop: &dyn Fn() -> bool, got: &AtomicU64) -> Result<bool, String> {
    let (from, len) = (n as u64 * PIECE, length(i, n));
    let (mut at, mut tries) = (0u64, 0u32);
    let mut b = vec![0u8; 1 << 20];
    let undo = |at: u64| { got.fetch_sub(at, SeqCst); };
    loop {
        if stop() { undo(at); return Ok(false); }
        let mut c = curl();
        // behind the bytes comes the server's answer: 206 means that it sent this part and not the file from its beginning
        c.args(["-r", &format!("{}-{}", from + at, from + len - 1), "-w", "\n%{http_code}", "--", &i.url]);
        let mut k = spawn(c)?;
        let mut out = k.stdout.take().unwrap();
        let before = at;
        while at < len {
            let want = (len - at).min(b.len() as u64) as usize;
            let r = match out.read(&mut b[..want]) { Ok(0) | Err(_) => break, Ok(r) => r };
            if let Err(e) = write_at(f, &b[..r], from + at) {
                let _ = (k.kill(), k.wait());
                return Err(if e.kind() == std::io::ErrorKind::StorageFull { "The drive is full.".into() } else { format!("{}: {e}", i.to.display()) });
            }
            at += r as u64;
            got.fetch_add(r as u64, SeqCst);
            if stop() { let _ = (k.kill(), k.wait()); undo(at); return Ok(false); }
        }
        let mut tail = vec![];
        let _ = out.take(8).read_to_end(&mut tail);
        let whole = from == 0 && len == i.bytes; // then it does not matter whether the site knows about parts
        if at == len && (tail == b"\n206" || whole && tail == b"\n200") { let _ = k.wait(); return Ok(true); }
        let mut said = String::new();
        let other = at == len && tail.len() >= 4; // it sends something else
        if other { let _ = k.kill(); }
        let _ = k.stderr.take().unwrap().read_to_string(&mut said);
        let end = k.wait().map_err(|e| e.to_string())?;
        // what ends early ends with curl's own words, which were taken for a part of the file: they are written over by the next try
        if !other { let cut = (at - before).min(4); at -= cut; undo(cut); }
        let (why, again) = if other { ("The site did not send the part of the file that was asked for.".to_string(), false) } else { explain(end.code(), &said) };
        if at > before { tries = 0; } else { tries += 1; }
        if !again || tries >= TRIES { undo(at); return Err(why); }
        for _ in 0..(5u32 << tries.min(4)) { if stop() { break; } std::thread::sleep(Duration::from_millis(200)); }
    }
}
#[cfg(windows)]
fn write_at(f: &File, mut b: &[u8], mut at: u64) -> std::io::Result<()> { while !b.is_empty() { let n = std::os::windows::fs::FileExt::seek_write(f, b, at)?; b = &b[n..]; at += n as u64; } Ok(()) }
#[cfg(not(windows))]
fn write_at(f: &File, b: &[u8], at: u64) -> std::io::Result<()> { std::os::unix::fs::FileExt::write_all_at(f, b, at) }

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4)
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
fn blocks(s: &mut [u32; 8], d: &[u8]) {
    for b in d.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (x, c) in w.iter_mut().zip(b.chunks_exact(4)) { *x = u32::from_be_bytes(c.try_into().unwrap()); }
        for i in 16..64 {
            let (a, e) = (w[i - 15], w[i - 2]);
            w[i] = w[i - 16].wrapping_add(a.rotate_right(7) ^ a.rotate_right(18) ^ a >> 3).wrapping_add(w[i - 7]).wrapping_add(e.rotate_right(17) ^ e.rotate_right(19) ^ e >> 10);
        }
        let mut v = *s;
        for i in 0..64 {
            let [a, b, c, d, e, f, g, h] = v;
            let t = h.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)).wrapping_add(e & f ^ !e & g).wrapping_add(K[i]).wrapping_add(w[i]);
            let u = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add(a & b ^ a & c ^ b & c);
            v = [t.wrapping_add(u), a, b, c, d.wrapping_add(t), e, f, g];
        }
        for (x, y) in s.iter_mut().zip(v) { *x = x.wrapping_add(y); }
    }
}
/// The same with the processor's instructions for it, about eight times as fast.
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn blocks_fast(s: &mut [u32; 8], d: &[u8]) {
    use std::arch::x86_64::*;
    let turn = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
    let t = _mm_shuffle_epi32::<0xB1>(_mm_loadu_si128(s.as_ptr().cast()));
    let hi = _mm_shuffle_epi32::<0x1B>(_mm_loadu_si128(s.as_ptr().add(4).cast()));
    let (mut a, mut c) = (_mm_alignr_epi8::<8>(t, hi), _mm_blend_epi16::<0xF0>(hi, t)); // ABEF, CDGH
    for b in d.chunks_exact(64) {
        let (a0, c0) = (a, c);
        let mut w: [__m128i; 4] = std::array::from_fn(|i| _mm_shuffle_epi8(_mm_loadu_si128(b.as_ptr().add(16 * i).cast()), turn));
        for i in 0..16 {
            if i > 3 {
                let (w0, w1, w2, w3) = (w[i & 3], w[(i + 1) & 3], w[(i + 2) & 3], w[(i + 3) & 3]);
                w[i & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w0, w1), _mm_alignr_epi8::<4>(w3, w2)), w3);
            }
            let x = _mm_add_epi32(w[i & 3], _mm_loadu_si128(K.as_ptr().add(4 * i).cast()));
            c = _mm_sha256rnds2_epu32(c, a, x);
            a = _mm_sha256rnds2_epu32(a, c, _mm_shuffle_epi32::<0x0E>(x));
        }
        (a, c) = (_mm_add_epi32(a, a0), _mm_add_epi32(c, c0));
    }
    let (t, c) = (_mm_shuffle_epi32::<0x1B>(a), _mm_shuffle_epi32::<0xB1>(c)); // FEBA, DCHG
    _mm_storeu_si128(s.as_mut_ptr().cast(), _mm_blend_epi16::<0xF0>(t, c));
    _mm_storeu_si128(s.as_mut_ptr().add(4).cast(), _mm_alignr_epi8::<8>(c, t));
}
struct Sha { s: [u32; 8], n: u64, fast: bool }
impl Sha {
    fn new(fast: bool) -> Sha { Sha { s: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], n: 0, fast } }
    fn can() -> bool { is_x86_feature_detected!("sha") && is_x86_feature_detected!("ssse3") && is_x86_feature_detected!("sse4.1") }
    /// Whole blocks of 64 bytes.
    fn add(&mut self, d: &[u8]) { self.n += d.len() as u64; if self.fast { unsafe { blocks_fast(&mut self.s, d) } } else { blocks(&mut self.s, d) } }
    /// The rest, and the sum.
    fn end(mut self, d: &[u8]) -> String {
        let whole = d.len() / 64 * 64;
        self.add(&d[..whole]);
        let bits = (self.n + (d.len() - whole) as u64) * 8;
        let mut b = d[whole..].to_vec();
        b.push(0x80);
        while b.len() % 64 != 56 { b.push(0); }
        b.extend(bits.to_be_bytes());
        self.add(&b);
        self.s.iter().map(|x| format!("{x:08x}")).collect()
    }
}
/// None: it was stopped.
fn sha256(p: &Path, stop: &AtomicBool) -> std::io::Result<Option<String>> {
    let mut f = File::open(p)?;
    let (mut h, mut b) = (Sha::new(Sha::can()), vec![0u8; 4 << 20]);
    loop {
        let mut n = 0;
        while n < b.len() { match f.read(&mut b[n..])? { 0 => break, r => n += r } }
        if stop.load(SeqCst) { return Ok(None); }
        if n < b.len() { return Ok(Some(h.end(&b[..n]))); }
        h.add(&b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn sums() {
        for fast in [false, true] {
            if fast && !Sha::can() { continue; }
            let of = |d: &[u8]| Sha::new(fast).end(d);
            assert_eq!(of(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
            assert_eq!(of(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
            assert_eq!(of(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
            assert_eq!(of(&vec![b'a'; 1_000_000]), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        }
        let d: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        if Sha::can() { for n in [1, 55, 56, 63, 64, 65, 119, 128, 99_999] { assert_eq!(Sha::new(true).end(&d[..n]), Sha::new(false).end(&d[..n]), "{n}"); } }
    }
    #[test] fn remembers_pieces() {
        let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-half", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let i = Item { url: String::new(), to: d.join("m.gguf"), bytes: 2 * PIECE + 5, sha: "ab".into() };
        assert_eq!((done(&i), complete(&i)), (0, false));
        let (part, list) = half(&i.to);
        std::fs::create_dir_all(part.parent().unwrap()).unwrap();
        File::create(&part).unwrap().set_len(7).unwrap();
        std::fs::write(&list, format!("{} ab\n0\n2\n1", i.bytes)).unwrap();
        assert_eq!(done(&i), 0); // the file has another length
        let f = File::create(&part).unwrap();
        f.set_len(i.bytes).unwrap();
        assert_eq!(done(&i), PIECE + 5); // the last line was cut off, so piece 1 is not there
        assert_eq!(done(&Item { sha: "cd".into(), ..i.clone() }), 0); // another version of the file
        drop(f);
        forget(&i);
        assert!(!d.exists());
    }
    #[test] fn explains() {
        assert_eq!(explain(Some(22), "curl: (22) The requested URL returned error: 401"), (explain(Some(22), "curl: (22) The requested URL returned error: 403").0, false));
        assert!(!explain(Some(22), "curl: (22) The requested URL returned error: 404").1 && explain(Some(22), "curl: (22) The requested URL returned error: 503").1);
        assert!(explain(Some(6), "curl: (6) Could not resolve host").0.contains("no connection"));
    }
}
