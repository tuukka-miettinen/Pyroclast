// Answers that must be JSON: a JSON schema becomes a grammar over bytes, the grammar a state machine that is built while it is
// used, and the machine says which tokens may come next. A schema keyword this cannot enforce is an error, never ignored.
use crate::json::{q, J};
use crate::tok::{Family, Tokenizer};
#[cfg(test)] use crate::tok;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type Bytes = [u64; 4]; // a set of byte values
#[derive(Clone, Copy, Debug, PartialEq)]
enum El { Set(u32), Rule(u32) }
type Seq = Vec<El>;

const MAX_SIZE: usize = 400_000; // elements in all rules together
const DIGITS: usize = 16; // of an unbounded number, before and after the point

/// Rules are lists of alternatives, which are sequences of byte sets and rules.
#[derive(Default)]
struct Grammar { rules: Vec<Vec<Seq>>, sets: Vec<Bytes>, known: HashMap<Bytes, u32>, size: usize }
impl Grammar {
    fn set(&mut self, b: Bytes) -> El { let n = self.sets.len() as u32; let i = *self.known.entry(b).or_insert(n); if i == n { self.sets.push(b); } El::Set(i) }
    fn ranges(&mut self, r: &[(u8, u8)]) -> El { let mut b = [0; 4]; for &(a, z) in r { for x in a..=z { b[x as usize / 64] |= 1 << (x % 64); } } self.set(b) }
    fn byte(&mut self, b: u8) -> El { self.ranges(&[(b, b)]) }
    fn lit(&mut self, s: &str) -> Seq { s.bytes().map(|b| self.byte(b)).collect() }
    fn reserve(&mut self) -> u32 { self.rules.push(vec![]); self.rules.len() as u32 - 1 }
    fn define(&mut self, r: u32, alts: Vec<Seq>) { self.size += alts.iter().map(|a| a.len() + 1).sum::<usize>(); self.rules[r as usize] = alts; }
    fn rule(&mut self, alts: Vec<Seq>) -> El { let r = self.reserve(); self.define(r, alts); El::Rule(r) }
    /// `s` repeated at least `min` and at most `max` times.
    fn repeat(&mut self, s: &[El], min: usize, max: Option<usize>) -> Result<Seq, String> {
        if s.len().saturating_mul(min.max(max.unwrap_or(0))).saturating_add(self.size) > MAX_SIZE { return Err("the schema is too large".into()); }
        let one = if s.len() == 1 { s[0] } else { self.rule(vec![s.to_vec()]) };
        let mut out = vec![one; min];
        match max {
            None => { let r = self.reserve(); self.define(r, vec![vec![], vec![one, El::Rule(r)]]); out.push(El::Rule(r)); }
            Some(m) => { let mut tail = None; for _ in min..m { tail = Some(self.rule(vec![vec![], std::iter::once(one).chain(tail).collect()])); } out.extend(tail); }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- characters of a JSON string
type Chars = Vec<(u32, u32)>; // code points, sorted, without overlaps
fn tidy(mut v: Chars) -> Chars {
    v.sort();
    let mut o: Chars = vec![];
    for (a, b) in v { match o.last_mut() { Some(l) if a <= l.1.saturating_add(1) => l.1 = l.1.max(b), _ => o.push((a, b)) } }
    o
}
fn except(v: &Chars) -> Chars {
    let (mut o, mut at) = (vec![], 0);
    for &(a, b) in v { if a > at { o.push((at, a - 1)); } at = b + 1; }
    if at <= 0x10FFFF { o.push((at, 0x10FFFF)); }
    o
}
/// The UTF-8 forms of the code points a..=b as sequences of byte ranges.
fn utf8(a: u32, b: u32, out: &mut Vec<Vec<(u8, u8)>>) {
    if a > b { return; }
    for end in [0x7F, 0x7FF, 0xD7FF, 0xDFFF, 0xFFFF] { if a <= end && b > end { utf8(a, end, out); utf8(end + 1, b, out); return; } }
    if (0xD800..=0xDFFF).contains(&a) { return; } // halves of UTF-16 pairs are no characters
    let n = match a { 0..=0x7F => 1, 0x80..=0x7FF => 2, 0x800..=0xFFFF => 3, _ => 4 };
    for i in 1..n {
        let m = (1u32 << (6 * i)) - 1; // the last i bytes run through everything, or the range is cut there
        if a >> (6 * i) != b >> (6 * i) {
            if a & m != 0 { utf8(a, a | m, out); utf8((a | m) + 1, b, out); return; }
            if b & m != m { utf8(a, (b & !m) - 1, out); utf8(b & !m, b, out); return; }
        }
    }
    let enc = |c: u32| { let mut t = [0; 4]; char::from_u32(c).unwrap().encode_utf8(&mut t); t };
    let (x, y) = (enc(a), enc(b));
    out.push((0..n as usize).map(|i| (x[i], y[i])).collect());
}

// ---------------------------------------------------------------- schema -> grammar
struct Compiler<'a> { g: Grammar, root: &'a J, refs: HashMap<String, u32>, named: HashMap<&'static str, El>, depth: usize }
const IGNORED: [&str; 16] = ["title", "description", "default", "examples", "$schema", "$id", "$comment", "$defs", "definitions", "deprecated", "readOnly", "writeOnly", "contentMediaType", "contentEncoding", "$anchor", "example"];
fn raw<'b>(s: &'b J, key: &str) -> Option<&'b J> { if let J::Obj(o) = s { o.iter().rev().find(|x| x.0 == key).map(|x| &x.1) } else { None } }
fn count(s: &J, key: &str) -> Result<Option<usize>, String> {
    match raw(s, key) { None => Ok(None), Some(v) => v.num().filter(|n| *n >= 0.0 && n.fract() == 0.0 && *n < 1e9).map(|n| Some(n as usize)).ok_or_else(|| format!("'{key}' must be a whole number")) }
}
fn type_of(v: &J) -> &'static str { match v { J::Null => "null", J::Bool(_) => "boolean", J::Num(_) => "number", J::Str(_) => "string", J::Arr(_) => "array", J::Obj(_) => "object" } }
fn fits(v: &J, t: &str) -> bool { type_of(v) == t || (t == "integer" && v.num().is_some_and(|n| n.fract() == 0.0)) }

/// Two schemas that must both hold, as one.
fn both(a: &J, b: &J) -> Result<J, String> {
    let (x, y) = match (a, b) { (J::Bool(true), o) | (o, J::Bool(true)) => return Ok(o.clone()), (J::Bool(false), _) | (_, J::Bool(false)) => return Ok(J::Bool(false)), (J::Obj(x), J::Obj(y)) => (x, y), _ => return Err("a schema must be an object, true or false".into()) };
    let mut o = x.clone();
    // "no other properties" of one side also forbids what only the other side lists
    let closed = |s: &J| raw(s, "additionalProperties") == Some(&J::Bool(false));
    for (k, v) in y {
        let Some(at) = o.iter().position(|e| e.0 == *k) else { o.push((k.clone(), v.clone())); continue };
        let have = o[at].1.clone();
        if have == *v || IGNORED.contains(&k.as_str()) && k != "$defs" && k != "definitions" { continue; }
        let num = |f: fn(f64, f64) -> f64| have.num().zip(v.num()).map(|(p, q)| if f(p, q) == p { have.clone() } else { v.clone() }).ok_or_else(|| format!("'{k}' must be a number"));
        o[at].1 = match k.as_str() {
            "properties" => { let mut p = if let J::Obj(p) = have { p } else { vec![] }; if let J::Obj(n) = v { for (name, s) in n { match p.iter().position(|e| e.0 == *name) { Some(i) => p[i].1 = both(&p[i].1, s)?, None => p.push((name.clone(), s.clone())) } } } J::Obj(p) }
            "required" => { let mut r = have.arr().to_vec(); for n in v.arr() { if !r.contains(n) { r.push(n.clone()); } } J::Arr(r) }
            "additionalProperties" | "items" => both(&have, v)?,
            "type" => {
                let list = |t: &J| if t.str().is_some() { vec![t.clone()] } else { t.arr().to_vec() };
                let (p, q) = (list(&have), list(v));
                let has = |l: &Vec<J>, t: &str| l.iter().any(|x| x.str() == Some(t));
                J::Arr(p.iter().filter(|t| q.contains(t) || t.str() == Some("integer") && has(&q, "number")).chain(q.iter().filter(|t| t.str() == Some("integer") && has(&p, "number") && !p.contains(t))).cloned().collect())
            }
            "enum" => J::Arr(have.arr().iter().filter(|x| v.arr().contains(x)).cloned().collect()),
            "minimum" | "exclusiveMinimum" | "minLength" | "minItems" => num(f64::max)?,
            "maximum" | "exclusiveMaximum" | "maxLength" | "maxItems" => num(f64::min)?,
            _ => return Err(format!("'{k}' occurs on two sides that must both hold, which is not supported")),
        };
    }
    for (one, two) in [(a, b), (b, a)] {
        if !closed(one) { continue; }
        let names = |s: &J| raw(s, "properties").map_or(vec![], |p| if let J::Obj(p) = p { p.iter().map(|e| e.0.clone()).collect() } else { vec![] });
        let (mine, other) = (names(one), names(two));
        if let Some(J::Obj(p)) = o.iter_mut().find(|e| e.0 == "properties").map(|e| &mut e.1) { p.retain(|e| mine.contains(&e.0) || !other.contains(&e.0)); }
    }
    Ok(J::Obj(o))
}

impl Compiler<'_> {
    fn name(&mut self, key: &'static str, make: impl FnOnce(&mut Self) -> Vec<Seq>) -> El {
        if let Some(&e) = self.named.get(key) { return e; }
        let r = self.g.reserve();
        self.named.insert(key, El::Rule(r)); // before its body, which may refer to it
        let alts = make(self);
        self.g.define(r, alts);
        El::Rule(r)
    }
    /// Nothing, a space, or a new line with its indent: every usual layout, but no endless white space.
    fn ws(&mut self) -> El {
        self.name("ws", |c| {
            let (sp, nl, blank) = (c.g.byte(b' '), c.g.byte(b'\n'), c.g.ranges(&[(b' ', b' '), (b'\t', b'\t')]));
            let mut v = vec![nl];
            v.extend(c.g.repeat(&[blank], 0, Some(64)).unwrap());
            vec![vec![], vec![sp], v]
        })
    }
    /// One of these characters as it stands in a JSON string; quotes, backslashes and control characters in their short escape.
    fn chars(&mut self, v: &Chars) -> El {
        let (mut plain, mut alts) = (vec![], vec![]);
        for &(a, b) in v {
            for c in a..=b.min(0x7F) {
                match c {
                    0x20..=0x7F if c != 0x22 && c != 0x5C => plain.push((c as u8, c as u8)),
                    _ => { let s = q(&(c as u8 as char).to_string()); let l = self.g.lit(&s[1..s.len() - 1]); alts.push(l); }
                }
            }
            let mut seqs = vec![];
            utf8(a.max(0x80), b, &mut seqs);
            for s in seqs { let l = s.iter().map(|&r| self.g.ranges(&[r])).collect(); alts.push(l); }
        }
        if !plain.is_empty() { let p = self.g.ranges(&plain); alts.push(vec![p]); }
        self.g.rule(alts)
    }
    /// Any character in any spelling JSON allows.
    fn char(&mut self) -> El {
        self.name("char", |c| {
            let plain = c.chars(&vec![(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x10FFFF)]);
            let (bs, u) = (c.g.byte(b'\\'), c.g.byte(b'u'));
            let h = c.g.ranges(&[(b'0', b'9'), (b'a', b'f'), (b'A', b'F')]);
            let d = c.g.ranges(&[(b'd', b'd'), (b'D', b'D')]);
            let (not_d, low7) = (c.g.ranges(&[(b'0', b'9'), (b'a', b'c'), (b'A', b'C'), (b'e', b'f'), (b'E', b'F')]), c.g.ranges(&[(b'0', b'7')]));
            let (hi, lo) = (c.g.ranges(&[(b'8', b'9'), (b'a', b'b'), (b'A', b'B')]), c.g.ranges(&[(b'c', b'f'), (b'C', b'F')]));
            let short = c.g.ranges(&[(b'"', b'"'), (b'\\', b'\\'), (b'/', b'/'), (b'b', b'b'), (b'f', b'f'), (b'n', b'n'), (b'r', b'r'), (b't', b't')]);
            vec![vec![plain], vec![bs, short], vec![bs, u, not_d, h, h, h], vec![bs, u, d, low7, h, h], vec![bs, u, d, hi, h, h, bs, u, d, lo, h, h]]
        })
    }
    fn string(&mut self) -> El {
        self.name("string", |c| { let (quote, ch) = (c.g.byte(b'"'), c.char()); let mut v = vec![quote]; v.extend(c.g.repeat(&[ch], 0, None).unwrap()); v.push(quote); vec![v] })
    }
    /// Any key but these. At a character that could still lead to one of them, no escapes: they could spell the same name.
    fn other_key(&mut self, names: &[String]) -> El {
        let quote = self.g.byte(b'"');
        let ch = self.char();
        let rest = self.g.repeat(&[ch], 0, None).unwrap();
        fn node(c: &mut Compiler, names: &[&[char]], rest: &Seq, quote: El) -> El {
            let mut alts = vec![];
            if !names.iter().any(|n| n.is_empty()) { alts.push(vec![quote]); }
            let mut firsts: Vec<char> = names.iter().filter_map(|n| n.first().copied()).collect();
            firsts.sort();
            firsts.dedup();
            for &f in &firsts {
                let sub: Vec<&[char]> = names.iter().filter(|n| n.first() == Some(&f)).map(|n| &n[1..]).collect();
                let (one, next) = (c.chars(&vec![(f as u32, f as u32)]), node(c, &sub, rest, quote));
                alts.push(vec![one, next]);
            }
            let taken = tidy(firsts.iter().map(|&f| (f as u32, f as u32)).chain([(0, 0x1F), (0x22, 0x22), (0x5C, 0x5C)]).collect());
            let mut v = vec![c.chars(&except(&taken))];
            v.extend(rest);
            v.push(quote);
            alts.push(v);
            c.g.rule(alts)
        }
        let names: Vec<Vec<char>> = names.iter().map(|n| n.chars().collect()).collect();
        let n = node(self, &names.iter().map(|n| &n[..]).collect::<Vec<_>>(), &rest, quote);
        self.g.rule(vec![vec![quote, n]])
    }
    fn any(&mut self) -> El {
        self.name("any", |c| {
            let (s, n, o, a) = (c.string(), c.number(false, None, None).unwrap(), c.object(&J::Obj(vec![])).unwrap(), c.array(&J::Obj(vec![])).unwrap());
            let w = ["true", "false", "null"].map(|w| c.g.lit(w));
            vec![vec![o], vec![a], vec![s], vec![n]].into_iter().chain(w).collect()
        })
    }

    fn schema(&mut self, s: &J) -> Result<El, String> {
        self.depth += 1;
        if self.depth > 200 { return Err("the schema is nested too deeply or refers to itself without end".into()); }
        if self.g.size > MAX_SIZE { return Err("the schema is too large".into()); }
        let r = self.schema_at(s);
        self.depth -= 1;
        r
    }
    fn target(&self, r: &str) -> Result<J, String> {
        let path = r.strip_prefix('#').ok_or_else(|| format!("$ref '{r}': only references within the schema are supported"))?;
        let mut at = self.root;
        for p in path.split('/').skip(1) {
            let p = p.replace("%24", "$").replace("%20", " ").replace("~1", "/").replace("~0", "~");
            at = match at { J::Arr(a) => p.parse::<usize>().ok().and_then(|i| a.get(i)), o => raw(o, &p) }.ok_or_else(|| format!("$ref '{r}' points to nothing"))?;
        }
        Ok(at.clone())
    }
    fn schema_at(&mut self, s: &J) -> Result<El, String> {
        let o = match s { J::Bool(true) => return Ok(self.any()), J::Bool(false) => return Ok(self.g.rule(vec![])), J::Obj(o) => o, _ => return Err("a schema must be an object, true or false".into()) };
        let rest = |without: &str| J::Obj(o.iter().filter(|e| e.0 != without).cloned().collect());
        let matter = |x: &J| if let J::Obj(o) = x { o.iter().any(|e| !IGNORED.contains(&e.0.as_str())) } else { true };
        if let Some(r) = raw(s, "$ref") {
            let r = r.str().ok_or("$ref must be a text")?.to_string();
            let rest = rest("$ref");
            if matter(&rest) { let t = self.target(&r)?; return self.schema(&both(&t, &rest)?); }
            if let Some(&id) = self.refs.get(&r) { return Ok(El::Rule(id)); }
            let id = self.g.reserve();
            self.refs.insert(r.clone(), id);
            let t = self.target(&r)?;
            let e = self.schema(&t)?;
            self.g.define(id, vec![vec![e]]);
            return Ok(El::Rule(id));
        }
        if let Some(all) = raw(s, "allOf") {
            let mut m = rest("allOf");
            for p in all.arr() {
                let mut p = p.clone();
                for _ in 0..50 { // a reference has to be opened before it can be joined
                    let Some(r) = raw(&p, "$ref").and_then(|r| r.str()).map(|r| r.to_string()) else { break };
                    let J::Obj(o) = &p else { break };
                    p = both(&self.target(&r)?, &J::Obj(o.iter().filter(|e| e.0 != "$ref").cloned().collect()))?;
                }
                m = both(&m, &p)?;
            }
            return self.schema(&m);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(list) = raw(s, key) {
                let rest = rest(key);
                let plain = !matter(&rest);
                let mut alts = vec![];
                for x in list.arr() { alts.push(vec![if plain { self.schema(x)? } else { let m = J::Obj(vec![("allOf".into(), J::Arr(vec![x.clone()]))]); self.schema(&both(&rest, &m)?)? }]); }
                return Ok(self.g.rule(alts));
            }
        }
        let allow = |keys: &[&str]| match o.iter().find(|e| !IGNORED.contains(&e.0.as_str()) && e.0 != "type" && !keys.contains(&e.0.as_str())) { Some(e) => Err(format!("the schema keyword '{}' is not supported here", e.0)), None => Ok(()) };
        let types: Option<Vec<String>> = match raw(s, "type") {
            None => None,
            Some(J::Str(t)) => Some(vec![t.clone()]),
            Some(J::Arr(a)) => Some(a.iter().map(|t| t.str().map(|t| t.to_string()).ok_or("'type' must be a text or a list of texts")).collect::<Result<_, _>>()?),
            _ => return Err("'type' must be a text or a list of texts".into()),
        };
        if raw(s, "enum").is_some() || raw(s, "const").is_some() {
            allow(&["enum", "const"])?;
            let mut v: Vec<J> = match raw(s, "enum") { Some(e) => e.arr().to_vec(), None => vec![raw(s, "const").unwrap().clone()] };
            if let Some(c) = raw(s, "const") { v.retain(|x| x == c); }
            if let Some(t) = &types { v.retain(|x| t.iter().any(|t| fits(x, t))); }
            let alts = v.iter().map(|x| self.g.lit(&x.python())).collect();
            return Ok(self.g.rule(alts));
        }
        const OBJECT: [&str; 3] = ["properties", "required", "additionalProperties"];
        const ARRAY: [&str; 5] = ["items", "prefixItems", "minItems", "maxItems", "uniqueItems"];
        const STRING: [&str; 4] = ["minLength", "maxLength", "pattern", "format"];
        const NUMBER: [&str; 5] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"];
        let has = |keys: &[&str]| o.iter().any(|e| keys.contains(&e.0.as_str()));
        let types = match types {
            Some(t) => t,
            // without a type, its keywords say what is meant
            None => {
                let t: Vec<String> = [(&OBJECT[..], "object"), (&ARRAY[..], "array"), (&STRING[..], "string"), (&NUMBER[..], "number")].iter().filter(|x| has(x.0)).map(|x| x.1.to_string()).collect();
                if t.is_empty() { allow(&[])?; return Ok(self.any()); }
                t
            }
        };
        allow(&[&OBJECT[..], &ARRAY, &STRING, &NUMBER].concat())?;
        let mut alts = vec![];
        for t in &types {
            alts.push(match t.as_str() {
                "object" => vec![self.object(s)?],
                "array" => vec![self.array(s)?],
                "string" => vec![self.text(s)?],
                "number" | "integer" => {
                    let int = t == "integer";
                    if let Some(m) = raw(s, "multipleOf") { if !(int && m.num() == Some(1.0)) { return Err("the schema keyword 'multipleOf' is not supported".into()); } }
                    let get = |k: &str, e: &str, f: fn(f64, f64) -> bool| -> Result<Option<(J, bool)>, String> {
                        // draft 4 wrote exclusiveMinimum as true/false beside minimum
                        let (a, b) = (raw(s, k), raw(s, e));
                        if let Some(J::Bool(x)) = b { return Ok(a.map(|a| (a.clone(), *x))); }
                        for x in [a, b].into_iter().flatten() { x.num().filter(|n| n.is_finite()).ok_or_else(|| format!("'{k}' must be a number"))?; }
                        Ok(match (a, b) { (Some(a), Some(b)) => Some(if f(a.num().unwrap(), b.num().unwrap()) { (a.clone(), false) } else { (b.clone(), true) }), (Some(a), None) => Some((a.clone(), false)), (None, Some(b)) => Some((b.clone(), true)), _ => None })
                    };
                    let (lo, hi) = (get("minimum", "exclusiveMinimum", |a, b| a > b)?, get("maximum", "exclusiveMaximum", |a, b| a < b)?);
                    vec![self.number(int, lo, hi)?]
                }
                "boolean" => { let (t, f) = (self.g.lit("true"), self.g.lit("false")); vec![self.g.rule(vec![t, f])] }
                "null" => self.g.lit("null"),
                t => return Err(format!("the type '{t}' is unknown")),
            });
        }
        Ok(self.g.rule(alts))
    }

    fn object(&mut self, s: &J) -> Result<El, String> {
        let mut props: Vec<(String, J)> = match raw(s, "properties") { None => vec![], Some(J::Obj(p)) => p.clone(), _ => return Err("'properties' must be an object".into()) };
        let need: Vec<String> = raw(s, "required").map_or(&[][..], |r| r.arr()).iter().filter_map(|r| r.str()).map(|r| r.to_string()).collect();
        let others = match raw(s, "additionalProperties") { Some(J::Bool(false)) => None, None if !props.is_empty() => None, None => Some(J::Bool(true)), Some(x) => Some(x.clone()) };
        for n in &need {
            if props.iter().any(|p| p.0 == *n) { continue; }
            if raw(s, "additionalProperties") == Some(&J::Bool(false)) { return Err(format!("'{n}' is required but not allowed")); }
            props.push((n.clone(), others.clone().unwrap_or(J::Bool(true))));
        }
        let (ws, comma, colon) = (self.ws(), self.g.byte(b','), self.g.byte(b':'));
        // what may follow when all listed properties are done: [nothing written yet, something written]
        let mut tail = [vec![], vec![]].map(|v: Seq| self.g.rule(vec![v]));
        if let Some(x) = others {
            let (key, v) = (if props.is_empty() { self.string() } else { let n: Vec<String> = props.iter().map(|p| p.0.clone()).collect(); self.other_key(&n) }, self.schema(&x)?);
            let pair = [key, colon, ws, v];
            let more = self.g.reserve();
            self.g.define(more, vec![vec![], [&[comma, ws][..], &pair, &[El::Rule(more)]].concat()]);
            tail = [self.g.rule(vec![vec![], [&pair[..], &[El::Rule(more)]].concat()]), El::Rule(more)];
        }
        // In the order of the schema; each optional property is written or left out.
        for (name, x) in props.iter().rev() {
            let v = self.schema(x)?;
            let mut pair = self.g.lit(&q(name));
            pair.extend([colon, ws, v]);
            let pair = self.g.rule(vec![pair]);
            let optional = !need.contains(name);
            let mut a = [vec![vec![pair, tail[1]]], vec![vec![comma, ws, pair, tail[1]]]];
            if optional { a[0].push(vec![tail[0]]); a[1].push(vec![tail[1]]); }
            tail = a.map(|a| self.g.rule(a));
        }
        let (open, close) = (self.g.byte(b'{'), self.g.byte(b'}'));
        Ok(self.g.rule(vec![vec![open, ws, tail[0], ws, close]]))
    }

    fn array(&mut self, s: &J) -> Result<El, String> {
        if raw(s, "uniqueItems") == Some(&J::Bool(true)) { return Err("the schema keyword 'uniqueItems' is not supported".into()); }
        let (min, max) = (count(s, "minItems")?.unwrap_or(0), count(s, "maxItems")?);
        let mut first: Vec<J> = raw(s, "prefixItems").map_or(vec![], |p| p.arr().to_vec());
        let items = match raw(s, "items") { Some(J::Arr(a)) => { first = a.clone(); None } Some(x) => Some(x.clone()), None => None };
        let (ws, comma, open, close) = (self.ws(), self.g.byte(b','), self.g.byte(b'['), self.g.byte(b']'));
        let n = first.len();
        let item = match items { Some(J::Bool(false)) => self.g.rule(vec![]), Some(x) => self.schema(&x)?, None => self.any() };
        // after the listed items
        let mut tail = if n == 0 {
            let mut v = vec![item];
            v.extend(self.g.repeat(&[comma, ws, item], min.saturating_sub(1), max.map(|m| m.saturating_sub(1)))?);
            let mut alts = vec![];
            if min == 0 { alts.push(vec![]); }
            if max != Some(0) { alts.push(v); }
            self.g.rule(alts)
        } else { let v = self.g.repeat(&[comma, ws, item], min.saturating_sub(n), max.map(|m| m.saturating_sub(n)))?; self.g.rule(vec![v]) };
        for (i, x) in first.iter().enumerate().rev() {
            let mut alts = vec![];
            if i >= min { alts.push(vec![]); }
            if max.is_none_or(|m| i < m) { let e = self.schema(x)?; alts.push(if i > 0 { vec![comma, ws, e, tail] } else { vec![e, tail] }); }
            tail = self.g.rule(alts);
        }
        if max.is_some_and(|m| m < min) { return Err("'maxItems' is smaller than 'minItems'".into()); }
        Ok(self.g.rule(vec![vec![open, ws, tail, ws, close]]))
    }

    fn text(&mut self, s: &J) -> Result<El, String> {
        let (min, max) = (count(s, "minLength")?.unwrap_or(0), count(s, "maxLength")?);
        if max.is_some_and(|m| m < min) { return Err("'maxLength' is smaller than 'minLength'".into()); }
        let (day, time) = (r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,9})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)");
        // any other format is a note to the reader, as the JSON Schema standard has it
        let format = match raw(s, "format").and_then(|f| f.str()) {
            Some("date") => Some(format!("^{day}$")), Some("time") => Some(format!("^{time}$")), Some("date-time") => Some(format!("^{day}T{time}$")),
            Some("uuid") => Some("^[0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$".into()),
            Some("ipv4") => Some(r"^((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$".into()),
            Some("email") => Some(r"^[A-Za-z0-9_%+-]+(\.[A-Za-z0-9_%+-]+)*@([A-Za-z0-9]+(-[A-Za-z0-9]+)*\.)+[A-Za-z]{2,24}$".into()),
            _ => None,
        };
        let pattern = raw(s, "pattern").map(|p| p.str().map(|p| p.to_string()).ok_or("'pattern' must be a text")).transpose()?;
        let quote = self.g.byte(b'"');
        let mut v = vec![quote];
        match (pattern, format) {
            (Some(_), Some(_)) => return Err("'pattern' and 'format' together are not supported".into()),
            (Some(p), None) | (None, Some(p)) => {
                if min > 0 || max.is_some() { return Err("a length limit together with 'pattern' or 'format' is not supported".into()); }
                v.push(Pattern { s: p.chars().collect(), i: 0, c: self, text: &p }.whole()?);
            }
            (None, None) if min == 0 && max.is_none() => return Ok(self.string()),
            (None, None) => { let ch = self.char(); v.extend(self.g.repeat(&[ch], min, max)?); }
        }
        v.push(quote);
        Ok(self.g.rule(vec![v]))
    }

    /// A number between the bounds (value, excluded). With bounds, digit by digit against them, and without an exponent.
    fn number(&mut self, int: bool, lo: Option<(J, bool)>, hi: Option<(J, bool)>) -> Result<El, String> {
        let (minus, digit, point) = (self.g.byte(b'-'), self.g.ranges(&[(b'0', b'9')]), self.g.byte(b'.'));
        if lo.is_none() && hi.is_none() {
            let (zero, lead) = (self.g.byte(b'0'), self.g.ranges(&[(b'1', b'9')]));
            let mut v = vec![lead];
            v.extend(self.g.repeat(&[digit], 0, Some(DIGITS - 1))?);
            let whole = self.g.rule(vec![vec![zero], v]);
            let sign = self.g.rule(vec![vec![], vec![minus]]);
            if int { return Ok(self.g.rule(vec![vec![sign, whole]])); }
            let mut f = vec![point];
            f.extend(self.g.repeat(&[digit], 1, Some(DIGITS))?);
            let f = self.g.rule(vec![vec![], f]);
            let (e, pm) = (self.g.ranges(&[(b'e', b'e'), (b'E', b'E')]), self.g.ranges(&[(b'+', b'+'), (b'-', b'-')]));
            let pm = self.g.rule(vec![vec![], vec![pm]]);
            let mut x = vec![e, pm];
            x.extend(self.g.repeat(&[digit], 1, Some(2))?);
            let x = self.g.rule(vec![vec![], x]);
            return Ok(self.g.rule(vec![vec![sign, whole, f, x]]));
        }
        let bound = |b: Option<(J, bool)>| b.map(|(j, x)| { let J::Num(t) = &j else { unreachable!() }; Bound::new(t, x) });
        let (lo, hi) = (bound(lo), bound(hi));
        let zero = |x: bool| Bound { neg: false, int: vec![0], frac: vec![], excl: x };
        let mut alts = vec![];
        if hi.as_ref().is_none_or(|h| !h.neg) {
            let from = match &lo { Some(l) if !l.neg => l.clone(), _ => zero(false) };
            for a in self.magnitude(int, &from, hi.as_ref())? { alts.push(a); }
        }
        if lo.as_ref().is_none_or(|l| l.neg) {
            let from = match &hi { Some(h) if h.neg => h.clone(), _ => zero(true) };
            for a in self.magnitude(int, &from, lo.as_ref())? { alts.push([vec![minus], a].concat()); }
        }
        Ok(self.g.rule(alts))
    }
    /// Digits of a number from `lo` to `hi`, both without their sign.
    fn magnitude(&mut self, int: bool, lo: &Bound, hi: Option<&Bound>) -> Result<Vec<Seq>, String> {
        let top = hi.map_or(DIGITS.max(lo.int.len() + 1), |h| h.int.len());
        if top > 320 { return Err("a number limit is too large".into()); }
        let mut alts = vec![];
        for len in lo.int.len()..=top {
            let mut d = Digits { c: self, int, lo, hi, len, frac: DIGITS.max(lo.frac.len()).max(hi.map_or(0, |h| h.frac.len())) + 1, memo: HashMap::new() };
            let e = d.at(0, len == lo.int.len(), hi.is_some_and(|h| len == h.int.len()));
            alts.push(vec![e]);
        }
        Ok(alts)
    }
}

#[derive(Clone)]
struct Bound { neg: bool, int: Vec<u8>, frac: Vec<u8>, excl: bool }
impl Bound {
    fn new(t: &str, excl: bool) -> Bound {
        let plain = if t.contains(['e', 'E']) { t.parse::<f64>().unwrap().to_string() } else { t.to_string() };
        let (neg, p) = plain.strip_prefix('-').map_or((false, &plain[..]), |p| (true, p));
        let (i, f) = p.split_once('.').unwrap_or((p, ""));
        let digits = |s: &str| s.bytes().map(|b| b - b'0').collect::<Vec<u8>>();
        let (mut int, mut frac) = (digits(i.trim_start_matches('0')), digits(f.trim_end_matches('0')));
        if int.is_empty() { int.push(0); }
        let neg = neg && (int != [0] || !frac.is_empty());
        if frac.is_empty() { frac.clear(); }
        Bound { neg, int, frac, excl }
    }
}
/// Numbers with `len` digits before the point, compared with the bounds from the left. `l`, `h`: so far equal to that bound.
struct Digits<'c, 'a, 'b> { c: &'c mut Compiler<'a>, int: bool, lo: &'b Bound, hi: Option<&'b Bound>, len: usize, frac: usize, memo: HashMap<(usize, bool, bool), El> }
impl Digits<'_, '_, '_> {
    fn at(&mut self, i: usize, l: bool, h: bool) -> El {
        if let Some(&e) = self.memo.get(&(i, l, h)) { return e; }
        let get = |b: &Bound| if i < self.len { b.int[i] } else { b.frac.get(i - self.len).copied().unwrap_or(0) };
        let left = |b: &Bound| b.frac.iter().skip(i.saturating_sub(self.len)).any(|&d| d > 0);
        let mut alts = vec![];
        if i >= self.len {
            let fits = (!l || (!left(self.lo) && !self.lo.excl)) && (!h || { let b = self.hi.unwrap(); left(b) || !b.excl });
            if fits { alts.push(vec![]); }
        }
        let (a, b) = (if l { get(self.lo) } else { (i == 0 && self.len > 1) as u8 }, if h { get(self.hi.unwrap()) } else { 9 });
        if i < self.len || (!self.int && i < self.len + self.frac) {
            let mut next: Vec<((bool, bool), Vec<(u8, u8)>)> = vec![];
            for d in a..=b {
                let k = (l && d == a, h && d == b);
                let r = (b'0' + d, b'0' + d);
                match next.iter_mut().find(|n| n.0 == k) { Some(n) => n.1.push(r), None => next.push((k, vec![r])) }
            }
            let point = self.c.g.byte(b'.');
            for ((l, h), set) in next {
                let (d, rest) = (self.c.g.ranges(&set), self.at(i + 1, l, h));
                alts.push(if i == self.len { vec![point, d, rest] } else { vec![d, rest] });
            }
        }
        let e = self.c.g.rule(alts);
        self.memo.insert((i, l, h), e);
        e
    }
}

/// A regular expression ('pattern') as a grammar for the inside of a JSON string.
struct Pattern<'c, 'a, 't> { s: Vec<char>, i: usize, c: &'c mut Compiler<'a>, text: &'t str }
impl Pattern<'_, '_, '_> {
    fn err<T>(&self, what: &str) -> Result<T, String> { Err(format!("the pattern '{}': {what}", self.text)) }
    fn peek(&self) -> Option<char> { self.s.get(self.i).copied() }
    fn eat(&mut self, c: char) -> bool { let y = self.peek() == Some(c); self.i += y as usize; y }
    fn count(&mut self) -> Option<usize> { let a = self.i; while self.peek().is_some_and(|c| c.is_ascii_digit()) { self.i += 1; } self.s[a..self.i].iter().collect::<String>().parse().ok() }
    fn whole(&mut self) -> Result<El, String> {
        let all = self.c.char();
        let any = self.c.g.repeat(&[all], 0, None)?;
        let mut alts = vec![];
        loop {
            let mut v = if self.eat('^') { vec![] } else { any.clone() };
            v.extend(self.branch()?);
            if !self.eat('$') { v.extend(any.clone()); }
            alts.push(v);
            if !self.eat('|') { break; }
        }
        if self.i < self.s.len() { return self.err(&format!("'{}' at place {} is not supported", self.s[self.i], self.i + 1)); }
        Ok(self.c.g.rule(alts))
    }
    fn branch(&mut self) -> Result<Seq, String> {
        let mut v = vec![];
        while let Some(c) = self.peek() {
            if matches!(c, '|' | ')' | '$') { break; }
            let one = self.atom()?;
            let (min, max) = match self.peek() {
                Some('*') => { self.i += 1; (0, None) }
                Some('+') => { self.i += 1; (1, None) }
                Some('?') => { self.i += 1; (0, Some(1)) }
                Some('{') => {
                    self.i += 1;
                    let Some(min) = self.count() else { return self.err("a '{' must be followed by a number") };
                    let max = if self.eat(',') { self.count() } else { Some(min) };
                    if !self.eat('}') || max.is_some_and(|m| m < min) { return self.err("a repetition is malformed"); }
                    (min, max)
                }
                _ => { v.push(one); continue; }
            };
            if !self.eat('?') && self.peek() == Some('+') { return self.err("possessive repetition is not supported"); } // "lazy" matches the same texts
            v.extend(self.c.g.repeat(&[one], min, max)?);
        }
        Ok(v)
    }
    fn atom(&mut self) -> Result<El, String> {
        let c = self.s[self.i];
        self.i += 1;
        match c {
            '(' => {
                if self.eat('?') && !self.eat(':') {
                    // (?<name>...) is only a group with a name
                    if !self.eat('<') || matches!(self.peek(), Some('=' | '!')) { return self.err("looking ahead or behind is not supported"); }
                    while self.peek().is_some_and(|c| c != '>') { self.i += 1; }
                    self.i += 1;
                }
                let mut alts = vec![self.branch()?];
                while self.eat('|') { alts.push(self.branch()?); }
                if !self.eat(')') { return self.err("a group is not closed, or '$' stands inside one"); }
                Ok(self.c.g.rule(alts))
            }
            '[' => { let s = self.class()?; Ok(self.c.chars(&s)) }
            '.' => Ok(self.c.chars(&except(&vec![(10, 10), (13, 13), (0x2028, 0x2029)]))),
            '\\' => { let s = self.escape(false)?; Ok(self.c.chars(&s)) }
            '^' | '*' | '+' | '?' | '{' => self.err(&format!("'{c}' at place {} is not supported", self.i)),
            c => Ok(self.c.chars(&vec![(c as u32, c as u32)])),
        }
    }
    fn escape(&mut self, class: bool) -> Result<Chars, String> {
        let Some(c) = self.peek() else { return self.err("it ends with a backslash") };
        self.i += 1;
        let digits = vec![(48, 57)];
        let word = vec![(48, 57), (65, 90), (95, 95), (97, 122)];
        let space = vec![(9, 13), (32, 32), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000), (0xFEFF, 0xFEFF)];
        let one = |c: u32| Ok(vec![(c, c)]);
        match c {
            'd' => Ok(digits), 'D' => Ok(except(&digits)), 'w' => Ok(word), 'W' => Ok(except(&word)), 's' => Ok(space), 'S' => Ok(except(&space)),
            'n' => one(10), 'r' => one(13), 't' => one(9), 'f' => one(12), 'v' => one(11), 'b' if class => one(8),
            'x' | 'u' => {
                let n = if c == 'x' { 2 } else { 4 };
                let h: String = self.s[self.i..(self.i + n).min(self.s.len())].iter().collect();
                self.i += n;
                match u32::from_str_radix(&h, 16) { Ok(v) if h.len() == n => one(v), _ => self.err("a \\x or \\u escape is malformed") }
            }
            c if c.is_ascii_alphanumeric() => self.err(&format!("\\{c} is not supported")),
            c => one(c as u32),
        }
    }
    fn class(&mut self) -> Result<Chars, String> {
        let not = self.eat('^');
        let mut v = vec![];
        loop {
            let Some(c) = self.peek() else { return self.err("a '[' is not closed") };
            self.i += 1;
            if c == ']' { break; }
            let a = if c == '\\' { self.escape(true)? } else { vec![(c as u32, c as u32)] };
            let single = a.len() == 1 && a[0].0 == a[0].1;
            if single && self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|&c| c != ']') {
                self.i += 1;
                let c = self.s[self.i];
                self.i += 1;
                let b = if c == '\\' { self.escape(true)? } else { vec![(c as u32, c as u32)] };
                if b.len() != 1 || b[0].0 != b[0].1 || b[0].0 < a[0].0 { return self.err("a range in [...] is malformed"); }
                v.push((a[0].0, b[0].0));
            } else { v.extend(a); }
        }
        let v = tidy(v);
        Ok(if not { except(&v) } else { v })
    }
}

// ---------------------------------------------------------------- grammar -> state machine
#[derive(Clone, Copy)]
enum Op { Set(u32), Rule(u32), End }
const ROOT: u32 = u32::MAX; // below the lowest open rule
const DEAD: u32 = 0;
const UNKNOWN: u32 = u32::MAX;
/// All the places in the grammar the text so far can stand at.
struct State { heads: Vec<u32>, next: Box<[u32; 256]>, end: bool }
struct Machine { ops: Vec<Op>, alts: Vec<Vec<u32>>, sets: Vec<Bytes>, nodes: Vec<(u32, u32)>, node_ids: HashMap<(u32, u32), u32>, states: Vec<State>, ids: HashMap<(Vec<u32>, bool), u32>, start: u32 }
impl Machine {
    fn new(g: Grammar, root: El) -> Result<Machine, String> {
        // Keep only what can be completed: then no text the machine allows ever leads into a dead end.
        let mut good = vec![false; g.rules.len()];
        let fine = |good: &[bool], a: &Seq| a.iter().all(|e| match e { El::Set(s) => g.sets[*s as usize] != [0; 4], El::Rule(r) => good[*r as usize] });
        loop {
            let mut more = false;
            for (i, r) in g.rules.iter().enumerate().rev() { if !good[i] && r.iter().any(|a| fine(&good, a)) { good[i] = true; more = true; } }
            if !more { break; }
        }
        let El::Rule(root) = root else { unreachable!() };
        if !good[root as usize] { return Err("no answer can satisfy this schema".into()); }
        let (mut ops, mut alts) = (vec![], vec![]);
        for r in &g.rules {
            alts.push(r.iter().filter(|a| fine(&good, a)).map(|a| { let at = ops.len() as u32; ops.extend(a.iter().map(|e| match e { El::Set(s) => Op::Set(*s), El::Rule(r) => Op::Rule(*r) })); ops.push(Op::End); at }).collect());
        }
        let mut m = Machine { ops, alts, sets: g.sets, nodes: vec![], node_ids: HashMap::new(), states: vec![], ids: HashMap::new(), start: 0 };
        m.intern(vec![], false); // DEAD
        let first = m.alts[root as usize].iter().map(|&a| (a, ROOT)).collect();
        m.start = m.close(first);
        Ok(m)
    }
    fn node(&mut self, pos: u32, parent: u32) -> u32 {
        let n = self.nodes.len() as u32;
        let i = *self.node_ids.entry((pos, parent)).or_insert(n);
        if i == n { self.nodes.push((pos, parent)); }
        i
    }
    fn intern(&mut self, heads: Vec<u32>, end: bool) -> u32 {
        let n = self.states.len() as u32;
        let i = *self.ids.entry((heads.clone(), end)).or_insert(n);
        if i == n { self.states.push(State { heads, next: Box::new([UNKNOWN; 256]), end }); }
        i
    }
    /// Follows rules and ends of rules from these places until every one waits for a byte.
    fn close(&mut self, mut todo: Vec<(u32, u32)>) -> u32 {
        let mut seen: HashSet<(u32, u32)> = todo.iter().copied().collect();
        let (mut heads, mut end) = (vec![], false);
        while let Some((pos, parent)) = todo.pop() {
            let mut go = |x: (u32, u32)| if seen.insert(x) { todo.push(x); };
            match self.ops[pos as usize] {
                Op::Set(_) => { let n = self.node(pos, parent); heads.push(n); }
                Op::End => if parent == ROOT { end = true; } else { go(self.nodes[parent as usize]); },
                Op::Rule(r) => {
                    // the last rule of a sequence needs no way back: lists do not grow the stack
                    let back = if let Op::End = self.ops[pos as usize + 1] { parent } else { self.node(pos + 1, parent) };
                    for &a in &self.alts[r as usize] { go((a, back)); }
                }
            }
        }
        heads.sort_unstable();
        self.intern(heads, end)
    }
    #[inline]
    fn step(&mut self, s: u32, b: u8) -> u32 {
        let n = self.states[s as usize].next[b as usize];
        if n != UNKNOWN { return n; }
        let mut to = vec![];
        for &h in &self.states[s as usize].heads {
            let (pos, parent) = self.nodes[h as usize];
            if let Op::Set(x) = self.ops[pos as usize] { if self.sets[x as usize][b as usize / 64] >> (b % 64) & 1 == 1 { to.push((pos + 1, parent)); } }
        }
        let n = if to.is_empty() { DEAD } else { self.close(to) };
        self.states[s as usize].next[b as usize] = n;
        n
    }
    fn run(&mut self, s: u32, text: &[u8]) -> u32 { let mut s = s; for &b in text { s = self.step(s, b); if s == DEAD { break; } } s }
    /// Forgets all states but `s`, whose new number it returns.
    fn forget(&mut self, s: u32) -> u32 {
        let (heads, end) = (std::mem::take(&mut self.states[s as usize].heads), self.states[s as usize].end);
        let old = std::mem::take(&mut self.nodes);
        self.node_ids.clear();
        self.states.clear();
        self.ids.clear();
        self.intern(vec![], false);
        let mut new = vec![];
        for h in heads {
            let mut chain = vec![];
            let mut at = h;
            while at != ROOT { let (pos, parent) = old[at as usize]; chain.push(pos); at = parent; }
            let n = chain.into_iter().rev().fold(ROOT, |p, pos| self.node(pos, p));
            new.push(n);
        }
        new.sort_unstable();
        self.start = u32::MAX; // long past it
        self.intern(new, end)
    }
}

/// The ordinary tokens in byte order, with the length of the part each shares with the one before.
pub struct Words { list: Vec<(u32, u32)>, tk: Arc<Tokenizer> }
impl Words {
    pub fn new(tk: Arc<Tokenizer>) -> Words {
        let mut v: Vec<u32> = (0..tk.len() as u32).filter(|&i| !tk.is_special(i) && !tk.bytes(i).is_empty()).collect();
        v.sort_unstable_by(|&a, &b| tk.bytes(a).cmp(tk.bytes(b)));
        let list = (0..v.len()).map(|i| (v[i], if i == 0 { 0 } else { tk.bytes(v[i]).iter().zip(tk.bytes(v[i - 1])).take_while(|(a, b)| a == b).count() as u32 })).collect();
        Words { list, tk }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase { /// nothing written yet
    Open, Thinking, Json, /// a tool call instead of an answer
    Call, /// Muse: who the message is for, and between two messages
    Head, Next }
/// Each lane enforces its own output constraint, including when guessing.
pub struct Rules { kind: Constraint, pub redrawn: usize, limit: Option<ThoughtLimit> }
enum Constraint { Text, NoCalls(u32), Json(Box<JsonRules>) }

// Keep the budget separate from the output format. For example a request
// can both forbid tool calls and bound the length of its thoughts.
struct ThoughtLimit { open: u32, close: u32, left: usize, inside: bool }
impl ThoughtLimit {
    fn take(&mut self, id: u32) {
        if id == self.close { self.inside = false; }
        else if id == self.open { self.inside = true; }
        else if self.inside { self.left = self.left.saturating_sub(1); }
    }
}
/// What the answer may look like: thoughts first if it likes, then JSON (or a tool call, if there are tools).
struct JsonRules { m: Machine, at: u32, phase: Phase, tools: bool, words: Arc<Words>, /// Muse: what stands in the head so far, and what may stand there
    head: Vec<u8>, heads: Vec<Vec<u8>>, called: bool }
impl Rules {
    /// With tool_choice=none, ordinary text is unrestricted. No need to
    /// sort the vocabulary or build a grammar for one forbidden token.
    pub fn no_calls(token: u32) -> Self { Self { kind: Constraint::NoCalls(token), redrawn: 0, limit: None } }
    pub fn text() -> Self { Self { kind: Constraint::Text, redrawn: 0, limit: None } }
    pub fn budget(mut self, n: usize, open: u32, close: u32) -> Self {
        self.limit = Some(ThoughtLimit { open, close, left: n, inside: false });
        self
    }
    fn forced_end(&self) -> Option<u32> {
        self.limit.as_ref().filter(|l| l.inside && l.left == 0).map(|l| l.close)
    }
    fn json(r: JsonRules) -> Self { Self { kind: Constraint::Json(Box::new(r)), redrawn: 0, limit: None } }
    pub fn label(&self) -> &'static str {
        match self.kind { Constraint::Text => "limited thought", Constraint::Json(_) => "JSON", Constraint::NoCalls(_) => "no tool calls" }
    }
    /// `schema`: None for any JSON object. `think`: whether the answer may begin with thoughts.
    pub fn new(schema: Option<&J>, words: Arc<Words>, think: bool, tools: bool) -> Result<Rules, String> {
        let m = machine(schema)?;
        Ok(Self::json(JsonRules { at: m.start, m, phase: if think { Phase::Open } else { Phase::Json }, tools, words, head: vec![], heads: vec![], called: false }))
    }
    /// For Muse Glimmer: thoughts, comments and calls of `tools` as it likes, but what it says to the user has to be JSON. Without a
    /// `schema` it has to call a tool. `within`: the answer begins within the message to the user.
    pub fn muse(schema: Option<Option<&J>>, words: Arc<Words>, tools: &[String], within: bool) -> Result<Rules, String> {
        let m = machine(schema.flatten())?;
        let heads = ["self", "commentary"].into_iter().chain(schema.map(|_| "user")).chain(tools.iter().map(|t| t.as_str())).map(|t| format!("assistant to={t}").into_bytes()).collect();
        Ok(Self::json(JsonRules { at: m.start, m, phase: if within { Phase::Json } else { Phase::Head }, tools: !tools.is_empty(), words, head: b"assistant".to_vec(), heads, called: false }))
    }
    /// The answer begins in the middle of a thought.
    pub fn thinking(mut self) -> Self {
        if let Some(l) = &mut self.limit { l.inside = true; }
        if let Constraint::Json(r) = &mut self.kind { r.phase = Phase::Thinking; }
        self
    }
    pub fn allows(&mut self, id: u32) -> bool {
        if let Some(end) = self.forced_end() { return id == end; }
        match &mut self.kind { Constraint::Text => true, Constraint::NoCalls(call) => id != *call, Constraint::Json(r) => r.allows(id) }
    }
    pub fn take(&mut self, id: u32) {
        if let Some(l) = &mut self.limit { l.take(id); }
        if let Constraint::Json(r) = &mut self.kind { r.take(id); }
    }
    pub fn mask(&mut self, logits: &mut [f32]) {
        self.redrawn += 1;
        if let Some(end) = self.forced_end() {
            for (i, l) in logits.iter_mut().enumerate() { if i != end as usize { *l = f32::NEG_INFINITY; } }
            return;
        }
        match &mut self.kind {
            Constraint::Text => {},
            Constraint::NoCalls(call) => logits[*call as usize] = f32::NEG_INFINITY,
            Constraint::Json(r) => r.mask(logits),
        }
    }
}
impl JsonRules {
    fn muse_allows(&mut self, id: u32) -> bool {
        use crate::tok::muse::*;
        let w = self.words.clone();
        match self.phase {
            _ if !w.tk.is_special(id) => match self.phase {
                Phase::Json => { let b = w.tk.bytes(id); !b.is_empty() && self.m.run(self.at, b) != DEAD }
                Phase::Head => { let b = w.tk.bytes(id); !b.is_empty() && self.heads.iter().any(|h| h.strip_prefix(&self.head[..]).is_some_and(|r| r.starts_with(b))) }
                Phase::Next => false,
                _ => true,
            },
            Phase::Json => id == END_OF_TURN && self.m.states[self.at as usize].end,
            Phase::Head => id == MESSAGE && self.heads.contains(&self.head),
            Phase::Next => id == START || id == END_OF_TURN && self.called,
            Phase::Call => id == END_OF_MESSAGE || id == END_OF_TURN,
            _ => id == END_OF_MESSAGE,
        }
    }
    fn muse_take(&mut self, id: u32) {
        use crate::tok::muse::*;
        match id {
            START => { self.head.clear(); self.phase = Phase::Head; }
            MESSAGE => self.phase = match &self.head[..] { b"assistant to=self" | b"assistant to=commentary" => Phase::Thinking, b"assistant to=user" => Phase::Json, _ => { self.called = true; Phase::Call } },
            END_OF_MESSAGE => self.phase = Phase::Next,
            END_OF_TURN => {}
            _ if self.phase == Phase::Head => { let w = self.words.clone(); self.head.extend_from_slice(w.tk.bytes(id)); }
            _ if self.phase == Phase::Json => self.step_json(id),
            _ => {}
        }
    }
    fn step_json(&mut self, id: u32) {
        let w = self.words.clone();
        self.at = self.m.run(self.at, w.tk.bytes(id));
        if self.m.states.len() > 50_000 { self.at = self.m.forget(self.at); }
    }
    /// DeepSeek: how a tool call begins, which no JSON does.
    fn calls(&self, id: u32) -> bool {
        let tk = &self.words.tk;
        tk.family == Family::DeepSeek && self.tools && self.at == self.m.start && matches!(self.phase, Phase::Open | Phase::Json) && matches!(tk.bytes(id), b"\n\n" | b"<")
    }
    fn allows(&mut self, id: u32) -> bool {
        if !self.heads.is_empty() { return self.muse_allows(id); }
        if self.calls(id) { return true; }
        let c = self.words.tk.c;
        match self.phase {
            Phase::Call => true,
            Phase::Thinking => id == c.think_end || !self.words.tk.is_special(id),
            _ if self.words.tk.is_special(id) => if id == c.think { self.phase == Phase::Open }
                else if id == c.calls { self.tools && self.at == self.m.start }
                else if id == c.eos { self.m.states[self.at as usize].end } else { false },
            _ => { let w = self.words.clone(); let b = w.tk.bytes(id); !b.is_empty() && self.m.run(self.at, b) != DEAD }
        }
    }
    /// Takes in a token that is allowed.
    fn take(&mut self, id: u32) {
        if !self.heads.is_empty() { return self.muse_take(id); }
        if self.calls(id) { self.phase = if self.words.tk.bytes(id) == b"<" { Phase::Call } else { Phase::Json }; return; }
        let c = self.words.tk.c;
        match (self.phase, id) {
            (Phase::Call, _) => {}
            (Phase::Open, _) if id == c.think => self.phase = Phase::Thinking,
            (Phase::Thinking, _) => if id == c.think_end { self.phase = Phase::Json; },
            _ if id == c.calls => self.phase = Phase::Call,
            _ if id == c.eos => {}
            _ => {
                self.phase = Phase::Json;
                self.step_json(id);
            }
        }
    }
    /// Takes every forbidden token out of the running.
    fn mask(&mut self, logits: &mut [f32]) {
        let mut ok = vec![false; logits.len()];
        let usual = self.words.tk.usual();
        for id in (0..usual.start).chain(usual.end..self.words.tk.len() as u32) { ok[id as usize] = self.allows(id); }
        let w = self.words.clone();
        if matches!(self.phase, Phase::Head | Phase::Next) { for x in &w.list { ok[x.0 as usize] = self.allows(x.0); } }
        else if self.phase == Phase::Call || self.phase == Phase::Thinking { for x in &w.list { ok[x.0 as usize] = true; } }
        else {
            let mut path = vec![self.at]; // the states after 0, 1, 2 ... bytes of the present token
            let mut dead = u32::MAX; // the first so many bytes of it are forbidden
            for &(id, same) in &w.list {
                if same >= dead { continue; }
                dead = u32::MAX;
                path.truncate(same as usize + 1);
                let b = w.tk.bytes(id);
                for (d, &x) in b.iter().enumerate().skip(same as usize) {
                    let n = self.m.step(path[d], x);
                    if n == DEAD { dead = d as u32 + 1; break; }
                    path.push(n);
                }
                ok[id as usize] = dead == u32::MAX;
            }
            if w.tk.family == Family::DeepSeek { for x in &w.list { if self.calls(x.0) { ok[x.0 as usize] = true; } } }
        }
        for (l, ok) in logits.iter_mut().zip(ok) { if !ok { *l = f32::NEG_INFINITY; } }
    }
}

fn machine(schema: Option<&J>) -> Result<Machine, String> {
    let none = J::Obj(vec![]);
    let mut c = Compiler { g: Grammar::default(), root: schema.unwrap_or(&none), refs: HashMap::new(), named: HashMap::new(), depth: 0 };
    let e = match schema { None => c.object(&none)?, Some(s) => c.schema(s)? };
    let root = c.g.rule(vec![vec![e]]);
    Machine::new(c.g, root)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn m(s: &str) -> Machine { machine(Some(&J::parse(s).unwrap())).unwrap_or_else(|e| panic!("{s}: {e}")) }
    fn ok(m: &mut Machine, t: &str) -> bool { let s = m.run(m.start, t.as_bytes()); m.states[s as usize].end }
    fn check(s: &str, good: &[&str], bad: &[&str]) {
        let mut m = m(s);
        for g in good { assert!(ok(&mut m, g), "{s} should allow {g}"); }
        for b in bad { assert!(!ok(&mut m, b), "{s} should forbid {b}"); }
    }
    fn refused(s: &str) -> String { machine(Some(&J::parse(s).unwrap())).err().unwrap_or_else(|| panic!("{s} should be refused")) }
    struct Dice(u64);
    impl Dice { fn roll(&mut self, n: usize) -> usize { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 20) as usize % n } }
    /// A random text the machine allows. Byte by byte, so every step of the way must leave a way on.
    fn random(m: &mut Machine, d: &mut Dice) -> Option<String> {
        let (mut s, mut t) = (m.start, vec![]);
        loop {
            let next: Vec<u8> = (0..=255).filter(|&b| m.step(s, b) != DEAD).collect();
            let end = m.states[s as usize].end;
            assert!(end || !next.is_empty(), "dead end after {}", String::from_utf8_lossy(&t));
            if end && (next.is_empty() || d.roll(3) == 0) { return Some(String::from_utf8(t).expect("valid UTF-8")); }
            if t.len() > 3000 { return None; }
            let close: Vec<u8> = next.iter().copied().filter(|b| b"\"]},:".contains(b)).collect();
            let b = if !close.is_empty() && d.roll(3) > 0 { close[d.roll(close.len())] } else { next[d.roll(next.len())] };
            t.push(b);
            s = m.step(s, b);
        }
    }

    #[test] fn any_object() {
        let mut m = machine(None).unwrap();
        for g in ["{}", "{ }", "{\"a\": [1, -2.5e-7, true, null, {\"ü\\n\": \"\\ud83d\\ude00😀\"}]}", "{\n  \"a\": {\n    \"b\": []\n  }\n}", "{\"a\":1,\"b\":\"\"}"] { assert!(ok(&mut m, g), "{g}"); J::parse(g).unwrap(); }
        for b in ["", "[]", "1", "{", "{\"a\"}", "{\"a\":01}", "{\"a\":1,}", "{a:1}", "{\"a\":\"\n\"}", "{\"a\":\"\\ud83d\"}", "{}}", "{\"a\":.5}", "{\"a\":1.}", " {}", "{\"a\":\"\\x\"}", "```json\n{}\n```"] { assert!(!ok(&mut m, b), "{b}"); }
    }
    #[test] fn random_texts_parse() {
        let mut d = Dice(88172645463325252);
        let mut m = machine(None).unwrap();
        let mut n = 0;
        while n < 400 { if let Some(t) = random(&mut m, &mut d) { J::parse(&t).unwrap_or_else(|e| panic!("{t}: {e}")); n += 1; } }
    }
    #[test] fn objects() {
        let s = r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"tags":{"type":"array","items":{"enum":["a","b"]}}},"required":["name","age"],"additionalProperties":false}"#;
        check(s, &[r#"{"name": "x", "age": 3}"#, r#"{"name":"x","age":-3,"tags":["a","b"]}"#, "{\n  \"name\": \"\",\n  \"age\": 0,\n  \"tags\": []\n}"],
            &["{}", r#"{"name": "x"}"#, r#"{"age":3,"name":"x"}"#, r#"{"name":"x","age":3.5}"#, r#"{"name":"x","age":3,"tags":["c"]}"#, r#"{"name":"x","age":3,"b":1}"#, r#"{"name":"x","age":3,}"#]);
        check(r#"{"properties":{"a":{"type":"null"},"b":{"type":"boolean"}}}"#, &["{}", r#"{"a":null}"#, r#"{"b":true}"#, r#"{"a":null, "b":false}"#], &[r#"{,"b":true}"#, r#"{"a":null,}"#]);
        // others beside the listed ones, but never a listed name with the wrong type, however it is spelled
        check(r#"{"type":"object","properties":{"ab":{"type":"integer"}},"additionalProperties":{"type":"string"}}"#,
            &["{}", r#"{"ab":1}"#, r#"{"ab":1,"abc":"x","a":"y","":"z","b":""}"#, r#"{"x\n":"1"}"#], &[r#"{"ab":"x"}"#, r#"{"abc":1}"#, r#"{"\u0061b":"x"}"#, r#"{"ab":1,"ab":"x"}"#]);
        assert!(refused(r#"{"type":"object","required":["x"],"additionalProperties":false}"#).contains("required"));
    }
    #[test] fn numbers() {
        fn range(s: &str, lo: f64, hi: f64, open: (bool, bool), steps: &[&str]) {
            let mut m = m(s);
            for t in steps { let x: f64 = t.parse().unwrap(); let want = (x > lo || x == lo && !open.0) && (x < hi || x == hi && !open.1); assert_eq!(ok(&mut m, t), want, "{s}: {t}"); }
        }
        let ints: Vec<String> = (-1200..1200).map(|i| i.to_string()).collect();
        let ints: Vec<&str> = ints.iter().map(|s| s.as_str()).collect();
        for (a, b) in [(0, 10), (1, 100), (-5, 5), (17, 523), (-999, -8), (7, 7), (-1000, 1000), (99, 101)] { range(&format!(r#"{{"type":"integer","minimum":{a},"maximum":{b}}}"#), a as f64, b as f64, (false, false), &ints); }
        range(r#"{"type":"integer","exclusiveMinimum":-3,"exclusiveMaximum":12}"#, -3.0, 12.0, (true, true), &ints);
        range(r#"{"type":"integer","minimum":42}"#, 42.0, f64::MAX, (false, false), &ints);
        range(r#"{"type":"integer","maximum":-42}"#, f64::MIN, -42.0, (false, false), &ints);
        let dec: Vec<String> = (-3000..3000).flat_map(|i| [format!("{:.3}", i as f64 / 1000.0), format!("{:.2}", i as f64 / 100.0)]).collect();
        let dec: Vec<&str> = dec.iter().map(|s| s.as_str()).filter(|s| !s.starts_with("-0.00")).collect();
        for (a, b) in [(0.0, 1.0), (-0.5, 0.25), (0.125, 2.5), (-2.75, -1.005), (1.0, 1.0), (-1.0, 12.5)] {
            range(&format!(r#"{{"type":"number","minimum":{a:?},"maximum":{b:?}}}"#), a, b, (false, false), &dec);
            if a < b { range(&format!(r#"{{"type":"number","exclusiveMinimum":{a:?},"exclusiveMaximum":{b:?}}}"#), a, b, (true, true), &dec); }
        }
        check(r#"{"type":"number"}"#, &["0", "-0.5", "1e5", "12.25E-3"], &["00", "+1", "1e", "NaN", "0x1"]);
        assert!(refused(r#"{"type":"integer","minimum":5,"maximum":4}"#).contains("satisfy"));
        refused(r#"{"type":"number","multipleOf":0.5}"#);
    }
    #[test] fn strings() {
        check(r#"{"type":"string","minLength":2,"maxLength":3}"#, &[r#""ab""#, r#""äö😀""#, r#""\n\u00e4""#, r#""\ud83d\ude00x""#], &[r#""a""#, r#""abcd""#, r#""😀""#, "ab"]);
        check(r#"{"type":"string","pattern":"^[A-Z]{2,3}-\\d+(x|yz)?$"}"#, &[r#""AB-1""#, r#""ABC-123yz""#], &[r#""A-1""#, r#""AB-""#, r#""AB-1xx""#, r#""ab-1""#]);
        check(r#"{"type":"string","pattern":"\"\\\\."}"#, &[r#""a\"\\b""#, r#""\"\\\\c""#], &[r#""\"a""#, r#""a""#]);
        check(r#"{"type":"string","pattern":"^[^\\x00-\\x7F]+$"}"#, &["\"äö€😀\""], &["\"aä\"", "\"\""]);
        check(r#"{"type":"string","pattern":"^(a*)*$|^b"}"#, &["\"\"", "\"aaa\"", "\"bcd\""], &["\"ab\"", "\"c\""]);
        check(r#"{"type":"string","format":"date-time"}"#, &["\"2026-12-20T01:46:39Z\"", "\"2026-01-02T23:59:59.123+01:00\""], &["\"2026-13-20T01:46:39Z\"", "\"2026-12-20\""]);
        check(r#"{"type":"string","format":"uuid"}"#, &["\"123e4567-e89b-12d3-a456-426614174000\""], &["\"123e4567\""]);
        check(r#"{"type":"string","format":"ipv4"}"#, &["\"192.168.0.1\"", "\"255.0.10.99\""], &["\"256.0.0.1\"", "\"1.2.3\"", "\"01.2.3.4\""]);
        check(r#"{"type":"string","format":"uri"}"#, &["\"anything\""], &["1"]);
        for p in ["(?=a)b", "a\\\\1", "a^b", "(", "[a", "a{2", "\\\\p{L}"] { refused(&format!(r#"{{"type":"string","pattern":"{p}"}}"#)); }
    }
    #[test] fn arrays() {
        check(r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}"#, &["[1]", "[1, 2,3]", "[\n  1,\n  2\n]"], &["[]", "[1,2,3,4]", "[\"a\"]", "[1,]"]);
        check(r#"{"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}],"items":false,"minItems":2}"#, &["[\"a\", 1]"], &["[\"a\"]", "[1,\"a\"]", "[\"a\",1,2]"]);
        check(r#"{"type":"array","prefixItems":[{"type":"string"}],"items":{"type":"null"}}"#, &["[]", "[\"a\"]", "[\"a\",null,null]"], &["[null]"]);
        check(r#"{"type":"array"}"#, &["[]", "[1,\"a\",{}]"], &["{}"]);
        check(r#"{"type":"array","maxItems":0}"#, &["[]"], &["[1]"]);
    }
    #[test] fn joined_and_recursive() {
        check(r##"{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["v","next"],"additionalProperties":false}}}"##,
            &[r#"{"v":1,"next":null}"#, r#"{"v":1,"next":{"v":2,"next":{"v":3,"next":null}}}"#], &[r#"{"v":1}"#, r#"{"v":1,"next":{"v":2}}"#]);
        check(r#"{"anyOf":[{"type":"object","properties":{"k":{"const":"a"}},"required":["k"]},{"type":"object","properties":{"k":{"const":"b"},"n":{"type":"integer"}},"required":["k","n"]}]}"#, &[r#"{"k":"a"}"#, r#"{"k":"b","n":1}"#], &[r#"{"k":"b"}"#, r#"{"k":"c"}"#]);
        check(r##"{"allOf":[{"$ref":"#/$defs/a"},{"properties":{"y":{"type":"integer","maximum":9}},"required":["y"]}],"$defs":{"a":{"type":"object","properties":{"x":{"type":"string"},"y":{"type":"number","minimum":5}},"required":["x"]}}}"##, &[r#"{"x":"","y":7}"#], &[r#"{"x":""}"#, r#"{"x":"","y":4}"#, r#"{"x":"","y":10}"#, r#"{"x":"","y":7.5}"#]);
        check(r#"{"type":["string","null"],"maxLength":2}"#, &["null", "\"ab\""], &["\"abc\"", "1"]);
        check(r#"{"enum":["x y",1,null,{"a":[1]}]}"#, &["\"x y\"", "1", "null", "{\"a\": [1]}"], &["\"x\"", "2"]);
        check("{}", &["1", "\"a\"", "{}", "[]", "null", "false"], &["", "nul"]);
        for s in [r#"{"not":{}}"#, r#"{"type":"object","patternProperties":{}}"#, r#"{"type":"array","uniqueItems":true}"#, r#"{"type":"array","contains":{}}"#, r##"{"$ref":"#/nope"}"##, r#"{"$ref":"http://x"}"#, r#"{"type":"thing"}"#, r##"{"$ref":"#"}"##, r#"{"type":"string","maxLength":900000}"#, "false"] { refused(s); }
    }
    #[test] fn random_schemas_hold() {
        // what comes out of a schema parses and satisfies a check of its own
        let s = r##"{"type":"object","properties":{"id":{"type":"integer","minimum":-20,"maximum":300},"p":{"type":"number","exclusiveMinimum":0,"maximum":1.5},"s":{"type":"string","minLength":1,"maxLength":4},"l":{"type":"array","minItems":1,"maxItems":3,"items":{"$ref":"#/$defs/e"}},"more":{"$ref":"#"}},"required":["id","p","s","l"],"additionalProperties":false,"$defs":{"e":{"enum":["red","blue"]}}}"##;
        fn valid(j: &J) -> bool {
            let J::Obj(o) = j else { return false };
            let n = |k: &str| j.get(k).and_then(|x| x.num());
            o.iter().all(|e| ["id", "p", "s", "l", "more"].contains(&e.0.as_str())) && n("id").is_some_and(|x| x.fract() == 0.0 && (-20.0..=300.0).contains(&x)) && n("p").is_some_and(|x| x > 0.0 && x <= 1.5)
                && j.get("s").and_then(|s| s.str()).is_some_and(|s| (1..=4).contains(&s.chars().count())) && j.get("l").is_some_and(|l| (1..=3).contains(&l.arr().len()) && l.arr().iter().all(|x| matches!(x.str(), Some("red" | "blue")))) && j.get("more").is_none_or(valid)
        }
        let (mut m, mut d, mut n) = (m(s), Dice(1234567), 0);
        while n < 300 { if let Some(t) = random(&mut m, &mut d) { assert!(valid(&J::parse(&t).unwrap_or_else(|e| panic!("{t}: {e}"))), "{t}"); n += 1; } }
    }
    #[test] fn no_calls_blocks_only_the_control_token() {
        for call in [tok::CALLS, tok::qwen::CALL, tok::deepseek::DSML] {
            let mut r = Rules::no_calls(call);
            assert!(!r.allows(call));
            for id in [tok::THINK, tok::THINK_END, call - 1, call + 1, tok::EOS] {
                assert!(r.allows(id));
                r.take(id);
                assert!(!r.allows(call));
            }
            let mut l = vec![1.0; call as usize + 8];
            r.mask(&mut l);
            assert_eq!(r.redrawn, 1);
            for (i, &v) in l.iter().enumerate() {
                assert_eq!(v, if i == call as usize { f32::NEG_INFINITY } else { 1.0 });
            }
        }
    }
    #[test] fn no_calls_and_thought_budget_are_independent() {
        let mut a = Rules::no_calls(7).budget(1, 2, 3).thinking();
        let mut b = Rules::no_calls(7).budget(0, 2, 3);
        assert!(a.allows(1) && b.allows(1));
        a.take(1);
        assert!(a.allows(3) && !a.allows(1) && b.allows(1));
        let mut logits = [1.0; 8];
        a.mask(&mut logits);
        assert_eq!(logits[3], 1.0);
        assert_eq!(logits.iter().filter(|v| v.is_finite()).count(), 1);
        a.take(3);
        b.take(2);
        assert!(a.allows(1) && !b.allows(1) && b.allows(3));
        b.take(3);
        assert!(!a.allows(7) && !b.allows(7));
        assert!(a.allows(1) && b.allows(1));
    }
    /// A thought ends after so many tokens, and nothing else is touched. Needs a model's tokenizer: PYROCLAST_MODEL.
    #[test] #[ignore] fn limited_thoughts() {
        let g = crate::gguf::Gguf::open(std::path::Path::new(&std::env::var("PYROCLAST_MODEL").unwrap())).unwrap();
        let tk = Arc::new(Tokenizer::load(&g).unwrap());
        let (words, c) = (Arc::new(Words::new(tk.clone())), tk.c);
        let word = tk.encode("well")[0];
        let free = |r: &mut Rules| { let mut l = vec![0f32; tk.len()]; r.mask(&mut l); l.iter().filter(|x| **x == 0.0).count() };
        for n in [0, 1, 5] {
            for json in [false, true] {
                let make = || if json { Rules::new(None, words.clone(), true, false).unwrap() } else { Rules::text() }.budget(n, c.think, c.think_end);
                // one begins within a thought, the other opens it itself
                let mut open = make();
                assert!(open.allows(c.think));
                open.take(c.think);
                for mut r in [make().thinking(), open] {
                    for _ in 0..n { assert!(r.allows(word) && r.allows(c.think_end) && free(&mut r) > 1000); r.take(word); }
                    assert!(!r.allows(word) && !r.allows(c.eos) && r.allows(c.think_end));
                    assert_eq!(free(&mut r), 1);
                    r.take(c.think_end);
                    assert_eq!(r.allows(word), !json);
                    if !json { assert_eq!(free(&mut r), tk.len()); for _ in 0..20 { r.take(word); assert!(r.allows(word) && r.allows(c.eos)); } }
                    else { let b = tk.encode("{")[0]; assert!(r.allows(b)); }
                }
            }
        }
    }
    /// With the model's own words: set PYROCLAST_MODEL to the model folder and run with --ignored.
    #[test] #[ignore] fn real_words() {
        let g = crate::gguf::Gguf::open(std::path::Path::new(&std::env::var("PYROCLAST_MODEL").unwrap())).unwrap();
        let tk = Arc::new(Tokenizer::load(&g).unwrap());
        let t = std::time::Instant::now();
        let words = Arc::new(Words::new(tk.clone()));
        println!("{} words sorted in {:.0} ms", words.list.len(), t.elapsed().as_secs_f64() * 1e3);
        let schema = J::parse(r#"{"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer","maximum":99999},"tags":{"type":"array","items":{"type":"string","maxLength":40}}},"required":["name","n"]}"#).unwrap();
        for (s, text) in [(None, "{\n  \"städte\": [\"Köln 😀\", {\"a\\n\": -1.5e3}],\n  \"ok\": true\n}"), (Some(&schema), "{\"name\": \"Ada \\\"L.\\\"\", \"n\": 4711, \"tags\": [\"x\", \"größer\"]}")] {
            let mut r = Rules::new(s, words.clone(), true, false).unwrap();
            let ids = [vec![tk.c.think], tk.encode("Well, \"no\" JSON } here."), vec![tk.c.think_end], tk.encode(text), vec![tk.c.eos]].concat();
            let mut worst = 0f64;
            for (i, &id) in ids.iter().enumerate() {
                let mut l = vec![0f32; tk.len()];
                let t = std::time::Instant::now();
                r.mask(&mut l);
                worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
                // the quick way through all words and the slow one, word by word, agree
                if i % 4 == 0 || i + 2 > ids.len() { for t in 0..l.len() as u32 { assert_eq!(l[t as usize] == 0.0, r.allows(t), "token {t} after {i}"); } }
                assert!(r.allows(id), "token {id} ({}) after {i}", String::from_utf8_lossy(tk.bytes(id)));
                assert!(l.iter().any(|&x| x == 0.0));
                r.take(id);
            }
            let Constraint::Json(r) = &r.kind else { panic!("expected JSON rules") };
            println!("{} tokens, slowest mask {worst:.1} ms, {} states", ids.len(), r.m.states.len());
        }
    }
    #[test] fn forgetting_changes_nothing() {
        let mut m = m(r#"{"type":"array","items":{"type":"array","items":{"type":"string","maxLength":5}}}"#);
        let s = m.run(m.start, b"[[\"a\",\"bc");
        let s = m.forget(s);
        let e = m.run(s, b"def\"], []]");
        assert!(e != DEAD && m.states[e as usize].end);
        assert_eq!(m.run(s, b"defg"), DEAD);
    }
}
