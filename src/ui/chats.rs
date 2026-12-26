// The chats of the page, one file each in the folder chats beside settings.json. The first line says what is needed for the list, the second
// one holds the messages with their files, as the page made them. The page draws them as text only, whatever is in them.
use crate::json::{q, J};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// A chat's file. Its name is made of 16 digits from the page and nothing else, so it cannot lead anywhere else.
fn file(root: &Path, body: &J) -> Result<PathBuf, String> {
    let id = body.get("id").and_then(J::str).unwrap_or("");
    if id.len() != 16 || !id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) { return Err("this is not a chat".into()); }
    Ok(root.join("chats").join(format!("{id}.json")))
}

/// All chats without their messages, the newest first.
pub fn list(root: &Path) -> String {
    let mut all: Vec<(f64, String)> = std::fs::read_dir(root.join("chats")).into_iter().flatten().flatten().filter_map(|e| {
        let name = e.file_name().to_string_lossy().into_owned();
        let id = name.strip_suffix(".json")?;
        file(root, &J::Obj(vec![("id".into(), J::Str(id.into()))])).ok()?;
        let mut first = String::new();
        BufReader::new(std::fs::File::open(e.path()).ok()?.take(4096)).read_line(&mut first).ok()?;
        let head = J::parse(&first).ok()?;
        let time = head.get("time")?.num()?;
        Some((time, format!("{{\"id\":{},\"title\":{},\"time\":{time:.0}}}", q(id), q(head.get("title")?.str()?))))
    }).collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    format!("[{}]", all.into_iter().map(|x| x.1).collect::<Vec<_>>().join(","))
}

/// The messages of a chat.
pub fn open(root: &Path, body: &J) -> Result<String, String> {
    let text = std::fs::read_to_string(file(root, body)?).map_err(|_| "This chat is no longer there.")?;
    let messages = text.split_once('\n').map_or("", |x| x.1).trim();
    match J::parse(messages) { Ok(J::Arr(_)) => Ok(messages.into()), _ => Err("This chat cannot be read.".into()) }
}

pub fn save(root: &Path, body: &J) -> Result<(), String> {
    let to = file(root, body)?;
    let messages = body.get("messages").filter(|m| matches!(m, J::Arr(_))).ok_or("there are no messages")?;
    let title: String = body.get("title").and_then(J::str).unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
    std::fs::create_dir_all(root.join("chats")).map_err(|e| format!("The chat could not be saved: {e}"))?;
    super::settings::replace(&to, &format!("{{\"title\":{},\"time\":{now}}}\n{}\n", q(&title), messages.python())).map_err(|e| format!("The chat could not be saved. {e}"))
}

pub fn delete(root: &Path, body: &J) -> Result<(), String> { std::fs::remove_file(file(root, body)?).map_err(|e| format!("The chat could not be deleted: {e}")) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn keeps_chats() {
        let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-chats", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let j = |s: &str| J::parse(s).unwrap();
        assert_eq!(list(&d), "[]");
        save(&d, &j(r#"{"id":"00000000000000aa","title":"  First\n \"one\" ","messages":[{"role":"user","content":"zwei\nZeilen, 漢字 \u0001"}]}"#)).unwrap();
        save(&d, &j(r#"{"id":"00000000000000bb","title":"Second","messages":[]}"#)).unwrap();
        let l = j(&list(&d));
        assert_eq!(l.arr().len(), 2);
        assert!(l.arr().iter().any(|c| c.get("title").and_then(J::str) == Some("First \"one\"")));
        let m = j(&open(&d, &j(r#"{"id":"00000000000000aa"}"#)).unwrap());
        assert_eq!(m.arr()[0].get("content").and_then(J::str), Some("zwei\nZeilen, 漢字 \u{1}"));
        // nothing but a chat can be named
        std::fs::write(d.join("settings.json"), "{}").unwrap();
        for id in ["", "../settings", "..\\settings", "00000000000000aa/../x", "00000000000000AA", "00000000000000a", "C:\\x"] {
            let b = J::Obj(vec![("id".into(), J::Str(id.into())), ("messages".into(), J::Arr(vec![]))]);
            assert!(open(&d, &b).is_err() && save(&d, &b).is_err() && delete(&d, &b).is_err(), "{id}");
        }
        assert!(save(&d, &j(r#"{"id":"00000000000000cc","messages":"x"}"#)).is_err());
        // a file from elsewhere does not spoil the list
        std::fs::write(d.join("chats").join("00000000000000dd.json"), "broken").unwrap();
        delete(&d, &j(r#"{"id":"00000000000000bb"}"#)).unwrap();
        assert_eq!(j(&list(&d)).arr().len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}
