//! OpenAI-compatible HTTP endpoint (`/v1/models`, `/v1/chat/completions`) for editors and other local clients.
//!
//! One engine, one request at a time. Prompts are rendered exactly as the GGUF chat template renders them (tool
//! declarations, tool calls and tool results included), so Inkling's native tool calling works. The K/V cache of the
//! previous request is kept and reused whenever the new prompt extends it token-for-token: clients echo earlier
//! replies back without their reasoning, so every finished reply is remembered under that echo and the echo is
//! replaced by the tokens that were actually generated (reasoning and all), which are the ones in the cache.
//!
//! Safety: listens on 127.0.0.1 only, refuses browser requests (any `Origin` header) and foreign `Host` headers
//! (DNS rebinding), and requires `Authorization: Bearer $INK_API_KEY` when that variable is set.

use crate::engine::Engine;
use crate::sampler::Sampler;
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use crate::batch::{BatchEngine, SampleCfg, SeqSlot, SWA_RING_BLKS};
use crate::engine::EXT;
use std::collections::VecDeque;
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const MODEL_ID: &str = "inkling-2-mini";
const MAX_BODY: usize = 64 << 20;

pub struct Cfg { pub model: String, pub ctx: usize, pub port: u16, pub effort: String, pub temp: f32, pub top_k: usize, pub top_p: f32,
                 pub seed: u64, pub max_gen: Option<usize>,
                 /// > 1: serve that many requests at once on the batched engine (see `run_batched`)
                 pub streams: usize, pub max_mem: Option<f64> }

// ----------------------------------------------------------------------------- JSON

#[derive(Clone, Debug, PartialEq)]
pub enum Json { Null, Bool(bool), Num(String), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }

impl Json {
    pub fn parse(s: &str) -> Result<Json, String> {
        let b = s.as_bytes();
        let mut i = 0;
        let v = parse_val(b, &mut i, 0)?;
        ws(b, &mut i);
        if i != b.len() { return Err(format!("trailing data at byte {i}")); }
        Ok(v)
    }
    pub fn get(&self, k: &str) -> Option<&Json> { match self { Json::Obj(v) => v.iter().find(|(a, _)| a == k).map(|(_, b)| b), _ => None } }
    pub fn as_str(&self) -> Option<&str> { match self { Json::Str(s) => Some(s), _ => None } }
    pub fn items(&self) -> &[Json] { match self { Json::Arr(v) => v, _ => &[] } }
    pub fn as_usize(&self) -> Option<usize> { match self { Json::Num(n) => n.parse::<f64>().ok().filter(|x| *x >= 0.0).map(|x| x as usize), _ => None } }
    fn truthy(&self) -> bool {
        match self { Json::Null => false, Json::Bool(b) => *b, Json::Str(s) => !s.is_empty(), Json::Arr(v) => !v.is_empty(), Json::Obj(v) => !v.is_empty(),
                     Json::Num(n) => n.parse::<f64>().map(|x| x != 0.0).unwrap_or(true) }
    }
    /// compact JSON (Python's `separators=(",", ":")`, `ensure_ascii=False`); `sort` sorts keys at every level
    pub fn dump(&self, sort: bool) -> String { let mut s = String::new(); self.write(&mut s, sort); s }
    fn write(&self, o: &mut String, sort: bool) {
        match self {
            Json::Null => o.push_str("null"),
            Json::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => o.push_str(n),
            Json::Str(s) => quote(s, o),
            Json::Arr(v) => {
                o.push('[');
                for (i, x) in v.iter().enumerate() { if i > 0 { o.push(',') } x.write(o, sort) }
                o.push(']')
            }
            Json::Obj(v) => {
                let mut kv: Vec<&(String, Json)> = v.iter().collect();
                if sort { kv.sort_by(|a, b| a.0.cmp(&b.0)); }
                o.push('{');
                for (i, (k, x)) in kv.into_iter().enumerate() { if i > 0 { o.push(',') } quote(k, o); o.push(':'); x.write(o, sort) }
                o.push('}')
            }
        }
    }
}

pub fn quote(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"), '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"), '\u{8}' => o.push_str("\\b"), '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}

fn q(s: &str) -> String { let mut o = String::new(); quote(s, &mut o); o }

fn ws(b: &[u8], i: &mut usize) { while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\n' | b'\r') { *i += 1; } }

fn parse_val(b: &[u8], i: &mut usize, depth: usize) -> Result<Json, String> {
    if depth > 128 { return Err("JSON nested too deep".into()); }
    ws(b, i);
    let err = |i: usize| format!("bad JSON at byte {i}");
    match b.get(*i) {
        Some(b'{') => {
            *i += 1;
            let mut v = Vec::new();
            ws(b, i);
            if b.get(*i) == Some(&b'}') { *i += 1; return Ok(Json::Obj(v)); }
            loop {
                ws(b, i);
                let k = parse_str(b, i)?;
                ws(b, i);
                if b.get(*i) != Some(&b':') { return Err(err(*i)); }
                *i += 1;
                v.push((k, parse_val(b, i, depth + 1)?));
                ws(b, i);
                match b.get(*i) { Some(b',') => *i += 1, Some(b'}') => { *i += 1; return Ok(Json::Obj(v)); } _ => return Err(err(*i)) }
            }
        }
        Some(b'[') => {
            *i += 1;
            let mut v = Vec::new();
            ws(b, i);
            if b.get(*i) == Some(&b']') { *i += 1; return Ok(Json::Arr(v)); }
            loop {
                v.push(parse_val(b, i, depth + 1)?);
                ws(b, i);
                match b.get(*i) { Some(b',') => *i += 1, Some(b']') => { *i += 1; return Ok(Json::Arr(v)); } _ => return Err(err(*i)) }
            }
        }
        Some(b'"') => Ok(Json::Str(parse_str(b, i)?)),
        Some(b't') if b[*i..].starts_with(b"true") => { *i += 4; Ok(Json::Bool(true)) }
        Some(b'f') if b[*i..].starts_with(b"false") => { *i += 5; Ok(Json::Bool(false)) }
        Some(b'n') if b[*i..].starts_with(b"null") => { *i += 4; Ok(Json::Null) }
        Some(c) if *c == b'-' || c.is_ascii_digit() => {
            let s = *i;
            *i += 1;
            while *i < b.len() && matches!(b[*i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') { *i += 1; }
            Ok(Json::Num(String::from_utf8_lossy(&b[s..*i]).into_owned()))
        }
        _ => Err(err(*i)),
    }
}

fn parse_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    if b.get(*i) != Some(&b'"') { return Err(format!("expected a string at byte {i}")); }
    *i += 1;
    let mut out: Vec<u8> = Vec::new();
    loop {
        match b.get(*i) {
            None => return Err("unterminated string".into()),
            Some(b'"') => { *i += 1; break; }
            Some(b'\\') => {
                let e = *b.get(*i + 1).ok_or("bad escape")?;
                *i += 2;
                match e {
                    b'"' => out.push(b'"'), b'\\' => out.push(b'\\'), b'/' => out.push(b'/'), b'b' => out.push(8), b'f' => out.push(12),
                    b'n' => out.push(b'\n'), b'r' => out.push(b'\r'), b't' => out.push(b'\t'),
                    b'u' => {
                        let mut cp = hex4(b, i)?;
                        if (0xD800..0xDC00).contains(&cp) && b.get(*i) == Some(&b'\\') && b.get(*i + 1) == Some(&b'u') {
                            *i += 2;
                            let lo = hex4(b, i)?;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF);
                        }
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(char::from_u32(cp).unwrap_or('\u{FFFD}').encode_utf8(&mut tmp).as_bytes());
                    }
                    _ => return Err("bad escape".into()),
                }
            }
            Some(&c) => { out.push(c); *i += 1; }
        }
    }
    String::from_utf8(out).map_err(|_| "invalid UTF-8 in string".into())
}

fn hex4(b: &[u8], i: &mut usize) -> Result<u32, String> {
    let s = b.get(*i..*i + 4).ok_or("bad \\u escape")?;
    let v = u32::from_str_radix(std::str::from_utf8(s).map_err(|_| "bad \\u escape")?, 16).map_err(|_| "bad \\u escape")?;
    *i += 4;
    Ok(v)
}

// ----------------------------------------------------------------------------- prompt rendering (the GGUF chat template)

/// a prompt piece: a control token, or literal text (never scanned for control tokens, so content cannot inject them)
enum Seg { Sp(&'static str), Txt(String) }

fn seg_key(segs: &[Seg]) -> String {
    segs.iter().map(|s| match s { Seg::Sp(t) => *t, Seg::Txt(t) => t.as_str() }).collect()
}

fn encode(tk: &Tokenizer, segs: &[Seg], out: &mut Vec<u32>) {
    for s in segs {
        match s {
            Seg::Sp(t) => out.extend(tk.encode(t, true)),
            Seg::Txt(t) => if !t.is_empty() { out.extend(tk.encode(t, false)) },
        }
    }
}

/// reasoning effort as rendered by the GGUF chat template
pub fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7, "high" => 0.9, "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 { "0".into() } else { format!("{v}") }
}

/// an assistant turn as the template renders it
struct Turn { name: String, reasoning: String, content: Json, calls: Vec<(String, Json)> }

fn render_turn(t: &Turn, out: &mut Vec<Seg>) -> Result<(), String> {
    let head = |out: &mut Vec<Seg>| { out.push(Seg::Sp("<|message_model|>")); if !t.name.is_empty() { out.push(Seg::Txt(t.name.clone())); } };
    if !t.reasoning.is_empty() {
        head(out); out.push(Seg::Sp("<|content_thinking|>")); out.push(Seg::Txt(t.reasoning.clone())); out.push(Seg::Sp("<|end_message|>"));
    }
    match &t.content {
        Json::Str(s) if !s.is_empty() || (t.calls.is_empty() && t.reasoning.is_empty()) => {
            head(out); out.push(Seg::Sp("<|content_text|>")); out.push(Seg::Txt(s.clone())); out.push(Seg::Sp("<|end_message|>"));
        }
        c @ Json::Arr(_) => for p in parts(c)? {
            head(out); out.push(Seg::Sp("<|content_text|>")); out.push(Seg::Txt(p)); out.push(Seg::Sp("<|end_message|>"));
        },
        _ => {}
    }
    for (name, args) in &t.calls {
        let Json::Obj(kv) = args else { return Err(format!("tool call {name}: arguments must be an object")) };
        let mut kv: Vec<&(String, Json)> = kv.iter().collect();
        kv.sort_by(|a, b| a.0.cmp(&b.0));
        let body: Vec<String> = kv.iter().map(|(k, v)| format!("{}:{}", q(k), v.dump(false))).collect();
        out.push(Seg::Sp("<|message_model|>")); out.push(Seg::Txt(name.clone())); out.push(Seg::Sp("<|content_invoke_tool_json|>"));
        out.push(Seg::Txt(format!("{{\"name\":{},\"args\":{{{}}}}}", q(name), body.join(","))));
        out.push(Seg::Sp("<|end_message|>"));
    }
    out.push(Seg::Sp("<|content_model_end_sampling|>"));
    Ok(())
}

/// the text parts of a message's `content` (a string or an array of parts)
fn parts(c: &Json) -> Result<Vec<String>, String> {
    match c {
        Json::Str(s) => Ok(vec![s.clone()]),
        Json::Arr(v) => v.iter().map(|p| match p {
            Json::Str(s) => Ok(s.clone()),
            _ => match p.get("type").and_then(Json::as_str) {
                None | Some("text") | Some("input_text") => Ok(p.get("text").and_then(Json::as_str).unwrap_or("").to_string()),
                Some(t) => Err(format!("unsupported content part type: {t} (this server is text-only)")),
            },
        }).collect(),
        _ => Ok(vec![]),
    }
}

fn parse_calls(m: &Json) -> Result<Vec<(String, Json)>, String> {
    m.get("tool_calls").map(Json::items).unwrap_or(&[]).iter().map(|tc| {
        let f = tc.get("function").ok_or("tool call without a function")?;
        let name = f.get("name").and_then(Json::as_str).ok_or("tool call function name must be a string")?.to_string();
        let args = match f.get("arguments") {
            Some(Json::Str(s)) if s.trim().is_empty() => Json::Obj(vec![]),
            Some(Json::Str(s)) => Json::parse(s).map_err(|e| format!("tool call {name}: arguments are not JSON: {e}"))?,
            Some(a) if a.truthy() => a.clone(),
            _ => Json::Obj(vec![]),
        };
        Ok((name, args))
    }).collect()
}

/// Render the request's messages + tools into prompt tokens. Assistant turns this server generated are replaced by
/// the exact generated tokens (looked up by their echo), so a multi-turn conversation extends the cached context.
fn render(req: &Json, effort: &str, tk: &Tokenizer, memo: &HashMap<String, Vec<u32>>) -> Result<(Vec<u32>, usize), String> {
    let msgs = req.get("messages").map(Json::items).unwrap_or(&[]);
    if msgs.is_empty() { return Err("`messages` must be a non-empty array".into()); }
    let mut toks = Vec::new();
    let mut hits = 0;
    let tools = req.get("tools").map(Json::items).unwrap_or(&[]);
    if !tools.is_empty() {
        let specs: Vec<Json> = tools.iter().map(|t| {
            let f = t.get("function").unwrap_or(t);
            let pick = |k: &str, d: Json| f.get(k).filter(|v| v.truthy()).cloned().unwrap_or(d);
            Json::Obj(vec![
                ("description".into(), pick("description", Json::Str(String::new()))),
                ("name".into(), f.get("name").cloned().unwrap_or(Json::Null)),
                ("parameters".into(), pick("parameters", Json::Obj(vec![]))),
                ("type".into(), t.get("type").filter(|v| v.truthy()).cloned().unwrap_or(Json::Str("function".into()))),
            ])
        }).collect();
        encode(tk, &[Seg::Sp("<|message_system|>"), Seg::Txt("tool_declare".into()), Seg::Sp("<|content_xml|>"),
                     Seg::Txt(Json::Arr(specs).dump(true)), Seg::Sp("<|end_message|>")], &mut toks);
    }
    let effort_segs = || vec![Seg::Sp("<|message_system|>"), Seg::Sp("<|content_text|>"),
                              Seg::Txt(format!("Thinking effort level: {}", effort_str(effort))), Seg::Sp("<|end_message|>")];
    let mut effort_done = false;
    for m in msgs {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("");
        let rtok = match role {
            "user" => "<|message_user|>", "assistant" => "<|message_model|>", "system" | "developer" => "<|message_system|>",
            "tool" => "<|message_tool|>", r => return Err(format!("unknown message role: {r:?}")),
        };
        if !effort_done && rtok != "<|message_system|>" { encode(tk, &effort_segs(), &mut toks); effort_done = true; }
        let content = m.get("content").cloned().unwrap_or(Json::Null);
        let mut segs = Vec::new();
        if role == "assistant" {
            let mut t = Turn { name: m.get("name").and_then(Json::as_str).unwrap_or("").into(), reasoning: String::new(), content, calls: parse_calls(m)? };
            render_turn(&t, &mut segs)?;
            if let Some(gen) = memo.get(&seg_key(&segs)) { toks.extend_from_slice(gen); hits += 1; continue; }
            t.reasoning = m.get("reasoning_content").and_then(Json::as_str).unwrap_or("").into();
            segs.clear();
            render_turn(&t, &mut segs)?;
        } else {
            let mut name = String::new();
            if role == "tool" {
                if let Some(n) = m.get("name").and_then(Json::as_str).filter(|n| !n.is_empty()) { name = n.into(); }
                else if let Some(id) = m.get("tool_call_id").and_then(Json::as_str) {
                    for tc in msgs.iter().flat_map(|p| p.get("tool_calls").map(Json::items).unwrap_or(&[])) {
                        if tc.get("id").and_then(Json::as_str) == Some(id) {
                            if let Some(n) = tc.get("function").and_then(|f| f.get("name")).and_then(Json::as_str) { name = n.into(); }
                        }
                    }
                }
            }
            for p in parts(&content)? {
                segs.push(Seg::Sp(rtok));
                if !name.is_empty() { segs.push(Seg::Txt(name.clone())); }
                segs.push(Seg::Sp("<|content_text|>")); segs.push(Seg::Txt(p)); segs.push(Seg::Sp("<|end_message|>"));
            }
        }
        encode(tk, &segs, &mut toks);
    }
    if !effort_done { encode(tk, &effort_segs(), &mut toks); }
    Ok((toks, hits))
}

// ----------------------------------------------------------------------------- output parsing

#[derive(PartialEq, Clone, Copy)]
enum Mode { Idle, Header, Think, Text, Tool }

enum Delta { Reason(String), Text(String), Call(usize) }

/// Splits the generated stream into reasoning, text and tool calls, emitting valid UTF-8 only.
struct Reply { mode: Mode, pending: Vec<u8>, header: Vec<u8>, tool: Vec<u8>, content: String, reasoning: String, calls: Vec<(String, Json)>, ended: bool }

impl Reply {
    fn new() -> Reply {
        Reply { mode: Mode::Idle, pending: Vec::new(), header: Vec::new(), tool: Vec::new(), content: String::new(), reasoning: String::new(),
                calls: Vec::new(), ended: false }
    }

    fn push(&mut self, tk: &Tokenizer, t: u32, d: &mut Vec<Delta>) {
        if tk.is_special(t) {
            self.emit(d, true);
            match String::from_utf8_lossy(&tk.decode_bytes(t)).as_ref() {
                "<|message_model|>" => { self.mode = Mode::Header; self.header.clear(); }
                "<|content_thinking|>" => self.mode = Mode::Think,
                "<|content_text|>" => self.mode = Mode::Text,
                "<|content_invoke_tool_json|>" => { self.mode = Mode::Tool; self.tool.clear(); }
                "<|end_message|>" => { if self.mode == Mode::Tool { self.finish_call(d); } self.mode = Mode::Idle; }
                "<|content_model_end_sampling|>" => self.ended = true,
                _ => {}
            }
            return;
        }
        let b = tk.decode_bytes(t);
        match self.mode {
            Mode::Header => self.header.extend_from_slice(&b),
            Mode::Tool => self.tool.extend_from_slice(&b),
            Mode::Think | Mode::Text | Mode::Idle => { self.pending.extend_from_slice(&b); self.emit(d, false); }
        }
    }

    /// emit the valid UTF-8 prefix of `pending` (everything, lossily, when `all`)
    fn emit(&mut self, d: &mut Vec<Delta>, all: bool) {
        let n = if all { self.pending.len() } else { match std::str::from_utf8(&self.pending) { Ok(_) => self.pending.len(), Err(e) => e.valid_up_to() } };
        if n == 0 { return; }
        let s = String::from_utf8_lossy(&self.pending[..n]).into_owned();
        self.pending.drain(..n);
        if self.mode == Mode::Think { self.reasoning += &s; d.push(Delta::Reason(s)); } else { self.content += &s; d.push(Delta::Text(s)); }
    }

    fn finish_call(&mut self, d: &mut Vec<Delta>) {
        let raw = String::from_utf8_lossy(&self.tool).into_owned();
        match Json::parse(&raw) {
            Ok(j) => {
                let name = j.get("name").and_then(Json::as_str).map(str::to_string)
                    .unwrap_or_else(|| String::from_utf8_lossy(&self.header).trim().to_string());
                let args = match j.get("args") { Some(a @ Json::Obj(_)) => a.clone(), _ => Json::Obj(vec![]) };
                self.calls.push((name, args));
                d.push(Delta::Call(self.calls.len() - 1));
            }
            // not a valid call: hand it over as text rather than drop it
            Err(_) => { self.content += &raw; d.push(Delta::Text(raw)); }
        }
    }
}

// ----------------------------------------------------------------------------- HTTP

struct Req { method: String, path: String, headers: Vec<(String, String)>, body: Vec<u8> }

impl Req {
    fn header(&self, k: &str) -> Option<&str> { self.headers.iter().find(|(a, _)| a == k).map(|(_, b)| b.as_str()) }
}

fn read_req(stream: &TcpStream) -> Result<Req, String> {
    let mut r = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").split('?').next().unwrap_or("").to_string());
    let mut headers = Vec::new();
    loop {
        let mut l = String::new();
        if r.read_line(&mut l).map_err(|e| e.to_string())? == 0 { break; }
        let l = l.trim_end();
        if l.is_empty() { break; }
        if let Some((k, v)) = l.split_once(':') { headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string())); }
    }
    let n: usize = headers.iter().find(|(k, _)| k == "content-length").and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    if n > MAX_BODY { return Err(format!("request body too large ({n} bytes)")); }
    let mut body = vec![0u8; n];
    r.read_exact(&mut body).map_err(|e| e.to_string())?;
    Ok(Req { method, path, headers, body })
}

fn respond(s: &mut TcpStream, status: &str, body: &str) {
    let _ = s.write_all(http(status, body).as_bytes());
    let _ = s.flush();
}

fn error(s: &mut TcpStream, status: &str, kind: &str, msg: &str) { respond(s, status, &error_body(kind, msg)); }

fn error_body(kind: &str, msg: &str) -> String { format!("{{\"error\":{{\"message\":{},\"type\":{}}}}}", q(msg), q(kind)) }

fn http(status: &str, body: &str) -> String {
    format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}", body.len())
}

fn models_body(max_ctx: usize) -> String {
    format!("{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"local\",\"context_length\":{max_ctx}}}]}}", q(MODEL_ID))
}

/// Refuse anything that is not a local, non-browser client (see the module docs).
fn allowed(req: &Req, port: u16, key: &Option<String>) -> Result<(), (&'static str, &'static str)> {
    if req.header("origin").is_some() { return Err(("403 Forbidden", "browser requests are not accepted")); }
    let host = req.header("host").unwrap_or("");
    let ok_host = ["127.0.0.1", "localhost"].iter().any(|h| host == *h || host == format!("{h}:{port}"));
    if !ok_host { return Err(("403 Forbidden", "unexpected Host header")); }
    if let Some(k) = key {
        if req.header("authorization").and_then(|a| a.strip_prefix("Bearer ")) != Some(k.as_str()) {
            return Err(("401 Unauthorized", "missing or wrong API key"));
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------- response formatting

/// One request's OpenAI `chat.completion` / `chat.completion.chunk` output.
struct Resp { id: String, created: u64, n: u64 }

impl Resp {
    fn new(n: u64) -> Resp {
        Resp { id: format!("chatcmpl-{n}"), created: SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0), n }
    }
    fn call_id(&self, i: usize) -> String { format!("call_{}_{i}", self.n) }
    fn chunk(&self, delta: &str, finish: &str, extra: &str) -> String {
        format!("data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{MODEL_ID}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]{extra}}}\n\n",
                self.id, self.created)
    }
    fn call_json(&self, i: usize, name: &str, args: &Json) -> String {
        format!("{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}", q(&self.call_id(i)), q(name), q(&args.dump(false)))
    }
    fn delta(&self, d: &Delta, reply: &Reply) -> String {
        let delta = match d {
            Delta::Reason(r) => format!("{{\"reasoning_content\":{}}}", q(r)),
            Delta::Text(r) => format!("{{\"content\":{}}}", q(r)),
            Delta::Call(i) => {
                let (name, args) = &reply.calls[*i];
                format!("{{\"tool_calls\":[{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                        q(&self.call_id(*i)), q(name), q(&args.dump(false)))
            }
        };
        self.chunk(&delta, "null", "")
    }
    /// HTTP header of a streamed response + the opening role chunk
    fn sse_head(&self) -> String {
        format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
                self.chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null", ""))
    }
    fn sse_tail(&self, finish: &str, usage: &str) -> String {
        format!("{}data: [DONE]\n\n", self.chunk("{}", &q(finish), &format!(",\"usage\":{usage}")))
    }
    /// complete non-streamed HTTP response
    fn full(&self, reply: &Reply, finish: &str, usage: &str) -> String {
        let calls: Vec<String> = reply.calls.iter().enumerate().map(|(i, (name, args))| self.call_json(i, name, args)).collect();
        let content = if reply.content.is_empty() && !calls.is_empty() { "null".to_string() } else { q(&reply.content) };
        let tool_calls = if calls.is_empty() { String::new() } else { format!(",\"tool_calls\":[{}]", calls.join(",")) };
        let body = format!(
            "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{MODEL_ID}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content},\"reasoning_content\":{}{tool_calls}}},\"finish_reason\":{}}}],\"usage\":{usage}}}",
            self.id, self.created, q(&reply.reasoning), q(finish));
        http("200 OK", &body)
    }
}

fn usage_json(prompt: usize, completion: usize) -> String {
    format!("{{\"prompt_tokens\":{prompt},\"completion_tokens\":{completion},\"total_tokens\":{}}}", prompt + completion)
}

/// The assistant turn a client will echo back for `reply` (no reasoning), as a memo key.
fn echo_key(reply: &Reply) -> Option<String> {
    let mut segs = Vec::new();
    let turn = Turn { name: String::new(), reasoning: String::new(), content: Json::Str(reply.content.clone()), calls: reply.calls.clone() };
    render_turn(&turn, &mut segs).ok().map(|_| seg_key(&segs))
}

/// Per-request generation limit: the request's own, else the server's, never past the context.
fn gen_limit(req: &Json, cfg_max: Option<usize>, ctx_left: usize) -> usize {
    let req_max = req.get("max_completion_tokens").or(req.get("max_tokens")).and_then(Json::as_usize);
    req_max.or(cfg_max).unwrap_or(usize::MAX).min(ctx_left.saturating_sub(4)).max(1)
}

// ----------------------------------------------------------------------------- server

struct Server<'a> {
    eng: &'a Engine, tk: &'a Tokenizer, cfg: &'a Cfg, sess: Session<'a>, sampler: Sampler,
    /// tokens whose K/V and conv state are in the cache, in order
    hist: Vec<u32>,
    /// generated assistant turns, by the way a client echoes them back
    memo: HashMap<String, Vec<u32>>,
    n_req: u64,
}

pub fn run(cfg: &Cfg) {
    if cfg.streams > 1 { return run_batched(cfg); }
    let eng = Engine::load(&cfg.model, cfg.ctx);
    let tk = Tokenizer::load(&eng.g);
    let key = std::env::var("INK_API_KEY").ok().filter(|k| !k.is_empty());
    let listener = TcpListener::bind(("127.0.0.1", cfg.port)).unwrap_or_else(|e| panic!("bind 127.0.0.1:{}: {e}", cfg.port));
    let mut srv = Server { eng: &eng, tk: &tk, cfg, sess: Session::new(&eng, &tk), sampler: Sampler::new(cfg.temp, cfg.top_k, cfg.top_p, eng.softcap, cfg.seed),
                           hist: Vec::new(), memo: HashMap::new(), n_req: 0 };
    eprintln!("[openai] serving {MODEL_ID} at http://127.0.0.1:{}/v1  (context {} tokens, effort {}, temp {}{})",
              cfg.port, eng.max_ctx, cfg.effort, cfg.temp, if key.is_some() { ", API key required" } else { "" });
    for conn in listener.incoming() {
        let Ok(mut s) = conn else { continue };
        let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
        let req = match read_req(&s) { Ok(r) => r, Err(e) => { error(&mut s, "400 Bad Request", "invalid_request_error", &e); continue; } };
        if let Err((status, msg)) = allowed(&req, cfg.port, &key) {
            eprintln!("[openai] refused {} {}: {msg}", req.method, req.path);
            error(&mut s, status, "permission_error", msg);
            continue;
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/v1/models") => respond(&mut s, "200 OK", &models_body(eng.max_ctx)),
            ("POST", "/v1/chat/completions") => srv.chat(&mut s, &req.body),
            _ => error(&mut s, "404 Not Found", "invalid_request_error", "unknown endpoint"),
        }
    }
}

impl<'a> Server<'a> {
    fn chat(&mut self, s: &mut TcpStream, body: &[u8]) {
        let pr = match prepare(body, &self.cfg.effort, self.tk, &self.memo, self.eng.max_ctx) {
            Ok(p) => p,
            Err((status, kind, msg)) => return error(s, status, kind, &msg),
        };
        let (req, toks, hits) = (pr.req, pr.toks, pr.hits);
        self.n_req += 1;
        let rs = Resp::new(self.n_req);
        let mut ok = true;
        if pr.stream { ok = s.write_all(rs.sse_head().as_bytes()).and_then(|_| s.flush()).is_ok(); }

        // reuse the cache when this prompt extends it, else start over
        let reuse = self.hist.len() < toks.len() && toks[..self.hist.len()] == self.hist[..];
        if !reuse { self.sess = Session::new(self.eng, self.tk); self.hist.clear(); }
        let reused = self.hist.len();
        let t0 = Instant::now();
        let first = self.sess.prefill(&toks[reused..]);
        let t_prefill = t0.elapsed();

        let max = gen_limit(&req, self.cfg.max_gen, self.sess.ctx_left());
        let tk = self.tk;
        let mut reply = Reply::new();
        let mut gen: Vec<u32> = Vec::new();
        let mut d = Vec::new();
        let t1 = Instant::now();
        let n = self.sess.generate(first, max, &mut self.sampler, |t| {
            gen.push(t);
            reply.push(tk, t, &mut d);
            if pr.stream && ok {
                for x in d.iter() {
                    ok = s.write_all(rs.delta(x, &reply).as_bytes()).and_then(|_| s.flush()).is_ok();
                    if !ok { break; }
                }
            }
            d.clear();
            ok && !reply.ended
        });
        let t_gen = t1.elapsed();
        reply.emit(&mut d, true);
        // `generate` stops on EOS without passing it to the callback; it is part of the turn all the same
        let eos = n > gen.len();
        if eos { gen.push(self.tk.eos); }
        let finished = eos || reply.ended;

        // the cache now holds the prompt and (all but possibly the last of) the generated tokens
        let n_past = self.sess.n_past;
        self.hist.truncate(0);
        self.hist.extend(toks.iter().chain(gen.iter()).take(n_past));
        self.sess = Session::resume(self.eng, self.tk, n_past);
        if finished { remember(&mut self.memo, &reply, &gen); }

        let finish = if !reply.calls.is_empty() { "tool_calls" } else if finished { "stop" } else { "length" };
        let usage = usage_json(toks.len(), gen.len());
        eprintln!("[openai] #{} prompt {} tok ({} cached{}, {} prefilled @ {:.0} tok/s) | generated {} tok @ {:.1} tok/s | {finish}{} | context {}/{}",
                  self.n_req, toks.len(), reused, if hits > 0 { format!(", {hits} turn(s) matched") } else { String::new() }, toks.len() - reused,
                  (toks.len() - reused) as f64 / t_prefill.as_secs_f64(), gen.len(), gen.len() as f64 / t_gen.as_secs_f64(),
                  if ok { "" } else { " (client went away)" }, n_past, self.eng.max_ctx);
        if !pr.stream { let _ = s.write_all(rs.full(&reply, finish, &usage).as_bytes()); }
        else if ok { let _ = s.write_all(rs.sse_tail(finish, &usage).as_bytes()); }
        let _ = s.flush();
    }
}

struct Prepared { req: Json, toks: Vec<u32>, hits: usize, stream: bool }

/// Parse and render a chat request into prompt tokens (errors as HTTP status, error type, message).
fn prepare(body: &[u8], default_effort: &str, tk: &Tokenizer, memo: &HashMap<String, Vec<u32>>, max_ctx: usize)
           -> Result<Prepared, (&'static str, &'static str, String)> {
    let bad = |m: String| ("400 Bad Request", "invalid_request_error", m);
    let req = std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(Json::parse).map_err(|e| bad(format!("body is not JSON: {e}")))?;
    let effort = match req.get("reasoning_effort") { Some(Json::Str(e)) => e.clone(), Some(Json::Num(n)) => n.clone(), _ => default_effort.to_string() };
    let (toks, hits) = render(&req, &effort, tk, memo).map_err(bad)?;
    if toks.len() + 64 > max_ctx {
        return Err(("400 Bad Request", "context_length_exceeded",
                    format!("prompt is {} tokens; this server's context is {max_ctx} (restart it with a larger -c)", toks.len())));
    }
    let stream = req.get("stream") == Some(&Json::Bool(true));
    Ok(Prepared { req, toks, hits, stream })
}

/// Remember a finished reply's tokens under the echo a client will send back (see the module docs).
fn remember(memo: &mut HashMap<String, Vec<u32>>, reply: &Reply, gen: &[u32]) {
    if let Some(k) = echo_key(reply) {
        if memo.len() >= 256 { memo.clear(); }
        memo.insert(k, gen.to_vec());
    }
}

// ----------------------------------------------------------------------------- multi-stream server (--streams N)
//
// The engine lives on the main thread; each connection gets a thread that reads its request, hands it over, and writes
// back whatever the engine thread sends (when the client goes away the send fails and the request is stopped).
// Every conversation owns a batch sequence slot. A request that extends a parked conversation only prefills its new
// tokens (`BatchEngine::extend`); all running requests decode together, one batched step at a time, and new requests
// join between steps. Parked conversations are evicted least-recently-used when sequence slots or KV memory run out.

/// what the engine thread sends a connection
enum Out { Bytes(String) }

struct Job { body: Vec<u8>, tx: mpsc::Sender<Out> }

fn conn_thread(mut s: TcpStream, port: u16, key: Option<String>, max_ctx: usize, jobs: mpsc::Sender<Job>) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let req = match read_req(&s) { Ok(r) => r, Err(e) => return error(&mut s, "400 Bad Request", "invalid_request_error", &e) };
    if let Err((status, msg)) = allowed(&req, port, &key) {
        eprintln!("[openai] refused {} {}: {msg}", req.method, req.path);
        return error(&mut s, status, "permission_error", msg);
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => respond(&mut s, "200 OK", &models_body(max_ctx)),
        ("POST", "/v1/chat/completions") => {
            let (tx, rx) = mpsc::channel();
            if jobs.send(Job { body: req.body, tx }).is_err() { return; }
            // ends when the engine thread drops its sender (request finished); a failed write drops `rx`, which stops it
            for Out::Bytes(b) in rx {
                if s.write_all(b.as_bytes()).and_then(|_| s.flush()).is_err() { break; }
            }
        }
        _ => error(&mut s, "404 Not Found", "invalid_request_error", "unknown endpoint"),
    }
}

/// a request being generated (or queued)
struct Live {
    tx: mpsc::Sender<Out>, rs: Resp, stream: bool, toks: Vec<u32>, hits: usize,
    reply: Reply, gen: Vec<u32>, max: usize,
    /// prompt tokens that were already in a parked conversation's cache
    cached: usize,
    /// prompt tokens in the cache so far (the prompt goes in pass by pass, between decode steps)
    fed: usize,
    eos: bool, gone: bool, oom: bool,
    queued: Instant, admitted: Option<Instant>, t_prefill: Duration, t_first: Option<Instant>,
}

impl Live {
    /// take one generated token: stream its deltas, note whether generation is over
    fn take(&mut self, tk: &Tokenizer, t: u32) {
        self.gen.push(t);
        if t == tk.eos { self.eos = true; return; }
        let mut d = Vec::new();
        self.reply.push(tk, t, &mut d);
        if self.stream && !self.gone {
            for x in &d {
                if self.tx.send(Out::Bytes(self.rs.delta(x, &self.reply))).is_err() { self.gone = true; break; }
            }
        }
    }
    fn done(&self, pos: usize, max_ctx: usize) -> bool {
        self.eos || self.reply.ended || self.gone || self.oom || self.gen.len() >= self.max || pos + 3 >= max_ctx
    }
}

/// a finished conversation whose K/V and conv state stay in the pool for its next turn
struct Parked { hist: Vec<u32>, slot: SeqSlot, used: Instant }

/// KV bytes kept free for activation growth during prefill
const ACT_MARGIN: usize = 512 << 20;

/// SWA page ring per sequence: 16 pages beyond the window let `extend` take 544-token passes (~4x the throughput of
/// the default 33-page ring's 32-token passes; see `inkling check-extend`), at ~250 MiB of SWA K/V per long conversation
const SERVER_SWA_RING: usize = SWA_RING_BLKS + 16;

fn evict_lru(parked: &mut Vec<Parked>, be: &mut BatchEngine) -> bool {
    let Some(i) = (0..parked.len()).min_by_key(|&i| parked[i].used) else { return false };
    let p = parked.swap_remove(i);
    eprintln!("[openai] evicted a parked conversation ({} tokens)", p.hist.len());
    be.release(p.slot);
    true
}

pub fn run_batched(cfg: &Cfg) {
    let eng = Engine::load(&cfg.model, cfg.ctx);
    let tk = Tokenizer::load(&eng.g);
    let key = std::env::var("INK_API_KEY").ok().filter(|k| !k.is_empty());
    let max_ctx = eng.max_ctx;
    // sequence slots: the running requests plus as many parked conversations again
    let n_slots = (cfg.streams * 2).max(8);
    let max_mem = BatchEngine::safe_mem_limit(&eng, cfg.max_mem);
    let mut be = BatchEngine::try_new_with_ring(&eng, n_slots, max_ctx, cfg.streams * SERVER_SWA_RING + 16, 256, true, max_mem, SERVER_SWA_RING)
        .unwrap_or_else(|e| { eprintln!("[openai] {e}"); std::process::exit(1) });

    let listener = TcpListener::bind(("127.0.0.1", cfg.port)).unwrap_or_else(|e| panic!("bind 127.0.0.1:{}: {e}", cfg.port));
    let (jobs_tx, jobs) = mpsc::channel::<Job>();
    {
        let (key, port) = (key.clone(), cfg.port);
        std::thread::spawn(move || for conn in listener.incoming() {
            let Ok(s) = conn else { continue };
            let (key, jobs_tx) = (key.clone(), jobs_tx.clone());
            std::thread::spawn(move || conn_thread(s, port, key, max_ctx, jobs_tx));
        });
    }
    eprintln!("[openai] serving {MODEL_ID} at http://127.0.0.1:{}/v1  ({} concurrent requests, {} sequence slots, context {max_ctx}, KV+state cap {:.1} GiB, effort {}, temp {}{})",
              cfg.port, cfg.streams, n_slots, max_mem as f64 / (1u64 << 30) as f64, cfg.effort, cfg.temp, if key.is_some() { ", API key required" } else { "" });

    let mut memo: HashMap<String, Vec<u32>> = HashMap::new();
    let mut queue: VecDeque<Live> = VecDeque::new();
    // generating requests, and requests whose prompt is still going in (each with its sequence slot)
    let (mut live, mut slots): (Vec<Live>, Vec<SeqSlot>) = (Vec::new(), Vec::new());
    let (mut pre, mut pre_slots): (Vec<Live>, Vec<SeqSlot>) = (Vec::new(), Vec::new());
    let mut parked: Vec<Parked> = Vec::new();
    let (mut n_req, mut n_calls) = (0u64, 0u64);
    let mut sample = || { n_calls += 1; SampleCfg { temp: cfg.temp, top_k: cfg.top_k, top_p: cfg.top_p, seed: cfg.seed ^ n_calls.wrapping_mul(0x9E37_79B9_7F4A_7C15) } };

    loop {
        // ---- intake (block only when there is nothing to do)
        let mut incoming = Vec::new();
        if live.is_empty() && pre.is_empty() && queue.is_empty() {
            match jobs.recv() { Ok(j) => incoming.push(j), Err(_) => return }
        }
        while let Ok(j) = jobs.try_recv() { incoming.push(j); }
        for j in incoming {
            match prepare(&j.body, &cfg.effort, &tk, &memo, max_ctx) {
                Err((status, kind, msg)) => { let _ = j.tx.send(Out::Bytes(http(status, &error_body(kind, &msg)))); }
                Ok(pr) => {
                    n_req += 1;
                    let rs = Resp::new(n_req);
                    // streamed responses start right away, so a client never times out waiting in the queue
                    if pr.stream && j.tx.send(Out::Bytes(rs.sse_head())).is_err() { continue; }
                    let max = gen_limit(&pr.req, cfg.max_gen, max_ctx - pr.toks.len());
                    queue.push_back(Live { tx: j.tx, rs, stream: pr.stream, toks: pr.toks, hits: pr.hits, reply: Reply::new(),
                                           gen: Vec::new(), max, cached: 0, fed: 0, eos: false, gone: false, oom: false,
                                           queued: Instant::now(), admitted: None, t_prefill: Duration::ZERO, t_first: None });
                }
            }
        }

        // ---- admission: resume a parked conversation this prompt extends, or start a new sequence with the prompt's
        // first window (packed prefill); the rest of every prompt goes in pass by pass below
        let mut fresh: Vec<Live> = Vec::new();
        let (mut need_swa, mut need_full) = (0usize, 0usize);
        while live.len() + pre.len() + fresh.len() < cfg.streams {
            let Some(mut l) = queue.pop_front() else { break };
            let best = (0..parked.len()).filter(|&i| parked[i].hist.len() < l.toks.len() && l.toks.starts_with(&parked[i].hist))
                .max_by_key(|&i| parked[i].hist.len());
            if let Some(i) = best {
                let p = parked.swap_remove(i);
                (l.cached, l.fed, l.admitted) = (p.hist.len(), p.hist.len(), Some(Instant::now()));
                pre.push(l);
                pre_slots.push(p.slot);
                continue;
            }
            // a new sequence needs a free slot and pages for its first window: evict parked conversations until it fits
            let (ns, nf) = be.pages_to_grow(None, l.toks.len().min(EXT));
            let mut ok = true;
            while be.free_seq_slots() <= fresh.len() || !be.kv_fits(need_swa + ns, need_full + nf, ACT_MARGIN) {
                if !evict_lru(&mut parked, &mut be) { ok = false; break; }
            }
            if !ok {
                if live.is_empty() && pre.is_empty() && fresh.is_empty() {
                    let msg = format!("prompt of {} tokens does not fit in the KV memory cap (raise --max-mem)", l.toks.len());
                    let _ = l.tx.send(Out::Bytes(if l.stream { l.rs.chunk(&format!("{{\"content\":{}}}", q(&msg)), "\"error\"", "") + "data: [DONE]\n\n" }
                                                 else { http("507 Insufficient Storage", &error_body("server_error", &msg)) }));
                } else {
                    queue.push_front(l);
                }
                break;
            }
            (need_swa, need_full) = (need_swa + ns, need_full + nf);
            l.admitted = Some(Instant::now());
            fresh.push(l);
        }
        if !fresh.is_empty() {
            let prompts: Vec<(usize, &[u32], usize)> = fresh.iter().enumerate().map(|(i, l)| (i, &l.toks[..l.toks.len().min(EXT)], 1)).collect();
            let (new_slots, _, _) = be.prefill_packed(&prompts, Some(sample()));
            for (mut l, s) in fresh.into_iter().zip(new_slots) {
                l.fed = l.toks.len().min(EXT);
                pre.push(l);
                pre_slots.push(s);
            }
        }

        // ---- one prefill pass for every prompt still going in (longest pass the SWA ring allows), packed together
        let mut work_len: Vec<usize> = (0..pre.len()).map(|i| (pre[i].toks.len() - pre[i].fed).min(be.extend_span(pre_slots[i].pos))).collect();
        if work_len.iter().any(|&n| n > 0) {
            let (mut ns, mut nf) = (0usize, 0usize);
            for i in 0..pre.len() { let (a, b) = be.pages_to_grow(Some(&pre_slots[i]), work_len[i]); ns += a; nf += b; }
            while !be.kv_fits(ns, nf, ACT_MARGIN) {
                if evict_lru(&mut parked, &mut be) { continue; }
                // nothing left to evict: give up on the prompt with the most left to go
                let k = (0..pre.len()).filter(|&k| work_len[k] > 0).max_by_key(|&k| pre[k].toks.len() - pre[k].fed).unwrap();
                pre[k].oom = true;
                let (a, b) = be.pages_to_grow(Some(&pre_slots[k]), work_len[k]);
                (ns, nf, work_len[k]) = (ns - a, nf - b, 0);
            }
            let work: Vec<(usize, &[u32])> = (0..pre.len()).filter(|&i| work_len[i] > 0)
                .map(|i| (i, &pre[i].toks[pre[i].fed..pre[i].fed + work_len[i]])).collect();
            if !work.is_empty() { be.extend(&mut pre_slots, &work, Some(sample())); }
            for i in 0..pre.len() { pre[i].fed += work_len[i]; }
        }
        // prompts that are all in (or cannot be) start generating: their first token was sampled by the last pass
        let mut i = 0;
        while i < pre.len() {
            if pre[i].fed < pre[i].toks.len() && !pre[i].oom { i += 1; continue; }
            let (mut l, s) = (pre.remove(i), pre_slots.remove(i));
            l.t_prefill = l.admitted.map(|t| t.elapsed()).unwrap_or_default();
            l.t_first = Some(Instant::now());
            if !l.oom { let t = s.next_tok; l.take(&tk, t); }
            live.push(l);
            slots.push(s);
        }

        // ---- retire finished requests (park their conversations), then one batched decode step for the rest
        retire(&mut live, &mut slots, &mut parked, &mut memo, &mut be, max_ctx, n_slots - cfg.streams);
        if slots.is_empty() { continue; }
        let (mut ns, mut nf) = (0usize, 0usize);
        for s in &slots { let (a, b) = be.pages_to_grow(Some(s), 1); ns += a; nf += b; }
        while !be.kv_fits(ns, nf, ACT_MARGIN) {
            if evict_lru(&mut parked, &mut be) { continue; }
            // nothing left to evict: stop the longest running request
            let j = (0..slots.len()).max_by_key(|&j| slots[j].pos).unwrap();
            live[j].oom = true;
            break;
        }
        retire(&mut live, &mut slots, &mut parked, &mut memo, &mut be, max_ctx, n_slots - cfg.streams);
        if slots.is_empty() { continue; }
        let toks = be.step_tokens(&mut slots, Some(sample()));
        for (l, t) in live.iter_mut().zip(toks) { l.take(&tk, t); }
        retire(&mut live, &mut slots, &mut parked, &mut memo, &mut be, max_ctx, n_slots - cfg.streams);
    }
}

/// Finish every request that is done: send its last chunk (or whole response), remember the reply for the next turn,
/// and park its conversation (dropping the least recently used beyond `max_parked`).
fn retire(live: &mut Vec<Live>, slots: &mut Vec<SeqSlot>, parked: &mut Vec<Parked>, memo: &mut HashMap<String, Vec<u32>>,
          be: &mut BatchEngine, max_ctx: usize, max_parked: usize) {
    let mut i = 0;
    while i < live.len() {
        if !live[i].done(slots[i].pos, max_ctx) { i += 1; continue; }
        let (mut l, slot) = (live.remove(i), slots.remove(i));
        let mut d = Vec::new();
        l.reply.emit(&mut d, true);
        if l.stream && !l.gone { for x in &d { let _ = l.tx.send(Out::Bytes(l.rs.delta(x, &l.reply))); } }
        let finished = l.eos || l.reply.ended;
        if finished { remember(memo, &l.reply, &l.gen); }
        let finish = if !l.reply.calls.is_empty() { "tool_calls" } else if finished { "stop" } else { "length" };
        let usage = usage_json(l.toks.len(), l.gen.len());
        let t_gen = l.t_first.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        eprintln!("[openai] #{} prompt {} tok ({} cached{}, {} prefilled in {:.2}s, queued {:.2}s) | generated {} tok @ {:.1} tok/s | {finish}{}{} | {} running",
                  l.rs.n, l.toks.len(), l.cached, if l.hits > 0 { format!(", {} turn(s) matched", l.hits) } else { String::new() },
                  l.toks.len() - l.cached, l.t_prefill.as_secs_f64(),
                  (l.queued.elapsed().as_secs_f64() - t_gen - l.t_prefill.as_secs_f64()).max(0.0), l.gen.len(), l.gen.len() as f64 / t_gen.max(1e-9),
                  if l.gone { " (client went away)" } else { "" }, if l.oom { " (KV memory full)" } else { "" }, live.len());
        if !l.gone { let _ = l.tx.send(Out::Bytes(if l.stream { l.rs.sse_tail(finish, &usage) } else { l.rs.full(&l.reply, finish, &usage) })); }
        let hist: Vec<u32> = l.toks.iter().chain(&l.gen).take(slot.pos).copied().collect();
        parked.push(Parked { hist, slot, used: Instant::now() });
        while parked.len() > max_parked { evict_lru(parked, be); }
    }
}
