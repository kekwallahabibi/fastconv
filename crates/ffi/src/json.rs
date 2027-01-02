//! Minimal JSON reader/writer for the in-tree FFI wire format.
//!
//! Requests and responses cross the JNI/C boundary as JSON text so the Rust
//! and Kotlin sides share one explicit, debuggable serialization. Numbers
//! keep their raw spelling: integer fields are parsed with checked integer
//! conversions (never through `f64`, which cannot represent every `u64`),
//! and float fields parse the raw token exactly once.
//!
//! Both directions are bounded: nesting depth and total node count are
//! capped before allocation grows with hostile input, and every string the
//! writer emits is pure ASCII (non-ASCII becomes `\uXXXX` escapes), which
//! is valid modified UTF-8 for `NewStringUTF` on the JNI side.

/// Maximum nesting depth accepted by the parser.
pub(crate) const MAX_DEPTH: usize = 64;
/// Maximum number of JSON values accepted by the parser.
pub(crate) const MAX_VALUES: usize = 100_000;
use std::fmt::Write as _;

/// Maximum request size in bytes accepted across the boundary.
pub(crate) const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;

/// One parsed JSON value. Numbers retain their raw token spelling.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Looks up `key` in an object value.
    pub(crate) fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(fields) => {
                fields.iter().find(|(name, _)| name == key).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    pub(crate) fn as_object(&self) -> Result<&[(String, JsonValue)], String> {
        match self {
            JsonValue::Object(fields) => Ok(fields),
            _ => Err("expected a JSON object".to_owned()),
        }
    }

    pub(crate) fn as_array(&self) -> Result<&[JsonValue], String> {
        match self {
            JsonValue::Array(items) => Ok(items),
            _ => Err("expected a JSON array".to_owned()),
        }
    }

    pub(crate) fn as_str(&self) -> Result<&str, String> {
        match self {
            JsonValue::String(value) => Ok(value),
            _ => Err("expected a JSON string".to_owned()),
        }
    }

    pub(crate) fn as_bool(&self) -> Result<bool, String> {
        match self {
            JsonValue::Bool(value) => Ok(*value),
            _ => Err("expected a JSON boolean".to_owned()),
        }
    }

    /// Raw number token, for checked conversion by the caller.
    pub(crate) fn as_number_raw(&self) -> Result<&str, String> {
        match self {
            JsonValue::Number(raw) => Ok(raw),
            _ => Err("expected a JSON number".to_owned()),
        }
    }
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    values: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos = self.pos.saturating_add(1);
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos = self.pos.saturating_add(1);
        }
    }

    fn expect(&mut self, want: char) -> Result<(), String> {
        match self.bump() {
            Some(ch) if ch == want => Ok(()),
            other => Err(format!(
                "expected '{want}' at offset {}, found {other:?}",
                self.pos
            )),
        }
    }

    fn literal(&mut self, want: &str) -> Result<(), String> {
        for expected in want.chars() {
            if self.bump() != Some(expected) {
                return Err(format!("invalid literal at offset {}", self.pos));
            }
        }
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_DEPTH {
            return Err("JSON nesting exceeds the depth limit".to_owned());
        }
        self.values = self.values.saturating_add(1);
        if self.values > MAX_VALUES {
            return Err("JSON value count exceeds the limit".to_owned());
        }
        self.skip_ws();
        match self.peek() {
            Some('{') => {
                self.pos = self.pos.saturating_add(1);
                let mut fields = Vec::new();
                self.skip_ws();
                if self.peek() == Some('}') {
                    self.pos = self.pos.saturating_add(1);
                    return Ok(JsonValue::Object(fields));
                }
                loop {
                    self.skip_ws();
                    let JsonValue::String(key) = self.parse_value(depth.saturating_add(1))? else {
                        return Err("object key must be a string".to_owned());
                    };
                    self.skip_ws();
                    self.expect(':')?;
                    let value = self.parse_value(depth.saturating_add(1))?;
                    if fields.iter().any(|(existing, _)| existing == &key) {
                        return Err(format!("duplicate object key '{key}'"));
                    }
                    fields.push((key, value));
                    self.skip_ws();
                    match self.bump() {
                        Some(',') => {}
                        Some('}') => break,
                        other => {
                            return Err(format!(
                                "expected ',' or '}}' at offset {}, found {other:?}",
                                self.pos
                            ));
                        }
                    }
                }
                Ok(JsonValue::Object(fields))
            }
            Some('[') => {
                self.pos = self.pos.saturating_add(1);
                let mut items = Vec::new();
                self.skip_ws();
                if self.peek() == Some(']') {
                    self.pos = self.pos.saturating_add(1);
                    return Ok(JsonValue::Array(items));
                }
                loop {
                    let item = self.parse_value(depth.saturating_add(1))?;
                    items.push(item);
                    self.skip_ws();
                    match self.bump() {
                        Some(',') => {}
                        Some(']') => break,
                        other => {
                            return Err(format!(
                                "expected ',' or ']' at offset {}, found {other:?}",
                                self.pos
                            ));
                        }
                    }
                }
                Ok(JsonValue::Array(items))
            }
            Some('"') => Ok(JsonValue::String(self.parse_string()?)),
            Some('t') => {
                self.literal("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some('f') => {
                self.literal("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some('n') => {
                self.literal("null")?;
                Ok(JsonValue::Null)
            }
            Some('-' | '0'..='9') => self.parse_number(),
            other => Err(format!(
                "unexpected character {other:?} at offset {}",
                self.pos
            )),
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let ch = self
                .bump()
                .ok_or_else(|| "truncated \\u escape".to_owned())?;
            let digit = ch
                .to_digit(16)
                .ok_or_else(|| format!("invalid \\u escape digit {ch:?}"))?;
            value = digit.saturating_add(value.saturating_mul(16));
        }
        Ok(value)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        // Bounded by the request-size cap enforced by the caller.
        let mut out = String::new();
        loop {
            let ch = self
                .bump()
                .ok_or_else(|| "unterminated string".to_owned())?;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc = self
                        .bump()
                        .ok_or_else(|| "unterminated escape".to_owned())?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let first = self.parse_hex4()?;
                            if (0xD800..0xDC00).contains(&first) {
                                // High surrogate: a low-surrogate escape must follow.
                                if self.bump() != Some('\\') || self.bump() != Some('u') {
                                    return Err("unpaired high surrogate in \\u escape".to_owned());
                                }
                                let second = self.parse_hex4()?;
                                if !(0xDC00..0xE000).contains(&second) {
                                    return Err("unpaired high surrogate in \\u escape".to_owned());
                                }
                                let combined =
                                    0x1_0000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                                let decoded = char::from_u32(combined)
                                    .ok_or_else(|| "invalid surrogate pair".to_owned())?;
                                out.push(decoded);
                            } else if (0xDC00..0xE000).contains(&first) {
                                return Err("unpaired low surrogate in \\u escape".to_owned());
                            } else {
                                let decoded = char::from_u32(first)
                                    .ok_or_else(|| "invalid \\u escape code point".to_owned())?;
                                out.push(decoded);
                            }
                        }
                        other => return Err(format!("invalid escape '\\{other}'")),
                    }
                }
                ch if u32::from(ch) < 0x20 => {
                    return Err("unescaped control character in string".to_owned());
                }
                ch => out.push(ch),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos = self.pos.saturating_add(1);
        }
        match self.peek() {
            Some('0') => {
                self.pos = self.pos.saturating_add(1);
            }
            Some('1'..='9') => {
                while matches!(self.peek(), Some('0'..='9')) {
                    self.pos = self.pos.saturating_add(1);
                }
            }
            _ => return Err(format!("invalid number at offset {start}")),
        }
        if self.peek() == Some('.') {
            self.pos = self.pos.saturating_add(1);
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err(format!("invalid fraction at offset {start}"));
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.pos = self.pos.saturating_add(1);
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.pos = self.pos.saturating_add(1);
            if matches!(self.peek(), Some('-' | '+')) {
                self.pos = self.pos.saturating_add(1);
            }
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err(format!("invalid exponent at offset {start}"));
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.pos = self.pos.saturating_add(1);
            }
        }
        let raw: String = self.chars[start..self.pos].iter().collect();
        Ok(JsonValue::Number(raw))
    }
}

/// Parses a complete JSON document; trailing content is rejected.
pub(crate) fn parse(input: &str) -> Result<JsonValue, String> {
    // The char count never exceeds the byte count; reserve with failure
    // instead of infallibly inflating a capped 4 MiB request into a
    // 16 MiB `Vec<char>` with no allocation check.
    let mut chars = Vec::new();
    chars
        .try_reserve(input.len())
        .map_err(|err| format!("request too large to parse: {err}"))?;
    chars.extend(input.chars());
    let mut parser = Parser {
        chars,
        pos: 0,
        values: 0,
    };
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.chars.len() {
        return Err(format!(
            "trailing characters after JSON document at offset {}",
            parser.pos
        ));
    }
    Ok(value)
}

/// Escapes `text` as JSON string content (without surrounding quotes).
///
/// Non-ASCII characters become `\uXXXX` escapes (surrogate pairs for astral
/// characters), so the result is always plain ASCII.
pub(crate) fn escape_into(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ch if u32::from(ch) < 0x20 || u32::from(ch) > 0x7E => {
                let mut buf = [0u16; 2];
                for &unit in ch.encode_utf16(&mut buf).iter() {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            ch => out.push(ch),
        }
    }
}

/// Returns `text` as a quoted JSON string.
pub(crate) fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len().saturating_add(2));
    out.push('"');
    escape_into(&mut out, text);
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::{JsonValue, escape_into, parse, quoted};

    #[test]
    fn parses_nested_document_and_preserves_number_spelling() -> Result<(), String> {
        let value = parse(r#"{"a":[1,2.5e3,-4,"x\n",true,null],"b":{}}"#)?;
        assert_eq!(
            value
                .get("a")
                .and_then(|v| if let JsonValue::Array(items) = v {
                    items.get(1)
                } else {
                    None
                }),
            Some(&JsonValue::Number("2.5e3".to_owned()))
        );
        assert_eq!(value.get("b"), Some(&JsonValue::Object(Vec::new())));
        Ok(())
    }

    #[test]
    fn decodes_surrogate_pairs_and_rejects_lone_surrogates() -> Result<(), String> {
        let value = parse("\"\\ud83d\\ude00\"")?;
        assert_eq!(value, JsonValue::String("😀".to_owned()));
        assert!(parse("\"\\ud83d!\"").is_err());
        assert!(parse("\"\\ude00\"").is_err());
        Ok(())
    }

    #[test]
    fn rejects_trailing_garbage_and_bad_numbers() {
        assert!(parse("{} x").is_err());
        assert!(parse("01").is_err());
        assert!(parse("[1,]").is_err());
        assert!(parse("\"unterminated").is_err());
        assert!(parse("\"bad\\q\"").is_err());
    }

    #[test]
    fn writer_escapes_to_ascii_and_roundtrips() -> Result<(), String> {
        assert_eq!(quoted("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        let original = "emoji 😀 ctrl\u{1} slash/";
        let mut escaped = String::new();
        escape_into(&mut escaped, original);
        assert!(escaped.is_ascii());
        let reparsed = parse(&quoted(original))?;
        assert_eq!(reparsed, JsonValue::String(original.to_owned()));
        Ok(())
    }
}
