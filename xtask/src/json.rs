//! JSON parsing, printing and `FromJson` helpers for xtask reports.
//!
//! `JsonValue`/`ToJson` live in `fastconv-domain`; this module adds the
//! ordered printer (field order must survive, so the domain model is the print
//! source), an RFC 8259 parser into the in-tree model, the `json!` literal
//! macro and the field accessors the ffprobe/cargo `FromJson` implementations
//! share.

use std::fmt::Write as _;

pub use fastconv_domain::{JsonValue, ToJson};

/// Short alias used by the GUI verification code that predates the in-tree
/// model.
pub type Value = JsonValue;

/// Maximum container nesting accepted by the parser and the printer.
///
/// Deeper documents are rejected instead of exhausting the stack; 128 levels is
/// far beyond any real report (a full `cargo metadata` document nests ~8 deep).
const MAX_DEPTH: usize = 128;

/// Parses a value from the in-tree [`JsonValue`] model.
pub trait FromJson: Sized {
    /// # Errors
    ///
    /// Returns a human-readable error naming the offending field or value.
    fn from_json(value: &JsonValue) -> Result<Self, String>;
}

/// Describes the JSON kind of `value` for error messages.
#[must_use]
pub fn kind(value: &JsonValue) -> &'static str {
    match value {
        JsonValue::Null => "null",
        JsonValue::Bool(_) => "a boolean",
        JsonValue::Int(_) | JsonValue::UInt(_) => "an integer",
        JsonValue::Float(_) => "a float",
        JsonValue::String(_) => "a string",
        JsonValue::Array(_) => "an array",
        JsonValue::Object(_) => "an object",
    }
}

/// Field accessors over the in-tree [`JsonValue`] model.
///
/// Implemented in xtask because the domain crate stays dependency-free: the
/// accessors are conveniences for the probe/report code, not domain rules.
pub trait JsonValueAccess {
    /// Looks up an object field; the first matching key wins.
    fn get(&self, key: &str) -> Option<&JsonValue>;
    /// Borrows the text of a string value.
    fn as_str(&self) -> Option<&str>;
    /// Borrows the items of an array value.
    fn as_array(&self) -> Option<&Vec<JsonValue>>;
    /// Borrows the ordered fields of an object value.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "pinned accessor API, exercised by tests")
    )]
    fn as_object(&self) -> Option<&[(String, JsonValue)]>;
    /// Mutably borrows the ordered fields of an object value.
    fn as_object_mut(&mut self) -> Option<&mut Vec<(String, JsonValue)>>;
    /// Reads a non-negative integer: `UInt`, or a non-negative `Int`.
    fn as_u64(&self) -> Option<u64>;
    /// Reads an integer: `Int`, or a `UInt` that fits into `i64`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "pinned accessor API, exercised by tests")
    )]
    fn as_i64(&self) -> Option<i64>;
    /// Reads a number as `f64`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "pinned accessor API, exercised by tests")
    )]
    fn as_f64(&self) -> Option<f64>;
    /// Reads a boolean.
    fn as_bool(&self) -> Option<bool>;
    /// Reports the JSON `null`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "pinned accessor API, exercised by tests")
    )]
    fn is_null(&self) -> bool;
    /// Resolves an RFC 6901 JSON pointer.
    fn pointer(&self, pointer: &str) -> Option<&JsonValue>;
}

impl JsonValueAccess for Value {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(fields) => fields
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(text) => Some(text),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&Vec<JsonValue>> {
        match self {
            JsonValue::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(fields) => Some(fields),
            _ => None,
        }
    }

    fn as_object_mut(&mut self) -> Option<&mut Vec<(String, JsonValue)>> {
        match self {
            JsonValue::Object(fields) => Some(fields),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::UInt(number) => Some(*number),
            JsonValue::Int(number) => u64::try_from(*number).ok(),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(number) => Some(*number),
            JsonValue::UInt(number) => i64::try_from(*number).ok(),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Float(number) => Some(*number),
            JsonValue::Int(number) => {
                let magnitude = fastconv_domain::u64_to_f64(number.unsigned_abs());
                Some(if *number < 0 { -magnitude } else { magnitude })
            }
            JsonValue::UInt(number) => Some(fastconv_domain::u64_to_f64(*number)),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(flag) => Some(*flag),
            _ => None,
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }

    fn pointer(&self, pointer: &str) -> Option<&JsonValue> {
        if pointer.is_empty() {
            return Some(self);
        }
        let mut current = self;
        for segment in pointer.strip_prefix('/')?.split('/') {
            let segment = decode_pointer_segment(segment);
            current = match current {
                JsonValue::Object(fields) => fields
                    .iter()
                    .find(|(key, _)| key == &segment)
                    .map(|(_, value)| value)?,
                JsonValue::Array(items) => items.get(pointer_index(&segment)?)?,
                _ => return None,
            };
        }
        Some(current)
    }
}

fn decode_pointer_segment(segment: &str) -> String {
    segment.replace("~1", "/").replace("~0", "~")
}

fn pointer_index(segment: &str) -> Option<usize> {
    // RFC 6901: an array index is `0` or digits without a leading zero (no sign).
    if segment.is_empty()
        || !segment.bytes().all(|byte| byte.is_ascii_digit())
        || (segment.len() > 1 && segment.starts_with('0'))
    {
        return None;
    }
    segment.parse().ok()
}

/// Converts a Rust value into a [`JsonValue`].
pub trait ToJsonValue {
    /// Consumes the value and returns its JSON representation.
    fn to_json_value(self) -> JsonValue;
}

/// Converts `value` into a [`JsonValue`] (helper used by the `json!` macro).
#[must_use]
pub fn json_value<T: ToJsonValue>(value: T) -> JsonValue {
    value.to_json_value()
}

/// Appends an object field, replacing an existing key in place.
///
/// The parser and the `json!` macro share this rule so a duplicate key keeps
/// its first position but the last value, exactly like the `serde_json` map did.
pub fn push_field(fields: &mut Vec<(String, JsonValue)>, key: String, value: JsonValue) {
    match fields.iter_mut().find(|(existing, _)| existing == &key) {
        Some((_, slot)) => *slot = value,
        None => fields.push((key, value)),
    }
}

impl ToJsonValue for JsonValue {
    fn to_json_value(self) -> JsonValue {
        self
    }
}

impl ToJsonValue for &JsonValue {
    fn to_json_value(self) -> JsonValue {
        self.clone()
    }
}

impl ToJsonValue for bool {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Bool(self)
    }
}

impl ToJsonValue for i8 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Int(i64::from(self))
    }
}

impl ToJsonValue for i16 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Int(i64::from(self))
    }
}

impl ToJsonValue for i32 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Int(i64::from(self))
    }
}

impl ToJsonValue for i64 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Int(self)
    }
}

impl ToJsonValue for isize {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Int(self as i64)
    }
}

impl ToJsonValue for u8 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::UInt(u64::from(self))
    }
}

impl ToJsonValue for u16 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::UInt(u64::from(self))
    }
}

impl ToJsonValue for u32 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::UInt(u64::from(self))
    }
}

impl ToJsonValue for u64 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::UInt(self)
    }
}

impl ToJsonValue for usize {
    fn to_json_value(self) -> JsonValue {
        JsonValue::UInt(self as u64)
    }
}

impl ToJsonValue for f32 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Float(f64::from(self))
    }
}

impl ToJsonValue for f64 {
    fn to_json_value(self) -> JsonValue {
        JsonValue::Float(self)
    }
}

impl ToJsonValue for &str {
    fn to_json_value(self) -> JsonValue {
        JsonValue::String(self.to_owned())
    }
}

impl ToJsonValue for String {
    fn to_json_value(self) -> JsonValue {
        JsonValue::String(self)
    }
}

impl ToJsonValue for &String {
    fn to_json_value(self) -> JsonValue {
        JsonValue::String(self.clone())
    }
}

impl<T: ToJsonValue> ToJsonValue for Option<T> {
    fn to_json_value(self) -> JsonValue {
        match self {
            None => JsonValue::Null,
            Some(value) => value.to_json_value(),
        }
    }
}

/// Builds a [`JsonValue`] from a JSON-like literal.
///
/// Supported shapes: `null`, `true`/`false`, string and number literals,
/// identifiers or single expressions, negative literals, nested arrays and
/// objects (keys are string literals), empty `[]`/`{}` and trailing commas.
/// Every array element and object value must be a single token tree (a
/// literal, an identifier or a bracketed group); hoist a complex expression
/// such as `env!(...)` into a binding first. A leading `-` is only special
/// inside arrays and objects and only for a literal (`-2`, `-128_i8`); group
/// any other negated expression, e.g. `[(-count)]`.
macro_rules! json {
    ($($json:tt)+) => {
        $crate::json::json_internal!($($json)+)
    };
}

macro_rules! json_internal {
    ([]) => {
        $crate::json::JsonValue::Array(::std::vec::Vec::new())
    };
    ([ $($tt:tt)+ ]) => {{
        let mut items = ::std::vec::Vec::new();
        $crate::json::json_internal!(@array items; $($tt)+);
        $crate::json::JsonValue::Array(items)
    }};
    ({}) => {
        $crate::json::JsonValue::Object(::std::vec::Vec::new())
    };
    ({ $($tt:tt)+ }) => {{
        let mut fields = ::std::vec::Vec::new();
        $crate::json::json_internal!(@object fields; $($tt)+);
        $crate::json::JsonValue::Object(fields)
    }};
    (null) => {
        $crate::json::JsonValue::Null
    };
    (true) => {
        $crate::json::JsonValue::Bool(true)
    };
    (false) => {
        $crate::json::JsonValue::Bool(false)
    };
    ($value:expr) => {
        $crate::json::json_value($value)
    };

    (@array $items:ident;) => {};
    (@array $items:ident; - $value:literal, $($rest:tt)*) => {{
        $items.push($crate::json::json_value(-$value));
        $crate::json::json_internal!(@array $items; $($rest)*);
    }};
    (@array $items:ident; - $value:literal) => {{
        $items.push($crate::json::json_value(-$value));
    }};
    (@array $items:ident; $first:tt, $($rest:tt)*) => {{
        $items.push($crate::json::json_internal!($first));
        $crate::json::json_internal!(@array $items; $($rest)*);
    }};
    (@array $items:ident; $first:tt) => {{
        $items.push($crate::json::json_internal!($first));
    }};

    (@object $fields:ident;) => {};
    (@object $fields:ident; $key:literal : - $value:literal, $($rest:tt)*) => {{
        $crate::json::push_field(
            &mut $fields,
            ::std::string::String::from($key),
            $crate::json::json_value(-$value),
        );
        $crate::json::json_internal!(@object $fields; $($rest)*);
    }};
    (@object $fields:ident; $key:literal : - $value:literal) => {{
        $crate::json::push_field(
            &mut $fields,
            ::std::string::String::from($key),
            $crate::json::json_value(-$value),
        );
    }};
    (@object $fields:ident; $key:literal : $value:tt, $($rest:tt)*) => {{
        $crate::json::push_field(
            &mut $fields,
            ::std::string::String::from($key),
            $crate::json::json_internal!($value),
        );
        $crate::json::json_internal!(@object $fields; $($rest)*);
    }};
    (@object $fields:ident; $key:literal : $value:tt) => {{
        $crate::json::push_field(
            &mut $fields,
            ::std::string::String::from($key),
            $crate::json::json_internal!($value),
        );
    }};
}

pub(crate) use json;
pub(crate) use json_internal;

/// Parses JSON text into the in-tree model.
///
/// # Errors
///
/// Returns a `JSON parse error at byte N: ...` message for malformed input or
/// input that exceeds the nesting cap.
pub fn from_str(text: &str) -> Result<JsonValue, String> {
    let mut parser = Parser::new(text);
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if let Some((offset, _)) = parser.chars.peek() {
        return Err(format!(
            "JSON parse error at byte {offset}: trailing characters after the top-level value"
        ));
    }
    Ok(value)
}

/// Parses JSON bytes into the in-tree model after UTF-8 validation.
///
/// # Errors
///
/// Returns an error naming the first invalid UTF-8 offset, or the syntax
/// error from [`from_str`].
pub fn from_slice(bytes: &[u8]) -> Result<JsonValue, String> {
    let text = std::str::from_utf8(bytes).map_err(|err| {
        format!(
            "JSON input is not valid UTF-8 at byte {}: {err}",
            err.valid_up_to()
        )
    })?;
    from_str(text)
}

/// Parses JSON bytes and converts them into `T`.
///
/// # Errors
///
/// Returns the syntax error for malformed JSON or the `FromJson` error.
pub fn parse<T: FromJson>(bytes: &[u8]) -> Result<T, String> {
    T::from_json(&from_slice(bytes)?)
}

/// Parses a JSON string and converts it into `T`.
///
/// # Errors
///
/// Returns the syntax error for malformed JSON or the `FromJson` error.
pub fn parse_str<T: FromJson>(text: &str) -> Result<T, String> {
    T::from_json(&from_str(text)?)
}

/// Character-driven RFC 8259 parser over valid UTF-8 text.
///
/// `char_indices` keeps the byte offset of every token for error messages; the
/// peekable iterator lets the grammar decide one character at a time.
struct Parser<'a> {
    text: &'a str,
    chars: std::iter::Peekable<std::str::CharIndices<'a>>,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            chars: text.char_indices().peekable(),
        }
    }

    fn offset(&mut self) -> usize {
        self.chars
            .peek()
            .map_or(self.text.len(), |(offset, _)| *offset)
    }

    fn skip_whitespace(&mut self) {
        while let Some(&(_, ch)) = self.chars.peek() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.chars.next();
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, expected: char) -> bool {
        if matches!(self.chars.peek(), Some((_, ch)) if *ch == expected) {
            self.chars.next();
            true
        } else {
            false
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.skip_whitespace();
        let Some((offset, ch)) = self.chars.next() else {
            return Err(format!(
                "JSON parse error at byte {}: unexpected end of input",
                self.text.len()
            ));
        };
        match ch {
            '{' => self.parse_object(depth, offset),
            '[' => self.parse_array(depth, offset),
            '"' => self.parse_string(offset).map(JsonValue::String),
            't' => {
                self.parse_literal("rue")?;
                Ok(JsonValue::Bool(true))
            }
            'f' => {
                self.parse_literal("alse")?;
                Ok(JsonValue::Bool(false))
            }
            'n' => {
                self.parse_literal("ull")?;
                Ok(JsonValue::Null)
            }
            '-' | '0'..='9' => self.parse_number(ch, offset),
            other => Err(format!(
                "JSON parse error at byte {offset}: unexpected character {other:?}"
            )),
        }
    }

    fn parse_literal(&mut self, rest: &str) -> Result<(), String> {
        for expected in rest.chars() {
            match self.chars.next() {
                Some((_, actual)) if actual == expected => {}
                Some((offset, actual)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: expected {expected:?} in literal, found {actual:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unexpected end of input in literal",
                        self.text.len()
                    ));
                }
            }
        }
        Ok(())
    }

    fn parse_object(&mut self, depth: usize, start: usize) -> Result<JsonValue, String> {
        check_depth(depth, start)?;
        let mut fields: Vec<(String, JsonValue)> = Vec::new();
        // Duplicate keys are rare, but scanning every earlier field for each key
        // would make a wide object quadratic; an exact-key index keeps it linear.
        let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        self.skip_whitespace();
        if self.eat('}') {
            return Ok(JsonValue::Object(fields));
        }
        loop {
            self.skip_whitespace();
            let key = match self.chars.next() {
                Some((offset, '"')) => self.parse_string(offset)?,
                Some((offset, other)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: expected a string key, found {other:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unterminated object",
                        self.text.len()
                    ));
                }
            };
            self.skip_whitespace();
            match self.chars.next() {
                Some((_, ':')) => {}
                Some((offset, other)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: expected ':' after object key, found {other:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unterminated object",
                        self.text.len()
                    ));
                }
            }
            let value = self.parse_value(depth + 1)?;
            if let Some(slot) = index.get(&key).copied() {
                fields[slot].1 = value;
            } else {
                index.insert(key.clone(), fields.len());
                fields.push((key, value));
            }
            self.skip_whitespace();
            match self.chars.next() {
                Some((_, '}')) => return Ok(JsonValue::Object(fields)),
                Some((_, ',')) => {}
                Some((offset, other)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: expected ',' or '}}' in object, found {other:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unterminated object",
                        self.text.len()
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize, start: usize) -> Result<JsonValue, String> {
        check_depth(depth, start)?;
        let mut items: Vec<JsonValue> = Vec::new();
        self.skip_whitespace();
        if self.eat(']') {
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_whitespace();
            match self.chars.next() {
                Some((_, ']')) => return Ok(JsonValue::Array(items)),
                Some((_, ',')) => {}
                Some((offset, other)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: expected ',' or ']' in array, found {other:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unterminated array",
                        self.text.len()
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self, start: usize) -> Result<String, String> {
        let mut out = String::new();
        loop {
            let Some((offset, ch)) = self.chars.next() else {
                return Err(format!(
                    "JSON parse error at byte {}: unterminated string starting at byte {start}",
                    self.text.len()
                ));
            };
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some((escape_offset, escape)) = self.chars.next() else {
                        return Err(format!(
                            "JSON parse error at byte {}: unterminated escape in string",
                            self.text.len()
                        ));
                    };
                    match escape {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => out.push(self.parse_unicode_escape()?),
                        other => {
                            return Err(format!(
                                "JSON parse error at byte {escape_offset}: invalid escape \\{other}"
                            ));
                        }
                    }
                }
                ch if ch < '\u{20}' => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: unescaped control character in string"
                    ));
                }
                ch => out.push(ch),
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, String> {
        let high = self.parse_hex4()?;
        let code = if (0xD800..=0xDBFF).contains(&high) {
            match self.chars.next() {
                Some((_, '\\')) => {}
                Some((offset, other)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: high surrogate must be followed by a low surrogate escape, found {other:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unterminated surrogate pair",
                        self.text.len()
                    ));
                }
            }
            match self.chars.next() {
                Some((_, 'u')) => {}
                Some((offset, other)) => {
                    return Err(format!(
                        "JSON parse error at byte {offset}: expected 'u' after '\\' in surrogate pair, found {other:?}"
                    ));
                }
                None => {
                    return Err(format!(
                        "JSON parse error at byte {}: unterminated surrogate pair",
                        self.text.len()
                    ));
                }
            }
            let low = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err(format!(
                    "JSON parse error at byte {}: expected a low surrogate after a high surrogate, found \\u{low:04X}",
                    self.offset()
                ));
            }
            0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
        } else {
            high
        };
        char::from_u32(code).ok_or_else(|| {
            format!(
                "JSON parse error at byte {}: \\u{code:04X} is not a Unicode scalar value",
                self.offset()
            )
        })
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut code = 0_u32;
        for _ in 0..4 {
            let Some((offset, ch)) = self.chars.next() else {
                return Err(format!(
                    "JSON parse error at byte {}: incomplete \\u escape",
                    self.text.len()
                ));
            };
            let digit = ch.to_digit(16).ok_or_else(|| {
                format!("JSON parse error at byte {offset}: invalid hex digit {ch:?} in \\u escape")
            })?;
            code = code * 16 + digit;
        }
        Ok(code)
    }

    fn parse_number(&mut self, first: char, start: usize) -> Result<JsonValue, String> {
        let mut token = String::new();
        token.push(first);
        let leading = if first == '-' {
            let Some((_, digit)) = self.chars.next() else {
                return Err(format!(
                    "JSON parse error at byte {}: incomplete number",
                    self.text.len()
                ));
            };
            if !digit.is_ascii_digit() {
                return Err(format!(
                    "JSON parse error at byte {start}: expected a digit after '-'"
                ));
            }
            token.push(digit);
            digit
        } else {
            first
        };
        if leading == '0' {
            if let Some(&(offset, next)) = self.chars.peek()
                && next.is_ascii_digit()
            {
                return Err(format!(
                    "JSON parse error at byte {offset}: leading zeros are not allowed"
                ));
            }
        } else {
            while let Some(&(_, digit)) = self.chars.peek() {
                if !digit.is_ascii_digit() {
                    break;
                }
                self.chars.next();
                token.push(digit);
            }
        }
        let mut is_float = false;
        if matches!(self.chars.peek(), Some((_, '.'))) {
            self.chars.next();
            is_float = true;
            token.push('.');
            let mut digits = 0_usize;
            while let Some(&(_, digit)) = self.chars.peek() {
                if !digit.is_ascii_digit() {
                    break;
                }
                self.chars.next();
                token.push(digit);
                digits += 1;
            }
            if digits == 0 {
                return Err(format!(
                    "JSON parse error at byte {}: expected a digit after '.'",
                    self.offset()
                ));
            }
        }
        if matches!(self.chars.peek(), Some((_, 'e' | 'E'))) {
            self.chars.next();
            is_float = true;
            token.push('e');
            if matches!(self.chars.peek(), Some((_, '+' | '-')))
                && let Some((_, sign)) = self.chars.next()
            {
                token.push(sign);
            }
            let mut digits = 0_usize;
            while let Some(&(_, digit)) = self.chars.peek() {
                if !digit.is_ascii_digit() {
                    break;
                }
                self.chars.next();
                token.push(digit);
                digits += 1;
            }
            if digits == 0 {
                return Err(format!(
                    "JSON parse error at byte {}: expected a digit in the exponent",
                    self.offset()
                ));
            }
        }
        if is_float {
            return float_value(&token, start);
        }
        if let Ok(integer) = token.parse::<i64>() {
            // Keep serde_json's classification: `-0` is negative zero, a float.
            if integer == 0 && token.starts_with('-') {
                return Ok(JsonValue::Float(-0.0));
            }
            Ok(JsonValue::Int(integer))
        } else if let Ok(integer) = token.parse::<u64>() {
            Ok(JsonValue::UInt(integer))
        } else {
            float_value(&token, start)
        }
    }
}

fn float_value(token: &str, start: usize) -> Result<JsonValue, String> {
    let value = token
        .parse::<f64>()
        .map_err(|_| format!("JSON parse error at byte {start}: invalid number"))?;
    if value.is_finite() {
        Ok(JsonValue::Float(value))
    } else {
        Err(format!(
            "JSON parse error at byte {start}: number is out of range"
        ))
    }
}

fn check_depth(depth: usize, start: usize) -> Result<(), String> {
    if depth >= MAX_DEPTH {
        Err(format!(
            "JSON parse error at byte {start}: nesting exceeds {MAX_DEPTH} levels"
        ))
    } else {
        Ok(())
    }
}

/// Prints `value` as compact JSON without a trailing newline.
///
/// # Errors
///
/// Returns an error only when a string token cannot be escaped.
pub fn to_string(value: &JsonValue) -> Result<String, String> {
    let mut out = String::new();
    write_compact(value, &mut out, 0)?;
    Ok(out)
}

/// Prints `value` as 2-space-indented JSON without a trailing newline.
///
/// # Errors
///
/// Returns an error only when a string token cannot be escaped.
pub fn to_string_pretty(value: &JsonValue) -> Result<String, String> {
    let mut out = String::new();
    write_pretty(value, &mut out, 0)?;
    Ok(out)
}

/// Prints `value` as 2-space-indented JSON bytes.
///
/// # Errors
///
/// Returns an error only when a string token cannot be escaped.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "part of the JSON helper API, exercised by tests")
)]
pub fn to_vec_pretty(value: &JsonValue) -> Result<Vec<u8>, String> {
    to_string_pretty(value).map(String::into_bytes)
}

fn write_compact(value: &JsonValue, out: &mut String, depth: usize) -> Result<(), String> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(number) => out.push_str(&number.to_string()),
        JsonValue::UInt(number) => out.push_str(&number.to_string()),
        JsonValue::Float(number) => out.push_str(&float_token(*number)),
        JsonValue::String(text) => out.push_str(&string_token(text)?),
        JsonValue::Array(items) => {
            check_print_depth(depth)?;
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_compact(item, out, depth + 1)?;
            }
            out.push(']');
        }
        JsonValue::Object(fields) => {
            check_print_depth(depth)?;
            out.push('{');
            for (index, (key, item)) in fields.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&string_token(key)?);
                out.push(':');
                write_compact(item, out, depth + 1)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_pretty(value: &JsonValue, out: &mut String, depth: usize) -> Result<(), String> {
    match value {
        JsonValue::Array(items) if !items.is_empty() => {
            check_print_depth(depth)?;
            out.push_str("[\n");
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(",\n");
                }
                push_indent(out, depth + 1);
                write_pretty(item, out, depth + 1)?;
            }
            out.push('\n');
            push_indent(out, depth);
            out.push(']');
        }
        JsonValue::Object(fields) if !fields.is_empty() => {
            check_print_depth(depth)?;
            out.push_str("{\n");
            for (index, (key, item)) in fields.iter().enumerate() {
                if index > 0 {
                    out.push_str(",\n");
                }
                push_indent(out, depth + 1);
                out.push_str(&string_token(key)?);
                out.push_str(": ");
                write_pretty(item, out, depth + 1)?;
            }
            out.push('\n');
            push_indent(out, depth);
            out.push('}');
        }
        other => write_compact(other, out, depth)?,
    }
    Ok(())
}

fn check_print_depth(depth: usize) -> Result<(), String> {
    if depth >= MAX_DEPTH {
        Err(format!("JSON nesting exceeds {MAX_DEPTH} levels"))
    } else {
        Ok(())
    }
}

fn push_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

/// Formats a float token with a shortest round-trip representation; non-finite
/// values print as `null`, matching serde's JSON behavior.
fn float_token(value: f64) -> String {
    if !value.is_finite() {
        return "null".to_owned();
    }
    let mut token = format!("{value:?}");
    if !token.contains('.') && !token.contains('e') && !token.contains('E') {
        token.push_str(".0");
    }
    token
}

/// Escapes a string as a JSON string token.
fn string_token(value: &str) -> Result<String, String> {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ch if ch < '\u{20}' => {
                write!(out, "\\u{:04x}", u32::from(ch))
                    .map_err(|err| format!("failed to escape a JSON string: {err}"))?;
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    Ok(out)
}

/// Requires `value` to be a JSON object and returns its fields.
///
/// # Errors
///
/// Returns an error when `value` is not an object.
pub fn as_object(value: &JsonValue) -> Result<&[(String, JsonValue)], String> {
    match value {
        JsonValue::Object(fields) => Ok(fields),
        other => Err(format!("expected a JSON object, got {}", kind(other))),
    }
}

/// Looks up an object field, if present.
#[must_use]
pub fn field<'a>(fields: &'a [(String, JsonValue)], name: &str) -> Option<&'a JsonValue> {
    fields
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
}

/// Parses a required object field.
///
/// # Errors
///
/// Returns an error naming `name` when it is missing or invalid.
pub fn required<T: FromJson>(fields: &[(String, JsonValue)], name: &str) -> Result<T, String> {
    match field(fields, name) {
        None => Err(format!("missing required field `{name}`")),
        Some(value) => T::from_json(value).map_err(|err| format!("field `{name}`: {err}")),
    }
}

/// Parses an optional object field; a missing or `null` field is `None`.
///
/// # Errors
///
/// Returns an error naming `name` when it is present but invalid.
pub fn optional<T: FromJson>(
    fields: &[(String, JsonValue)],
    name: &str,
) -> Result<Option<T>, String> {
    match field(fields, name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => T::from_json(value)
            .map(Some)
            .map_err(|err| format!("field `{name}`: {err}")),
    }
}

impl FromJson for String {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::String(text) => Ok(text.clone()),
            other => Err(format!("expected a string, got {}", kind(other))),
        }
    }
}

impl FromJson for bool {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::Bool(flag) => Ok(*flag),
            other => Err(format!("expected a boolean, got {}", kind(other))),
        }
    }
}

impl FromJson for i64 {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::Int(number) => Ok(*number),
            JsonValue::UInt(number) => i64::try_from(*number)
                .map_err(|_| format!("integer {number} does not fit into i64")),
            other => Err(format!("expected an integer, got {}", kind(other))),
        }
    }
}

impl FromJson for u32 {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let number = match value {
            JsonValue::Int(number) if *number >= 0 => u64::try_from(*number)
                .map_err(|_| format!("integer {number} does not fit into u32"))?,
            JsonValue::UInt(number) => *number,
            JsonValue::Int(number) => {
                return Err(format!("expected a non-negative integer, got {number}"));
            }
            other => return Err(format!("expected an integer, got {}", kind(other))),
        };
        u32::try_from(number).map_err(|_| format!("integer {number} is out of range for u32"))
    }
}

impl<T: FromJson> FromJson for Vec<T> {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::Array(items) => items.iter().map(T::from_json).collect(),
            other => Err(format!("expected an array, got {}", kind(other))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        JsonValue, JsonValueAccess, ToJson, as_object, field, from_slice, from_str, json_value,
        parse, parse_str, required, to_string, to_string_pretty, to_vec_pretty,
    };
    use fastconv_domain::{
        BenchmarkMetrics, BenchmarkSample, CpuInfo, HostHardware, MediaKind, PeakMemory, SimdLevel,
        WorkloadUnit,
    };
    use std::num::{NonZeroU64, NonZeroUsize};

    #[test]
    fn benchmark_and_hardware_shape_matches_expected_output() -> Result<(), String> {
        let metrics = BenchmarkMetrics::new(
            "clip",
            MediaKind::Video,
            "fastconv",
            BenchmarkSample {
                duration: std::time::Duration::from_secs(2),
                input_bytes: NonZeroU64::new(2_000_000).ok_or("input bytes")?,
                output_bytes: NonZeroU64::new(1_000_000).ok_or("output bytes")?,
                unit: WorkloadUnit::VideoFrames(NonZeroU64::new(60).ok_or("frames")?),
                peak_memory: PeakMemory::MeasuredBytes(NonZeroU64::new(1024).ok_or("peak")?),
            },
        )
        .map_err(|err| err.to_string())?;
        let hardware = HostHardware::new(
            CpuInfo::new(
                "test cpu",
                "x86_64",
                NonZeroUsize::new(8).ok_or("cores")?,
                NonZeroUsize::new(16).ok_or("threads")?,
                SimdLevel::X86Avx2,
                None,
            )
            .map_err(|err| err.to_string())?,
            Vec::new(),
            Vec::new(),
        );
        let report = JsonValue::object(vec![
            ("hardware", hardware.to_json()?),
            ("results", JsonValue::array(vec![metrics.to_json()?])),
        ]);
        assert_eq!(
            to_string(&report)?,
            concat!(
                "{\"hardware\":{\"cpu\":{\"model_name\":\"test cpu\",\"architecture\":\"x86_64\",",
                "\"physical_cores\":8,\"logical_threads\":16,\"simd_level\":\"X86Avx2\",",
                "\"total_memory_bytes\":null},\"gpu_adapters\":[],\"gpu_backends\":[]},",
                "\"results\":[{\"workload_name\":\"clip\",\"media_kind\":\"Video\",",
                "\"tool_label\":\"fastconv\",\"duration_ms\":2000.0,\"input_bytes\":2000000,",
                "\"output_bytes\":1000000,\"throughput\":{\"FramesPerSec\":{\"fps\":30.0,",
                "\"megabytes_per_sec\":1.0}},\"peak_memory\":{\"MeasuredBytes\":1024}}]}"
            )
        );
        Ok(())
    }

    #[test]
    fn pretty_printer_uses_the_two_space_layout() -> Result<(), String> {
        let sample = r#"{"array":[1,2],"emptyArray":[],"emptyObject":{},"flag":true,"nested":{"float":1.0,"null":null},"text":"a\"b"}"#;
        let expected = r#"{
  "array": [
    1,
    2
  ],
  "emptyArray": [],
  "emptyObject": {},
  "flag": true,
  "nested": {
    "float": 1.0,
    "null": null
  },
  "text": "a\"b"
}"#;
        let parsed = from_str(sample)?;
        assert_eq!(to_string_pretty(&parsed)?, expected);
        assert_eq!(to_vec_pretty(&parsed)?, expected.as_bytes());
        let compact = to_string(&parsed)?;
        assert_eq!(from_str(&compact)?, parsed);
        Ok(())
    }

    #[test]
    fn float_tokens_keep_the_fraction_and_null_non_finite() -> Result<(), String> {
        assert_eq!(to_string(&JsonValue::Float(1.0))?, "1.0");
        assert_eq!(to_string(&JsonValue::Float(0.5))?, "0.5");
        assert_eq!(to_string(&JsonValue::Float(-0.0))?, "-0.0");
        assert_eq!(to_string(&JsonValue::Float(f64::NAN))?, "null");
        assert_eq!(to_string(&JsonValue::Float(f64::INFINITY))?, "null");
        assert_eq!(to_string(&JsonValue::Float(f64::NEG_INFINITY))?, "null");
        assert_eq!(to_string(&JsonValue::Int(-3))?, "-3");
        assert_eq!(to_string(&JsonValue::UInt(3))?, "3");
        Ok(())
    }

    #[test]
    fn numbers_keep_their_json_kind() -> Result<(), String> {
        let value =
            from_str("[1.0, 1, 18446744073709551615, -9223372036854775808, 18446744073709551616]")?;
        assert_eq!(
            value,
            JsonValue::Array(vec![
                JsonValue::Float(1.0),
                JsonValue::Int(1),
                JsonValue::UInt(u64::MAX),
                JsonValue::Int(i64::MIN),
                JsonValue::Float(18_446_744_073_709_551_616.0),
            ])
        );
        // `-0` keeps serde_json's negative-zero classification, so the sign survives printing.
        assert_eq!(to_string(&from_str("-0")?)?, "-0.0");
        assert_eq!(from_str("-0.0")?, JsonValue::Float(-0.0));
        Ok(())
    }

    #[test]
    fn invalid_numbers_are_rejected() {
        for text in ["01", "+1", ".5", "1.", "1e", "1e+", "-", "-01", "00"] {
            assert!(from_str(text).is_err(), "must reject {text:?}");
        }
    }

    #[test]
    fn strings_decode_escapes_and_surrogate_pairs() -> Result<(), String> {
        let escaped = from_str(r#""\"\\\/\b\f\n\r\t""#)?;
        assert_eq!(
            escaped,
            JsonValue::String("\"\\/\u{8}\u{c}\n\r\t".to_owned())
        );
        assert_eq!(
            from_str(r#""\uD83D\uDE00""#)?,
            JsonValue::String("😀".to_owned())
        );
        assert_eq!(from_str("\"😀\"")?, JsonValue::String("😀".to_owned()));
        Ok(())
    }

    #[test]
    fn malformed_strings_are_rejected() {
        for text in [
            r#""\uD800""#,
            r#""\uDC00""#,
            r#""\uD800x""#,
            r#""\uD800\u0041""#,
            r#""\u12""#,
            r#""\u12G4""#,
            r#""\x""#,
            "\"a\nb\"",
            "\"unterminated",
        ] {
            assert!(from_str(text).is_err(), "must reject {text:?}");
        }
    }

    #[test]
    fn trailing_content_and_commas_are_rejected() {
        for text in [
            "",
            "   ",
            "1 2",
            "[1,]",
            r#"{"a":1,}"#,
            "{\"a\" 1}",
            "[1 2]",
        ] {
            assert!(from_str(text).is_err(), "must reject {text:?}");
        }
    }

    #[test]
    fn duplicate_object_keys_keep_the_first_position() -> Result<(), String> {
        assert_eq!(
            from_str(r#"{"a":1,"b":2,"a":3}"#)?,
            JsonValue::Object(vec![
                ("a".to_owned(), JsonValue::Int(3)),
                ("b".to_owned(), JsonValue::Int(2)),
            ])
        );
        Ok(())
    }

    #[test]
    fn colliding_key_hashes_still_resolve() -> Result<(), String> {
        // These two keys share the FNV-1a 64-bit hash 184ade9a961953a2, so an
        // index keyed on a hash alone would lose the second one.
        let value = from_str(r#"{"7mohtcOFVz":1,"c1E51sSEyx":2,"7mohtcOFVz":3,"c1E51sSEyx":4}"#)?;
        assert_eq!(value.get("7mohtcOFVz"), Some(&JsonValue::Int(3)));
        assert_eq!(value.get("c1E51sSEyx"), Some(&JsonValue::Int(4)));
        assert_eq!(value.as_object().map(<[(String, JsonValue)]>::len), Some(2));
        Ok(())
    }

    #[test]
    fn nesting_is_capped_at_128_levels() {
        let ok = format!("{}{}", "[".repeat(128), "]".repeat(128));
        assert!(from_str(&ok).is_ok(), "128 levels must parse");
        let too_deep = format!("{}{}", "[".repeat(129), "]".repeat(129));
        assert!(from_str(&too_deep).is_err(), "129 levels must be rejected");
    }

    #[test]
    fn printer_rejects_deep_programmatic_values() {
        let mut value = JsonValue::Null;
        for _ in 0..128 {
            value = JsonValue::Array(vec![value]);
        }
        assert!(to_string(&value).is_ok());
        assert!(to_string_pretty(&value).is_ok());
        value = JsonValue::Array(vec![value]);
        assert!(to_string(&value).is_err());
        assert!(to_string_pretty(&value).is_err());
    }

    #[test]
    fn from_slice_validates_utf8_and_parses_bytes() -> Result<(), String> {
        assert_eq!(
            from_slice(br#"{"a":1}"#)?,
            JsonValue::Object(vec![("a".to_owned(), JsonValue::Int(1))])
        );
        let error = from_slice(&[b'{', 0xFF, b'}']).err().unwrap_or_default();
        assert!(error.contains("UTF-8"), "{error}");
        assert!(error.contains("byte 1"), "{error}");
        Ok(())
    }

    #[test]
    fn accessors_navigate_the_value() -> Result<(), String> {
        let mut value =
            from_str(r#"{"a":[{"b":1}],"text":"x","flag":true,"nothing":null,"ratio":0.5}"#)?;
        assert_eq!(value.get("text").and_then(|v| v.as_str()), Some("x"));
        assert_eq!(
            value.get("a").and_then(|v| v.as_array()).map(Vec::len),
            Some(1)
        );
        assert_eq!(value.get("missing"), None);
        assert_eq!(
            value.get("flag").and_then(JsonValueAccess::as_bool),
            Some(true)
        );
        assert_eq!(
            value.get("ratio").and_then(JsonValueAccess::as_f64),
            Some(0.5)
        );
        assert!(value.get("nothing").is_some_and(JsonValueAccess::is_null));
        assert_eq!(value.pointer("/a/0/b"), Some(&JsonValue::Int(1)));
        assert_eq!(value.pointer(""), Some(&value));
        assert_eq!(value.pointer("/a/x"), None);
        assert_eq!(value.pointer("/a/1"), None);
        assert_eq!(value.pointer("a"), None);
        assert_eq!(value.pointer("/missing"), None);
        assert_eq!(value.pointer("/a/0/b/c"), None);
        let escaped = from_str(r#"{"a/b":3,"t~":4}"#)?;
        assert_eq!(escaped.pointer("/a~1b"), Some(&JsonValue::Int(3)));
        assert_eq!(escaped.pointer("/t~0"), Some(&JsonValue::Int(4)));
        let list = from_str("[10,20,30]")?;
        assert_eq!(list.pointer("/0"), Some(&JsonValue::Int(10)));
        assert_eq!(list.pointer("/2"), Some(&JsonValue::Int(30)));
        // RFC 6901 array indices have no leading zero and no sign.
        assert_eq!(list.pointer("/01"), None);
        assert_eq!(list.pointer("/+1"), None);
        assert_eq!(JsonValue::Int(1).as_u64(), Some(1));
        assert_eq!(JsonValue::Int(-1).as_u64(), None);
        assert_eq!(JsonValue::UInt(1).as_i64(), Some(1));
        assert_eq!(JsonValue::UInt(u64::MAX).as_i64(), None);
        assert_eq!(JsonValue::UInt(u64::MAX).as_u64(), Some(u64::MAX));
        assert_eq!(JsonValue::Int(1).as_f64(), Some(1.0));
        assert_eq!(
            JsonValue::UInt(u64::MAX).as_f64(),
            Some(1.844_674_407_370_955_2e19)
        );
        assert_eq!(value.as_object().map(<[(String, JsonValue)]>::len), Some(5));
        let fields = value
            .as_object_mut()
            .ok_or_else(|| "object expected".to_owned())?;
        fields.push(("extra".to_owned(), JsonValue::Int(2)));
        assert_eq!(value.get("extra"), Some(&JsonValue::Int(2)));
        Ok(())
    }

    #[test]
    fn json_macro_builds_nested_values() {
        let flag = true;
        let name = "clip";
        let value = json!({
            "name": name,
            "flag": flag,
            "count": 3,
            "delta": -2,
            "ratio": 0.5,
            "tags": ["a", "b",],
            "nested": {"ok": true,},
            "empty_object": {},
            "empty_array": [],
        });
        assert_eq!(
            value,
            JsonValue::Object(vec![
                ("name".to_owned(), JsonValue::String("clip".to_owned())),
                ("flag".to_owned(), JsonValue::Bool(true)),
                ("count".to_owned(), JsonValue::Int(3)),
                ("delta".to_owned(), JsonValue::Int(-2)),
                ("ratio".to_owned(), JsonValue::Float(0.5)),
                (
                    "tags".to_owned(),
                    JsonValue::Array(vec![
                        JsonValue::String("a".to_owned()),
                        JsonValue::String("b".to_owned()),
                    ])
                ),
                (
                    "nested".to_owned(),
                    JsonValue::Object(vec![("ok".to_owned(), JsonValue::Bool(true))])
                ),
                ("empty_object".to_owned(), JsonValue::Object(Vec::new())),
                ("empty_array".to_owned(), JsonValue::Array(Vec::new())),
            ])
        );
        // Duplicate keys keep the first position and the last value, like the parser.
        assert_eq!(
            json!({"a": 1, "b": 2, "a": 3}),
            JsonValue::Object(vec![
                ("a".to_owned(), JsonValue::Int(3)),
                ("b".to_owned(), JsonValue::Int(2)),
            ])
        );
        // The macro must not change Rust expression precedence.
        assert_eq!(json!(-2 + 3), JsonValue::Int(1));
        assert_eq!(
            json!([-1, -128_i8]),
            JsonValue::Array(vec![JsonValue::Int(-1), JsonValue::Int(-128)])
        );
    }

    #[test]
    fn json_value_converts_primitives_and_options() {
        assert_eq!(json_value(7_u8), JsonValue::UInt(7));
        assert_eq!(json_value(-7_i16), JsonValue::Int(-7));
        assert_eq!(json_value(0.5_f32), JsonValue::Float(0.5));
        assert_eq!(
            json_value(String::from("x")),
            JsonValue::String("x".to_owned())
        );
        assert_eq!(json_value(Some(1_i64)), JsonValue::Int(1));
        assert_eq!(json_value(Option::<i64>::None), JsonValue::Null);
        let borrowed = &JsonValue::Bool(true);
        assert_eq!(json_value(borrowed), JsonValue::Bool(true));
    }

    #[test]
    fn cargo_metadata_is_navigable_through_json_value() -> Result<(), String> {
        let metadata: JsonValue = from_str(
            r#"{"workspace_members":["path+file:///repo#fastconv@0.1.0"],"packages":[{"id":"path+file:///repo#fastconv@0.1.0","name":"fastconv","license":"AGPL-3.0-only"}]}"#,
        )?;
        let fields = as_object(&metadata)?;
        let members = required::<Vec<String>>(fields, "workspace_members")?;
        assert_eq!(members, vec!["path+file:///repo#fastconv@0.1.0".to_owned()]);
        let packages = field(fields, "packages")
            .and_then(|value| match value {
                JsonValue::Array(items) => Some(items),
                _ => None,
            })
            .ok_or("packages array")?;
        let package = as_object(packages.first().ok_or("first package")?)?;
        assert_eq!(
            required::<String>(package, "id")?,
            "path+file:///repo#fastconv@0.1.0"
        );
        assert_eq!(required::<String>(package, "name")?, "fastconv");
        assert_eq!(required::<String>(package, "license")?, "AGPL-3.0-only");
        Ok(())
    }

    #[test]
    fn parse_reports_missing_fields_and_wrong_types() -> Result<(), String> {
        let missing = parse_str::<ParsedSample>(r#"{"name":"a"}"#);
        assert_eq!(
            missing.err(),
            Some("missing required field `count`".to_owned())
        );

        let wrong_type = parse_str::<ParsedSample>(r#"{"name":7,"count":1}"#);
        assert_eq!(
            wrong_type.err(),
            Some("field `name`: expected a string, got an integer".to_owned())
        );

        let negative = parse_str::<ParsedSample>(r#"{"name":"a","count":-1}"#);
        assert_eq!(
            negative.err(),
            Some("field `count`: expected a non-negative integer, got -1".to_owned())
        );

        let out_of_range = parse_str::<ParsedSample>(r#"{"name":"a","count":4294967296}"#);
        assert_eq!(
            out_of_range.err(),
            Some("field `count`: integer 4294967296 is out of range for u32".to_owned())
        );

        let float = parse_str::<ParsedSample>(r#"{"name":"a","count":1.5}"#);
        assert_eq!(
            float.err(),
            Some("field `count`: expected an integer, got a float".to_owned())
        );

        let ok: ParsedSample = parse(r#"{"name":"a","count":3,"unknown":true}"#.as_bytes())?;
        assert_eq!(ok.name, "a");
        assert_eq!(ok.count, 3);
        Ok(())
    }

    struct ParsedSample {
        name: String,
        count: u32,
    }

    impl super::FromJson for ParsedSample {
        fn from_json(value: &JsonValue) -> Result<Self, String> {
            let fields = as_object(value)?;
            Ok(Self {
                name: required(fields, "name")?,
                count: required(fields, "count")?,
            })
        }
    }
}
