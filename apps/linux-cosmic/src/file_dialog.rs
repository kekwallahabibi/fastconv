//! Native file dialogs via the XDG desktop portal, through a hand-rolled
//! D-Bus wire client (std-only, no `rfd` dependency).
//!
//! The crate root already carries `#![forbid(unsafe_code)]`. The dialog flow
//! is blocking (one dedicated dialog thread per dialog, spawned in
//! `app.rs` and never joined at exit), which keeps both the `iced`
//! UI thread and the shared blocking pool free while the user picks.
//!
//! Wire summary: connect to the session bus address from
//! `DBUS_SESSION_BUS_ADDRESS` (falling back to `$XDG_RUNTIME_DIR/bus`),
//! authenticate with SASL `EXTERNAL`, `Hello` to learn our unique bus name,
//! `AddMatch` for `org.freedesktop.portal.Request::Response`, then call
//! `OpenFile`/`SaveFile` on `org.freedesktop.portal.FileChooser` and wait
//! for the `Response` signal carrying `file://` URIs.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, BufReader, Read, Write};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const PORTAL_DESTINATION: &str = "org.freedesktop.portal.Desktop";
const PORTAL_OBJECT_PATH: &str = "/org/freedesktop/portal/desktop";
const FILE_CHOOSER_INTERFACE: &str = "org.freedesktop.portal.FileChooser";
const REQUEST_INTERFACE: &str = "org.freedesktop.portal.Request";
const BUS_INTERFACE: &str = "org.freedesktop.DBus";
const BUS_OBJECT_PATH: &str = "/org/freedesktop/DBus";
#[cfg(test)]
const PROPERTIES_INTERFACE: &str = "org.freedesktop.DBus.Properties";

/// Hard bounds on one inbound bus message, checked before allocating.
const MAX_HEADER_FIELDS_LEN: u32 = 1 << 20;
const MAX_BODY_LEN: u32 = 16 << 20;

/// Errors surfaced by the portal helper. Cancellation is *not* an error:
/// the pick methods return `Ok(None)` when the user cancels.
#[derive(Debug)]
pub enum FileDialogError {
    /// No usable session-bus address / socket.
    SessionBusUnavailable(String),
    /// SASL authentication was rejected.
    AuthFailed(String),
    /// Malformed or oversized bus traffic.
    Protocol(String),
    /// The portal/bus answered with a D-Bus error message.
    PortalError(String),
    /// A `file://` URI could not be turned back into a path.
    InvalidUri(String),
    /// Socket I/O failure.
    Io(io::Error),
}

impl fmt::Display for FileDialogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SessionBusUnavailable(msg) => write!(f, "no session bus: {msg}"),
            Self::AuthFailed(msg) => write!(f, "bus authentication failed: {msg}"),
            Self::PortalError(msg) => write!(f, "portal error: {msg}"),
            Self::Protocol(msg) => write!(f, "bus protocol error: {msg}"),
            Self::InvalidUri(msg) => write!(f, "invalid file URI: {msg}"),
            Self::Io(err) => write!(f, "bus I/O error: {err}"),
        }
    }
}

impl std::error::Error for FileDialogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for FileDialogError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

type Result<T> = std::result::Result<T, FileDialogError>;

fn protocol(msg: impl Into<String>) -> FileDialogError {
    FileDialogError::Protocol(msg.into())
}

// ---------------------------------------------------------------------------
// Public builder
// ---------------------------------------------------------------------------

/// One chooser filter: a label plus glob (`u=0`) or MIME (`u=1`) patterns,
/// serialized as one `(s, a(sa(us)))` portal filter entry.
#[derive(Debug, Clone)]
struct Filter {
    label: String,
    patterns: Vec<(u32, String)>,
}

/// Blocking portal file chooser. Build it, then call exactly one pick
/// method; each opens a fresh portal dialog on the session bus.
#[derive(Debug, Clone, Default)]
pub struct FileDialog {
    title: String,
    filters: Vec<Filter>,
    current_folder: Option<PathBuf>,
    file_name: Option<String>,
}

impl FileDialog {
    /// Empty chooser with no title, filters or initial folder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Dialog title shown by the portal.
    #[must_use]
    pub fn set_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Glob filter, e.g. `add_filter("Images", &["*.png", "*.jpg"])`.
    ///
    /// Multiple filters are offered as separate entries by the portal;
    /// patterns are passed through verbatim as glob strings.
    #[must_use]
    pub fn add_filter(mut self, label: impl Into<String>, patterns: &[&str]) -> Self {
        self.filters.push(Filter {
            label: label.into(),
            patterns: patterns
                .iter()
                .map(|pattern| (0u32, (*pattern).to_string()))
                .collect(),
        });
        self
    }

    /// MIME-type filter, e.g. `add_filter_mime("Images", &["image/png"])`.
    #[must_use]
    pub fn add_filter_mime(mut self, label: impl Into<String>, patterns: &[&str]) -> Self {
        self.filters.push(Filter {
            label: label.into(),
            patterns: patterns
                .iter()
                .map(|pattern| (1u32, (*pattern).to_string()))
                .collect(),
        });
        self
    }

    /// Folder the dialog opens in (sent as raw `ay` path bytes per the
    /// `FileChooser` spec; relative paths are resolved against the
    /// process working directory).
    #[must_use]
    pub fn set_current_folder(mut self, folder: impl Into<PathBuf>) -> Self {
        self.current_folder = Some(folder.into());
        self
    }

    /// Suggested file name for the save dialog.
    #[must_use]
    pub fn set_file_name(mut self, name: impl Into<String>) -> Self {
        self.file_name = Some(name.into());
        self
    }

    /// Pick a single existing file.
    ///
    /// # Errors
    ///
    /// Returns [`FileDialogError`] when the session bus or portal cannot
    /// be reached or answers with an error. User cancellation is `Ok(None)`.
    pub fn pick_file(&self) -> Result<Option<PathBuf>> {
        Ok(self.run_open(false, false)?.and_then(|mut paths| {
            if paths.is_empty() {
                None
            } else {
                Some(paths.remove(0))
            }
        }))
    }

    /// Pick many existing files.
    ///
    /// # Errors
    ///
    /// Returns [`FileDialogError`] when the session bus or portal cannot
    /// be reached or answers with an error. User cancellation is `Ok(None)`.
    pub fn pick_files(&self) -> Result<Option<Vec<PathBuf>>> {
        self.run_open(true, false)
    }

    /// Pick a single existing folder.
    ///
    /// # Errors
    ///
    /// Returns [`FileDialogError`] when the session bus or portal cannot
    /// be reached or answers with an error. User cancellation is `Ok(None)`.
    pub fn pick_folder(&self) -> Result<Option<PathBuf>> {
        Ok(self.run_open(false, true)?.and_then(|mut paths| {
            if paths.is_empty() {
                None
            } else {
                Some(paths.remove(0))
            }
        }))
    }

    /// Ask where to save, pre-filled with [`Self::set_file_name`] if set.
    ///
    /// # Errors
    ///
    /// Returns [`FileDialogError`] when the session bus or portal cannot
    /// be reached or answers with an error. User cancellation is `Ok(None)`.
    pub fn save_file(&self) -> Result<Option<PathBuf>> {
        let mut conn = Connection::connect()?;
        conn.activate_portal()?;
        let token = next_token();
        conn.add_match_response()?;
        let request_path = conn.call_save_file(&self.title, &self.save_options(&token))?;
        let response = conn.wait_for_response(&request_path)?;
        response.into_first_path()
    }

    fn run_open(&self, multiple: bool, directory: bool) -> Result<Option<Vec<PathBuf>>> {
        let mut conn = Connection::connect()?;
        conn.activate_portal()?;
        let token = next_token();
        conn.add_match_response()?;
        let request_path =
            conn.call_open_file(&self.title, &self.open_options(&token, multiple, directory))?;
        let response = conn.wait_for_response(&request_path)?;
        match response.code {
            0 => Ok(Some(
                response
                    .uris
                    .iter()
                    .map(|uri| file_uri_to_path(uri))
                    .collect::<Result<Vec<PathBuf>>>()?,
            )),
            1 => Ok(None),
            code => Err(FileDialogError::PortalError(format!(
                "file chooser failed with response code {code}"
            ))),
        }
    }

    fn open_options(&self, token: &str, multiple: bool, directory: bool) -> Vec<OptionEntry> {
        let mut options = vec![
            OptionEntry::string("handle_token", token),
            OptionEntry::boolean("modal", true),
        ];
        if multiple {
            options.push(OptionEntry::boolean("multiple", true));
        }
        if directory {
            options.push(OptionEntry::boolean("directory", true));
        }
        self.push_common_options(&mut options);
        options
    }

    fn save_options(&self, token: &str) -> Vec<OptionEntry> {
        let mut options = vec![
            OptionEntry::string("handle_token", token),
            OptionEntry::boolean("modal", true),
        ];
        if let Some(name) = &self.file_name {
            options.push(OptionEntry::string("current_name", name));
        }
        self.push_common_options(&mut options);
        options
    }

    fn push_common_options(&self, options: &mut Vec<OptionEntry>) {
        if !self.filters.is_empty() {
            options.push(OptionEntry::Filters(self.filters.clone()));
        }
        if let Some(folder) = &self.current_folder {
            let absolute = if folder.is_absolute() {
                folder.clone()
            } else {
                std::env::current_dir().map_or_else(|_| folder.clone(), |cwd| cwd.join(folder))
            };
            // The FileChooser spec types current_folder as `ay`:
            // raw path bytes plus a trailing NUL, no URI scheme.
            let mut folder_bytes = absolute.as_os_str().as_bytes().to_vec();
            folder_bytes.push(0);
            options.push(OptionEntry::Bytes("current_folder", folder_bytes));
        }
    }
}

/// One `a{sv}` portal option before marshaling.
#[derive(Debug, Clone)]
enum OptionEntry {
    Bool(&'static str, bool),
    Str(&'static str, String),
    Bytes(&'static str, Vec<u8>),
    Filters(Vec<Filter>),
}

impl OptionEntry {
    fn boolean(key: &'static str, value: bool) -> Self {
        Self::Bool(key, value)
    }

    fn string(key: &'static str, value: impl Into<String>) -> Self {
        Self::Str(key, value.into())
    }

    fn key(&self) -> &str {
        match self {
            Self::Bool(key, _) | Self::Str(key, _) | Self::Bytes(key, _) => key,
            Self::Filters(_) => "filters",
        }
    }
}

// ---------------------------------------------------------------------------
// URI helpers
// ---------------------------------------------------------------------------

fn hex_value(byte: u8) -> Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(FileDialogError::InvalidUri(
            "invalid percent escape in URI".to_string(),
        )),
    }
}

/// Turn a portal `file://` URI back into a path. Only empty/`localhost`
/// hosts are accepted; `+` stays a literal plus (URIs are not form-encoded).
pub(crate) fn file_uri_to_path(uri: &str) -> Result<PathBuf> {
    let rest = uri
        .strip_prefix("file://")
        .ok_or_else(|| FileDialogError::InvalidUri(format!("not a file URI: {uri}")))?;
    let path_part: &str = if rest.starts_with('/') {
        // `file:///path`: empty host, path keeps its leading slash.
        rest
    } else {
        let slash = rest
            .find('/')
            .ok_or_else(|| FileDialogError::InvalidUri(format!("file URI has no path: {uri}")))?;
        let host = &rest[..slash];
        if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
            return Err(FileDialogError::InvalidUri(format!(
                "file URI host is not local: {uri}"
            )));
        }
        &rest[slash..]
    };
    let raw = path_part.as_bytes();
    let mut decoded: Vec<u8> = Vec::with_capacity(raw.len());
    let mut index = 0usize;
    while index < raw.len() {
        if raw[index] == b'%' {
            let hi = raw
                .get(index + 1)
                .ok_or_else(|| FileDialogError::InvalidUri("truncated % escape".into()))?;
            let lo = raw
                .get(index + 2)
                .ok_or_else(|| FileDialogError::InvalidUri("truncated % escape".into()))?;
            decoded.push((hex_value(*hi)? << 4) | hex_value(*lo)?);
            index += 3;
        } else {
            decoded.push(raw[index]);
            index += 1;
        }
    }
    if decoded.contains(&0u8) {
        return Err(FileDialogError::InvalidUri(
            "file URI contains NUL byte".to_string(),
        ));
    }
    if decoded.is_empty() {
        return Err(FileDialogError::InvalidUri(format!(
            "file URI has an empty path: {uri}"
        )));
    }
    Ok(PathBuf::from(std::ffi::OsString::from_vec(decoded)))
}

// ---------------------------------------------------------------------------
// D-Bus writer (always little-endian; header byte 0 announces 'l')
// ---------------------------------------------------------------------------

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn align(&mut self, alignment: usize) {
        let remainder = self.buf.len() % alignment;
        if remainder != 0 {
            self.buf.resize(self.buf.len() + (alignment - remainder), 0);
        }
    }

    fn byte(&mut self, value: u8) {
        self.buf.push(value);
    }

    fn bytes(&mut self, value: &[u8]) {
        self.buf.extend_from_slice(value);
    }

    fn u32_le(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn boolean(&mut self, value: bool) {
        self.align(4);
        self.u32_le(u32::from(value));
    }

    fn u32_value(&mut self, value: u32) {
        self.align(4);
        self.u32_le(value);
    }

    fn string(&mut self, value: &str) {
        self.align(4);
        self.u32_le(u32::try_from(value.len()).unwrap_or(u32::MAX));
        self.bytes(value.as_bytes());
        self.byte(0);
    }

    fn signature(&mut self, value: &str) {
        self.byte(u8::try_from(value.len()).unwrap_or(u8::MAX));
        self.bytes(value.as_bytes());
        self.byte(0);
    }

    /// Array header: returns `(length_placeholder, element_start)`.
    /// Per the D-Bus spec the length counts element bytes only — the
    /// padding needed to align the first element is NOT included
    /// (verified against zvariant's serializer: `len = end - start`
    /// with `start` taken after the first padding).
    fn array_begin(&mut self, element_alignment: usize) -> (usize, usize) {
        self.align(4);
        let placeholder = self.buf.len();
        self.u32_le(0);
        self.align(element_alignment);
        let element_start = self.buf.len();
        (placeholder, element_start)
    }

    fn patch_array_len(&mut self, placeholder: usize, element_start: usize) {
        let len = u32::try_from(self.buf.len() - element_start).unwrap_or(u32::MAX);
        self.buf[placeholder..placeholder + 4].copy_from_slice(&len.to_le_bytes());
    }

    fn variant_bool(&mut self, value: bool) {
        self.signature("b");
        self.boolean(value);
    }

    fn variant_string(&mut self, value: &str) {
        self.signature("s");
        self.string(value);
    }

    #[cfg(test)]
    fn variant_string_array(&mut self, values: &[String]) {
        self.signature("as");
        let (placeholder, element_start) = self.array_begin(4);
        for value in values {
            self.string(value);
        }
        self.patch_array_len(placeholder, element_start);
    }

    /// `a(sa(us))` filters value (without the surrounding variant); the
    /// kind is a `u32` (0 = glob, 1 = MIME type) per the `FileChooser` spec.
    fn filters_value(&mut self, filters: &[Filter]) {
        let (outer, outer_start) = self.array_begin(8);
        for filter in filters {
            self.align(8);
            self.string(&filter.label);
            let (inner, inner_start) = self.array_begin(8);
            for (kind, pattern) in &filter.patterns {
                self.align(8);
                self.u32_value(*kind);
                self.string(pattern);
            }
            self.patch_array_len(inner, inner_start);
        }
        self.patch_array_len(outer, outer_start);
    }

    fn variant_filters(&mut self, filters: &[Filter]) {
        self.signature("a(sa(us))");
        self.filters_value(filters);
    }

    /// `ay` variant: array of bytes (element alignment 1).
    fn variant_bytes(&mut self, bytes: &[u8]) {
        self.signature("ay");
        let (placeholder, element_start) = self.array_begin(1);
        self.bytes(bytes);
        self.patch_array_len(placeholder, element_start);
    }

    /// `a{sv}` dict from portal options; the array alignment is 8 because
    /// dict entries are structs.
    fn options_dict(&mut self, options: &[OptionEntry]) {
        let (placeholder, element_start) = self.array_begin(8);
        for option in options {
            self.align(8);
            self.string(option.key());
            match option {
                OptionEntry::Bool(_, value) => self.variant_bool(*value),
                OptionEntry::Str(_, value) => self.variant_string(value),
                OptionEntry::Bytes(_, bytes) => self.variant_bytes(bytes),
                OptionEntry::Filters(filters) => self.variant_filters(filters),
            }
        }
        self.patch_array_len(placeholder, element_start);
    }
}

#[derive(Clone)]
enum FieldValue {
    Str(String),
    Signature(String),
}

/// Assemble one complete message (fixed header + fields + body), with all
/// alignment computed from the message start.
fn build_message(
    message_type: u8,
    serial: u32,
    fields: &[(u8, FieldValue)],
    body: &[u8],
) -> Vec<u8> {
    let mut writer = Writer::new();
    // 16-byte fixed header placeholder; body length patched at the end.
    writer.bytes(&[b'l', message_type, 0, 1]);
    writer.u32_le(0); // body length
    writer.u32_le(serial);
    let fields_placeholder = writer.buf.len();
    writer.u32_le(0); // header fields length
    for (code, value) in fields {
        // Each header field is a struct, so it starts 8-aligned relative
        // to the message start (libdbus pads the same way; dbus-broker
        // rejects unaligned fields).
        writer.align(8);
        writer.byte(*code);
        match value {
            FieldValue::Str(text) => {
                // Field 1 (path) is an object path; its variant signature
                // must be "o", other string fields use "s". libdbus sends
                // the same distinction and dbus-broker enforces it.
                writer.signature(if *code == 1 { "o" } else { "s" });
                writer.string(text);
            }
            FieldValue::Signature(sig) => {
                writer.signature("g");
                writer.signature(sig);
            }
        }
    }
    let fields_len = u32::try_from(writer.buf.len() - fields_placeholder - 4).unwrap_or(u32::MAX);
    writer.buf[fields_placeholder..fields_placeholder + 4]
        .copy_from_slice(&fields_len.to_le_bytes());
    writer.align(8);
    writer.bytes(body);
    let body_len = u32::try_from(body.len()).unwrap_or(u32::MAX);
    writer.buf[4..8].copy_from_slice(&body_len.to_le_bytes());
    writer.buf
}

// ---------------------------------------------------------------------------
// D-Bus reader (both endiannesses; alignment is absolute from message start)
// ---------------------------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    little: bool,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8], little: bool) -> Self {
        Self {
            buf,
            pos: 0,
            little,
        }
    }

    fn align(&mut self, alignment: usize) -> Result<()> {
        if alignment > 1 {
            let remainder = self.pos % alignment;
            if remainder != 0 {
                self.pos = self
                    .pos
                    .checked_add(alignment - remainder)
                    .ok_or_else(|| protocol("alignment overflow"))?;
            }
        }
        Ok(())
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or_else(|| protocol("length overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| protocol("unexpected end of message"))?;
        self.pos = end;
        Ok(slice)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16_value(&mut self) -> Result<u16> {
        self.align(2)?;
        let bytes: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| protocol("short u16"))?;
        Ok(if self.little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    }

    fn u32_value(&mut self) -> Result<u32> {
        self.align(4)?;
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| protocol("short u32"))?;
        Ok(if self.little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }

    fn u64_value(&mut self) -> Result<u64> {
        self.align(8)?;
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| protocol("short u64"))?;
        Ok(if self.little {
            u64::from_le_bytes(bytes)
        } else {
            u64::from_be_bytes(bytes)
        })
    }

    fn boolean(&mut self) -> Result<bool> {
        Ok(self.u32_value()? != 0)
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u32_value()?).map_err(|_| protocol("string too long"))?;
        let text = self.take(len)?;
        if self.byte()? != 0 {
            return Err(protocol("string missing NUL terminator"));
        }
        String::from_utf8(text.to_vec()).map_err(|_| protocol("invalid UTF-8 string"))
    }

    fn signature(&mut self) -> Result<String> {
        let len = usize::from(self.byte()?);
        let text = self.take(len)?;
        if self.byte()? != 0 {
            return Err(protocol("signature missing NUL terminator"));
        }
        String::from_utf8(text.to_vec()).map_err(|_| protocol("invalid UTF-8 signature"))
    }

    /// Alignment of the complete type starting at `sig[start..]`.
    fn type_alignment(sig: &str, start: usize) -> Result<usize> {
        let byte = sig
            .as_bytes()
            .get(start)
            .copied()
            .ok_or_else(|| protocol("empty signature"))?;
        Ok(match byte {
            b'y' | b'g' | b'v' => 1,
            b'n' | b'q' => 2,
            b'b' | b'i' | b'u' | b'h' | b's' | b'o' | b'a' => 4,
            b'x' | b't' | b'd' | b'(' | b'{' => 8,
            _ => return Err(protocol("unknown type in signature")),
        })
    }

    /// Index just past the complete type starting at `sig[start..]`.
    fn complete_type_end(sig: &str, start: usize) -> Result<usize> {
        let byte = sig
            .as_bytes()
            .get(start)
            .copied()
            .ok_or_else(|| protocol("empty signature"))?;
        match byte {
            b'{' => {
                let mut depth = 0usize;
                let mut index = start;
                while let Some(&current) = sig.as_bytes().get(index) {
                    match current {
                        b'{' => depth += 1,
                        b'}' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Ok(index + 1);
                            }
                        }
                        _ => {}
                    }
                    index += 1;
                }
                Err(protocol("unterminated dict-entry signature"))
            }
            b'(' => {
                let mut depth = 0usize;
                let mut index = start;
                while let Some(&current) = sig.as_bytes().get(index) {
                    match current {
                        b'(' => depth += 1,
                        b')' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Ok(index + 1);
                            }
                        }
                        _ => {}
                    }
                    index += 1;
                }
                Err(protocol("unterminated struct signature"))
            }
            b'a' => Self::complete_type_end(sig, start + 1),
            b'y' | b'b' | b'n' | b'q' | b'i' | b'u' | b'x' | b't' | b'd' | b's' | b'o' | b'g'
            | b'v' | b'h' => Ok(start + 1),
            _ => Err(protocol("unknown type in signature")),
        }
    }

    /// Skip exactly one value of the complete type `sig[start..]`.
    fn skip_value(&mut self, sig: &str, start: usize, depth: u32) -> Result<()> {
        // Peer-controlled signatures must not drive unbounded recursion:
        // nested variants cost only a few bytes per level, so cap depth
        // well within stack limits (libdbus uses 32).
        if depth > 32 {
            return Err(protocol("signature nesting too deep"));
        }
        let byte = sig
            .as_bytes()
            .get(start)
            .copied()
            .ok_or_else(|| protocol("empty signature"))?;
        match byte {
            b'y' => {
                let _ = self.byte()?;
            }
            b'g' => {
                let _ = self.signature()?;
            }
            b'n' | b'q' => {
                let _ = self.u16_value()?;
            }
            b'b' => {
                let _ = self.boolean()?;
            }
            b'i' | b'u' | b'h' => {
                let _ = self.u32_value()?;
            }
            b'x' | b't' | b'd' => {
                let _ = self.u64_value()?;
            }
            b's' | b'o' => {
                let _ = self.string()?;
            }
            b'v' => {
                let inner = self.signature()?;
                self.skip_value(&inner, 0, depth + 1)?;
            }
            b'a' => {
                let elem_start = start + 1;
                let elem_end = Self::complete_type_end(sig, elem_start)?;
                let elem_alignment = Self::type_alignment(sig, elem_start)?;
                let len =
                    usize::try_from(self.u32_value()?).map_err(|_| protocol("array too long"))?;
                // The length counts element bytes only: align to the
                // first element first, then `end = pos + len`.
                self.align(elem_alignment)?;
                let end = self
                    .pos
                    .checked_add(len)
                    .ok_or_else(|| protocol("array length overflow"))?;
                while self.pos < end {
                    let before = self.pos;
                    self.skip_value(sig, elem_start, depth + 1)?;
                    if self.pos == before {
                        return Err(protocol("array element made no progress"));
                    }
                    if self.pos > end {
                        return Err(protocol("array element overruns array"));
                    }
                }
                let _ = elem_end;
            }
            b'{' => {
                self.align(8)?;
                let end = Self::complete_type_end(sig, start)?;
                if end <= start + 3 {
                    return Err(protocol("empty dict-entry type"));
                }
                // Key is one basic type; value is one complete type.
                let value_start = Self::complete_type_end(sig, start + 1)?;
                self.skip_value(sig, start + 1, depth + 1)?;
                self.skip_value(sig, value_start, depth + 1)?;
            }
            b'(' => {
                self.align(8)?;
                let end = Self::complete_type_end(sig, start)?;
                if end <= start + 2 {
                    return Err(protocol("empty struct type"));
                }
                let mut index = start + 1;
                while index + 1 < end {
                    self.skip_value(sig, index, depth + 1)?;
                    index = Self::complete_type_end(sig, index)?;
                }
            }
            _ => return Err(protocol("unknown type in signature")),
        }
        Ok(())
    }

    /// Read an `a(s…)`-style array of strings (`as`).
    fn string_array(&mut self) -> Result<Vec<String>> {
        let len = usize::try_from(self.u32_value()?).map_err(|_| protocol("array too long"))?;
        self.align(4)?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| protocol("array length overflow"))?;
        let mut values = Vec::new();
        while self.pos < end {
            values.push(self.string()?);
            if self.pos > end {
                return Err(protocol("string overruns array"));
            }
        }
        Ok(values)
    }
}

// ---------------------------------------------------------------------------
// Parsed inbound message
// ---------------------------------------------------------------------------

struct Message {
    kind: u8,
    reply_serial: Option<u32>,
    path: Option<String>,
    interface: Option<String>,
    member: Option<String>,
    error_name: Option<String>,
    sender: Option<String>,
    signature: String,
    little: bool,
    body: Vec<u8>,
}

fn parse_message(raw: Vec<u8>) -> Result<Message> {
    if raw.len() < 16 {
        return Err(protocol("short fixed header"));
    }
    let little = match raw[0] {
        b'l' => true,
        b'B' => false,
        _ => return Err(protocol("unknown byte order")),
    };
    let message_type = raw[1];
    let read_u32 = |offset: usize| -> u32 {
        let bytes: [u8; 4] = raw[offset..offset + 4].try_into().unwrap_or([0; 4]);
        if little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    };
    let body_len = usize::try_from(read_u32(4)).map_err(|_| protocol("body too long"))?;
    let fields_len =
        usize::try_from(read_u32(12)).map_err(|_| protocol("header fields too long"))?;

    let mut reader = Reader::new(&raw, little);
    reader.pos = 16;
    let fields_end = 16usize
        .checked_add(fields_len)
        .ok_or_else(|| protocol("header length overflow"))?;
    let mut message = Message {
        kind: message_type,
        reply_serial: None,
        path: None,
        interface: None,
        member: None,
        error_name: None,
        sender: None,
        signature: String::new(),
        little,
        body: Vec::new(),
    };
    while reader.pos < fields_end {
        // Header fields are structs: each starts 8-aligned (senders pad
        // between fields, and possibly after the last one).
        reader.align(8)?;
        if reader.pos >= fields_end {
            break;
        }
        let code = reader.byte()?;
        let sig = reader.signature()?;
        let expected_sig = match code {
            1 => "o",
            2..=4 | 6 | 7 => "s",
            5 | 9 => "u",
            8 => "g",
            _ => "",
        };
        if !expected_sig.is_empty() && sig != expected_sig {
            return Err(protocol("header field signature mismatch"));
        }
        match code {
            1 => message.path = Some(reader.string()?),
            2 => message.interface = Some(reader.string()?),
            3 => message.member = Some(reader.string()?),
            4 => message.error_name = Some(reader.string()?),
            5 => message.reply_serial = Some(reader.u32_value()?),
            6 => {
                let _ = reader.string()?;
            }
            7 => message.sender = Some(reader.string()?),
            8 => message.signature = reader.signature()?,
            9 => {
                let _ = reader.u32_value()?;
            }
            _ => reader.skip_value(&sig, 0, 0)?,
        }
        if reader.pos > fields_end {
            return Err(protocol("header field overruns header"));
        }
    }
    let mut body_start = fields_end;
    if body_start % 8 != 0 {
        body_start += 8 - (body_start % 8);
    }
    let body_end = body_start
        .checked_add(body_len)
        .ok_or_else(|| protocol("body length overflow"))?;
    if body_end > raw.len() {
        return Err(protocol("body overruns message"));
    }
    let mut raw = raw;
    let mut body = raw.split_off(body_start);
    body.truncate(body_len);
    message.body = body;
    Ok(message)
}

// ---------------------------------------------------------------------------
// Portal response
// ---------------------------------------------------------------------------

struct PortalResponse {
    code: u32,
    uris: Vec<String>,
    current_folder: Option<String>,
}

impl PortalResponse {
    fn into_first_path(self) -> Result<Option<PathBuf>> {
        match self.code {
            0 => {
                let first = self.uris.first();
                match first {
                    Some(uri) => Ok(Some(file_uri_to_path(uri)?)),
                    None => Ok(None),
                }
            }
            1 => Ok(None),
            code => Err(FileDialogError::PortalError(format!(
                "file chooser failed with response code {code}"
            ))),
        }
    }
}

fn parse_response_body(body: &[u8], little: bool) -> Result<PortalResponse> {
    let mut reader = Reader::new(body, little);
    let code = reader.u32_value()?;
    let len = usize::try_from(reader.u32_value()?).map_err(|_| protocol("dict too long"))?;
    reader.align(8)?;
    let end = reader
        .pos
        .checked_add(len)
        .ok_or_else(|| protocol("dict length overflow"))?;
    let mut response = PortalResponse {
        code,
        uris: Vec::new(),
        current_folder: None,
    };
    while reader.pos < end {
        reader.align(8)?;
        let key = reader.string()?;
        let variant_sig = reader.signature()?;
        match (key.as_str(), variant_sig.as_str()) {
            ("uris", "as") => response.uris = reader.string_array()?,
            ("current_folder", "s") => response.current_folder = Some(reader.string()?),
            _ => reader.skip_value(&variant_sig, 0, 0)?,
        }
        if reader.pos > end {
            return Err(protocol("dict entry overruns dict"));
        }
    }
    Ok(response)
}

// ---------------------------------------------------------------------------
// Session-bus address handling
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum BusAddress {
    Path(PathBuf),
    #[cfg(target_os = "linux")]
    Abstract(Vec<u8>),
}

fn percent_decode_bytes(text: &str) -> Vec<u8> {
    let raw = text.as_bytes();
    let mut decoded = Vec::with_capacity(raw.len());
    let mut index = 0usize;
    while index < raw.len() {
        if raw[index] == b'%' && index + 2 < raw.len() {
            let hi = hex_value(raw[index + 1]);
            let lo = hex_value(raw[index + 2]);
            if let (Ok(hi), Ok(lo)) = (hi, lo) {
                decoded.push((hi << 4) | lo);
                index += 3;
                continue;
            }
        }
        decoded.push(raw[index]);
        index += 1;
    }
    decoded
}

/// Parse `DBUS_SESSION_BUS_ADDRESS`-style lists into connectable unix
/// addresses. Non-unix transports are skipped.
fn parse_bus_addresses(value: &str) -> Vec<BusAddress> {
    let mut addresses = Vec::new();
    for entry in value.split(';') {
        let Some(rest) = entry.strip_prefix("unix:") else {
            continue;
        };
        let mut path: Option<String> = None;
        let mut abstract_name: Option<String> = None;
        for param in rest.split(',') {
            if let Some(value) = param.strip_prefix("path=") {
                path = Some(value.to_string());
            } else if let Some(value) = param.strip_prefix("abstract=") {
                abstract_name = Some(value.to_string());
            }
        }
        match (path, abstract_name) {
            (Some(path), _) => {
                addresses.push(BusAddress::Path(PathBuf::from(
                    std::ffi::OsString::from_vec(percent_decode_bytes(&path)),
                )));
            }
            #[cfg(target_os = "linux")]
            (None, Some(name)) => {
                addresses.push(BusAddress::Abstract(percent_decode_bytes(&name)));
            }
            #[cfg(not(target_os = "linux"))]
            (None, Some(name)) => {
                let _ = &name;
            }
            (None, None) => {}
        }
    }
    addresses
}

fn current_uid() -> u32 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:")
                && let Some(first) = rest.split_whitespace().next()
                && let Ok(uid) = first.parse::<u32>()
            {
                return uid;
            }
        }
    }
    std::env::var("UID")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(1000)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0F)]));
    }
    encoded
}

fn connect_stream(address: &BusAddress) -> io::Result<UnixStream> {
    match address {
        BusAddress::Path(path) => UnixStream::connect(path),
        #[cfg(target_os = "linux")]
        BusAddress::Abstract(name) => {
            use std::os::linux::net::SocketAddrExt;
            let socket = <std::os::unix::net::SocketAddr as SocketAddrExt>::from_abstract_name(
                name.as_slice(),
            )
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
            UnixStream::connect_addr(&socket)
        }
    }
}

fn next_token() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |dur| u64::try_from(dur.as_nanos()).unwrap_or(u64::MAX));
    format!("fastconv{}_{nanos:x}_{count:x}", std::process::id())
}

/// Expected portal request object path for a token on our connection.
/// (The authoritative path comes from the `OpenFile` reply; this is only
/// used to sanity-check the shape in tests.)
#[cfg(test)]
fn expected_request_path(unique_name: &str, token: &str) -> String {
    let sender: String = unique_name
        .trim_start_matches(':')
        .chars()
        .map(|ch| if ch == ':' || ch == '.' { '_' } else { ch })
        .collect();
    format!("/org/freedesktop/portal/desktop/request/{sender}/{token}")
}

// ---------------------------------------------------------------------------
// Blocking connection
// ---------------------------------------------------------------------------

/// Aggregate caps for signals queued while awaiting a method reply:
/// per-message byte caps alone do not bound retained memory.
const MAX_PENDING_SIGNALS: usize = 64;
const MAX_PENDING_SIGNAL_BYTES: usize = 64 << 20;

struct Connection {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
    serial: u32,
    pending_signals: VecDeque<Message>,
    pending_signal_bytes: usize,
    portal_owner: Option<String>,
}

/// Bytes retained by one queued signal, for the aggregate pending cap:
/// body capacity plus every parsed header string's capacity.
fn retained_bytes(message: &Message) -> usize {
    let mut total = message.body.capacity() + message.signature.capacity();
    for value in [
        &message.path,
        &message.interface,
        &message.member,
        &message.error_name,
        &message.sender,
    ]
    .into_iter()
    .flatten()
    {
        total += value.capacity();
    }
    total
}

impl Connection {
    fn connect() -> Result<Self> {
        let mut candidates = std::env::var("DBUS_SESSION_BUS_ADDRESS")
            .ok()
            .map_or_else(Vec::new, |value| parse_bus_addresses(&value));
        if candidates.is_empty() {
            if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
                candidates.push(BusAddress::Path(PathBuf::from(runtime).join("bus")));
            }
            candidates.push(BusAddress::Path(PathBuf::from(format!(
                "/run/user/{}/bus",
                current_uid()
            ))));
        }
        let mut last_error: Option<FileDialogError> = None;
        for address in &candidates {
            // Try the full connect+auth+Hello sequence per candidate: a
            // socket that connects but then fails auth must not defeat
            // the remaining fallback addresses.
            let attempt = connect_stream(address)
                .map_err(FileDialogError::Io)
                .and_then(|stream| {
                    Self::authenticate(stream).and_then(|mut conn| {
                        conn.hello()?;
                        Ok(conn)
                    })
                });
            match attempt {
                Ok(conn) => return Ok(conn),
                Err(err) => last_error = Some(err),
            }
        }
        Err(match last_error {
            Some(FileDialogError::Io(err)) => {
                FileDialogError::SessionBusUnavailable(format!("{err}"))
            }
            Some(err) => err,
            None => FileDialogError::SessionBusUnavailable(
                "no unix session-bus address configured".to_string(),
            ),
        })
    }

    fn authenticate(mut stream: UnixStream) -> Result<Self> {
        // Bound every setup phase (auth, Hello, method replies): a
        // stale or non-answering bus must fail instead of blocking the
        // dialog thread forever. The user-paced Response wait clears
        // the read timeout again (see `wait_for_response`).
        let timeout = Some(std::time::Duration::from_secs(25));
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
        let uid = current_uid().to_string();
        stream.write_all(b"\0AUTH EXTERNAL ")?;
        stream.write_all(hex_encode(uid.as_bytes()).as_bytes())?;
        stream.write_all(b"\r\n")?;
        stream.flush()?;

        let mut reader = BufReader::new(stream.try_clone()?);
        let reply = read_auth_line(&mut reader)?;
        if !reply.starts_with("OK") {
            return Err(FileDialogError::AuthFailed(reply.trim().to_string()));
        }
        // FD passing is unused (results come back as URIs); a bus that
        // refuses negotiation is still fully usable without it.
        reader.get_mut().write_all(b"NEGOTIATE_UNIX_FD\r\n")?;
        reader.get_mut().flush()?;
        let _negotiation = read_auth_line(&mut reader)?;
        // D-Bus SASL ends with the literal BEGIN command, not an empty line.
        reader.get_mut().write_all(b"BEGIN\r\n")?;
        reader.get_mut().flush()?;

        Ok(Self {
            reader,
            writer: stream,
            serial: 1,
            pending_signals: VecDeque::new(),
            pending_signal_bytes: 0,
            portal_owner: None,
        })
    }

    fn hello(&mut self) -> Result<String> {
        let message = self.call(
            Some(BUS_INTERFACE),
            BUS_OBJECT_PATH,
            BUS_INTERFACE,
            "Hello",
            &[],
            &[],
        )?;
        let mut reader = Reader::new(&message.body, message.little);
        reader.string()
    }

    /// Activate the portal service (`StartServiceByName`). A portal
    /// that is installed but not running has no owner, so
    /// `GetNameOwner` alone would fail without starting it. Must run
    /// BEFORE `add_match_response` subscribes to `NameOwnerChanged`,
    /// or the startup ownership transition would be queued and later
    /// mistaken for owner loss.
    fn activate_portal(&mut self) -> Result<()> {
        let mut body = Writer::new();
        body.string(PORTAL_DESTINATION);
        body.u32_value(0);
        let _ = self.call(
            Some(BUS_INTERFACE),
            BUS_OBJECT_PATH,
            BUS_INTERFACE,
            "StartServiceByName",
            &fields_for_body("su"),
            &body.buf,
        )?;
        Ok(())
    }

    fn add_match_response(&mut self) -> Result<()> {
        // Watch both the portal's Response signals and ownership loss
        // of the portal's well-known name (portal crash/restart while
        // a dialog is open must end the wait, not hang it).
        for rule in [
            "type='signal',sender='org.freedesktop.portal.Desktop',\
                    interface='org.freedesktop.portal.Request',member='Response'",
            "type='signal',interface='org.freedesktop.DBus',\
                    member='NameOwnerChanged',arg0='org.freedesktop.portal.Desktop'",
        ] {
            let mut body = Writer::new();
            body.string(rule);
            let _ = self.call(
                Some(BUS_INTERFACE),
                BUS_OBJECT_PATH,
                BUS_INTERFACE,
                "AddMatch",
                &fields_for_body("s"),
                &body.buf,
            )?;
        }
        Ok(())
    }

    /// Unique name currently owning `name` on the bus (`GetNameOwner`).
    fn get_name_owner(&mut self, name: &str) -> Result<String> {
        let mut body = Writer::new();
        body.string(name);
        let message = self.call(
            Some(BUS_INTERFACE),
            BUS_OBJECT_PATH,
            BUS_INTERFACE,
            "GetNameOwner",
            &fields_for_body("s"),
            &body.buf,
        )?;
        let mut reader = Reader::new(&message.body, message.little);
        reader.string()
    }

    fn call_open_file(&mut self, title: &str, options: &[OptionEntry]) -> Result<String> {
        self.call_chooser("OpenFile", title, options)
    }

    fn call_save_file(&mut self, title: &str, options: &[OptionEntry]) -> Result<String> {
        self.call_chooser("SaveFile", title, options)
    }

    fn call_chooser(
        &mut self,
        member: &str,
        title: &str,
        options: &[OptionEntry],
    ) -> Result<String> {
        // Authenticate the eventual Response by sender: record the
        // portal's current unique name before opening the dialog.
        // Signals can be unicast past match rules by any session peer
        // that knows our name and the (guessable) request path.
        self.portal_owner = Some(self.get_name_owner(PORTAL_DESTINATION)?);
        let mut body = Writer::new();
        body.string(""); // parent_window: no transient parent
        body.string(title);
        body.options_dict(options);
        let message = self.call(
            Some(PORTAL_DESTINATION),
            PORTAL_OBJECT_PATH,
            FILE_CHOOSER_INTERFACE,
            member,
            &fields_for_body("ssa{sv}"),
            &body.buf,
        )?;
        let mut reader = Reader::new(&message.body, message.little);
        reader.string()
    }

    /// `org.freedesktop.portal.FileChooser.version` via `Properties.Get`.
    /// Used by the ignored live-bus test to prove portal reachability
    /// without opening a dialog.
    #[cfg(test)]
    fn portal_version(&mut self) -> Result<u32> {
        let mut body = Writer::new();
        body.string(FILE_CHOOSER_INTERFACE);
        body.string("version");
        let message = self.call(
            Some(PORTAL_DESTINATION),
            PORTAL_OBJECT_PATH,
            PROPERTIES_INTERFACE,
            "Get",
            &fields_for_body("ss"),
            &body.buf,
        )?;
        let mut reader = Reader::new(&message.body, message.little);
        let variant_sig = reader.signature()?;
        if variant_sig != "u" {
            return Err(protocol(format!(
                "version property has signature {variant_sig}"
            )));
        }
        reader.u32_value()
    }

    fn call(
        &mut self,
        destination: Option<&str>,
        path: &str,
        interface: &str,
        member: &str,
        signature_fields: &[(u8, FieldValue)],
        body: &[u8],
    ) -> Result<Message> {
        let serial = self.serial;
        self.serial = self.serial.wrapping_add(1).max(1);
        let mut fields: Vec<(u8, FieldValue)> = vec![
            (1, FieldValue::Str(path.to_string())),
            (2, FieldValue::Str(interface.to_string())),
            (3, FieldValue::Str(member.to_string())),
        ];
        if let Some(dest) = destination {
            fields.push((6, FieldValue::Str(dest.to_string())));
        }
        fields.extend(signature_fields.iter().cloned());
        let bytes = build_message(1, serial, &fields, body);
        self.writer.write_all(&bytes)?;
        self.writer.flush()?;
        self.wait_for_reply(serial)
    }

    fn wait_for_reply(&mut self, serial: u32) -> Result<Message> {
        loop {
            let message = self.next_message()?;
            match message.kind {
                2 if message.reply_serial == Some(serial) => return Ok(message),
                3 if message.reply_serial == Some(serial) => {
                    let detail = error_detail(&message);
                    return Err(FileDialogError::PortalError(match message.error_name {
                        Some(name) => format!("{name}: {detail}"),
                        None => detail,
                    }));
                }
                4 => {
                    let retained = retained_bytes(&message);
                    if self.pending_signals.len() >= MAX_PENDING_SIGNALS
                        || self.pending_signal_bytes + retained > MAX_PENDING_SIGNAL_BYTES
                    {
                        return Err(protocol("too many queued signals"));
                    }
                    self.pending_signal_bytes += retained;
                    self.pending_signals.push_back(message);
                }
                _ => {}
            }
        }
    }

    fn wait_for_response(&mut self, request_path: &str) -> Result<PortalResponse> {
        // The user may take arbitrarily long to pick; this wait is
        // additionally safe because dialog work runs on a dedicated
        // thread that process exit does not join.
        self.reader.get_mut().set_read_timeout(None)?;
        loop {
            let message = if let Some(pending) = self.pending_signals.pop_front() {
                self.pending_signal_bytes = self
                    .pending_signal_bytes
                    .saturating_sub(retained_bytes(&pending));
                pending
            } else {
                self.next_message()?
            };
            if message.kind == 4
                && message.interface.as_deref() == Some("org.freedesktop.DBus")
                && message.member.as_deref() == Some("NameOwnerChanged")
                && message.sender.as_deref() == Some("org.freedesktop.DBus")
            {
                let mut reader = Reader::new(&message.body, message.little);
                let name = reader.string()?;
                let old_owner = reader.string()?;
                let new_owner = reader.string()?;
                if name == PORTAL_DESTINATION && new_owner != old_owner && !old_owner.is_empty() {
                    return Err(FileDialogError::PortalError(
                        "portal owner lost or changed".to_string(),
                    ));
                }
                continue;
            }
            if let Some(owner) = &self.portal_owner
                && message.sender.as_deref() != Some(owner.as_str())
            {
                continue;
            }
            if message.kind == 4
                && message.interface.as_deref() == Some(REQUEST_INTERFACE)
                && message.member.as_deref() == Some("Response")
                && message.path.as_deref() == Some(request_path)
            {
                return parse_response_body(&message.body, message.little);
            }
        }
    }

    fn next_message(&mut self) -> Result<Message> {
        let mut fixed = [0u8; 16];
        self.reader.read_exact(&mut fixed)?;
        let little = match fixed[0] {
            b'l' => true,
            b'B' => false,
            other => return Err(protocol(format!("unknown byte order byte {other:#x}"))),
        };
        let fields_len = read_u32(&fixed[12..16], little);
        let body_len = read_u32(&fixed[4..8], little);
        if fields_len > MAX_HEADER_FIELDS_LEN || body_len > MAX_BODY_LEN {
            return Err(protocol(format!(
                "oversized message (fields {fields_len}, body {body_len})"
            )));
        }
        let fields_len = usize::try_from(fields_len).map_err(|_| protocol("fields too long"))?;
        let body_len = usize::try_from(body_len).map_err(|_| protocol("body too long"))?;
        let padding = (8 - ((16 + fields_len) % 8)) % 8;
        let total = fields_len
            .checked_add(padding)
            .and_then(|n| n.checked_add(body_len))
            .ok_or_else(|| protocol("message length overflow"))?;
        let mut raw: Vec<u8> = Vec::new();
        raw.try_reserve_exact(16 + total)
            .map_err(|_| protocol("allocation failed"))?;
        raw.resize(16 + total, 0);
        raw[..16].copy_from_slice(&fixed);
        if total > 0 {
            self.reader.read_exact(&mut raw[16..])?;
        }
        parse_message(raw)
    }
}

fn fields_for_body(signature: &str) -> Vec<(u8, FieldValue)> {
    if signature.is_empty() {
        Vec::new()
    } else {
        vec![(8, FieldValue::Signature(signature.to_string()))]
    }
}

fn read_u32(bytes: &[u8], little: bool) -> u32 {
    let array: [u8; 4] = bytes.try_into().unwrap_or([0; 4]);
    if little {
        u32::from_le_bytes(array)
    } else {
        u32::from_be_bytes(array)
    }
}

fn read_auth_line(reader: &mut BufReader<UnixStream>) -> Result<String> {
    let mut line: Vec<u8> = Vec::new();
    loop {
        let mut byte = [0u8; 1];
        let read = reader.read(&mut byte)?;
        if read == 0 {
            return Err(protocol("connection closed during authentication"));
        }
        line.push(byte[0]);
        if line.len() > 4096 {
            return Err(protocol("authentication reply too long"));
        }
        if byte[0] == b'\n' {
            break;
        }
    }
    String::from_utf8(line).map_err(|_| FileDialogError::AuthFailed("non-UTF-8 reply".into()))
}

fn error_detail(message: &Message) -> String {
    let mut reader = Reader::new(&message.body, message.little);
    reader.string().unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn response_body(code: u32, uris: &[&str], folder: Option<&str>) -> Vec<u8> {
        let mut body = Writer::new();
        body.u32_value(code);
        let (placeholder, element_start) = body.array_begin(8);
        body.align(8);
        body.string("uris");
        body.variant_string_array(
            &uris
                .iter()
                .map(|uri| (*uri).to_string())
                .collect::<Vec<_>>(),
        );
        if let Some(folder) = folder {
            body.align(8);
            body.string("current_folder");
            body.variant_string(folder);
        }
        // Extra unknown entry exercises the generic skip path.
        body.align(8);
        body.string("handle");
        body.signature("o");
        body.string("/org/freedesktop/portal/desktop/request/1_2/token");
        body.patch_array_len(placeholder, element_start);
        body.buf
    }

    fn response_message(code: u32, uris: &[&str]) -> Vec<u8> {
        let body = response_body(code, uris, None);
        build_message(
            4,
            7,
            &[
                (
                    1,
                    FieldValue::Str("/org/freedesktop/portal/desktop/request/1_2/token".into()),
                ),
                (2, FieldValue::Str(REQUEST_INTERFACE.into())),
                (3, FieldValue::Str("Response".into())),
                (8, FieldValue::Signature("ua{sv}".into())),
            ],
            &body,
        )
    }

    #[test]
    fn percent_decoding() -> Result<()> {
        // Encoded URIs as a conforming portal would emit them.
        assert_eq!(
            file_uri_to_path("file:///home/user/My%20Files/a%2Bb%20%26%20100%25.png")?,
            Path::new("/home/user/My Files/a+b & 100%.png")
        );
        // Unicode arrives as UTF-8 percent bytes.
        assert_eq!(
            file_uri_to_path("file:///media/M%C3%BCller/%E2%98%83.txt")?,
            Path::new("/media/Müller/☃.txt")
        );
        Ok(())
    }

    #[test]
    fn uri_host_and_escape_rules() -> Result<()> {
        assert_eq!(
            file_uri_to_path("file://localhost/etc/hosts")?,
            Path::new("/etc/hosts")
        );
        assert!(file_uri_to_path("file://example.com/etc/hosts").is_err());
        assert!(file_uri_to_path("file:///bad%zz").is_err());
        assert!(file_uri_to_path("file:///bad%").is_err());
        assert!(file_uri_to_path("https:///etc/hosts").is_err());
        assert!(file_uri_to_path("file://").is_err());
        Ok(())
    }

    #[test]
    fn sasl_hex_and_address_parsing() {
        assert_eq!(hex_encode(b"1000"), "31303030");
        let parsed =
            parse_bus_addresses("unix:path=/run/user/1000/bus,guid=abc;tcp:host=127.0.0.1");
        assert_eq!(
            parsed,
            vec![BusAddress::Path(PathBuf::from("/run/user/1000/bus"))]
        );
        assert_eq!(parse_bus_addresses(""), Vec::<BusAddress>::new());
        assert_eq!(
            parse_bus_addresses("tcp:host=localhost,port=1234"),
            Vec::<BusAddress>::new()
        );
    }

    #[test]
    fn request_path_shape() {
        assert_eq!(
            expected_request_path(":1.42", "fastconv1_abc_0"),
            "/org/freedesktop/portal/desktop/request/1_42/fastconv1_abc_0"
        );
    }

    #[test]
    fn open_file_call_marshaling() -> Result<()> {
        let dialog = FileDialog::new()
            .add_filter("Images", &["*.png", "*.jpg"])
            .add_filter_mime("Text", &["text/plain"])
            .set_current_folder("/home/user/Pictures");
        let token = "fastconv1_dead_0";
        let options = dialog.open_options(token, true, false);

        let mut body = Writer::new();
        body.string("");
        body.string("");
        body.options_dict(&options);
        let bytes = build_message(
            1,
            3,
            &[
                (1, FieldValue::Str(PORTAL_OBJECT_PATH.into())),
                (2, FieldValue::Str(FILE_CHOOSER_INTERFACE.into())),
                (3, FieldValue::Str("OpenFile".into())),
                (6, FieldValue::Str(PORTAL_DESTINATION.into())),
                (8, FieldValue::Signature("ssa{sv}".into())),
            ],
            &body.buf,
        );

        let message = parse_message(bytes.clone())?;
        assert_eq!(message.kind, 1);
        assert_eq!(message.path.as_deref(), Some(PORTAL_OBJECT_PATH));
        assert_eq!(message.interface.as_deref(), Some(FILE_CHOOSER_INTERFACE));
        assert_eq!(message.member.as_deref(), Some("OpenFile"));
        assert_eq!(message.signature, "ssa{sv}");

        // Body: parent "", title "", then the options dict.
        let mut reader = Reader::new(&message.body, message.little);
        assert_eq!(reader.string()?, "");
        assert_eq!(reader.string()?, "");
        let len = usize::try_from(reader.u32_value()?).map_err(|_| protocol("bad len"))?;
        reader.align(8)?;
        let end = reader.pos + len;
        let mut seen: Vec<(String, String)> = Vec::new();
        let mut filters_seen: Vec<(String, Vec<(u32, String)>)> = Vec::new();
        while reader.pos < end {
            reader.align(8)?;
            let key = reader.string()?;
            let sig = reader.signature()?;
            match (key.as_str(), sig.as_str()) {
                ("handle_token", "s") => {
                    seen.push((key, reader.string()?));
                }
                ("current_folder", "ay") => {
                    let len =
                        usize::try_from(reader.u32_value()?).map_err(|_| protocol("bad len"))?;
                    let end = reader.pos + len;
                    let mut bytes = Vec::new();
                    while reader.pos < end {
                        bytes.push(reader.byte()?);
                    }
                    seen.push((key, String::from_utf8_lossy(&bytes).into_owned()));
                }
                ("modal" | "multiple", "b") => seen.push((key, reader.boolean()?.to_string())),
                ("filters", "a(sa(us))") => {
                    let outer_len =
                        usize::try_from(reader.u32_value()?).map_err(|_| protocol("bad len"))?;
                    reader.align(8)?;
                    let outer_end = reader.pos + outer_len;
                    while reader.pos < outer_end {
                        reader.align(8)?;
                        let label = reader.string()?;
                        let inner_len = usize::try_from(reader.u32_value()?)
                            .map_err(|_| protocol("bad len"))?;
                        reader.align(8)?;
                        let inner_end = reader.pos + inner_len;
                        let mut patterns = Vec::new();
                        while reader.pos < inner_end {
                            reader.align(8)?;
                            let kind = reader.u32_value()?;
                            patterns.push((kind, reader.string()?));
                        }
                        filters_seen.push((label, patterns));
                    }
                }
                other => return Err(protocol(format!("unexpected option {other:?}"))),
            }
        }
        assert_eq!(reader.pos, end);
        assert!(
            seen.contains(&("handle_token".to_string(), token.to_string())),
            "options seen: {seen:?}"
        );
        assert!(seen.contains(&("multiple".to_string(), "true".to_string())));
        assert!(seen.contains(&(
            "current_folder".to_string(),
            "/home/user/Pictures\0".to_string()
        )));
        assert_eq!(
            filters_seen,
            vec![
                (
                    "Images".to_string(),
                    vec![(0u32, "*.png".to_string()), (0u32, "*.jpg".to_string())]
                ),
                ("Text".to_string(), vec![(1u32, "text/plain".to_string())]),
            ]
        );
        Ok(())
    }

    #[test]
    fn array_length_excludes_first_element_padding() {
        // Hand-derived layout for body `""` + `""` + a{sv}{"modal": true}:
        // string("") -> bytes 0..5; string("") -> pad to 8, bytes 8..13;
        // dict len placeholder at 16..20, padding to 8-align = 20..24;
        // entry: "modal" at 24 (4+5+1=10 -> 34), variant sig "b" -> 37,
        // string("modal") 24..34, sig "b" 34..37, pad to 40, bool 40..44.
        // Element bytes = 44-24 = 20, so the length field must be 20
        // (the 4-byte first-element padding at 20..24 excluded).
        let mut body = Writer::new();
        body.string("");
        body.string("");
        body.options_dict(&[OptionEntry::boolean("modal", true)]);
        assert_eq!(body.buf.len(), 44);
        let len = u32::from_le_bytes(body.buf[16..20].try_into().unwrap_or([0; 4]));
        assert_eq!(len, 20);
    }

    #[test]
    fn directory_and_save_options() {
        let dialog = FileDialog::new().set_file_name("out.png");
        let open = dialog.open_options("tok", false, true);
        assert!(
            open.iter()
                .any(|entry| matches!(entry, OptionEntry::Bool("directory", true)))
        );
        assert!(
            !open
                .iter()
                .any(|entry| matches!(entry, OptionEntry::Bool("multiple", _)))
        );
        let save = dialog.save_options("tok");
        assert!(save.iter().any(
            |entry| matches!(entry, OptionEntry::Str("current_name", name) if name == "out.png")
        ));
    }

    #[test]
    fn response_parsing_success_cancel_and_error() -> Result<()> {
        let bytes = response_message(
            0,
            &["file:///home/user/my%20file.png", "file:///tmp/a+b.png"],
        );
        let message = parse_message(bytes.clone())?;
        assert_eq!(message.kind, 4);
        assert_eq!(message.member.as_deref(), Some("Response"));
        let response = parse_response_body(&message.body, message.little)?;
        assert_eq!(response.code, 0);
        let paths = response
            .uris
            .iter()
            .map(|uri| file_uri_to_path(uri))
            .collect::<Result<Vec<PathBuf>>>()?;
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/home/user/my file.png"),
                PathBuf::from("/tmp/a+b.png")
            ]
        );

        let cancel_body = response_body(1, &[], None);
        let cancel = parse_response_body(&cancel_body, true)?;
        assert!(cancel.into_first_path()?.is_none());

        let error_body = response_body(2, &[], None);
        let error = parse_response_body(&error_body, true)?;
        assert!(error.into_first_path().is_err());
        Ok(())
    }

    #[test]
    fn malformed_inputs_are_rejected() {
        assert!(parse_message(vec![b'x'; 16]).is_err());
        assert!(parse_message(vec![b'l'; 8]).is_err());
        let bad_sig = build_message(
            4,
            1,
            &[(8, FieldValue::Signature("a(sa(say))".into()))],
            &[0xFF, 0xFF, 0xFF, 0xFF],
        );
        // Parsing the header alone is fine; skipping the bogus body is not.
        let message = parse_message(bad_sig.clone());
        assert!(message.is_ok());
        assert!(parse_response_body(&[1, 2, 3], true).is_err());
    }

    #[test]
    fn token_shape_is_portal_safe() {
        let token = next_token();
        assert!(token.starts_with("fastconv"));
        assert!(token.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
    }

    /// Live wire-format oracle: opens a real chooser through the portal.
    /// A malformed `a{sv}` options dict (e.g. an array length that
    /// includes first-element padding) makes the portal reply with an
    /// error instead of a request handle, so receiving the handle at
    /// all proves the marshaling. The connection is then dropped,
    /// which cancels the portal-side dialog.
    /// Run explicitly (externally time-bounded):
    /// `timeout 30 cargo test -- --ignored live_open_close`
    #[test]
    #[ignore = "requires a live session bus with xdg-desktop-portal"]
    fn live_open_close_roundtrip() -> Result<()> {
        let mut conn = Connection::connect()?;
        let token = next_token();
        conn.add_match_response()?;
        let options = vec![
            OptionEntry::string("handle_token", token.as_str()),
            OptionEntry::boolean("modal", false),
        ];
        let request_path = conn.call_open_file("", &options)?;
        assert!(
            request_path.starts_with("/org/freedesktop/portal/desktop/request/"),
            "unexpected request path {request_path}"
        );
        // Dropping the connection cancels the portal request; no
        // Response wait (and no Request.Close, which some portals do
        // not export) is needed for the marshaling oracle.
        drop(conn);
        Ok(())
    }

    /// Live smoke test: proves session-bus auth + Hello + a portal
    /// `Properties.Get` round-trip without opening any dialog.
    /// Run explicitly: `cargo test -- --ignored live_portal`
    #[test]
    #[ignore = "requires a live session bus with xdg-desktop-portal"]
    fn live_portal_version() -> Result<()> {
        let mut conn = Connection::connect()?;
        let version = conn.portal_version()?;
        assert!(
            version >= 3,
            "unexpected FileChooser portal version {version}"
        );
        Ok(())
    }
}
