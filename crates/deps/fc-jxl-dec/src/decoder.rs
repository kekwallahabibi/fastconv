//! Streaming decoder state machine and container handling.
//!
//! Input is pulled from the caller's [`JxlBitstreamInput`] into an
//! internal buffer (bounded by the caller's own limits and the sample
//! limit); each `process` call advances the decoder to the next event.
//! Incomplete input yields [`Event::NeedMoreInput`]; callers decide
//! whether EOF at that point is an error.

use std::io::{self, IoSliceMut};

use crate::api::{
    AlphaMode, Event, ExtraChannel, JxlAnimation, JxlAuxBox, JxlAuxBoxType, JxlBasicInfo,
    JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlColorSpace, JxlColorType, JxlDataFormat,
    JxlDecoderOptions, JxlExtraChannel, JxlFrameHeader, JxlOutputBuffer, JxlPixelFormat,
    JxlPrimaries, JxlRenderingIntent, JxlTransferFunction, JxlWhitePoint, Orientation, ToneMapping,
    VisibleFrameInfo,
};
use crate::bit_reader::BitReader;
use crate::color;
use crate::error::{Error, Result};
use crate::frame::{
    CodedFrame, Toc, check_sample_limit, decode_modular_frame, decode_vardct_frame, section_slices,
};
use crate::frame_header::{BlendingMode, Encoding, FrameHeader, FrameType};
use crate::headers::{
    ColorEncoding, ColorSpace, FileHeader, Primaries, RenderingIntent, Size, TransferFunction,
    WhitePoint,
};

const CONTAINER_SIGNATURE: [u8; 12] = [
    0, 0, 0, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a,
];
/// Hard cap on buffered codestream bytes pulled from the input.
const MAX_BUFFERED_BYTES: usize = 512 * 1024 * 1024;
/// Per-`process()` pull bound: callers loop on `NeedMoreInput`, so one call
/// never has to buffer a whole codestream just to emit `BasicInfo`.
const MAX_PULL_BYTES: usize = 8 * 1024 * 1024;
const FLAG_INPUT_EXHAUSTED: u8 = 1;
const FLAG_PARSED_FIRST_FRAME: u8 = 2;
/// Preview frame header/TOC parsed, but its payload has not been skipped yet.
const FLAG_SKIP_PENDING_PREVIEW: u8 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Start,
    BasicInfoEmitted,
    FrameParsed,
    Done,
}

struct Canvas {
    /// Encoded-space colour channels (1 or 3) at image size.
    color: Vec<Vec<f32>>,
    dims: (usize, usize),
    gray: bool,
    /// Extra channels at image size (extended).
    extra: Vec<Vec<f32>>,
}

pub struct JxlDecoder {
    options: JxlDecoderOptions,
    stage: Stage,
    // Input handling.
    raw_pending: Vec<u8>,
    codestream: Vec<u8>,
    codestream_complete: bool,
    flags: u8,
    frame_payload_len: usize,
    container: Option<ContainerState>,
    // Parsed state.
    file_header: Option<FileHeader>,
    icc_profile: Option<Vec<u8>>,
    basic_info: Option<JxlBasicInfo>,
    embedded_profile: Option<JxlColorProfile>,
    output_profile: Option<JxlColorProfile>,
    pixel_format: Option<JxlPixelFormat>,
    // Per-frame state.
    frame_header: Option<FrameHeader>,
    frame_toc_end: usize,
    frame_start: usize,
    /// Set once a frame with `is_last` has finished decoding/scanning.
    is_last_completed: bool,
    codestream_base_offset: u64,
    scanned_frames: Vec<VisibleFrameInfo>,
    visible_index: usize,
    // Animation compositing.
    canvas: Option<Canvas>,
    reference_slots: [Option<Canvas>; 4],
    pre_ct_slots: [Option<CodedFrame>; 4],
    lf_frame_slots: [Option<CodedFrame>; 3],
    aux_boxes: Vec<(JxlAuxBoxType, Vec<JxlAuxBox>)>,
    aux_bytes_total: usize,
    aux_box_count: usize,
    lz77_window: Vec<u32>,
    finished: bool,
}

struct ContainerState {
    pos: usize,
    signature_checked: bool,
    /// A box with size32 == 0 extends to EOF; store its type and any carried
    /// partial payload (e.g. the 4-byte `jxlp` index) across input pulls.
    eof_box: Option<([u8; 4], Vec<u8>, bool)>,
}

impl JxlDecoder {
    #[must_use]
    pub fn new(options: JxlDecoderOptions) -> Self {
        Self {
            options,
            stage: Stage::Start,
            raw_pending: Vec::new(),
            codestream: Vec::new(),
            codestream_complete: false,
            flags: 0,
            frame_payload_len: 0,
            container: None,
            file_header: None,
            icc_profile: None,
            basic_info: None,
            embedded_profile: None,
            output_profile: None,
            pixel_format: None,
            frame_header: None,
            frame_toc_end: 0,
            frame_start: 0,
            is_last_completed: false,
            codestream_base_offset: 0,
            scanned_frames: Vec::new(),
            visible_index: 0,
            canvas: None,
            reference_slots: [None, None, None, None],
            pre_ct_slots: [None, None, None, None],
            lf_frame_slots: [None, None, None],
            aux_boxes: Vec::new(),
            aux_bytes_total: 0,
            aux_box_count: 0,
            lz77_window: Vec::new(),
            finished: false,
        }
    }

    pub fn reset(&mut self) {
        let options = self.options.clone();
        *self = Self::new(options);
    }

    pub fn close_input(&mut self) {
        self.codestream_complete = true;
    }

    #[must_use]
    pub fn basic_info(&self) -> Option<&JxlBasicInfo> {
        self.basic_info.as_ref()
    }

    #[must_use]
    pub fn embedded_color_profile(&self) -> Option<&JxlColorProfile> {
        self.embedded_profile.as_ref()
    }

    /// Profile of the pixels emitted by [`Self::emit_pixels`].
    ///
    /// Non-sRGB structured encodings and embedded ICC profiles are converted
    /// to sRGB on output, so this can differ from [`Self::embedded_color_profile`].
    #[must_use]
    pub fn output_color_profile(&self) -> Option<&JxlColorProfile> {
        self.output_profile.as_ref()
    }

    #[must_use]
    pub fn current_pixel_format(&self) -> Option<&JxlPixelFormat> {
        self.pixel_format.as_ref()
    }

    /// Sets the output pixel format; valid only after `BasicInfo`.
    ///
    /// # Errors
    /// Returns [`Error::ApiUsage`] before `BasicInfo` and
    /// [`Error::Unsupported`] for formats other than 8-bit interleaved colour
    /// output or when extra-channel output planes are requested.
    pub fn set_pixel_format(&mut self, pixel_format: JxlPixelFormat) -> Result<()> {
        let Some(basic) = self.basic_info.as_ref() else {
            return Err(Error::ApiUsage("cannot set pixel format before BasicInfo"));
        };
        if pixel_format.color_data_format != Some(JxlDataFormat::U8 { bit_depth: 8 }) {
            return Err(Error::Unsupported(
                "only 8-bit interleaved colour output is supported",
            ));
        }
        if pixel_format.extra_channel_format.len() > basic.extra_channels.len()
            || pixel_format
                .extra_channel_format
                .iter()
                .any(Option::is_some)
        {
            return Err(Error::Unsupported(
                "extra channel output planes are not supported",
            ));
        }
        self.pixel_format = Some(pixel_format);
        Ok(())
    }

    #[must_use]
    pub fn frame_header(&self) -> Option<JxlFrameHeader> {
        let fh = self.frame_header.as_ref()?;
        if !fh.is_visible() {
            return None;
        }
        let file_header = self.file_header.as_ref()?;
        let animation = &file_header.metadata.animation;
        let duration =
            animation.map(|anim| fh.duration_ms(anim.tps_numerator, anim.tps_denominator));
        let size = self.basic_info.as_ref().map_or(
            (
                file_header.size.width as usize,
                file_header.size.height as usize,
            ),
            |b| b.size,
        );
        Some(JxlFrameHeader {
            name: fh.name.clone(),
            duration,
            size,
        })
    }

    #[must_use]
    pub fn scanned_frames(&self) -> &[VisibleFrameInfo] {
        &self.scanned_frames
    }

    #[must_use]
    pub fn file_length(&self) -> Option<u64> {
        if self.finished || self.stage == Stage::Done {
            Some(self.codestream.len() as u64)
        } else {
            None
        }
    }

    #[must_use]
    pub fn aux_boxes(&self, box_type: JxlAuxBoxType) -> &[JxlAuxBox] {
        self.aux_boxes
            .iter()
            .find(|(t, _)| t.fourcc() == box_type.fourcc())
            .map_or(&[], |(_, boxes)| boxes.as_slice())
    }

    #[must_use]
    pub fn trailing_box(&self) -> Option<&JxlAuxBox> {
        None
    }

    /// Pulls all currently available input into the internal buffer.
    fn pull_input(&mut self, input: &mut dyn crate::api::JxlBitstreamInput) -> Result<usize> {
        let available = input.available_bytes().map_err(io_error)?;
        if available == 0 {
            self.flags |= FLAG_INPUT_EXHAUSTED;
            return Ok(0);
        }
        let combined = self
            .codestream
            .len()
            .checked_add(self.raw_pending.len())
            .unwrap_or(MAX_BUFFERED_BYTES);
        let want = available
            .min(MAX_BUFFERED_BYTES.saturating_sub(combined))
            .min(MAX_PULL_BYTES);
        if want == 0 {
            // Buffered codestream is at the cap; let decoding drain existing
            // frames before pulling more, instead of spinning or exceeding it.
            return Ok(0);
        }
        let start_len = self.raw_pending.len();
        self.raw_pending
            .try_reserve(want)
            .map_err(|_| Error::SizeOverflow)?;
        self.raw_pending.resize(start_len + want, 0);
        let mut bufs: [IoSliceMut<'_>; 1] = [IoSliceMut::new(&mut self.raw_pending[start_len..])];
        let read = input.read(&mut bufs).map_err(io_error)?;
        if read == 0 {
            // `available_bytes` on some readers (e.g. `Take<File>`) never
            // reports 0 at EOF because seek-to-end returns the take limit;
            // a zero read is the reliable exhaustion signal.
            self.flags |= FLAG_INPUT_EXHAUSTED;
        }
        self.raw_pending.truncate(start_len + read);
        Ok(read)
    }

    /// Moves container payloads into `codestream`, or the whole raw buffer
    /// for naked codestreams. Returns false when more bytes are needed to
    /// make progress.
    fn extract_codestream(&mut self) -> Result<bool> {
        if self.container.is_some() {
            // Container state is already established; never require the raw
            // buffer to start with the signature again after a prefix drain.
            self.extract_container_boxes()?;
            return Ok(true);
        }
        if self.raw_pending.len() < CONTAINER_SIGNATURE.len() {
            // May still become a container; wait for enough bytes unless
            // the prefix already rules it out.
            let is_prefix = CONTAINER_SIGNATURE.starts_with(&self.raw_pending[..]);
            if is_prefix && !self.at_codestream_end() {
                return Ok(false);
            }
            if self.raw_pending.is_empty() {
                return Ok(false);
            }
        }
        if self.raw_pending.starts_with(&CONTAINER_SIGNATURE) {
            self.extract_container_boxes()?;
            Ok(true)
        } else if self.raw_pending.starts_with(&[0xff, 0x0a])
            || !CONTAINER_SIGNATURE.starts_with(&self.raw_pending[..])
        {
            let raw = std::mem::take(&mut self.raw_pending);
            append_codestream(&mut self.codestream, &raw)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
    )]
    fn extract_container_boxes(&mut self) -> Result<()> {
        if self.container.is_none() {
            self.container = Some(ContainerState {
                pos: 0,
                signature_checked: false,
                eof_box: None,
            });
        }
        let state = self.container.as_mut().ok_or(Error::InvalidContainer)?;
        if !state.signature_checked {
            state.pos = CONTAINER_SIGNATURE.len();
            state.signature_checked = true;
        }
        // A zero-size box runs to EOF: every subsequent byte belongs to it,
        // regardless of input chunk boundaries.
        if state.eof_box.is_some() {
            let (box_type, mut carried, mut header_done) =
                state.eof_box.take().ok_or(Error::InvalidContainer)?;
            let raw = std::mem::take(&mut self.raw_pending);
            feed_eof_box_payload(
                &mut self.codestream,
                &self.options,
                box_type,
                &mut carried,
                &mut header_done,
                self.aux_bytes_total,
                &raw,
            )?;
            if self.codestream_complete || self.flags & FLAG_INPUT_EXHAUSTED != 0 {
                finish_eof_box(
                    &self.options,
                    &mut self.aux_boxes,
                    &mut self.aux_bytes_total,
                    &mut self.aux_box_count,
                    box_type,
                    carried,
                )?;
            } else {
                let state = self.container.as_mut().ok_or(Error::InvalidContainer)?;
                state.eof_box = Some((box_type, carried, header_done));
                state.pos = 0;
            }
            return Ok(());
        }
        loop {
            let remaining = self.raw_pending.len().saturating_sub(state.pos);
            if remaining < 8 {
                if self.codestream.len().saturating_add(self.raw_pending.len())
                    >= MAX_BUFFERED_BYTES
                {
                    return Err(Error::LimitExceeded("container box"));
                }
                if state.pos > 0 {
                    let consumed = state.pos.min(self.raw_pending.len());
                    self.raw_pending.drain(..consumed);
                    state.pos = 0;
                }
                if remaining > 0 && self.flags & FLAG_INPUT_EXHAUSTED != 0 {
                    // Partial box header at EOF: terminal truncation, not
                    // an endless wait for data that cannot arrive.
                    return Err(Error::OutOfBounds(1));
                }
                return Ok(());
            }
            let box_start = state.pos;
            let size32 = u32::from_be_bytes(
                self.raw_pending[box_start..box_start + 4]
                    .try_into()
                    .map_err(|_| Error::InvalidContainer)?,
            );
            let box_type: [u8; 4] = self.raw_pending[box_start + 4..box_start + 8]
                .try_into()
                .map_err(|_| Error::InvalidContainer)?;
            if size32 == 0 {
                // Box payload extends to EOF: open it and keep it open across pulls.
                let mut carried = Vec::new();
                let mut header_done = false;
                let chunk = &self.raw_pending[box_start + 8..];
                feed_eof_box_payload(
                    &mut self.codestream,
                    &self.options,
                    box_type,
                    &mut carried,
                    &mut header_done,
                    self.aux_bytes_total,
                    chunk,
                )?;
                self.raw_pending.clear();
                if self.codestream_complete || self.flags & FLAG_INPUT_EXHAUSTED != 0 {
                    // Buffer was cleared above; the container cursor must
                    // not point past it on the next extraction.
                    let state = self.container.as_mut().ok_or(Error::InvalidContainer)?;
                    state.pos = 0;
                    finish_eof_box(
                        &self.options,
                        &mut self.aux_boxes,
                        &mut self.aux_bytes_total,
                        &mut self.aux_box_count,
                        box_type,
                        carried,
                    )?;
                } else {
                    let state = self.container.as_mut().ok_or(Error::InvalidContainer)?;
                    state.eof_box = Some((box_type, carried, header_done));
                    state.pos = 0;
                }
                return Ok(());
            }
            let (header_len, payload_len) = if size32 == 1 {
                if remaining < 16 {
                    if self.flags & FLAG_INPUT_EXHAUSTED != 0 {
                        return Err(Error::OutOfBounds(1));
                    }
                    return Ok(());
                }
                let size64 = u64::from_be_bytes(
                    self.raw_pending[box_start + 8..box_start + 16]
                        .try_into()
                        .map_err(|_| Error::InvalidContainer)?,
                );
                if size64 < 16 {
                    return Err(Error::InvalidContainer);
                }
                (
                    16usize,
                    usize::try_from(size64 - 16).map_err(|_| Error::SizeOverflow)?,
                )
            } else {
                if size32 < 8 {
                    return Err(Error::InvalidContainer);
                }
                (8usize, (size32 - 8) as usize)
            };
            let total = header_len
                .checked_add(payload_len)
                .ok_or(Error::SizeOverflow)?;
            if remaining < total {
                if self.codestream.len().saturating_add(self.raw_pending.len())
                    >= MAX_BUFFERED_BYTES
                {
                    // Buffered at the cap with an incomplete box: pulling
                    // can never progress, so fail instead of spinning on
                    // NeedMoreInput forever.
                    return Err(Error::LimitExceeded("container box"));
                }
                if state.pos > 0 {
                    let consumed = state.pos.min(self.raw_pending.len());
                    self.raw_pending.drain(..consumed);
                    state.pos = 0;
                }
                if self.flags & FLAG_INPUT_EXHAUSTED != 0 {
                    return Err(Error::OutOfBounds(1));
                }
                return Ok(());
            }
            let payload_start = box_start + header_len;
            match &box_type {
                b"jxlc" => {
                    append_codestream(
                        &mut self.codestream,
                        &self.raw_pending[payload_start..payload_start + payload_len],
                    )?;
                }
                b"jxlp" => {
                    if payload_len < 4 {
                        return Err(Error::InvalidContainer);
                    }
                    append_codestream(
                        &mut self.codestream,
                        &self.raw_pending[payload_start + 4..payload_start + payload_len],
                    )?;
                }
                _ => {
                    if self
                        .options
                        .request_aux_boxes
                        .iter()
                        .any(|t| t.fourcc() == box_type)
                    {
                        let aux_type = match &box_type {
                            b"Exif" => JxlAuxBoxType::Exif,
                            b"xml " => JxlAuxBoxType::Xml,
                            b"jumb" => JxlAuxBoxType::Jumb,
                            other => JxlAuxBoxType::Other(*other),
                        };
                        if self.aux_bytes_total.saturating_add(payload_len) > MAX_AUX_BOX_BYTES
                            || self.aux_box_count >= MAX_AUX_BOXES
                        {
                            return Err(Error::LimitExceeded("aux box"));
                        }
                        push_aux_box(
                            &mut self.aux_boxes,
                            &mut self.aux_bytes_total,
                            &mut self.aux_box_count,
                            JxlAuxBox {
                                box_type: aux_type,
                                contents: self.raw_pending
                                    [payload_start..payload_start + payload_len]
                                    .to_vec(),
                            },
                        )?;
                    }
                }
            }
            state.pos = box_start + total;
            // Drop consumed prefix occasionally to bound memory.
            if state.pos > 1024 * 1024 {
                let consumed = state.pos;
                self.raw_pending.drain(..consumed);
                // Signature position accounting: after drain, box parsing
                // resumes at offset 0 (signature already consumed).
                state.pos = 0;
                state.signature_checked = true;
            }
        }
    }

    /// Advances decoding by one event, consuming input as needed.
    ///
    /// # Errors
    /// Returns parse errors for malformed or unsupported codestreams and
    /// propagates input-source errors.
    pub fn process(
        &mut self,
        input: &mut dyn crate::api::JxlBitstreamInput,
        mut buffers: Option<&mut [JxlOutputBuffer<'_>]>,
        _parallel_runner: Option<&mut (dyn crate::api::JxlParallelRunner + '_)>,
    ) -> Result<Event> {
        if self.stage == Stage::Done {
            return Ok(Event::Complete);
        }
        self.pull_input(input)?;
        let _ = self.extract_codestream()?;
        match self.stage {
            Stage::Start => {
                if self.codestream.len() < 2 {
                    if self.input_cannot_progress() {
                        return Err(Error::OutOfBounds(1));
                    }
                    return Ok(Event::NeedMoreInput {
                        size_hint: 2 - self.codestream.len(),
                    });
                }
                match self.parse_headers() {
                    Ok(()) => {
                        self.stage = Stage::BasicInfoEmitted;
                        Ok(Event::BasicInfo)
                    }
                    Err(Error::OutOfBounds(missing)) => {
                        if self.input_cannot_progress() {
                            Err(Error::OutOfBounds(missing))
                        } else {
                            Ok(Event::NeedMoreInput { size_hint: missing })
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            Stage::BasicInfoEmitted | Stage::FrameParsed => loop {
                // A preview whose header parsed before its payload arrived
                // must keep skipping on re-entry instead of being decoded.
                if self.flags & FLAG_SKIP_PENDING_PREVIEW != 0 {
                    let frame_end = self
                        .frame_toc_end
                        .checked_add(self.frame_payload_len)
                        .ok_or(Error::SizeOverflow)?;
                    if self.codestream.len() < frame_end {
                        if self.input_cannot_progress() {
                            return Err(Error::OutOfBounds(1));
                        }
                        return Ok(Event::NeedMoreInput {
                            size_hint: frame_end - self.codestream.len(),
                        });
                    }
                    self.frame_header = None;
                    self.flags &= !FLAG_SKIP_PENDING_PREVIEW;
                    self.flags |= FLAG_PARSED_FIRST_FRAME;
                    self.advance_past_frame(frame_end);
                    continue;
                }
                if self.frame_header.is_none() && self.stage == Stage::BasicInfoEmitted {
                    match self.parse_frame_header_and_toc() {
                        Ok(FrameParse::Frame) => {
                            let is_first_frame = self.flags & FLAG_PARSED_FIRST_FRAME == 0;
                            if is_first_frame && self.should_skip_preview() {
                                self.flags |= FLAG_SKIP_PENDING_PREVIEW;
                                continue;
                            }
                            self.flags |= FLAG_PARSED_FIRST_FRAME;
                            self.stage = Stage::FrameParsed;
                            if self
                                .frame_header
                                .as_ref()
                                .is_some_and(FrameHeader::is_visible)
                            {
                                return Ok(Event::FrameHeader);
                            }
                            // Non-visible frame: consume it now (it feeds
                            // reference/LF slots) without emitting an event.
                            match self.decode_current_frame(buffers.as_deref_mut())? {
                                Some(event) => return Ok(event),
                                None => continue,
                            }
                        }
                        Ok(FrameParse::EndOfStream) => {
                            self.stage = Stage::Done;
                            self.finished = true;
                            return Ok(Event::Complete);
                        }
                        Err(Error::OutOfBounds(missing)) => {
                            if self.input_cannot_progress() {
                                return Err(Error::OutOfBounds(missing));
                            }
                            return Ok(Event::NeedMoreInput { size_hint: missing });
                        }
                        Err(e) => return Err(e),
                    }
                }
                if let Some(event) = self.decode_current_frame(buffers.as_deref_mut())? {
                    return Ok(event);
                }
            },
            Stage::Done => Ok(Event::Complete),
        }
    }

    fn should_skip_preview(&self) -> bool {
        self.options.skip_preview
            && self
                .file_header
                .as_ref()
                .is_some_and(|fh| fh.metadata.preview.is_some())
    }

    /// Records `frame_end` as consumed and drops the drained codestream
    /// prefix so multi-frame streams do not retain every frame's bytes.
    fn advance_past_frame(&mut self, frame_end: usize) {
        self.frame_start = frame_end;
        if frame_end > MAX_PULL_BYTES {
            self.codestream_base_offset = self
                .codestream_base_offset
                .saturating_add(u64::try_from(frame_end).unwrap_or(u64::MAX));
            self.codestream.drain(..frame_end);
            self.frame_start = 0;
            self.frame_toc_end = 0;
        }
    }

    fn parse_headers(&mut self) -> Result<()> {
        let mut br = BitReader::new(&self.codestream);
        let file_header = FileHeader::read(&mut br)?;
        let metadata = &file_header.metadata;
        check_sample_limit(
            self.options.sample_limit,
            file_header.size,
            metadata.extra_channels.len(),
        )?;
        if let Some(preview) = metadata.preview {
            check_sample_limit(
                self.options.sample_limit,
                preview,
                metadata.extra_channels.len(),
            )?;
        }
        self.frame_start = br.total_bits_read().div_ceil(8);
        // ICC profile (if any) follows the file header at the next stage,
        // byte-aligned per the reference implementation's reader usage.
        let mut icc: Option<Vec<u8>> = None;
        if metadata.color_encoding.want_icc {
            br.jump_to_byte_boundary();
            icc = Some(color::read_icc_profile(&mut br, &mut self.lz77_window)?);
            self.frame_start = br.total_bits_read().div_ceil(8);
        }
        let (width, height) = (
            file_header.size.width as usize,
            file_header.size.height as usize,
        );
        let oriented_size =
            if self.options.adjust_orientation && metadata.orientation.is_transposing() {
                (height, width)
            } else {
                (width, height)
            };
        let extra_channels: Vec<JxlExtraChannel> = metadata
            .extra_channels
            .iter()
            .map(|ec| JxlExtraChannel {
                ec_type: ec.ec_type,
                alpha_associated: ec.alpha_associated,
            })
            .collect();
        self.basic_info = Some(JxlBasicInfo {
            size: oriented_size,
            bit_depth: if metadata.bit_depth.floating_point {
                JxlBitDepth::Float {
                    bits_per_sample: metadata.bit_depth.bits_per_sample,
                    exponent_bits_per_sample: metadata.bit_depth.exponent_bits,
                }
            } else {
                JxlBitDepth::Int {
                    bits_per_sample: metadata.bit_depth.bits_per_sample,
                }
            },
            orientation: metadata.orientation,
            extra_channels,
            animation: metadata.animation.map(|anim| JxlAnimation {
                tps_numerator: anim.tps_numerator,
                tps_denominator: anim.tps_denominator,
                num_loops: anim.num_loops,
                have_timecodes: anim.have_timecodes,
            }),
            uses_original_profile: !metadata.xyb_encoded,
            tone_mapping: ToneMapping {
                intensity_target: metadata.tone_mapping.intensity_target,
                min_nits: metadata.tone_mapping.min_nits,
                relative_to_max_display: metadata.tone_mapping.relative_to_max_display,
                linear_below: metadata.tone_mapping.linear_below,
            },
            preview_size: metadata
                .preview
                .map(|p| (p.width as usize, p.height as usize)),
        });
        self.embedded_profile = Some(match &icc {
            Some(bytes) => JxlColorProfile::Icc(bytes.clone()),
            None => JxlColorProfile::ColorEncoding(to_api_encoding(&metadata.color_encoding)),
        });
        // `emit_pixels` converts ICC and non-sRGB structured encodings to
        // sRGB; report the profile of those emitted pixels here.
        self.output_profile = if icc.is_some()
            || (metadata.color_encoding.color_space != ColorSpace::Gray
                && !is_srgb_encoding(&metadata.color_encoding))
        {
            Some(JxlColorProfile::ColorEncoding(JxlColorEncoding::srgb(
                false,
            )))
        } else {
            self.embedded_profile.clone()
        };
        self.icc_profile = icc;
        self.file_header = Some(file_header);
        Ok(())
    }

    fn parse_frame_header_and_toc(&mut self) -> Result<FrameParse> {
        if self.frame_start >= self.codestream.len() {
            if self.at_codestream_end() {
                return self
                    .is_last_completed
                    .then_some(FrameParse::EndOfStream)
                    .ok_or(Error::OutOfBounds(1));
            }
            return Err(Error::OutOfBounds(1));
        }
        let file_header = self
            .file_header
            .as_ref()
            .ok_or(Error::InvalidValue("file header not parsed"))?
            .clone();
        let mut br = BitReader::new(&self.codestream[self.frame_start..]);
        let header = FrameHeader::read(&mut br, &file_header.metadata, file_header.size)?;
        // Frame (crop) dimensions are an independent dimension source:
        // bound them by the same sample limit before any frame-sized
        // allocation happens downstream.
        check_sample_limit(
            self.options.sample_limit,
            Size {
                width: header.width,
                height: header.height,
            },
            file_header.metadata.extra_channels.len(),
        )?;
        let num_entries = header.num_toc_entries();
        let toc = Toc::read(&mut br, num_entries, &mut self.lz77_window)?;
        self.frame_payload_len =
            usize::try_from(toc.total_bytes()).map_err(|_| Error::SizeOverflow)?;
        let toc_end = self.frame_start + br.total_bits_read().div_ceil(8);
        self.frame_toc_end = toc_end;
        self.frame_header = Some(header);
        Ok(FrameParse::Frame)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
    )]
    /// Decodes the parsed frame. Returns `None` for internal frames that must
    /// be consumed before the next caller-visible event.
    fn decode_current_frame(
        &mut self,
        buffers: Option<&mut [JxlOutputBuffer<'_>]>,
    ) -> Result<Option<Event>> {
        let header = self
            .frame_header
            .take()
            .ok_or(Error::InvalidValue("frame header not parsed"))?;
        let file_header = self
            .file_header
            .clone()
            .ok_or(Error::InvalidValue("file header not parsed"))?;
        if self.options.render_spot_colors
            && file_header
                .metadata
                .extra_channels
                .iter()
                .any(|ec| ec.ec_type == ExtraChannel::SpotColor)
        {
            return Err(Error::Unsupported("spot colour rendering"));
        }
        let frame_offset = self.frame_start;
        let toc_end = self.frame_toc_end;

        // Locate TOC again to slice sections (cheap; frames are decoded
        // once). Re-reading keeps the state machine simple.
        let toc = {
            let mut br = BitReader::new(&self.codestream[self.frame_start..]);
            let _ = FrameHeader::read(&mut br, &file_header.metadata, file_header.size)?;
            let num_entries = header.num_toc_entries();
            // Permutation entropy decode consumes a fresh LZ77 window;
            // decoding again must not disturb the main window state.
            let mut window: Vec<u32> = Vec::new();
            Toc::read(&mut br, num_entries, &mut window)?
        };
        let payload_start = toc_end;
        let payload_len = usize::try_from(toc.total_bytes()).map_err(|_| Error::SizeOverflow)?;
        let frame_end = payload_start
            .checked_add(payload_len)
            .ok_or(Error::SizeOverflow)?;
        if self.codestream.len() < frame_end {
            if self.input_cannot_progress() {
                return Err(Error::OutOfBounds(1));
            }
            self.frame_header = Some(header);
            return Ok(Some(Event::NeedMoreInput {
                size_hint: frame_end - self.codestream.len(),
            }));
        }
        let is_visible = header.is_visible();
        let has_more = !header.is_last;

        if self.options.scan_frames_only {
            if is_visible {
                self.record_scanned(&header, frame_offset);
            }
            self.advance_past_frame(frame_end);
            self.stage = Stage::BasicInfoEmitted;
            if header.is_last {
                self.is_last_completed = true;
            }
            if !is_visible {
                return Ok(None);
            }
            return Ok(Some(Event::FrameComplete {
                has_more_frames: if !has_more && self.at_codestream_end() {
                    false
                } else {
                    has_more
                },
            }));
        }

        let payload_owned: Vec<u8> = self.codestream[payload_start..frame_end].to_vec();
        let sections = section_slices(&toc, &header, &payload_owned)?;

        // LF frames feed later frames; decode and stash.
        if header.frame_type == FrameType::Lf {
            let coded = self.decode_coded_frame(&header, &file_header, &sections)?;
            let level = header.lf_level.saturating_sub(1) as usize;
            if level < 3 {
                self.lf_frame_slots[level] = Some(coded);
            }
            self.advance_past_frame(frame_end);
            self.stage = Stage::BasicInfoEmitted;
            return Ok(None);
        }
        if header.frame_type == FrameType::ReferenceOnly {
            let coded = self.decode_coded_frame(&header, &file_header, &sections)?;
            if header.can_be_referenced() && (header.save_as_reference as usize) < 4 {
                let slot = header.save_as_reference as usize;
                if header.save_before_ct {
                    self.pre_ct_slots[slot] = Some(clone_coded(&coded));
                    self.reference_slots[slot] = None;
                } else {
                    // Post-CT reference: render the frame onto a canvas
                    // without touching the visible canvas or emitting pixels.
                    let mut target = self
                        .canvas
                        .as_ref()
                        .map_or_else(|| Self::blank_canvas(&coded, &file_header), clone_canvas);
                    self.render_canvas_into(&coded, &header, &file_header, &mut target)?;
                    self.reference_slots[slot] = Some(target);
                    self.pre_ct_slots[slot] = None;
                }
            }
            self.advance_past_frame(frame_end);
            self.stage = Stage::BasicInfoEmitted;
            return Ok(None);
        }

        let coded = self.decode_coded_frame(&header, &file_header, &sections)?;
        if is_visible {
            self.record_scanned(&header, frame_offset);
            self.render_and_emit(&coded, &header, &file_header, buffers)?;
        } else {
            // Hidden regular frame (duration 0, not last): still apply it to
            // the canvas, but emit neither pixels nor a completion event.
            self.render_canvas(&coded, &header, &file_header)?;
        }
        if header.can_be_referenced() && (header.save_as_reference as usize) < 4 {
            let slot = header.save_as_reference as usize;
            if header.save_before_ct {
                self.pre_ct_slots[slot] = Some(clone_coded(&coded));
                self.reference_slots[slot] = None;
            } else if let Some(canvas) = &self.canvas {
                self.reference_slots[slot] = Some(clone_canvas(canvas));
                self.pre_ct_slots[slot] = None;
            }
        }
        self.advance_past_frame(frame_end);
        self.stage = Stage::BasicInfoEmitted;
        if header.is_last {
            self.is_last_completed = true;
        }
        Ok(if is_visible {
            Some(Event::FrameComplete {
                has_more_frames: has_more,
            })
        } else {
            None
        })
    }

    /// True when no future `process` call can make progress: the input is
    /// exhausted, or the retained buffers sit at the hard cap with a parse
    /// step still needing bytes that can never be pulled.
    fn input_cannot_progress(&self) -> bool {
        self.at_codestream_end()
            || self.codestream.len().saturating_add(self.raw_pending.len()) >= MAX_BUFFERED_BYTES
    }

    fn at_codestream_end(&self) -> bool {
        if self.codestream_complete {
            return true;
        }
        // Chunked pulls leave `raw_pending` empty between chunks, so only
        // an actually-exhausted input (a pull that saw zero available
        // bytes) may be treated as end-of-stream here.
        self.flags & FLAG_INPUT_EXHAUSTED != 0 && self.raw_pending.is_empty()
    }

    fn record_scanned(&mut self, header: &FrameHeader, offset: usize) {
        let Some(file_header) = self.file_header.as_ref() else {
            return;
        };
        let duration_ms = match &file_header.metadata.animation {
            Some(anim) => header.duration_ms(anim.tps_numerator, anim.tps_denominator),
            None => 0.0,
        };
        let info = VisibleFrameInfo {
            index: self.visible_index,
            duration_ms,
            duration_ticks: header.duration,
            file_offset: self
                .codestream_base_offset
                .saturating_add(u64::try_from(offset).unwrap_or(u64::MAX)),
            is_last: header.is_last,
            is_keyframe: true,
            name: header.name.clone(),
        };
        self.visible_index += 1;
        self.scanned_frames.push(info);
    }

    fn decode_coded_frame(
        &mut self,
        header: &FrameHeader,
        file_header: &FileHeader,
        sections: &[crate::frame::SectionData<'_>],
    ) -> Result<CodedFrame> {
        let sample_limit = self.options.sample_limit.unwrap_or(usize::MAX);
        match header.encoding {
            Encoding::Modular => decode_modular_frame(
                header,
                file_header,
                sections,
                sample_limit,
                &mut self.lz77_window,
            ),
            Encoding::VarDct => decode_vardct_frame(
                header,
                file_header,
                sections,
                sample_limit,
                &mut self.lz77_window,
            ),
        }
    }

    fn blank_canvas(coded: &CodedFrame, file_header: &FileHeader) -> Canvas {
        let image_w = file_header.size.width as usize;
        let image_h = file_header.size.height as usize;
        Canvas {
            color: vec![vec![0.0f32; image_w * image_h]; if coded.gray { 1 } else { 3 }],
            dims: (image_w, image_h),
            gray: coded.gray,
            extra: vec![vec![0.0f32; image_w * image_h]; coded.extra.len()],
        }
    }

    fn ensure_canvas(&mut self, coded: &CodedFrame, file_header: &FileHeader) {
        if self.canvas.is_none() {
            self.canvas = Some(Self::blank_canvas(coded, file_header));
        }
    }

    /// Applies a frame to the visible canvas without emitting pixels.
    fn render_canvas(
        &mut self,
        coded: &CodedFrame,
        header: &FrameHeader,
        file_header: &FileHeader,
    ) -> Result<()> {
        self.ensure_canvas(coded, file_header);
        let mut canvas = self
            .canvas
            .take()
            .ok_or(Error::InvalidValue("canvas missing"))?;
        let result = self.render_canvas_into(coded, header, file_header, &mut canvas);
        self.canvas = Some(canvas);
        result
    }

    /// Applies a frame to the visible canvas and emits its pixels.
    fn render_and_emit(
        &mut self,
        coded: &CodedFrame,
        header: &FrameHeader,
        file_header: &FileHeader,
        buffers: Option<&mut [JxlOutputBuffer<'_>]>,
    ) -> Result<()> {
        self.render_canvas(coded, header, file_header)?;
        if let Some(buffers) = buffers {
            self.emit_pixels(buffers, file_header)?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
    )]
    fn render_canvas_into(
        &mut self,
        coded: &CodedFrame,
        header: &FrameHeader,
        file_header: &FileHeader,
        canvas: &mut Canvas,
    ) -> Result<()> {
        // 1. Chroma upsampling for JPEG-subsampled channels.
        let mut color = coded.color.clone();
        let mut dims = coded.color_dims.clone();
        if !coded.gray || color.len() >= 3 {
            for c in 0..3.min(color.len()) {
                if header.hshift(c) != 0 {
                    let (w, h) = dims[c];
                    color[c] = color::h_chroma_upsample(&color[c], w, h);
                    dims[c].0 *= 2;
                }
                if header.vshift(c) != 0 {
                    let (w, h) = dims[c];
                    color[c] = color::v_chroma_upsample(&color[c], w, h);
                    dims[c].1 *= 2;
                }
            }
        }
        // 2. Gaborish.
        if header.restoration.gab && (!coded.gray || color.len() >= 3) {
            for c in 0..3.min(color.len()) {
                let rf = &header.restoration;
                let (w1, w2) = match c {
                    0 => (rf.gab_x_weight1, rf.gab_x_weight2),
                    1 => (rf.gab_y_weight1, rf.gab_y_weight2),
                    _ => (rf.gab_b_weight1, rf.gab_b_weight2),
                };
                let (w, h) = dims[c];
                color[c] = color::gaborish_channel(&color[c], w, h, w1, w2);
            }
        }
        // 3. EPF.
        let rf = &header.restoration;
        if rf.epf_iters > 0 && (!coded.gray || color.len() >= 3) {
            let sigma = if header.encoding == Encoding::VarDct {
                coded.epf_sigma.clone()
            } else {
                Some(color::EpfSigma::for_modular(header))
            };
            if let Some(sigma) = sigma {
                let (w, h) = dims[0];
                let mut chans: [Vec<f32>; 3] =
                    [color[0].clone(), color[1].clone(), color[2].clone()];
                if rf.epf_iters >= 3 {
                    color::epf_pass(
                        &mut chans,
                        w,
                        h,
                        0,
                        rf.epf_pass0_sigma_scale,
                        rf.epf_border_sad_mul,
                        rf.epf_channel_scale,
                        &sigma,
                    );
                }
                if rf.epf_iters >= 1 {
                    color::epf_pass(
                        &mut chans,
                        w,
                        h,
                        1,
                        1.0,
                        rf.epf_border_sad_mul,
                        rf.epf_channel_scale,
                        &sigma,
                    );
                }
                if rf.epf_iters >= 2 {
                    color::epf_pass(
                        &mut chans,
                        w,
                        h,
                        2,
                        rf.epf_pass2_sigma_scale,
                        rf.epf_border_sad_mul,
                        rf.epf_channel_scale,
                        &sigma,
                    );
                }
                color[0].clone_from(&chans[0]);
                color[1].clone_from(&chans[1]);
                color[2].clone_from(&chans[2]);
            }
        }
        // 4. Upsampling (colour and extra channels).
        let mut extra = coded.extra.clone();
        let mut extra_dims = coded.extra_dims.clone();
        let up = header.upsampling as usize;
        if up > 1 {
            for c in 0..color.len() {
                let (w, h) = dims[c];
                let weights = match up {
                    2 => &file_header.transform_data.weights2[..],
                    4 => &file_header.transform_data.weights4[..],
                    _ => &file_header.transform_data.weights8[..],
                };
                color[c] = color::upsample_channel(&color[c], w, h, up, weights);
                dims[c] = (dims[c].0 * up, dims[c].1 * up);
            }
        }
        for (i, ec_up) in header.ec_upsampling.iter().enumerate() {
            if *ec_up > 1 && i < extra.len() {
                let (w, h) = extra_dims[i];
                let weights = match ec_up {
                    2 => &file_header.transform_data.weights2[..],
                    4 => &file_header.transform_data.weights4[..],
                    _ => &file_header.transform_data.weights8[..],
                };
                extra[i] = color::upsample_channel(&extra[i], w, h, *ec_up as usize, weights);
                extra_dims[i] = (
                    extra_dims[i].0 * *ec_up as usize,
                    extra_dims[i].1 * *ec_up as usize,
                );
            }
        }
        // 5. Colour conversion to encoded space.
        let metadata = &file_header.metadata;
        let mut encoded_color: Vec<Vec<f32>> = Vec::new();
        if metadata.xyb_encoded {
            let params = color::xyb_params(file_header, metadata.tone_mapping.intensity_target)?;
            let enc = &metadata.color_encoding;
            if coded.gray {
                let (w, h) = if color.len() >= 3 { dims[1] } else { dims[0] };
                let mut out = vec![0.0f32; w * h];
                if color.len() >= 3 {
                    // VarDCT grayscale still carries three XYB planes [X, Y, B].
                    let expected = w
                        .checked_mul(h)
                        .ok_or(Error::InvalidValue("XYB grayscale plane overflow"))?;
                    if color[0].len() < expected
                        || color[1].len() < expected
                        || color[2].len() < expected
                    {
                        return Err(Error::InvalidValue(
                            "XYB grayscale planes have mismatched dimensions",
                        ));
                    }
                    for i in 0..expected {
                        let v = color::xyb_to_encoded(
                            &params,
                            enc,
                            color[0][i],
                            color[1][i],
                            color[2][i],
                        );
                        out[i] = v[0];
                    }
                } else {
                    for i in 0..w * h {
                        let v = color::xyb_to_encoded(&params, enc, 0.0, color[0][i], 0.0);
                        out[i] = v[0];
                    }
                }
                encoded_color.push(out);
            } else {
                if color.len() < 3 {
                    return Err(Error::InvalidValue(
                        "XYB colour conversion requires three colour channels",
                    ));
                }
                let mut outs: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for c in 0..3 {
                    outs[c] = vec![0.0f32; color[c].len()];
                }
                for i in 0..color[0].len() {
                    let v =
                        color::xyb_to_encoded(&params, enc, color[0][i], color[1][i], color[2][i]);
                    outs[0][i] = v[0];
                    outs[1][i] = v[1];
                    outs[2][i] = v[2];
                }
                encoded_color = outs.to_vec();
            }
        } else if header.do_ycbcr {
            if coded.gray || color.len() < 3 {
                return Err(Error::InvalidValue(
                    "YCbCr colour conversion requires three colour channels",
                ));
            }
            // VarDCT YCbCr: channels are [Cb, Y, Cr].
            let y = &color[1];
            let cb = &color[0];
            let cr = &color[2];
            let mut r = vec![0.0f32; y.len()];
            let mut g = vec![0.0f32; y.len()];
            let mut b = vec![0.0f32; y.len()];
            for i in 0..y.len() {
                let yv = y[i] + 128.0 / 255.0;
                r[i] = yv + 1.402 * cr[i];
                g[i] = yv - 0.299 * 1.402 / 0.587 * cr[i] - 0.114 * 1.772 / 0.587 * cb[i];
                b[i] = yv + 1.772 * cb[i];
            }
            encoded_color = vec![r, g, b];
        } else {
            encoded_color.clone_from(&color);
        }
        // 6. Blend onto the target canvas.
        blend_frame(
            canvas,
            &self.reference_slots,
            &self.pre_ct_slots,
            &encoded_color,
            &dims,
            &extra,
            &extra_dims,
            header,
            file_header,
            coded.gray,
        )
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
    )]
    fn emit_pixels(
        &mut self,
        buffers: &mut [JxlOutputBuffer<'_>],
        file_header: &FileHeader,
    ) -> Result<()> {
        let format = self.pixel_format.clone();
        let Some(format) = format else {
            return Ok(());
        };
        let canvas = self
            .canvas
            .as_ref()
            .ok_or(Error::InvalidValue("canvas missing"))?;
        let metadata = &file_header.metadata;
        let icc_data = self.icc_profile.clone();
        // Prepare output conversion.
        let mut icc_matrix: Option<color::IccMatrix> = None;
        if let Some(bytes) = &icc_data {
            icc_matrix = Some(color::parse_icc_matrix(bytes)?);
        }
        let to_srgb = if icc_matrix.is_some()
            || is_srgb_encoding(&metadata.color_encoding)
            || metadata.color_encoding.color_space == ColorSpace::Gray
        {
            None
        } else {
            Some(color::linear_to_srgb_matrix(&metadata.color_encoding)?)
        };
        let (out_w, out_h) = self
            .basic_info
            .as_ref()
            .ok_or(Error::InvalidValue("basic info missing"))?
            .size;
        let orientation = metadata.orientation;
        let coded_w = canvas.dims.0;
        let adjust = self.options.adjust_orientation;
        let alpha_idx = metadata
            .extra_channels
            .iter()
            .position(|ec| ec.ec_type == ExtraChannel::Alpha);
        let black_idx = metadata
            .extra_channels
            .iter()
            .position(|ec| ec.ec_type == ExtraChannel::Black);
        let buffer = buffers
            .first_mut()
            .ok_or(Error::ApiUsage("no output buffer provided"))?;
        let num_rows = buffer.num_rows();
        let bytes_per_row = buffer.bytes_per_row();
        let stride = buffer.byte_stride();
        let buf = buffer.buf();
        let spp_check = format.color_type.samples_per_pixel();
        let row_bytes = out_w
            .checked_mul(spp_check)
            .ok_or(Error::ApiUsage("output buffer dimensions overflow"))?;
        if num_rows < out_h || bytes_per_row < row_bytes {
            return Err(Error::ApiUsage("output buffer too small"));
        }
        // The caller-supplied slice must actually cover every row at the
        // declared stride; otherwise the pixel writes below would panic.
        let needed_bytes = if out_h == 0 {
            0
        } else {
            (out_h - 1)
                .checked_mul(stride)
                .and_then(|last| last.checked_add(row_bytes))
                .ok_or(Error::ApiUsage("output buffer dimensions overflow"))?
        };
        if buf.len() < needed_bytes {
            return Err(Error::ApiUsage("output buffer too small"));
        }
        let spp = format.color_type.samples_per_pixel();
        for oy in 0..out_h {
            for ox in 0..out_w {
                let (cx, cy) = if adjust {
                    display_to_coded(orientation, ox, oy, out_w, out_h)
                } else {
                    (ox, oy)
                };
                if cx >= coded_w || cy >= canvas.dims.1 {
                    continue;
                }
                let idx = cy * coded_w + cx;
                let mut rgba = [0.0f32; 4];
                if canvas.gray {
                    let g = canvas.color[0][idx];
                    rgba = [g, g, g, 1.0];
                } else {
                    rgba[0] = canvas.color[0][idx];
                    rgba[1] = canvas.color[1][idx];
                    rgba[2] = canvas.color[2][idx];
                }
                if let Some(ai) = alpha_idx {
                    rgba[3] = canvas.extra[ai][idx];
                } else {
                    rgba[3] = 1.0;
                }
                // Alpha association adjustment.
                if matches!(self.options.alpha_mode, AlphaMode::Unpremultiplied) {
                    if let Some(ai) = alpha_idx {
                        let assoc = metadata.extra_channels[ai].alpha_associated;
                        if assoc && rgba[3] > 0.0 {
                            for c in 0..3 {
                                rgba[c] = (rgba[c] / rgba[3]).clamp(0.0, 1.0);
                            }
                        }
                    }
                } else if matches!(self.options.alpha_mode, AlphaMode::Premultiplied)
                    && let Some(ai) = alpha_idx
                    && !metadata.extra_channels[ai].alpha_associated
                {
                    for c in 0..3 {
                        rgba[c] *= rgba[3];
                    }
                }
                // Convert to sRGB output if needed.
                let out_vals: [f32; 4];
                if metadata.xyb_encoded {
                    // Canvas is in encoded space of the original profile
                    // (or linear profile space for ICC/XYB). Convert:
                    if let Some(icc) = &icc_matrix {
                        let lin = color::icc_linear_to_srgb(icc, [rgba[0], rgba[1], rgba[2]]);
                        out_vals = [
                            color::linear_to_srgb(lin[0]),
                            color::linear_to_srgb(lin[1]),
                            color::linear_to_srgb(lin[2]),
                            rgba[3],
                        ];
                    } else if metadata.color_encoding.color_space == ColorSpace::Xyb {
                        // `xyb_to_encoded` already returned linear samples
                        // for explicit XYB encodings; applying the (default
                        // sRGB) transfer function again would double-linearize.
                        out_vals = [
                            color::linear_to_srgb(rgba[0]),
                            color::linear_to_srgb(rgba[1]),
                            color::linear_to_srgb(rgba[2]),
                            rgba[3],
                        ];
                    } else if is_srgb_encoding(&metadata.color_encoding)
                        || metadata.color_encoding.color_space == ColorSpace::Gray
                    {
                        out_vals = rgba;
                    } else {
                        // encoded in original primaries/TF -> linear -> sRGB
                        let enc = &metadata.color_encoding;
                        let lin = [
                            color::tf_to_linear(enc, rgba[0]),
                            color::tf_to_linear(enc, rgba[1]),
                            color::tf_to_linear(enc, rgba[2]),
                        ];
                        match to_srgb {
                            Some(m) => {
                                let v = color::apply_mat(
                                    &m,
                                    &[f64::from(lin[0]), f64::from(lin[1]), f64::from(lin[2])],
                                );
                                out_vals = [
                                    color::linear_to_srgb(v[0] as f32),
                                    color::linear_to_srgb(v[1] as f32),
                                    color::linear_to_srgb(v[2] as f32),
                                    rgba[3],
                                ];
                            }
                            None => {
                                out_vals = [
                                    color::linear_to_srgb(lin[0]),
                                    color::linear_to_srgb(lin[1]),
                                    color::linear_to_srgb(lin[2]),
                                    rgba[3],
                                ];
                            }
                        }
                    }
                } else if let Some(icc) = &icc_matrix {
                    let lin = color::icc_encoded_to_linear_srgb(icc, [rgba[0], rgba[1], rgba[2]]);
                    out_vals = [
                        color::linear_to_srgb(lin[0]),
                        color::linear_to_srgb(lin[1]),
                        color::linear_to_srgb(lin[2]),
                        rgba[3],
                    ];
                } else if canvas.gray || is_srgb_encoding(&metadata.color_encoding) {
                    out_vals = rgba;
                } else {
                    let enc = &metadata.color_encoding;
                    let lin = [
                        color::tf_to_linear(enc, rgba[0]),
                        color::tf_to_linear(enc, rgba[1]),
                        color::tf_to_linear(enc, rgba[2]),
                    ];
                    match to_srgb {
                        Some(m) => {
                            let v = color::apply_mat(
                                &m,
                                &[f64::from(lin[0]), f64::from(lin[1]), f64::from(lin[2])],
                            );
                            out_vals = [
                                color::linear_to_srgb(v[0] as f32),
                                color::linear_to_srgb(v[1] as f32),
                                color::linear_to_srgb(v[2] as f32),
                                rgba[3],
                            ];
                        }
                        None => {
                            out_vals = [
                                color::linear_to_srgb(lin[0]),
                                color::linear_to_srgb(lin[1]),
                                color::linear_to_srgb(lin[2]),
                                rgba[3],
                            ];
                        }
                    }
                }
                let row_start = oy * stride;
                let px = &mut buf[row_start + ox * spp..row_start + ox * spp + spp];
                let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                match format.color_type {
                    JxlColorType::Grayscale => px[0] = to_u8(out_vals[0]),
                    JxlColorType::GrayscaleAlpha => {
                        px[0] = to_u8(out_vals[0]);
                        px[1] = to_u8(out_vals[3]);
                    }
                    JxlColorType::Rgb => {
                        px[0] = to_u8(out_vals[0]);
                        px[1] = to_u8(out_vals[1]);
                        px[2] = to_u8(out_vals[2]);
                    }
                    JxlColorType::Bgr => {
                        px[0] = to_u8(out_vals[2]);
                        px[1] = to_u8(out_vals[1]);
                        px[2] = to_u8(out_vals[0]);
                    }
                    JxlColorType::Rgba => {
                        px[0] = to_u8(out_vals[0]);
                        px[1] = to_u8(out_vals[1]);
                        px[2] = to_u8(out_vals[2]);
                        px[3] = to_u8(out_vals[3]);
                    }
                    JxlColorType::Bgra => {
                        px[0] = to_u8(out_vals[2]);
                        px[1] = to_u8(out_vals[1]);
                        px[2] = to_u8(out_vals[0]);
                        px[3] = to_u8(out_vals[3]);
                    }
                    JxlColorType::Cmyk => {
                        px[0] = to_u8(1.0 - out_vals[0]);
                        px[1] = to_u8(1.0 - out_vals[1]);
                        px[2] = to_u8(1.0 - out_vals[2]);
                        // K is the Black extra channel, never inverse alpha.
                        px[3] = match black_idx {
                            Some(bi) if bi < canvas.extra.len() => to_u8(canvas.extra[bi][idx]),
                            _ => 0,
                        };
                    }
                }
            }
        }
        Ok(())
    }
}

enum FrameParse {
    Frame,
    EndOfStream,
}

/// Appends codestream bytes while enforcing [`MAX_BUFFERED_BYTES`] on the
/// retained codestream, not just on one pull.
fn append_codestream(codestream: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    let new_len = codestream
        .len()
        .checked_add(bytes.len())
        .ok_or(Error::SizeOverflow)?;
    if new_len > MAX_BUFFERED_BYTES {
        return Err(Error::LimitExceeded("buffered codestream"));
    }
    codestream
        .try_reserve_exact(bytes.len())
        .map_err(|_| Error::SizeOverflow)?;
    codestream.extend_from_slice(bytes);
    Ok(())
}

/// Feeds payload bytes of a size-0 (to-EOF) box, carrying partial state
/// such as the `jxlp` index across pulls.
fn feed_eof_box_payload(
    codestream: &mut Vec<u8>,
    options: &JxlDecoderOptions,
    box_type: [u8; 4],
    carried: &mut Vec<u8>,
    header_done: &mut bool,
    aux_bytes_total: usize,
    chunk: &[u8],
) -> Result<()> {
    match &box_type {
        b"jxlc" => {
            append_codestream(codestream, carried)?;
            carried.clear();
            append_codestream(codestream, chunk)?;
        }
        b"jxlp" => {
            // The 4-byte sequence header is stripped exactly once; later
            // chunks are pure codestream payload even when `carried` was
            // cleared after the header completed.
            let mut consumed = 0;
            if !*header_done {
                let take = (4 - carried.len()).min(chunk.len());
                carried
                    .try_reserve_exact(take)
                    .map_err(|_| Error::SizeOverflow)?;
                carried.extend_from_slice(&chunk[..take]);
                consumed = take;
                if carried.len() == 4 {
                    *header_done = true;
                    carried.clear();
                }
            }
            if *header_done {
                append_codestream(codestream, &chunk[consumed..])?;
            }
        }
        _ => {
            if options
                .request_aux_boxes
                .iter()
                .any(|t| t.fourcc() == box_type)
            {
                let new_len = carried
                    .len()
                    .checked_add(chunk.len())
                    .ok_or(Error::SizeOverflow)?;
                if aux_bytes_total.saturating_add(new_len) > MAX_AUX_BOX_BYTES {
                    return Err(Error::LimitExceeded("aux box"));
                }
                carried
                    .try_reserve_exact(chunk.len())
                    .map_err(|_| Error::SizeOverflow)?;
                carried.extend_from_slice(chunk);
            }
        }
    }
    Ok(())
}

/// Cumulative ceiling for retained auxiliary boxes across all types.
const MAX_AUX_BOX_BYTES: usize = 64 * 1024 * 1024;
const MAX_AUX_BOXES: usize = 10_000;

fn push_aux_box(
    aux_boxes: &mut Vec<(JxlAuxBoxType, Vec<JxlAuxBox>)>,
    total_bytes: &mut usize,
    box_count: &mut usize,
    bx: JxlAuxBox,
) -> Result<()> {
    if *box_count >= MAX_AUX_BOXES {
        return Err(Error::LimitExceeded("aux boxes"));
    }
    if total_bytes.saturating_add(bx.contents.len()) > MAX_AUX_BOX_BYTES {
        return Err(Error::LimitExceeded("aux boxes"));
    }
    *total_bytes = total_bytes.saturating_add(bx.contents.len());
    *box_count += 1;
    if let Some((_, boxes)) = aux_boxes
        .iter_mut()
        .find(|(t, _)| t.fourcc() == bx.box_type.fourcc())
    {
        boxes.push(bx);
    } else {
        aux_boxes.push((bx.box_type, vec![bx]));
    }
    Ok(())
}

fn finish_eof_box(
    options: &JxlDecoderOptions,
    aux_boxes: &mut Vec<(JxlAuxBoxType, Vec<JxlAuxBox>)>,
    total_bytes: &mut usize,
    box_count: &mut usize,
    box_type: [u8; 4],
    carried: Vec<u8>,
) -> Result<()> {
    if options
        .request_aux_boxes
        .iter()
        .any(|t| t.fourcc() == box_type)
    {
        let aux_type = match &box_type {
            b"Exif" => JxlAuxBoxType::Exif,
            b"xml " => JxlAuxBoxType::Xml,
            b"jumb" => JxlAuxBoxType::Jumb,
            other => JxlAuxBoxType::Other(*other),
        };
        push_aux_box(
            aux_boxes,
            total_bytes,
            box_count,
            JxlAuxBox {
                box_type: aux_type,
                contents: carried,
            },
        )?;
    }
    Ok(())
}
#[allow(
    clippy::needless_pass_by_value,
    reason = "owned io::Error is consumed to build the crate error at the API boundary"
)]
fn io_error(e: io::Error) -> Error {
    Error::Io(e.to_string())
}

fn clone_coded(c: &CodedFrame) -> CodedFrame {
    CodedFrame {
        color: c.color.clone(),
        color_dims: c.color_dims.clone(),
        extra: c.extra.clone(),
        extra_dims: c.extra_dims.clone(),
        gray: c.gray,
        epf_sigma: c.epf_sigma.clone(),
    }
}

fn clone_canvas(c: &Canvas) -> Canvas {
    Canvas {
        color: c.color.clone(),
        dims: c.dims,
        gray: c.gray,
        extra: c.extra.clone(),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
pub(crate) fn to_api_encoding(enc: &ColorEncoding) -> JxlColorEncoding {
    JxlColorEncoding {
        color_space: match enc.color_space {
            ColorSpace::Rgb => JxlColorSpace::Rgb,
            ColorSpace::Gray => JxlColorSpace::Gray,
            ColorSpace::Xyb => JxlColorSpace::Xyb,
        },
        white_point: match enc.white_point {
            WhitePoint::D65 => JxlWhitePoint::D65,
            WhitePoint::Custom => JxlWhitePoint::Custom,
            WhitePoint::E => JxlWhitePoint::E,
            WhitePoint::Dci => JxlWhitePoint::DCI,
        },
        custom_white_point: if enc.white_point == WhitePoint::Custom {
            Some(xy_f32(enc.white_xy))
        } else {
            None
        },
        primaries: match enc.primaries {
            Primaries::Srgb => JxlPrimaries::SRGB,
            Primaries::Custom => JxlPrimaries::Custom,
            Primaries::Bt2100 => JxlPrimaries::BT2100,
            Primaries::P3 => JxlPrimaries::P3,
        },
        custom_primaries: if enc.primaries == Primaries::Custom {
            Some([
                xy_f32(enc.custom_primaries[0]),
                xy_f32(enc.custom_primaries[1]),
                xy_f32(enc.custom_primaries[2]),
            ])
        } else {
            None
        },
        transfer_function: match enc.transfer_function {
            TransferFunction::Bt709 => JxlTransferFunction::BT709,
            TransferFunction::UnknownTf => JxlTransferFunction::Unknown,
            TransferFunction::Linear => JxlTransferFunction::Linear,
            TransferFunction::Srgb => JxlTransferFunction::SRGB,
            TransferFunction::Pq => JxlTransferFunction::PQ,
            TransferFunction::Dci => JxlTransferFunction::DCI,
            TransferFunction::Hlg => JxlTransferFunction::HLG,
        },
        rendering_intent: match enc.rendering_intent {
            RenderingIntent::Perceptual => JxlRenderingIntent::Perceptual,
            RenderingIntent::Relative => JxlRenderingIntent::Relative,
            RenderingIntent::Saturation => JxlRenderingIntent::Saturation,
            RenderingIntent::Absolute => JxlRenderingIntent::Absolute,
        },
        have_gamma: enc.have_gamma,
        gamma: if enc.have_gamma {
            enc.gamma as f32 * 1e-7
        } else {
            0.0
        },
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
fn xy_f32(v: (i32, i32)) -> (f32, f32) {
    (v.0 as f32 / 1_000_000.0, v.1 as f32 / 1_000_000.0)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
pub(crate) fn is_srgb_encoding(enc: &ColorEncoding) -> bool {
    // `have_gamma` overrides `transfer_function` (which stays at its default
    // `Srgb`), so an explicit power curve must take the conversion path.
    !enc.have_gamma
        && enc.white_point == WhitePoint::D65
        && enc.transfer_function == TransferFunction::Srgb
        && (enc.color_space == ColorSpace::Gray
            || (enc.color_space == ColorSpace::Rgb && enc.primaries == Primaries::Srgb))
}

fn display_to_coded(
    orientation: Orientation,
    ox: usize,
    oy: usize,
    out_w: usize,
    out_h: usize,
) -> (usize, usize) {
    // Inverse of the orientation display mapping: display pixel (ox,oy)
    // in oriented coordinates maps back to coded coordinates.
    let (cw, ch) = if orientation.is_transposing() {
        (out_h, out_w)
    } else {
        (out_w, out_h)
    };
    match orientation {
        Orientation::Identity => (ox, oy),
        Orientation::FlipHorizontal => (cw - 1 - ox, oy),
        Orientation::Rotate180 => (cw - 1 - ox, ch - 1 - oy),
        Orientation::FlipVertical => (ox, ch - 1 - oy),
        Orientation::Transpose => (oy, ox),
        Orientation::Rotate90Cw => (oy, ch - 1 - ox),
        Orientation::AntiTranspose => (cw - 1 - oy, ch - 1 - ox),
        Orientation::Rotate90Ccw => (cw - 1 - oy, ox),
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
fn blend_frame(
    canvas: &mut Canvas,
    reference_slots: &[Option<Canvas>; 4],
    pre_ct_slots: &[Option<CodedFrame>; 4],
    encoded_color: &[Vec<f32>],
    dims: &[(usize, usize)],
    extra: &[Vec<f32>],
    extra_dims: &[(usize, usize)],
    header: &FrameHeader,
    file_header: &FileHeader,
    gray: bool,
) -> Result<()> {
    let metadata = &file_header.metadata;
    let _ = metadata;
    // Source frame for blending: encoded indices 0-3 select reference
    // slots directly (slot 0 included); an empty slot blends over zeros.
    // Each channel descriptor (colour and every extra channel) selects its
    // own background source.
    let resolve_src = |source: usize| -> Result<Option<&Canvas>> {
        if source < 4 {
            if pre_ct_slots[source].is_some() {
                return Err(Error::Unsupported(
                    "blending from pre-colour-transform reference",
                ));
            }
            Ok(reference_slots[source].as_ref())
        } else {
            Ok(None)
        }
    };
    let x0 = header.x0;
    let y0 = header.y0;
    let frame_w = header.width as usize;
    let frame_h = header.height as usize;
    let (canvas_w, canvas_h) = canvas.dims;
    let num_color = canvas.color.len();
    let full_cover = x0 <= 0
        && y0 <= 0
        && x0 + frame_w as i32 >= canvas_w as i32
        && y0 + frame_h as i32 >= canvas_h as i32;
    // A full-canvas Replace never reads its background; resolving it could
    // spuriously reject a pre-CT reference that blending never touches.
    let color_bg_needed = header.blending_info.mode != BlendingMode::Replace || !full_cover;
    let src_canvas: Option<&Canvas> = if color_bg_needed {
        resolve_src(header.blending_info.source as usize)?
    } else {
        None
    };
    // Background planes come from the selected slot; an empty slot blends
    // over zeroed planes (upstream fg_buf defaults to zeros).
    let (src_color, src_dims_used): (Vec<Vec<f32>>, (usize, usize)) = match src_canvas {
        Some(c) => (c.color.clone(), c.dims),
        None => (
            vec![vec![0.0f32; canvas.dims.0 * canvas.dims.1]; canvas.color.len()],
            canvas.dims,
        ),
    };
    let _ = src_dims_used;
    // Outside the frame rectangle each plane keeps its selected source
    // (upstream ExtendToImageDimensionsStage): colour from the colour
    // descriptor's source, each extra channel from its own descriptor's.
    if !full_cover {
        for c in 0..canvas.color.len() {
            match src_canvas {
                Some(sc) if c < sc.color.len() && sc.color[c].len() == canvas.color[c].len() => {
                    canvas.color[c].clone_from(&sc.color[c]);
                }
                _ => canvas.color[c].fill(0.0),
            }
        }
        for ei in 0..canvas.extra.len() {
            // ReferenceOnly frames carry no EC descriptors; fall back to
            // the default (Replace, source 0) per channel index.
            let info = header.ec_blending_info.get(ei).copied().unwrap_or_default();
            match resolve_src(info.source as usize)? {
                Some(sc) if ei < sc.extra.len() && sc.extra[ei].len() == canvas.extra[ei].len() => {
                    canvas.extra[ei].clone_from(&sc.extra[ei]);
                }
                _ => canvas.extra[ei].fill(0.0),
            }
        }
    }
    // Foreground/background alpha channels are the ones selected by the
    // blending descriptor, not merely the first Alpha extra channel.
    let alpha_pos = {
        let selected = header.blending_info.alpha_channel as usize;
        if selected < metadata.extra_channels.len()
            && metadata.extra_channels[selected].ec_type == ExtraChannel::Alpha
        {
            Some(selected)
        } else {
            metadata
                .extra_channels
                .iter()
                .position(|ec| ec.ec_type == ExtraChannel::Alpha)
        }
    };

    let blend_pixel = |mode: BlendingMode, clamp: bool, bg: f32, fg: f32| -> f32 {
        match mode {
            BlendingMode::Add => bg + fg,
            BlendingMode::Mul => bg * if clamp { fg.clamp(0.0, 1.0) } else { fg },
            BlendingMode::Replace | BlendingMode::Blend | BlendingMode::AlphaWeightedAdd => fg,
        }
    };

    for cy in 0..frame_h {
        let y = y0 + cy as i32;
        if y < 0 || y as usize >= canvas_h {
            continue;
        }
        for cx in 0..frame_w {
            let x = x0 + cx as i32;
            if x < 0 || x as usize >= canvas_w {
                continue;
            }
            let (x, y) = (x as usize, y as usize);
            let cidx = y * canvas_w + x;
            // Blend background alpha comes from the selected source slot
            // (zero when the slot is empty), never from the live canvas
            // being written by this loop.
            let src_ba = |_canvas: &Canvas| -> f32 {
                match src_canvas {
                    Some(sc) => canvas_alpha(sc, alpha_pos, cidx),
                    None => 0.0,
                }
            };
            // Colour channels.
            if gray {
                let fg = encoded_color[0][cy * dims[0].0 + cx];
                let bg = if !src_color.is_empty() && cidx < src_color[0].len() {
                    src_color[0][cidx]
                } else {
                    0.0
                };
                canvas.color[0][cidx] = match header.blending_info.mode {
                    BlendingMode::Blend | BlendingMode::AlphaWeightedAdd => {
                        let fa = alpha_value(extra, extra_dims, alpha_pos, cx, cy);
                        let ba = src_ba(canvas);
                        blend_channel(
                            header.blending_info.mode,
                            header.blending_info.clamp,
                            alpha_associated(metadata, alpha_pos),
                            bg,
                            fg,
                            fa,
                            ba,
                        )
                    }
                    m => blend_pixel(m, header.blending_info.clamp, bg, fg),
                };
            } else {
                for c in 0..num_color.min(3) {
                    let fg = encoded_color[c][cy * dims[c].0 + cx];
                    let bg = if c < src_color.len() && cidx < src_color[c].len() {
                        src_color[c][cidx]
                    } else {
                        0.0
                    };
                    canvas.color[c][cidx] = match header.blending_info.mode {
                        BlendingMode::Blend | BlendingMode::AlphaWeightedAdd => {
                            let fa = alpha_value(extra, extra_dims, alpha_pos, cx, cy);
                            let ba = src_ba(canvas);
                            blend_channel(
                                header.blending_info.mode,
                                header.blending_info.clamp,
                                alpha_associated(metadata, alpha_pos),
                                bg,
                                fg,
                                fa,
                                ba,
                            )
                        }
                        m => blend_pixel(m, header.blending_info.clamp, bg, fg),
                    };
                }
            }
            // Extra channels.
            for (ei, ec_info) in metadata.extra_channels.iter().enumerate() {
                if ei >= extra.len() {
                    break;
                }
                let (ew, _eh) = extra_dims[ei];
                let fg = extra[ei][cy * ew + cx];
                let info = header.ec_blending_info.get(ei).copied().unwrap_or_default();
                let ec_src_canvas = if info.mode == BlendingMode::Replace && full_cover {
                    None
                } else {
                    resolve_src(info.source as usize)?
                };
                let bg = match ec_src_canvas {
                    Some(sc) if ei < sc.extra.len() && cidx < sc.extra[ei].len() => {
                        sc.extra[ei][cidx]
                    }
                    _ => 0.0,
                };
                canvas.extra[ei][cidx] = match info.mode {
                    BlendingMode::Blend | BlendingMode::AlphaWeightedAdd => {
                        // Each extra channel blends against ITS descriptor's
                        // selected alpha channel, not the colour descriptor's.
                        let ec_alpha = Some(info.alpha_channel as usize);
                        let fa = alpha_value(extra, extra_dims, ec_alpha, cx, cy);
                        let ba = match ec_src_canvas {
                            Some(sc) => canvas_alpha(sc, ec_alpha, cidx),
                            None => 0.0,
                        };
                        if Some(ei) == ec_alpha {
                            blend_alpha_value(info.mode, info.clamp, bg, fg)
                        } else {
                            blend_channel(
                                info.mode,
                                info.clamp,
                                alpha_associated(metadata, ec_alpha),
                                bg,
                                fg,
                                fa,
                                ba,
                            )
                        }
                    }
                    m => blend_pixel(m, info.clamp, bg, fg),
                };
                let _ = ec_info;
            }
        }
    }
    Ok(())
}

fn alpha_value(
    extra: &[Vec<f32>],
    extra_dims: &[(usize, usize)],
    alpha_pos: Option<usize>,
    cx: usize,
    cy: usize,
) -> f32 {
    let Some(ai) = alpha_pos else {
        return 1.0;
    };
    if ai >= extra.len() {
        return 1.0;
    }
    let (w, _) = extra_dims[ai];
    extra[ai][cy * w + cx]
}

fn canvas_alpha(canvas: &Canvas, alpha_pos: Option<usize>, idx: usize) -> f32 {
    match alpha_pos {
        Some(ai) if ai < canvas.extra.len() => canvas.extra[ai][idx],
        _ => 1.0,
    }
}

fn alpha_associated(metadata: &crate::headers::ImageMetadata, alpha_pos: Option<usize>) -> bool {
    match alpha_pos {
        Some(ai) if ai < metadata.extra_channels.len() => {
            metadata.extra_channels[ai].alpha_associated
        }
        _ => false,
    }
}

fn blend_channel(
    mode: BlendingMode,
    clamp: bool,
    associated: bool,
    bg: f32,
    fg: f32,
    fa: f32,
    ba: f32,
) -> f32 {
    // The incoming frame is the foreground on top of the selected
    // background source (upstream `BlendBelow` naming is from the
    // in-place pipeline's perspective, where its bg buffer holds the
    // incoming frame). Associated colours are premultiplied.
    let fa_c = if clamp { fa.clamp(0.0, 1.0) } else { fa };
    match mode {
        BlendingMode::Blend => {
            if associated {
                fg + bg * (1.0 - fa_c)
            } else {
                let new_a = fa_c + ba * (1.0 - fa_c);
                if new_a > 0.0 {
                    (fg * fa_c + bg * ba * (1.0 - fa_c)) / new_a
                } else {
                    0.0
                }
            }
        }
        // dst = bg + fg * fg_alpha (incoming weighted by its own alpha).
        BlendingMode::AlphaWeightedAdd => bg + fg * fa_c,
        _ => fg,
    }
}

fn blend_alpha_value(mode: BlendingMode, clamp: bool, bg: f32, fg: f32) -> f32 {
    // Incoming alpha is on top; union alpha is symmetric apart from clamp.
    let top_a = if clamp { fg.clamp(0.0, 1.0) } else { fg };
    match mode {
        BlendingMode::Blend => 1.0 - (1.0 - top_a) * (1.0 - bg),
        // AlphaWeightedAdd leaves the alpha channel itself unchanged
        // (upstream keeps the incoming alpha plane for the alpha EC);
        // other modes likewise take the incoming alpha.
        _ => fg,
    }
}
