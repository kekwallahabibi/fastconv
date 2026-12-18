//! Additive file-descriptor boundary. Path-based entry points keep their
//! canonicalisation/alias checks; FD-based entry points validate the already
//! opened handles here and then share the exact same bounded probe helpers.

use std::fs::File;
use std::io::{self, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::ProbeError;
use crate::audio::probe_audio_track_opened;
use crate::image::{probe_image_opened, probe_image_with_alpha_opened};
use crate::video::probe_video_opened;

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

/// A read file handle validated once at the system boundary.
#[derive(Debug)]
pub struct ValidatedInputFd {
    file: File,
    len: u64,
    label: PathBuf,
}

impl ValidatedInputFd {
    /// Validates `file` as a seekable, non-directory input and records its
    /// length plus a diagnostic label (no path is re-opened or re-canonicalised).
    ///
    /// # Errors
    ///
    /// Returns [`ProbeError::Io`] when metadata or seeking fails and
    /// [`ProbeError::NotAFile`] for a directory handle.
    pub fn from_file(mut file: File, label: PathBuf) -> Result<Self, ProbeError> {
        let metadata = file.metadata().map_err(|source| ProbeError::Io {
            path: label.clone(),
            source,
        })?;
        if metadata.is_dir() {
            return Err(ProbeError::NotAFile(label));
        }
        let len = file
            .seek(SeekFrom::End(0))
            .map_err(|source| ProbeError::Io {
                path: label.clone(),
                source,
            })?;
        file.seek(SeekFrom::Start(0))
            .map_err(|source| ProbeError::Io {
                path: label.clone(),
                source,
            })?;
        Ok(Self { file, len, label })
    }

    /// Diagnostic label for this handle (not a path used for I/O).
    #[must_use]
    pub fn label(&self) -> &Path {
        &self.label
    }

    /// Borrow the validated file handle so callers can hand it to the pipeline.
    #[must_use]
    pub const fn file(&self) -> &File {
        &self.file
    }

    /// Mutably borrow the validated file handle (e.g. to rewind before decoding).
    #[must_use]
    pub fn file_mut(&mut self) -> &mut File {
        &mut self.file
    }

    /// Consume the wrapper and return the validated file handle.
    #[must_use]
    pub fn into_file(self) -> File {
        self.file
    }

    /// Validated byte length of the input.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// True when the input has no bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Rewinds and clones the handle so a probe can consume it without moving
    /// the caller's FD. Both handles observe the same inode.
    fn reader(&mut self) -> Result<File, ProbeError> {
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|source| ProbeError::Io {
                path: self.label.clone(),
                source,
            })?;
        self.file.try_clone().map_err(|source| ProbeError::Io {
            path: self.label.clone(),
            source,
        })
    }

    /// Rewinds the caller's handle after a probe has read from its clone.
    fn rewind(&mut self) -> Result<(), ProbeError> {
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|source| ProbeError::Io {
                path: self.label.clone(),
                source,
            })?;
        Ok(())
    }
}

/// A write file handle validated once at the system boundary.
#[derive(Debug)]
pub struct ValidatedOutputFd {
    file: File,
    label: PathBuf,
}

impl ValidatedOutputFd {
    /// Validates `file` as a non-directory output and records its label.
    ///
    /// # Errors
    ///
    /// Returns [`ProbeError::Io`] when metadata fails and
    /// [`ProbeError::NotAFile`] for a directory handle.
    pub fn from_file(file: File, label: PathBuf) -> Result<Self, ProbeError> {
        let metadata = file.metadata().map_err(|source| ProbeError::Io {
            path: label.clone(),
            source,
        })?;
        if metadata.is_dir() {
            return Err(ProbeError::NotAFile(label));
        }
        Ok(Self { file, label })
    }

    /// Diagnostic label for this handle.
    #[must_use]
    pub fn label(&self) -> &Path {
        &self.label
    }

    /// Borrow the validated file handle so callers can hand it to the pipeline.
    #[must_use]
    pub const fn file(&self) -> &File {
        &self.file
    }

    /// Mutably borrow the validated file handle.
    #[must_use]
    pub fn file_mut(&mut self) -> &mut File {
        &mut self.file
    }

    /// Consume the wrapper and return the validated file handle.
    #[must_use]
    pub fn into_file(self) -> File {
        self.file
    }
}

/// Rejects an input/output pair that resolves to the same underlying file.
///
/// Path-alias validation stays in the path API; for FD input this compares the
/// stable `(device, inode)` identity through safe `MetadataExt` accessors.
///
/// # Errors
///
/// Returns [`ProbeError::Io`] when either handle's metadata cannot be read or
/// when both handles refer to the same underlying file.
pub fn validate_fd_pair(
    input: &ValidatedInputFd,
    output: &ValidatedOutputFd,
) -> Result<(), ProbeError> {
    #[cfg(unix)]
    {
        let in_meta = input.file.metadata().map_err(|source| ProbeError::Io {
            path: input.label.clone(),
            source,
        })?;
        let out_meta = output.file.metadata().map_err(|source| ProbeError::Io {
            path: output.label.clone(),
            source,
        })?;
        if in_meta.dev() == out_meta.dev() && in_meta.ino() != 0 && in_meta.ino() == out_meta.ino()
        {
            return Err(ProbeError::Io {
                path: output.label.clone(),
                source: io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "input and output file descriptors refer to the same file",
                ),
            });
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (input, output);
    }
    Ok(())
}

/// Probes image headers from a validated FD, reusing the path probe's bounded logic.
///
/// # Errors
///
/// Returns [`ProbeError`] from the shared probe or when the handle cannot be rewound.
pub fn probe_image_fd(input: &mut ValidatedInputFd) -> Result<crate::ProbedImage, ProbeError> {
    let reader = input.reader()?;
    let result = probe_image_opened(reader, input.label());
    input.rewind()?;
    result
}

/// Probes still-image headers including the alpha signal from a validated FD.
///
/// # Errors
///
/// Returns [`ProbeError`] from the shared probe or when the handle cannot be rewound.
pub fn probe_image_with_alpha_fd(
    input: &mut ValidatedInputFd,
) -> Result<crate::ProbedImageWithAlpha, ProbeError> {
    let reader = input.reader()?;
    let result = probe_image_with_alpha_opened(reader, input.label(), false);
    input.rewind()?;
    result
}

/// Probes audio headers from a validated FD, reusing the path probe's bounded logic.
///
/// # Errors
///
/// Returns [`ProbeError`] from the shared probe or when the handle cannot be rewound.
pub fn probe_audio_fd(input: &mut ValidatedInputFd) -> Result<crate::ProbedAudio, ProbeError> {
    let reader = input.reader()?;
    let result = probe_audio_track_opened(input.label(), 0, reader);
    input.rewind()?;
    result
}

/// Probes video container headers from a validated FD.
///
/// # Errors
///
/// Returns [`ProbeError`] from the shared probe or when the handle cannot be rewound.
pub fn probe_video_fd(input: &mut ValidatedInputFd) -> Result<crate::ProbedVideo, ProbeError> {
    let reader = input.reader()?;
    let result = probe_video_opened(input.label(), reader, input.len());
    input.rewind()?;
    result
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;
    use std::fs::{self, File, OpenOptions};
    use std::io::Read;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("fastconv-probe-fd-{}-{name}", std::process::id()))
    }

    #[test]
    fn validates_file_and_records_len() -> Result<(), Box<dyn std::error::Error>> {
        let path = temp_path("len.txt");
        fs::write(&path, b"hello")?;
        let file = File::open(&path)?;
        let input = ValidatedInputFd::from_file(file, path.clone())?;
        assert_eq!(input.len(), 5);
        assert!(!input.is_empty());
        assert_eq!(input.label(), path);
        fs::remove_file(&path)?;
        Ok(())
    }

    #[test]
    fn rejects_directory_input() {
        let dir = temp_path("dir");
        fs::create_dir_all(&dir).ok();
        let file = File::open(&dir);
        if let Ok(file) = file {
            assert!(matches!(
                ValidatedInputFd::from_file(file, dir.clone()),
                Err(ProbeError::NotAFile(_))
            ));
        }
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn rejects_directory_output() {
        let dir = temp_path("outdir");
        fs::create_dir_all(&dir).ok();
        let file = OpenOptions::new().write(true).open(&dir);
        if let Ok(file) = file {
            assert!(matches!(
                ValidatedOutputFd::from_file(file, dir.clone()),
                Err(ProbeError::NotAFile(_))
            ));
        }
        let _ = fs::remove_dir(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_same_fd_pair() -> Result<(), Box<dyn std::error::Error>> {
        let path = temp_path("pair.txt");
        fs::write(&path, b"data")?;
        let input = ValidatedInputFd::from_file(File::open(&path)?, path.clone())?;
        let output = ValidatedOutputFd::from_file(
            OpenOptions::new().write(true).open(&path)?,
            path.clone(),
        )?;
        let Err(err) = validate_fd_pair(&input, &output) else {
            return Err("same FD must be rejected".into());
        };
        assert!(
            matches!(&err, ProbeError::Io { source, .. } if source.kind() == io::ErrorKind::InvalidInput),
            "unexpected same-FD error: {err}"
        );
        // Validation must not truncate the output handle.
        drop(output);
        assert_eq!(fs::read(&path)?, b"data");
        fs::remove_file(&path)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn accepts_distinct_fd_pair() -> Result<(), Box<dyn std::error::Error>> {
        let in_path = temp_path("in.txt");
        let out_path = temp_path("out.txt");
        fs::write(&in_path, b"data")?;
        fs::write(&out_path, b"")?;
        let input = ValidatedInputFd::from_file(File::open(&in_path)?, in_path.clone())?;
        let output = ValidatedOutputFd::from_file(
            OpenOptions::new().write(true).open(&out_path)?,
            out_path.clone(),
        )?;
        assert!(validate_fd_pair(&input, &output).is_ok());
        fs::remove_file(&in_path)?;
        fs::remove_file(&out_path)?;
        Ok(())
    }

    #[test]
    fn fd_probes_a_png_and_rewinds() -> Result<(), Box<dyn std::error::Error>> {
        let path = temp_path("probe.png");
        let mut file = File::create(&path)?;
        let mut encoder = fc_png::Encoder::new(&mut file, 2, 2);
        encoder.set_color(fc_png::ColorType::Rgb);
        encoder.set_depth(fc_png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|err| ProbeError::Io {
            path: path.clone(),
            source: std::io::Error::other(err.to_string()),
        })?;
        writer
            .write_image_data(&[0_u8; 12])
            .map_err(|err| ProbeError::Io {
                path: path.clone(),
                source: std::io::Error::other(err.to_string()),
            })?;
        drop(writer);
        drop(file);

        let mut input = ValidatedInputFd::from_file(File::open(&path)?, path.clone())?;
        let probed = probe_image_fd(&mut input)?;
        assert_eq!(probed.dimensions.width().get(), 2);
        // A second probe must succeed because the handle was rewound.
        assert_eq!(probe_image_fd(&mut input)?.dimensions.width().get(), 2);
        let mut bytes = Vec::new();
        input.reader()?.read_to_end(&mut bytes)?;
        assert_ne!(bytes.len(), 0);
        fs::remove_file(&path)?;
        Ok(())
    }

    #[cfg(not(feature = "img-jxl"))]
    #[test]
    fn compiled_out_image_format_is_reported_explicitly() {
        let result = ProbeError::require_feature(
            Path::new("in.jxl"),
            "JPEG XL",
            "img-jxl",
            cfg!(feature = "img-jxl"),
        );
        assert!(result.is_err(), "compiled-out JXL must fail explicitly");
        let Err(err) = result else { return };
        assert!(matches!(err, ProbeError::FeatureDisabled { .. }));
    }

    #[cfg(not(feature = "audio-aiff"))]
    #[test]
    fn compiled_out_audio_format_is_reported_explicitly() {
        let result = ProbeError::require_feature(
            Path::new("out.aiff"),
            "AIFF",
            "audio-aiff",
            cfg!(feature = "audio-aiff"),
        );
        assert!(result.is_err(), "compiled-out AIFF must fail explicitly");
        let Err(err) = result else { return };
        assert!(matches!(err, ProbeError::FeatureDisabled { .. }));
    }

    #[cfg(not(feature = "container-avi"))]
    #[test]
    fn compiled_out_container_is_reported_explicitly() {
        let result = ProbeError::require_feature(
            Path::new("in.avi"),
            "AVI",
            "container-avi",
            cfg!(feature = "container-avi"),
        );
        assert!(result.is_err(), "compiled-out AVI must fail explicitly");
        let Err(err) = result else { return };
        assert!(matches!(err, ProbeError::FeatureDisabled { .. }));
    }
}
