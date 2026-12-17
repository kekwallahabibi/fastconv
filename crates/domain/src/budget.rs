//! Validated, unified resource limits shared by every conversion backend.
//!
//! A single [`ResourceBudget`] replaces the per-module hard-coded caps that
//! used to govern worker-pool sizes and scratch allocations. Desktop defaults
//! reproduce those constants bit-for-bit; mobile presets tighten them so a
//! secondary hidden cap can never grant more memory or concurrency than the
//! caller's budget allows.

use std::fmt;
use std::num::{NonZeroU64, NonZeroUsize};

#[cfg(feature = "serde")]
use crate::json::{JsonValue, ToJson};

use crate::{CpuInfo, DomainError};

/// Historical desktop cap for heavy (4K) image workers.
pub const DEFAULT_MAX_HEAVY_IMAGE_WORKERS: usize = 8;
/// Historical desktop cap for animation-frame workers.
pub const DEFAULT_MAX_ANIMATION_WORKERS: usize = 8;
/// Historical desktop cap for concurrently processed video files.
pub const DEFAULT_MAX_CPU_VIDEO_FILE_WORKERS: usize = 2;
/// Historical desktop scratch-buffer cap: 512 MiB.
pub const DEFAULT_MAX_SCRATCH_BYTES: u64 = 512 * 1024 * 1024;
/// Historical desktop decoded-frame/raw-pixel cap: 256 MiB.
pub const DEFAULT_MAX_DECODED_VIDEO_FRAME_POOL_BYTES: u64 = 256 * 1024 * 1024;

/// Largest accepted worker count. Guards against nonsensical thread floods.
const MAX_WORKERS: usize = 1024;
/// Largest accepted byte budget: 64 GiB.
const MAX_BYTES: u64 = 64 * 1024 * 1024 * 1024;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Validated limits on concurrency and live memory for one conversion run.
///
/// All fields are private and validated on construction, so no pipeline stage
/// can observe a zero or absurd cap. `desktop_default()` is intentionally
/// identical to the pre-budget constants; `mobile_preset` implements the
/// tiered low-memory policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceBudget {
    max_heavy_image_workers: NonZeroUsize,
    max_animation_workers: NonZeroUsize,
    max_cpu_video_file_workers: NonZeroUsize,
    max_scratch_bytes: NonZeroU64,
    max_decoded_video_frame_pool_bytes: NonZeroU64,
    prefer_performance_cores: bool,
}

const fn nonzero_usize(value: usize) -> NonZeroUsize {
    match NonZeroUsize::new(value) {
        Some(value) => value,
        None => NonZeroUsize::MIN,
    }
}

const fn nonzero_u64(value: u64) -> NonZeroU64 {
    match NonZeroU64::new(value) {
        Some(value) => value,
        None => NonZeroU64::MIN,
    }
}

fn validate_workers(value: usize, field: &'static str) -> Result<NonZeroUsize, DomainError> {
    let reason = if value == 0 {
        "must be greater than zero"
    } else if value > MAX_WORKERS {
        "exceeds the 1024-worker upper bound"
    } else {
        return NonZeroUsize::new(value).ok_or(DomainError::InvalidResourceBudget {
            field,
            reason: "must be greater than zero",
        });
    };
    Err(DomainError::InvalidResourceBudget { field, reason })
}

fn validate_bytes(value: u64, field: &'static str) -> Result<NonZeroU64, DomainError> {
    let reason = if value == 0 {
        "must be greater than zero"
    } else if value > MAX_BYTES {
        "exceeds the 64 GiB upper bound"
    } else {
        return NonZeroU64::new(value).ok_or(DomainError::InvalidResourceBudget {
            field,
            reason: "must be greater than zero",
        });
    };
    Err(DomainError::InvalidResourceBudget { field, reason })
}

impl ResourceBudget {
    /// Creates a budget with the exact historical desktop limits.
    #[must_use]
    pub const fn desktop_default() -> Self {
        Self {
            max_heavy_image_workers: nonzero_usize(DEFAULT_MAX_HEAVY_IMAGE_WORKERS),
            max_animation_workers: nonzero_usize(DEFAULT_MAX_ANIMATION_WORKERS),
            max_cpu_video_file_workers: nonzero_usize(DEFAULT_MAX_CPU_VIDEO_FILE_WORKERS),
            max_scratch_bytes: nonzero_u64(DEFAULT_MAX_SCRATCH_BYTES),
            max_decoded_video_frame_pool_bytes: nonzero_u64(
                DEFAULT_MAX_DECODED_VIDEO_FRAME_POOL_BYTES,
            ),
            prefer_performance_cores: false,
        }
    }

    /// Creates a fully validated custom budget.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::InvalidResourceBudget`] if any cap is zero or
    /// exceeds the safety upper bound (1024 workers / 64 GiB).
    pub fn new(
        max_heavy_image_workers: usize,
        max_animation_workers: usize,
        max_cpu_video_file_workers: usize,
        max_scratch_bytes: u64,
        max_decoded_video_frame_pool_bytes: u64,
        prefer_performance_cores: bool,
    ) -> Result<Self, DomainError> {
        Ok(Self {
            max_heavy_image_workers: validate_workers(
                max_heavy_image_workers,
                "max_heavy_image_workers",
            )?,
            max_animation_workers: validate_workers(
                max_animation_workers,
                "max_animation_workers",
            )?,
            max_cpu_video_file_workers: validate_workers(
                max_cpu_video_file_workers,
                "max_cpu_video_file_workers",
            )?,
            max_scratch_bytes: validate_bytes(max_scratch_bytes, "max_scratch_bytes")?,
            max_decoded_video_frame_pool_bytes: validate_bytes(
                max_decoded_video_frame_pool_bytes,
                "max_decoded_video_frame_pool_bytes",
            )?,
            prefer_performance_cores,
        })
    }

    /// Creates the tiered mobile budget from total system memory and the
    /// number of performance cores reported by the hardware probe.
    ///
    /// Every tier caps video-file concurrency at one worker and prefers
    /// performance cores; worker and byte limits scale with available memory.
    #[must_use]
    pub fn mobile_preset(
        total_memory_bytes: Option<NonZeroU64>,
        performance_cores: Option<NonZeroUsize>,
    ) -> Self {
        let (min_cores, max_cores, scratch, frame_pool) = match total_memory_bytes {
            Some(memory) if memory.get() >= 8 * GIB => (4, 4, 128 * MIB, 128 * MIB),
            Some(memory) if memory.get() >= 4 * GIB => (2, 3, 96 * MIB, 96 * MIB),
            _ => (2, 2, 64 * MIB, 64 * MIB),
        };
        let workers = performance_cores.map_or(min_cores, |cores| cores.get().clamp(1, max_cores));
        let workers = nonzero_usize(workers);
        Self {
            max_heavy_image_workers: workers,
            max_animation_workers: workers,
            max_cpu_video_file_workers: NonZeroUsize::MIN,
            max_scratch_bytes: nonzero_u64(scratch),
            max_decoded_video_frame_pool_bytes: nonzero_u64(frame_pool),
            prefer_performance_cores: true,
        }
    }

    /// Creates the mobile budget implied by a validated [`CpuInfo`] probe.
    #[must_use]
    pub fn for_mobile_cpu(cpu: &CpuInfo) -> Self {
        Self::mobile_preset(cpu.total_memory_bytes(), cpu.performance_cores())
    }

    #[must_use]
    pub const fn max_heavy_image_workers(&self) -> NonZeroUsize {
        self.max_heavy_image_workers
    }

    #[must_use]
    pub const fn max_animation_workers(&self) -> NonZeroUsize {
        self.max_animation_workers
    }

    #[must_use]
    pub const fn max_cpu_video_file_workers(&self) -> NonZeroUsize {
        self.max_cpu_video_file_workers
    }

    #[must_use]
    pub const fn max_scratch_bytes(&self) -> NonZeroU64 {
        self.max_scratch_bytes
    }

    #[must_use]
    pub const fn max_decoded_video_frame_pool_bytes(&self) -> NonZeroU64 {
        self.max_decoded_video_frame_pool_bytes
    }

    #[must_use]
    pub const fn prefer_performance_cores(&self) -> bool {
        self.prefer_performance_cores
    }

    /// Scratch cap expressed as `usize`, saturating on 32-bit hosts.
    #[must_use]
    pub fn max_scratch_bytes_usize(&self) -> usize {
        usize::try_from(self.max_scratch_bytes.get()).unwrap_or(usize::MAX)
    }

    /// Decoded-frame cap expressed as `usize`, saturating on 32-bit hosts.
    #[must_use]
    pub fn max_decoded_video_frame_pool_bytes_usize(&self) -> usize {
        usize::try_from(self.max_decoded_video_frame_pool_bytes.get()).unwrap_or(usize::MAX)
    }

    /// Replaces the heavy-image worker cap.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::InvalidResourceBudget`] if `value` is zero or
    /// exceeds the 1024-worker bound.
    pub fn with_max_heavy_image_workers(self, value: usize) -> Result<Self, DomainError> {
        Ok(Self {
            max_heavy_image_workers: validate_workers(value, "max_heavy_image_workers")?,
            ..self
        })
    }

    /// Replaces the animation worker cap.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::InvalidResourceBudget`] for a zero or absurd value.
    pub fn with_max_animation_workers(self, value: usize) -> Result<Self, DomainError> {
        Ok(Self {
            max_animation_workers: validate_workers(value, "max_animation_workers")?,
            ..self
        })
    }

    /// Replaces the concurrent video-file cap.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::InvalidResourceBudget`] for a zero or absurd value.
    pub fn with_max_cpu_video_file_workers(self, value: usize) -> Result<Self, DomainError> {
        Ok(Self {
            max_cpu_video_file_workers: validate_workers(value, "max_cpu_video_file_workers")?,
            ..self
        })
    }

    /// Replaces the scratch-byte cap.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::InvalidResourceBudget`] if `value` is zero or
    /// exceeds the 64 GiB bound.
    pub fn with_max_scratch_bytes(self, value: u64) -> Result<Self, DomainError> {
        Ok(Self {
            max_scratch_bytes: validate_bytes(value, "max_scratch_bytes")?,
            ..self
        })
    }

    /// Replaces the decoded-video frame-pool cap.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::InvalidResourceBudget`] if `value` is zero or
    /// exceeds the 64 GiB bound.
    pub fn with_max_decoded_video_frame_pool_bytes(self, value: u64) -> Result<Self, DomainError> {
        Ok(Self {
            max_decoded_video_frame_pool_bytes: validate_bytes(
                value,
                "max_decoded_video_frame_pool_bytes",
            )?,
            ..self
        })
    }

    #[must_use]
    pub const fn with_prefer_performance_cores(mut self, value: bool) -> Self {
        self.prefer_performance_cores = value;
        self
    }
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self::desktop_default()
    }
}

impl fmt::Display for ResourceBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "resource budget: image={}, animation={}, video-files={}, scratch={} B, frame-pool={} B, performance-cores={}",
            self.max_heavy_image_workers,
            self.max_animation_workers,
            self.max_cpu_video_file_workers,
            self.max_scratch_bytes,
            self.max_decoded_video_frame_pool_bytes,
            self.prefer_performance_cores
        )
    }
}

#[cfg(feature = "serde")]
impl ToJson for ResourceBudget {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            (
                "max_heavy_image_workers",
                self.max_heavy_image_workers.to_json()?,
            ),
            (
                "max_animation_workers",
                self.max_animation_workers.to_json()?,
            ),
            (
                "max_cpu_video_file_workers",
                self.max_cpu_video_file_workers.to_json()?,
            ),
            ("max_scratch_bytes", self.max_scratch_bytes.to_json()?),
            (
                "max_decoded_video_frame_pool_bytes",
                self.max_decoded_video_frame_pool_bytes.to_json()?,
            ),
            (
                "prefer_performance_cores",
                self.prefer_performance_cores.to_json()?,
            ),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimdLevel;
    use std::num::NonZeroUsize;

    fn expect_invalid(field: &'static str, result: &Result<ResourceBudget, DomainError>) {
        assert_eq!(
            *result,
            Err(DomainError::InvalidResourceBudget {
                field,
                reason: "must be greater than zero"
            })
        );
    }

    #[test]
    fn desktop_default_reproduces_historical_constants_exactly() {
        let budget = ResourceBudget::desktop_default();
        assert_eq!(budget.max_heavy_image_workers().get(), 8);
        assert_eq!(budget.max_animation_workers().get(), 8);
        assert_eq!(budget.max_cpu_video_file_workers().get(), 2);
        assert_eq!(budget.max_scratch_bytes().get(), 512 * 1024 * 1024);
        assert_eq!(
            budget.max_decoded_video_frame_pool_bytes().get(),
            256 * 1024 * 1024
        );
        assert!(!budget.prefer_performance_cores());
        assert_eq!(ResourceBudget::default(), budget);
        assert_eq!(budget.max_scratch_bytes_usize(), 512 * 1024 * 1024);
    }

    #[test]
    fn all_zero_caps_are_rejected() {
        expect_invalid(
            "max_heavy_image_workers",
            &ResourceBudget::new(0, 8, 2, 1, 1, false),
        );
        expect_invalid(
            "max_animation_workers",
            &ResourceBudget::new(8, 0, 2, 1, 1, false),
        );
        expect_invalid(
            "max_cpu_video_file_workers",
            &ResourceBudget::new(8, 8, 0, 1, 1, false),
        );
        expect_invalid(
            "max_scratch_bytes",
            &ResourceBudget::new(8, 8, 2, 0, 1, false),
        );
        expect_invalid(
            "max_decoded_video_frame_pool_bytes",
            &ResourceBudget::new(8, 8, 2, 1, 0, false),
        );
    }

    #[test]
    fn absurd_upper_bounds_are_rejected() {
        for value in [1025, usize::MAX] {
            assert_eq!(
                ResourceBudget::new(value, 8, 2, 1, 1, false),
                Err(DomainError::InvalidResourceBudget {
                    field: "max_heavy_image_workers",
                    reason: "exceeds the 1024-worker upper bound"
                })
            );
        }
        for value in [MAX_BYTES + 1, u64::MAX] {
            assert_eq!(
                ResourceBudget::new(8, 8, 2, value, 1, false),
                Err(DomainError::InvalidResourceBudget {
                    field: "max_scratch_bytes",
                    reason: "exceeds the 64 GiB upper bound"
                })
            );
        }
    }

    #[test]
    fn mobile_preset_follows_memory_tiers() {
        let low = ResourceBudget::mobile_preset(None, None);
        assert_eq!(low.max_heavy_image_workers().get(), 2);
        assert_eq!(low.max_animation_workers().get(), 2);
        assert_eq!(low.max_cpu_video_file_workers().get(), 1);
        assert_eq!(low.max_scratch_bytes().get(), 64 * MIB);
        assert_eq!(low.max_decoded_video_frame_pool_bytes().get(), 64 * MIB);
        assert!(low.prefer_performance_cores());

        let mid = ResourceBudget::mobile_preset(NonZeroU64::new(6 * GIB), NonZeroUsize::new(9));
        assert_eq!(mid.max_heavy_image_workers().get(), 3);
        assert_eq!(mid.max_animation_workers().get(), 3);
        assert_eq!(mid.max_scratch_bytes().get(), 96 * MIB);
        assert_eq!(mid.max_decoded_video_frame_pool_bytes().get(), 96 * MIB);

        let high = ResourceBudget::mobile_preset(NonZeroU64::new(12 * GIB), NonZeroUsize::new(8));
        assert_eq!(high.max_heavy_image_workers().get(), 4);
        assert_eq!(high.max_animation_workers().get(), 4);
        assert_eq!(high.max_scratch_bytes().get(), 128 * MIB);

        let below_four = ResourceBudget::mobile_preset(NonZeroU64::new(3 * GIB), None);
        assert_eq!(below_four.max_scratch_bytes().get(), 64 * MIB);
        let exact_four = ResourceBudget::mobile_preset(NonZeroU64::new(4 * GIB), None);
        assert_eq!(exact_four.max_scratch_bytes().get(), 96 * MIB);
        let exact_eight = ResourceBudget::mobile_preset(NonZeroU64::new(8 * GIB), None);
        assert_eq!(exact_eight.max_scratch_bytes().get(), 128 * MIB);
    }

    #[test]
    fn mobile_preset_clamps_performance_core_counts() {
        let one = ResourceBudget::mobile_preset(None, NonZeroUsize::new(1));
        assert_eq!(one.max_heavy_image_workers().get(), 1);
        let many = ResourceBudget::mobile_preset(NonZeroU64::new(12 * GIB), NonZeroUsize::new(64));
        assert_eq!(many.max_animation_workers().get(), 4);
    }

    #[test]
    fn for_mobile_cpu_uses_probe_fields() -> Result<(), DomainError> {
        let cores = NonZeroUsize::new(4).unwrap_or(NonZeroUsize::MIN);
        let cpu = CpuInfo::new(
            "ARM",
            "aarch64",
            cores,
            cores,
            SimdLevel::ArmNeon,
            NonZeroU64::new(6 * GIB),
        )?
        .with_performance_cores(NonZeroUsize::new(2));
        let budget = ResourceBudget::for_mobile_cpu(&cpu);
        assert_eq!(budget.max_heavy_image_workers().get(), 2);
        assert_eq!(budget.max_scratch_bytes().get(), 96 * MIB);
        assert!(budget.prefer_performance_cores());
        Ok(())
    }

    #[test]
    fn builders_validate_and_preserve_other_fields() {
        let budget = ResourceBudget::desktop_default();
        let tightened = budget
            .with_max_scratch_bytes(32 * MIB)
            .unwrap_or(budget)
            .with_prefer_performance_cores(true);
        assert_eq!(tightened.max_scratch_bytes().get(), 32 * MIB);
        assert_eq!(
            tightened.max_heavy_image_workers(),
            budget.max_heavy_image_workers()
        );
        assert!(tightened.prefer_performance_cores());
        assert_eq!(
            budget.with_max_animation_workers(0),
            Err(DomainError::InvalidResourceBudget {
                field: "max_animation_workers",
                reason: "must be greater than zero"
            })
        );
        assert!(
            budget
                .with_max_cpu_video_file_workers(1)
                .is_ok_and(|b| b.max_cpu_video_file_workers().get() == 1)
        );
    }

    #[test]
    fn display_includes_field_and_reason() {
        let err = DomainError::InvalidResourceBudget {
            field: "max_scratch_bytes",
            reason: "must be greater than zero",
        };
        assert_eq!(
            err.to_string(),
            "resource budget field 'max_scratch_bytes' is invalid: must be greater than zero"
        );
    }
}
