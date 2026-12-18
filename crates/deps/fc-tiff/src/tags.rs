//! TIFF tag codes and small enumerated tag values, from TIFF 6.0 Table 1.

/// A TIFF tag identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Tag {
    /// `NewSubfileType` tag (254).
    NewSubfileType = 254,
    /// `ImageWidth` tag (256).
    ImageWidth = 256,
    /// `ImageLength` tag (257).
    ImageLength = 257,
    /// `BitsPerSample` tag (258).
    BitsPerSample = 258,
    /// `Compression` tag (259).
    Compression = 259,
    /// `PhotometricInterpretation` tag (262).
    PhotometricInterpretation = 262,
    /// `FillOrder` tag (266).
    FillOrder = 266,
    /// `ImageDescription` tag (270).
    ImageDescription = 270,
    /// `StripOffsets` tag (273).
    StripOffsets = 273,
    /// `Orientation` tag (274).
    Orientation = 274,
    /// `SamplesPerPixel` tag (277).
    SamplesPerPixel = 277,
    /// `RowsPerStrip` tag (278).
    RowsPerStrip = 278,
    /// `StripByteCounts` tag (279).
    StripByteCounts = 279,
    /// `XResolution` tag (282).
    XResolution = 282,
    /// `YResolution` tag (283).
    YResolution = 283,
    /// `PlanarConfiguration` tag (284).
    PlanarConfiguration = 284,
    /// `ResolutionUnit` tag (296).
    ResolutionUnit = 296,
    /// `Software` tag (305).
    Software = 305,
    /// `DateTime` tag (306).
    DateTime = 306,
    /// `Artist` tag (315).
    Artist = 315,
    /// `HostComputer` tag (316).
    HostComputer = 316,
    /// `Predictor` tag (317).
    Predictor = 317,
    /// `ColorMap` tag (320).
    ColorMap = 320,
    /// `TileWidth` tag (322).
    TileWidth = 322,
    /// `TileLength` tag (323).
    TileLength = 323,
    /// `TileOffsets` tag (324).
    TileOffsets = 324,
    /// `TileByteCounts` tag (325).
    TileByteCounts = 325,
    /// `Copyright` tag (33432).
    Copyright = 33432,
    /// `ExtraSamples` tag (338).
    ExtraSamples = 338,
    /// `SampleFormat` tag (339).
    SampleFormat = 339,
}

impl Tag {
    /// Returns the numeric tag code.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Value of the `ExtraSamples` tag (TIFF 6.0 section 19).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ExtraSamples {
    /// Unspecified data (0).
    Unspecified = 0,
    /// Associated (premultiplied) alpha (1).
    AssociatedAlpha = 1,
    /// Unassociated alpha (2).
    UnassociatedAlpha = 2,
}

impl ExtraSamples {
    /// Returns the numeric tag value.
    #[must_use]
    pub const fn to_u16(self) -> u16 {
        self as u16
    }

    /// Converts a numeric tag value, if it names a known variant.
    #[must_use]
    pub const fn from_u16(value: u16) -> Option<Self> {
        match value {
            0 => Some(Self::Unspecified),
            1 => Some(Self::AssociatedAlpha),
            2 => Some(Self::UnassociatedAlpha),
            _ => None,
        }
    }
}

/// Value of the `Predictor` tag (TIFF 6.0 section 14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Predictor {
    /// No prediction (1).
    None = 1,
    /// Horizontal differencing (2).
    Horizontal = 2,
    /// Floating-point horizontal differencing (3).
    FloatingPoint = 3,
}

impl Predictor {
    /// Returns the numeric tag value.
    #[must_use]
    pub const fn to_u16(self) -> u16 {
        self as u16
    }

    /// Converts a numeric tag value, if it names a known variant.
    #[must_use]
    pub const fn from_u16(value: u16) -> Option<Self> {
        match value {
            1 => Some(Self::None),
            2 => Some(Self::Horizontal),
            3 => Some(Self::FloatingPoint),
            _ => None,
        }
    }
}
