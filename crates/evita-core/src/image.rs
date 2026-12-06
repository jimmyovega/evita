//! CPU-side linear-light RGBA image buffer. GPU textures mirror this layout.

use thiserror::Error;

/// Errors raised when constructing image buffers.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ImageError {
    #[error("image dimensions must be non-zero, got {width}x{height}")]
    ZeroSize { width: u32, height: u32 },
    #[error("pixel buffer has {actual} floats, expected {expected}")]
    BadLength { expected: usize, actual: usize },
}

/// Interleaved RGBA, 32-bit float per channel, linear light, premultiplied = false.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageF32 {
    width: u32,
    height: u32,
    data: Vec<f32>,
}

impl ImageF32 {
    pub const CHANNELS: usize = 4;

    /// A new image filled with transparent black.
    pub fn new(width: u32, height: u32) -> Result<Self, ImageError> {
        Self::check(width, height)?;
        let len = width as usize * height as usize * Self::CHANNELS;
        Ok(Self {
            width,
            height,
            data: vec![0.0; len],
        })
    }

    /// Wrap an existing interleaved RGBA buffer.
    pub fn from_raw(width: u32, height: u32, data: Vec<f32>) -> Result<Self, ImageError> {
        Self::check(width, height)?;
        let expected = width as usize * height as usize * Self::CHANNELS;
        if data.len() != expected {
            return Err(ImageError::BadLength {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    fn check(width: u32, height: u32) -> Result<(), ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::ZeroSize { width, height });
        }
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[f32] {
        &self.data
    }

    pub fn pixels_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// RGBA at (x, y). Panics when out of bounds.
    pub fn get(&self, x: u32, y: u32) -> [f32; 4] {
        let i = self.index(x, y);
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    pub fn set(&mut self, x: u32, y: u32, px: [f32; 4]) {
        let i = self.index(x, y);
        self.data[i..i + 4].copy_from_slice(&px);
    }

    fn index(&self, x: u32, y: u32) -> usize {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x},{y}) out of bounds"
        );
        (y as usize * self.width as usize + x as usize) * Self::CHANNELS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_size() {
        assert_eq!(
            ImageF32::new(0, 4),
            Err(ImageError::ZeroSize {
                width: 0,
                height: 4
            })
        );
    }

    #[test]
    fn rejects_bad_length() {
        let err = ImageF32::from_raw(2, 2, vec![0.0; 15]).unwrap_err();
        assert_eq!(
            err,
            ImageError::BadLength {
                expected: 16,
                actual: 15
            }
        );
    }

    #[test]
    fn get_set_round_trip() {
        let mut img = ImageF32::new(3, 2).unwrap();
        img.set(2, 1, [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(img.get(2, 1), [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(img.get(0, 0), [0.0; 4]);
    }
}
