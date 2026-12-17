//! Analysis masks (parsing classes, matte) stored at analysis resolution as u8,
//! upsampled when an effect uses them (#100). 8 bits is plenty for a soft mask
//! and keeps a 1024² matte at 1 MiB in RAM and in the cache.

use std::fmt;
use thiserror::Error;

/// Largest mask side we accept, from a model or from the cache.
pub const MAX_MASK_SIDE: u32 = 8192;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MaskPlaneError {
    #[error("mask size {width}x{height} is empty or larger than {MAX_MASK_SIDE} per side")]
    Size { width: u32, height: u32 },
    #[error("mask {width}x{height} needs {expected} values, got {got}")]
    Length {
        width: u32,
        height: u32,
        expected: usize,
        got: usize,
    },
}

/// One soft mask, row-major, 0 = outside, 255 = inside.
#[derive(Clone, PartialEq, Eq)]
pub struct MaskPlane {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl fmt::Debug for MaskPlane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MaskPlane({}x{})", self.width, self.height)
    }
}

impl MaskPlane {
    fn check(width: u32, height: u32) -> Result<usize, MaskPlaneError> {
        if width == 0 || height == 0 || width > MAX_MASK_SIDE || height > MAX_MASK_SIDE {
            return Err(MaskPlaneError::Size { width, height });
        }
        Ok(width as usize * height as usize)
    }

    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, MaskPlaneError> {
        let expected = Self::check(width, height)?;
        if data.len() != expected {
            return Err(MaskPlaneError::Length {
                width,
                height,
                expected,
                got: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// From model output in 0..1 (values outside are clamped; NaN → 0).
    pub fn from_unit_f32(width: u32, height: u32, v: &[f32]) -> Result<Self, MaskPlaneError> {
        let data = v
            .iter()
            .map(|&x| {
                let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
                (x * 255.0).round() as u8
            })
            .collect();
        Self::new(width, height, data)
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Value at pixel `(x, y)` in 0..1.
    pub fn get(&self, x: u32, y: u32) -> f32 {
        f32::from(self.data[y as usize * self.width as usize + x as usize]) / 255.0
    }

    /// Bilinear sample at continuous mask coordinates (pixel centres at `i + 0.5`),
    /// clamped at the edges.
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let fx = (x - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (y - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let top = self.get(x0, y0) * (1.0 - tx) + self.get(x1, y0) * tx;
        let bot = self.get(x0, y1) * (1.0 - tx) + self.get(x1, y1) * tx;
        top * (1.0 - ty) + bot * ty
    }

    /// Fraction of pixels where both masks are ≥ 0.5 over pixels where either is.
    /// Used for parity and golden tests (#38, #39). `None` if sizes differ.
    pub fn iou(&self, o: &Self) -> Option<f32> {
        if (self.width, self.height) != (o.width, o.height) {
            return None;
        }
        let (mut inter, mut union) = (0u64, 0u64);
        for (&a, &b) in self.data.iter().zip(&o.data) {
            let (a, b) = (a >= 128, b >= 128);
            inter += u64::from(a && b);
            union += u64::from(a || b);
        }
        Some(if union == 0 {
            1.0
        } else {
            inter as f32 / union as f32
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_and_length_checked() {
        assert!(MaskPlane::new(2, 2, vec![0; 4]).is_ok());
        assert!(matches!(
            MaskPlane::new(0, 2, vec![]),
            Err(MaskPlaneError::Size { .. })
        ));
        assert!(matches!(
            MaskPlane::new(MAX_MASK_SIDE + 1, 1, vec![]),
            Err(MaskPlaneError::Size { .. })
        ));
        assert!(matches!(
            MaskPlane::new(2, 2, vec![0; 3]),
            Err(MaskPlaneError::Length { .. })
        ));
    }

    #[test]
    fn quantises_and_samples() {
        let m = MaskPlane::from_unit_f32(2, 1, &[0.0, 1.0]).unwrap();
        assert_eq!(m.data(), &[0, 255]);
        assert!((m.sample(1.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(m.sample(-10.0, 0.5), 0.0);
        assert_eq!(m.sample(10.0, 0.5), 1.0);
        let n = MaskPlane::from_unit_f32(1, 1, &[f32::NAN]).unwrap();
        assert_eq!(n.data(), &[0]);
    }

    #[test]
    fn iou() {
        let a = MaskPlane::new(2, 2, vec![255, 255, 0, 0]).unwrap();
        let b = MaskPlane::new(2, 2, vec![255, 0, 0, 0]).unwrap();
        assert_eq!(a.iou(&b), Some(0.5));
        assert_eq!(a.iou(&MaskPlane::new(1, 1, vec![0]).unwrap()), None);
    }
}
