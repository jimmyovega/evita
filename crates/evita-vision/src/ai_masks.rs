//! The photo's AI masks from scene analysis, for layer masks (#91): Skin and
//! Face from face parsing (#103, #133), Subject and Background from the matte
//! (#104).

use crate::cache::Entry;
use crate::landmarks::FaceLandmarks;
use crate::matte::{Matte, matte_mask};
use crate::parsing::{FACE, FaceParsing, SKIN, kept_faces, region_mask};
use evita_core::mask::Frame;
use evita_core::{AiMasks, AiSource};

/// Cached analysis results for one photo, as layer-mask sources.
#[derive(Debug, Clone, Default)]
pub struct VisionMasks {
    pub parsing: Option<Entry<FaceParsing>>,
    /// When set, faces the landmarker scores below `min_presence` are left
    /// out of the skin mask.
    pub landmarks: Option<FaceLandmarks>,
    pub min_presence: f32,
    pub matte: Option<Entry<Matte>>,
}

impl AiMasks for VisionMasks {
    fn has(&self, source: AiSource) -> bool {
        match source {
            AiSource::Skin | AiSource::Face => self.parsing.as_ref().is_some_and(|p| {
                kept_faces(p, self.landmarks.as_ref(), self.min_presence)
                    .next()
                    .is_some()
            }),
            AiSource::Subject | AiSource::Background => {
                self.matte.as_ref().is_some_and(|m| !m.planes.is_empty())
            }
        }
    }

    fn raster(&self, source: AiSource, frame: Frame) -> Option<Vec<f32>> {
        if !self.has(source) {
            return None;
        }
        Some(match source {
            AiSource::Skin | AiSource::Face => region_mask(
                self.parsing.as_ref()?,
                self.landmarks.as_ref(),
                self.min_presence,
                if source == AiSource::Skin { SKIN } else { FACE },
                frame,
            ),
            AiSource::Subject => matte_mask(self.matte.as_ref()?, frame),
            AiSource::Background => {
                let mut m = matte_mask(self.matte.as_ref()?, frame);
                for v in &mut m {
                    *v = 1.0 - *v;
                }
                m
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask::MaskPlane;

    #[test]
    fn subject_and_background_come_from_the_matte_and_add_up_to_one() {
        let none = VisionMasks::default();
        assert!(!none.has(AiSource::Subject) && !none.has(AiSource::Background));
        assert!(none.raster(AiSource::Subject, Frame::whole(4, 4)).is_none());

        let data = (0..64u32).map(|i| (i * 4) as u8).collect();
        let masks = VisionMasks {
            matte: Some(Entry {
                meta: Matte {
                    width: 80,
                    height: 80,
                },
                planes: vec![MaskPlane::new(8, 8, data).unwrap()],
            }),
            ..Default::default()
        };
        assert!(masks.has(AiSource::Subject) && masks.has(AiSource::Background));
        assert!(!masks.has(AiSource::Skin));
        let f = Frame::whole(20, 20);
        let s = masks.raster(AiSource::Subject, f).unwrap();
        let b = masks.raster(AiSource::Background, f).unwrap();
        assert!(s.iter().zip(&b).all(|(x, y)| (x + y - 1.0).abs() < 1e-6));
        assert!(s.iter().any(|&v| v > 0.5) && s.iter().any(|&v| v < 0.5));
    }
}
