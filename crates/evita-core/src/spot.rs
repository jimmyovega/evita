//! Spot healing and cloning (#151): per-spot fixes for pimples, stray hairs,
//! dust and small scars, stored as data and replayed on every render.
//!
//! A [`Spot`] is a disc on the photo (the destination) and an offset to a
//! source disc of the same size. **Heal** copies the source's texture and
//! shifts it so its edge matches the colour and tone around the destination,
//! so the fix carries the right skin tone and the local pores. **Clone**
//! copies the source as it is (hair across the forehead, edges next to an eye
//! or a lip). Rendering is in `evita-effects` (`heal`); spots render before
//! every other edit, in order, each seeing the result of the ones before.
//!
//! Positions, radii and offsets are in long-edge units (as brush strokes are),
//! so spots render the same at any preview size. Spots belong to one photo:
//! presets and copied settings never carry them.
//!
//! **Automatic blemish removal** ([`AutoBlemishes`]) finds spots on skin and
//! adds them as ordinary heal spots marked [`Spot::auto`], so they render
//! exactly like hand-placed ones; changing its settings replaces the auto
//! spots and leaves the user's own alone.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Most spots on one photo.
pub const MAX_SPOTS: usize = 5000;
/// Largest spot radius, in long-edge units (a tenth of the long side).
pub const MAX_SPOT_RADIUS: f32 = 0.1;

/// How a spot fills its disc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpotMode {
    /// The source's texture, matched to the colour and tone around the spot.
    #[default]
    Heal,
    /// The source as it is.
    Clone,
}

impl SpotMode {
    pub fn label(self) -> &'static str {
        match self {
            SpotMode::Heal => "Heal",
            SpotMode::Clone => "Clone",
        }
    }
}

/// One healed or cloned spot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spot {
    /// Centre `[x, y]`, long-edge units.
    pub at: [f32; 2],
    /// Radius, long-edge units, `(0, MAX_SPOT_RADIUS]`. The edge is soft over
    /// its outer 40 %.
    pub radius: f32,
    /// Source centre minus [`Self::at`], long-edge units.
    pub offset: [f32; 2],
    #[serde(default)]
    pub mode: SpotMode,
    /// Placed by automatic blemish removal, which replaces these when its
    /// settings change.
    #[serde(default, skip_serializing_if = "is_false")]
    pub auto: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Automatic blemish removal's settings (#151), kept with the photo's edits
/// so undo and reopening restore the slider with its spots.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutoBlemishes {
    /// Largest spot removed, 0 (smallest) ..= 1 (largest).
    pub size: f32,
    /// Remove moles too (#12; they're identity, so off by default).
    #[serde(default)]
    pub moles: bool,
}

impl Default for AutoBlemishes {
    fn default() -> Self {
        Self {
            size: 0.5,
            moles: false,
        }
    }
}

impl AutoBlemishes {
    /// Check the settings (done for every project read).
    pub fn validate(&self) -> Result<(), SpotError> {
        if self.size.is_finite() && (0.0..=1.0).contains(&self.size) {
            Ok(())
        } else {
            Err(SpotError::Settings(format!(
                "blemish size {} is outside [0, 1]",
                self.size
            )))
        }
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum SpotError {
    #[error("{0} spots on one photo (limit {MAX_SPOTS})")]
    TooMany(usize),
    #[error("spot {index}: {what}")]
    Bad { index: usize, what: String },
    #[error("{0}")]
    Settings(String),
}

impl Spot {
    /// The source disc's centre, long-edge units.
    pub fn source(&self) -> [f32; 2] {
        [self.at[0] + self.offset[0], self.at[1] + self.offset[1]]
    }

    fn check(&self, index: usize) -> Result<(), SpotError> {
        let bad = |what: String| Err(SpotError::Bad { index, what });
        let finite = self
            .at
            .iter()
            .chain(&self.offset)
            .chain([&self.radius])
            .all(|v| v.is_finite());
        if !finite {
            return bad("a value is not a finite number".into());
        }
        // Long-edge units: both coordinates of a point on the photo are in
        // [0, 1].
        if !self.at.iter().all(|v| (0.0..=1.0).contains(v)) {
            return bad(format!("centre {:?} is off the photo", self.at));
        }
        if !(self.radius > 0.0 && self.radius <= MAX_SPOT_RADIUS) {
            return bad(format!(
                "radius {} is outside (0, {MAX_SPOT_RADIUS}]",
                self.radius
            ));
        }
        if !self.offset.iter().all(|v| (-1.0..=1.0).contains(v)) {
            return bad(format!("source offset {:?} is off the photo", self.offset));
        }
        Ok(())
    }
}

/// Check a photo's spots (done for every project read).
pub fn validate_spots(spots: &[Spot]) -> Result<(), SpotError> {
    if spots.len() > MAX_SPOTS {
        return Err(SpotError::TooMany(spots.len()));
    }
    spots.iter().enumerate().try_for_each(|(i, s)| s.check(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spot() -> Spot {
        Spot {
            at: [0.4, 0.3],
            radius: 0.01,
            offset: [0.03, 0.0],
            mode: SpotMode::Heal,
            auto: false,
        }
    }

    #[test]
    fn spots_round_trip_and_mode_defaults_to_heal() {
        let s = spot();
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<Spot>(&json).unwrap(), s);
        let old: Spot =
            serde_json::from_str(r#"{"at":[0.1,0.2],"radius":0.02,"offset":[0,0.05]}"#).unwrap();
        assert_eq!(old.mode, SpotMode::Heal);
        assert_eq!(old.source(), [0.1, 0.25]);
    }

    #[test]
    fn bad_spots_are_refused() {
        assert!(validate_spots(&[spot()]).is_ok());
        type Case = (fn(&mut Spot), &'static str);
        let cases: [Case; 6] = [
            (|s| s.radius = 0.0, "radius"),
            (|s| s.radius = 0.5, "radius"),
            (|s| s.at = [1.5, 0.2], "off the photo"),
            (|s| s.at = [-0.1, 0.2], "off the photo"),
            (|s| s.offset = [2.0, 0.0], "source offset"),
            (|s| s.offset = [f32::NAN, 0.0], "finite"),
        ];
        for (f, want) in cases {
            let mut s = spot();
            f(&mut s);
            let e = validate_spots(&[spot(), s]).unwrap_err().to_string();
            assert!(e.starts_with("spot 1:") && e.contains(want), "{e}");
        }
        assert!(validate_spots(&vec![spot(); MAX_SPOTS + 1]).is_err());
        assert!(
            serde_json::from_str::<Spot>(r#"{"at":[0,0],"radius":0.1,"offset":[0,0],"x":1}"#)
                .is_err()
        );
    }
}
