use std::f64::consts::TAU;

use crate::Error;

/// A peaking parametric EQ band. Frequencies above a track's Nyquist limit are bypassed.
#[derive(Clone, Copy, Debug)]
pub struct EqBand {
    pub frequency_hz: f64,
    pub q: f64,
    pub gain_db: f64,
}

impl EqBand {
    pub(crate) fn validate(self) -> Result<(), Error> {
        if self.frequency_hz.is_finite()
            && self.frequency_hz > 0.0
            && (0.01..=100.0).contains(&self.q)
            && (-60.0..=60.0).contains(&self.gain_db)
        {
            return Ok(());
        }
        Err(Error::Invalid("invalid parametric EQ band"))
    }
}

struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    state: Vec<[f64; 2]>,
}

impl Biquad {
    fn peak(band: EqBand, rate: u32, channels: usize) -> Option<Self> {
        if band.frequency_hz >= f64::from(rate) * 0.5 || band.gain_db == 0.0 {
            return None;
        }
        let (sin, cos) = (TAU * band.frequency_hz / f64::from(rate)).sin_cos();
        let alpha = sin / (2.0 * band.q);
        let amplitude = 10.0_f64.powf(band.gain_db / 40.0);
        let a0 = 1.0 + alpha / amplitude;
        Some(Self {
            b: [
                (1.0 + alpha * amplitude) / a0,
                -2.0 * cos / a0,
                (1.0 - alpha * amplitude) / a0,
            ],
            a: [-2.0 * cos / a0, (1.0 - alpha / amplitude) / a0],
            state: vec![[0.0; 2]; channels],
        })
    }
}

pub(crate) struct Eq(Vec<Biquad>);

impl Eq {
    pub(crate) fn new(bands: &[EqBand], rate: u32, channels: usize) -> Self {
        Self(
            bands
                .iter()
                .filter_map(|band| Biquad::peak(*band, rate, channels))
                .collect(),
        )
    }

    pub(crate) fn apply(&mut self, samples: &mut [f32]) {
        for band in &mut self.0 {
            for frame in samples.chunks_exact_mut(band.state.len()) {
                for (sample, state) in frame.iter_mut().zip(&mut band.state) {
                    let input = f64::from(*sample);
                    let output = band.b[0] * input + state[0];
                    state[0] = band.b[1] * input - band.a[0] * output + state[1];
                    state[1] = band.b[2] * input - band.a[1] * output;
                    *sample = output as f32;
                }
            }
        }
    }
}
