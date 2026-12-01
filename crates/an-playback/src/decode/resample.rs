use std::f64::consts::PI;

const PHASES: usize = 1024;

/// Streaming Blackman-windowed sinc. Integer phase accumulation makes chunk
/// boundaries immaterial. Odd reflection at the track edges preserves the
/// endpoint level and slope without inserting silence into the filter history.
pub(crate) struct Sinc {
    from: u32,
    to: u32,
    channels: usize,
    radius: usize,
    kernels: Vec<f32>,
    samples: Vec<f32>,
    base: u64,
    input: u64,
    output: u64,
}

impl Sinc {
    pub fn new(from: u32, to: u32, channels: usize) -> Self {
        let cutoff = (f64::from(to) / f64::from(from)).min(1.0) * 0.95;
        let radius = ((32.0 / cutoff).ceil() as usize).min(512);
        let taps = 2 * radius + 1;
        let kernels = (0..=PHASES)
            .flat_map(|phase| {
                let fraction = phase as f64 / PHASES as f64;
                let mut weights: Vec<_> = (0..taps)
                    .map(|tap| {
                        let x = tap as f64 - radius as f64 - fraction;
                        let y = PI * x / radius as f64;
                        let arg = PI * cutoff * x;
                        let sinc = if arg == 0.0 { 1.0 } else { arg.sin() / arg };
                        let window = if y.abs() <= PI {
                            0.42 + 0.5 * y.cos() + 0.08 * (2.0 * y).cos()
                        } else {
                            0.0
                        };
                        sinc * window
                    })
                    .collect();
                let sum: f64 = weights.iter().sum();
                weights.iter_mut().for_each(|weight| *weight /= sum);
                weights.into_iter().map(|weight| weight as f32)
            })
            .collect();
        Self {
            from,
            to,
            channels,
            radius,
            kernels,
            samples: Vec::new(),
            base: 0,
            input: 0,
            output: 0,
        }
    }

    pub fn push(&mut self, samples: &[f32], eof: bool) -> Vec<f32> {
        self.input += (samples.len() / self.channels) as u64;
        self.samples.extend_from_slice(samples);
        let mut result = Vec::new();
        let total = scale_round(self.input, self.to, self.from);
        let taps = self.radius * 2 + 1;
        while self.output < total {
            let index = u128::from(self.output) * u128::from(self.from);
            let center = (index / u128::from(self.to)) as u64;
            if !eof && center + self.radius as u64 >= self.input {
                break;
            }
            let rem = (index % u128::from(self.to)) as usize;
            let phase = (rem * PHASES + self.to as usize / 2) / self.to as usize;
            let kernel = &self.kernels[phase * taps..][..taps];
            let start = center as i64 - self.radius as i64;
            let old_len = result.len();
            result.resize(old_len + self.channels, 0.0);
            for (tap, &weight) in kernel.iter().enumerate() {
                let source = start + tap as i64;
                if (0..self.input as i64).contains(&source) {
                    for (out, &value) in result[old_len..].iter_mut().zip(self.frame(source as u64))
                    {
                        *out += value * weight;
                    }
                } else {
                    let edge = if source < 0 { 0 } else { self.input - 1 };
                    let mirror = (2 * edge as i64 - source).clamp(0, self.input as i64 - 1) as u64;
                    for ((out, &edge), &mirror) in result[old_len..]
                        .iter_mut()
                        .zip(self.frame(edge))
                        .zip(self.frame(mirror))
                    {
                        *out += (2.0 * edge - mirror) * weight;
                    }
                }
            }
            self.output += 1;
        }
        // Retain enough history for the next convolution and a reflected tail.
        let center = (u128::from(self.output) * u128::from(self.from) / u128::from(self.to)) as u64;
        let keep = center
            .min(self.input)
            .saturating_sub(self.radius as u64 + 2);
        let discard = (keep - self.base) as usize * self.channels;
        self.samples.drain(..discard);
        self.base = keep;
        result
    }

    fn frame(&self, index: u64) -> &[f32] {
        let offset = (index - self.base) as usize * self.channels;
        &self.samples[offset..][..self.channels]
    }
}

pub(crate) fn scale_round(frames: u64, numerator: u32, denominator: u32) -> u64 {
    ((u128::from(frames) * u128::from(numerator) + u128::from(denominator / 2))
        / u128::from(denominator)) as u64
}
