use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

use wasapi::{
    AudioClient, AudioClock, Device, DeviceEnumerator, DeviceEventCallbacks,
    DeviceEventRegistration, DeviceState, Direction, Handle, Role, SampleType, ShareMode,
    StreamMode, WasapiError, WaveFormat,
};
use windows::{
    Win32::{
        Foundation::HANDLE,
        Media::Audio::IAudioRenderClient,
        System::Threading::{AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW},
    },
    core::w,
};

use super::{AudioFormat, AudioOutput, Encoding, OutputStream, RenderTick, WasapiMode, WasapiSink};
use crate::Error;

struct Com;

impl Drop for Com {
    fn drop(&mut self) {
        unsafe { wasapi::deinitialize() };
    }
}

struct Mmcss(HANDLE);

impl Drop for Mmcss {
    fn drop(&mut self) {
        let _ = unsafe { AvRevertMmThreadCharacteristics(self.0) };
    }
}

const DEFAULT_CHANGED: u8 = 1;
const DEVICE_LOST: u8 = 2;

impl AudioOutput for WasapiSink {
    fn open(&mut self, preferred: AudioFormat) -> Result<Box<dyn OutputStream>, Error> {
        wasapi::initialize_mta().ok().map_err(windows_error)?;
        let com = Com;
        let enumerator = DeviceEnumerator::new().map_err(wasapi_error)?;
        let device = enumerator
            .get_default_device(Direction::Render)
            .map_err(wasapi_error)?;
        let id = device.get_id().map_err(wasapi_error)?;
        let signal = Arc::new(AtomicU8::new(0));
        let mut callbacks = DeviceEventCallbacks::new();
        let (changed, default_id) = (signal.clone(), id.clone());
        callbacks.set_default_device_callback(move |direction, role, new_id| {
            if direction == Direction::Render
                && matches!(role, Role::Console)
                && new_id.as_ref() != Some(&default_id)
            {
                changed.fetch_or(DEFAULT_CHANGED, Ordering::Release);
            }
        });
        let (state, active_id) = (signal.clone(), id.clone());
        callbacks.set_device_state_callback(move |id, device_state| {
            if id == active_id && !matches!(device_state, DeviceState::Active) {
                state.fetch_or(DEVICE_LOST, Ordering::Release);
            }
        });
        let (removed, removed_id) = (signal.clone(), id.clone());
        callbacks.set_device_removed_callback(move |id| {
            if id == removed_id {
                removed.fetch_or(DEVICE_LOST, Ordering::Release);
            }
        });
        let registration = enumerator
            .register_notification_callback(callbacks)
            .map_err(wasapi_error)?;
        // Cover a default-endpoint change between enumeration and registration.
        let current = enumerator
            .get_default_device(Direction::Render)
            .map_err(wasapi_error)?;
        if current.get_id().map_err(wasapi_error)? != id {
            return Err(Error::DeviceChanged);
        }

        let (client, format, encoding, period) = open_client(&device, preferred, self.mode)?;
        let event = client.set_get_eventhandle().map_err(wasapi_error)?;
        let render: IAudioRenderClient =
            unsafe { client.as_iaudioclient().GetService() }.map_err(windows_error)?;
        let clock = client.get_audioclock().map_err(wasapi_error)?;
        let frequency = clock.get_frequency().map_err(wasapi_error)?;
        if frequency == 0 {
            return Err(Error::Output("WASAPI clock frequency is zero".into()));
        }
        let buffer_frames = client.get_buffer_size().map_err(wasapi_error)? as usize;
        let mmcss = Mmcss(
            unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut 0) }
                .map_err(windows_error)?,
        );
        Ok(Box::new(Stream {
            client,
            event,
            render,
            clock,
            frequency,
            format,
            encoding,
            period,
            buffer_frames,
            exclusive: self.mode == WasapiMode::Exclusive,
            running: false,
            signal,
            _registration: registration,
            _mmcss: mmcss,
            _com: com,
        }))
    }
}

fn open_client(
    device: &Device,
    preferred: AudioFormat,
    mode: WasapiMode,
) -> Result<(AudioClient, AudioFormat, Encoding, Duration), Error> {
    let query = device.get_iaudioclient().map_err(wasapi_error)?;
    let mix = query.get_mixformat().map_err(wasapi_error)?;
    let mixer_format = AudioFormat {
        sample_rate: mix.get_samplespersec(),
        channels: mix.get_nchannels(),
    };
    let (default_period, _) = query.get_device_period().map_err(wasapi_error)?;
    let output_formats = [preferred, mixer_format];
    let mut failure = Error::Output("endpoint does not support a usable WASAPI format".into());
    for (index, format) in output_formats.into_iter().enumerate() {
        if index != 0 && format == preferred {
            break;
        }
        let encodings: &[_] = match mode {
            WasapiMode::Shared => &[Encoding::Float32],
            WasapiMode::Exclusive => &[
                Encoding::Float32,
                Encoding::Pcm24In32,
                Encoding::Pcm32,
                Encoding::Pcm24,
                Encoding::Pcm16,
            ],
        };
        for &encoding in encodings {
            let (bits, valid, kind) = match encoding {
                Encoding::Float32 => (32, 32, SampleType::Float),
                Encoding::Pcm24In32 => (32, 24, SampleType::Int),
                _ => (encoding.bytes() * 8, encoding.bytes() * 8, SampleType::Int),
            };
            let wave = WaveFormat::new(
                bits,
                valid,
                kind,
                format.sample_rate as usize,
                usize::from(format.channels),
                None,
            );
            let basic = wave.to_waveformatex().ok();
            let candidates = [
                Some(&wave),
                basic.as_ref().filter(|_| mode == WasapiMode::Exclusive),
            ];
            for candidate in candidates.into_iter().flatten() {
                let stream_mode = match mode {
                    WasapiMode::Shared => StreamMode::EventsShared {
                        autoconvert: true,
                        buffer_duration_hns: default_period * 2,
                    },
                    WasapiMode::Exclusive => {
                        if let Err(error) = query.is_supported(candidate, ShareMode::Exclusive) {
                            let error = wasapi_error(error);
                            if matches!(error, Error::DeviceLost(_)) {
                                return Err(error);
                            }
                            continue;
                        }
                        let period_hns = query
                            .calculate_aligned_period_near(default_period, Some(128), candidate)
                            .map_err(wasapi_error)?;
                        StreamMode::EventsExclusive { period_hns }
                    }
                };
                let mut client = device.get_iaudioclient().map_err(wasapi_error)?;
                match client.initialize_client(candidate, Direction::Render, stream_mode, None) {
                    Ok(()) => {
                        let period = match stream_mode {
                            StreamMode::EventsExclusive { period_hns } => duration(period_hns)?,
                            _ => match client.get_current_shared_mode_engine_period() {
                                Ok((engine_format, frames)) if frames > 0 => {
                                    Duration::from_secs_f64(
                                        f64::from(frames)
                                            / f64::from(engine_format.get_samplespersec()),
                                    )
                                }
                                _ => duration(default_period)?,
                            },
                        };
                        return Ok((client, format, encoding, period));
                    }
                    Err(error) => {
                        failure = wasapi_error(error);
                        if matches!(failure, Error::DeviceLost(_)) {
                            return Err(failure);
                        }
                    }
                }
            }
        }
    }
    Err(failure)
}

fn duration(hns: i64) -> Result<Duration, Error> {
    if hns <= 0 {
        return Err(Error::Output("WASAPI reported a nonpositive period".into()));
    }
    Ok(Duration::from_nanos(hns as u64 * 100))
}

struct Stream {
    client: AudioClient,
    event: Handle,
    render: IAudioRenderClient,
    clock: AudioClock,
    frequency: u64,
    format: AudioFormat,
    encoding: Encoding,
    period: Duration,
    buffer_frames: usize,
    exclusive: bool,
    running: bool,
    signal: Arc<AtomicU8>,
    _registration: DeviceEventRegistration,
    _mmcss: Mmcss,
    _com: Com,
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.running {
            let _ = self.client.stop_stream();
        }
    }
}

impl OutputStream for Stream {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn encoding(&self) -> Encoding {
        self.encoding
    }

    fn buffer_frames(&self) -> usize {
        self.buffer_frames
    }

    fn period(&self) -> Duration {
        self.period
    }

    fn start(&mut self) -> Result<(), Error> {
        self.client.start_stream().map_err(wasapi_error)?;
        self.running = true;
        Ok(())
    }

    fn pause(&mut self) -> Result<(), Error> {
        self.client.stop_stream().map_err(wasapi_error)?;
        self.running = false;
        Ok(())
    }

    fn wait(&mut self, timeout: Duration) -> Result<Option<RenderTick>, Error> {
        match self.event.wait_for_event(timeout.as_millis() as u32) {
            Ok(()) => {}
            Err(WasapiError::EventTimeout) => {
                // Some invalidations stop event delivery without changing the endpoint ID.
                self.clock.get_position().map_err(wasapi_error)?;
                return Ok(None);
            }
            Err(error) => return Err(wasapi_error(error)),
        }
        let available = if self.exclusive {
            self.buffer_frames
        } else {
            let padding = self.client.get_current_padding().map_err(wasapi_error)? as usize;
            self.buffer_frames.saturating_sub(padding)
        };
        let (position, _) = self.clock.get_position().map_err(wasapi_error)?;
        let device_frame = (u128::from(position) * u128::from(self.format.sample_rate)
            / u128::from(self.frequency)) as u64;
        Ok(Some(RenderTick {
            device_frame,
            available_frames: available,
        }))
    }

    fn submit(&mut self, frames: usize, fill: &mut dyn FnMut(&mut [u8])) -> Result<(), Error> {
        let bytes = frames * usize::from(self.format.channels) * self.encoding.bytes();
        // GetBuffer grants access to exactly this frame range until ReleaseBuffer.
        // Always send PCM bytes, including when every sample is zero.
        unsafe {
            let data = self
                .render
                .GetBuffer(frames as u32)
                .map_err(windows_error)?;
            fill(std::slice::from_raw_parts_mut(data, bytes));
            self.render
                .ReleaseBuffer(frames as u32, 0)
                .map_err(windows_error)?;
        }
        Ok(())
    }

    fn check_device(&self) -> Result<(), Error> {
        match self.signal.load(Ordering::Acquire) {
            signal if signal & DEVICE_LOST != 0 => {
                Err(Error::DeviceLost("endpoint was removed or disabled".into()))
            }
            signal if signal & DEFAULT_CHANGED != 0 => Err(Error::DeviceChanged),
            _ => Ok(()),
        }
    }
}

fn wasapi_error(error: WasapiError) -> Error {
    match error {
        WasapiError::Windows(error) => windows_error(error),
        WasapiError::DeviceNotFound(_) => Error::DeviceLost(error.to_string()),
        _ => Error::Output(error.to_string()),
    }
}

fn windows_error(error: windows::core::Error) -> Error {
    // Device invalidated, service stopped, resources invalidated, or no default endpoint.
    match error.code().0 as u32 {
        0x8889_0004 | 0x8889_0010 | 0x8889_0026 | 0x8007_0490 => {
            Error::DeviceLost(error.to_string())
        }
        _ => Error::Output(error.to_string()),
    }
}
