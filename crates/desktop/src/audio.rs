#[cfg(feature = "audio-cpal")]
mod imp {
    use anyhow::{Context, Result, anyhow};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{SampleFormat, StreamConfig};
    use live_translator_core::{AudioChunk, AudioPlayback, Clock, CoreError};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::thread::JoinHandle;

    /// Low-latency headphone output stream backed by `cpal` (WASAPI on Windows 11, ALSA/PipeWire on Linux).
    ///
    /// Owns the `!Send` `cpal::Stream` on a dedicated thread so `CpalHeadphonePlayback` is cleanly
    /// `Send + Sync` across all platforms (including Windows WASAPI COM threading rules).
    ///
    /// Key timing guarantee: `on_onset(clock.now_ms())` is invoked from inside the hardware audio
    /// output callback on the exact callback cycle that pulls the first sample of an utterance.
    pub struct CpalHeadphonePlayback {
        output_sample_rate: u32,
        shared: Arc<PlaybackShared>,
        shutdown_tx: Mutex<Option<mpsc::Sender<()>>>,
        owner_thread: Mutex<Option<JoinHandle<()>>>,
    }

    struct PlaybackShared {
        clock: Arc<dyn Clock>,
        state: Mutex<PlaybackQueue>,
        done_cvar: Condvar,
        cancelled: AtomicBool,
    }

    struct PlaybackQueue {
        /// Resampled mono f32 samples for the active utterance.
        samples: VecDeque<f32>,
        /// Fired once when the audio callback pulls the very first sample of the active utterance.
        pending_onset: Option<Box<dyn FnOnce(i64) + Send>>,
        /// True while an utterance is currently being drained by the audio callback.
        active: bool,
    }

    impl CpalHeadphonePlayback {
        pub fn open_default(clock: Arc<dyn Clock>) -> Result<Self> {
            let shared = Arc::new(PlaybackShared {
                clock,
                state: Mutex::new(PlaybackQueue {
                    samples: VecDeque::new(),
                    pending_onset: None,
                    active: false,
                }),
                done_cvar: Condvar::new(),
                cancelled: AtomicBool::new(false),
            });

            let (ready_tx, ready_rx) = mpsc::channel::<Result<u32, String>>();
            let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();
            let shared_thread = Arc::clone(&shared);

            let owner_thread = std::thread::Builder::new()
                .name("pontevoz-audio-out".into())
                .spawn(move || {
                    let init_res = (|| -> Result<(cpal::Stream, u32)> {
                        let host = cpal::default_host();
                        let device = host.default_output_device().ok_or_else(|| {
                            anyhow!("no default audio output device (headphones/speakers) found")
                        })?;
                        let supported = device
                            .default_output_config()
                            .context("querying default output config")?;
                        let output_sample_rate = supported.sample_rate().0;
                        let channels = supported.channels() as usize;
                        let sample_format = supported.sample_format();
                        let config: StreamConfig = supported.into();

                        let err_fn = |err| tracing::error!("audio output stream error: {err}");
                        let shared_cb = Arc::clone(&shared_thread);

                        let stream = match sample_format {
                            SampleFormat::F32 => device.build_output_stream(
                                &config,
                                move |data: &mut [f32], _| {
                                    fill_output_f32(&shared_cb, data, channels)
                                },
                                err_fn,
                                None,
                            )?,
                            SampleFormat::I16 => device.build_output_stream(
                                &config,
                                move |data: &mut [i16], _| {
                                    let mut tmp = vec![0.0f32; data.len()];
                                    fill_output_f32(&shared_cb, &mut tmp, channels);
                                    for (dst, src) in data.iter_mut().zip(tmp.iter()) {
                                        *dst = (src.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                                    }
                                },
                                err_fn,
                                None,
                            )?,
                            SampleFormat::U16 => device.build_output_stream(
                                &config,
                                move |data: &mut [u16], _| {
                                    let mut tmp = vec![0.0f32; data.len()];
                                    fill_output_f32(&shared_cb, &mut tmp, channels);
                                    for (dst, src) in data.iter_mut().zip(tmp.iter()) {
                                        *dst = ((src.clamp(-1.0, 1.0) * 0.5 + 0.5)
                                            * u16::MAX as f32)
                                            as u16;
                                    }
                                },
                                err_fn,
                                None,
                            )?,
                            other => {
                                return Err(anyhow!("unsupported output sample format: {other:?}"));
                            }
                        };

                        stream.play().context("starting audio output stream")?;
                        Ok((stream, output_sample_rate))
                    })();

                    match init_res {
                        Ok((_stream, sr)) => {
                            let _ = ready_tx.send(Ok(sr));
                            // Keep `_stream` alive on this thread until shutdown is signaled.
                            let _ = shutdown_rx.recv();
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                        }
                    }
                })
                .context("spawning audio output thread")?;

            let output_sample_rate = match ready_rx.recv() {
                Ok(Ok(sr)) => sr,
                Ok(Err(msg)) => {
                    let _ = owner_thread.join();
                    return Err(anyhow!("{msg}"));
                }
                Err(_) => {
                    let _ = owner_thread.join();
                    return Err(anyhow!("audio output thread exited unexpectedly"));
                }
            };

            Ok(Self {
                output_sample_rate,
                shared,
                shutdown_tx: Mutex::new(Some(shutdown_tx)),
                owner_thread: Mutex::new(Some(owner_thread)),
            })
        }
    }

    impl Drop for CpalHeadphonePlayback {
        fn drop(&mut self) {
            self.stop_and_flush();
            if let Ok(mut tx) = self.shutdown_tx.lock() {
                if let Some(sender) = tx.take() {
                    let _ = sender.send(());
                }
            }
            if let Ok(mut th) = self.owner_thread.lock() {
                if let Some(handle) = th.take() {
                    let _ = handle.join();
                }
            }
        }
    }

    fn fill_output_f32(shared: &PlaybackShared, out: &mut [f32], channels: usize) {
        let mut onset_to_fire: Option<(Box<dyn FnOnce(i64) + Send>, i64)> = None;
        let mut finished = false;

        {
            let mut q = shared.state.lock().unwrap();
            let frames = out.len() / channels.max(1);
            for frame_idx in 0..frames {
                if let Some(sample) = q.samples.pop_front() {
                    if let Some(cb) = q.pending_onset.take() {
                        onset_to_fire = Some((cb, shared.clock.now_ms()));
                    }
                    let base = frame_idx * channels;
                    for ch in 0..channels {
                        out[base + ch] = sample;
                    }
                } else {
                    let base = frame_idx * channels;
                    for ch in 0..channels {
                        out[base + ch] = 0.0;
                    }
                }
            }
            if q.active && q.samples.is_empty() {
                q.active = false;
                finished = true;
            }
        }

        if let Some((cb, onset_ms)) = onset_to_fire {
            cb(onset_ms);
        }
        if finished {
            shared.done_cvar.notify_all();
        }
    }

    impl AudioPlayback for CpalHeadphonePlayback {
        fn play_blocking(
            &self,
            _seq_id: u64,
            mut audio: AudioChunk,
            on_onset: Box<dyn FnOnce(i64) + Send>,
        ) -> Result<(), CoreError> {
            if audio.samples.is_empty() {
                return Ok(());
            }
            self.shared.cancelled.store(false, Ordering::SeqCst);

            let resampled =
                resample_mono(&audio.samples, audio.sample_rate, self.output_sample_rate);
            audio.wipe();

            let mut q = self.shared.state.lock().unwrap();
            if self.shared.cancelled.load(Ordering::SeqCst) {
                return Ok(());
            }
            q.samples.clear();
            q.samples.extend(resampled);
            q.pending_onset = Some(on_onset);
            q.active = true;

            while q.active && !self.shared.cancelled.load(Ordering::SeqCst) {
                q = self.shared.done_cvar.wait(q).unwrap();
            }
            Ok(())
        }

        fn stop_and_flush(&self) {
            self.shared.cancelled.store(true, Ordering::SeqCst);
            let mut q = self.shared.state.lock().unwrap();
            for s in &mut q.samples {
                *s = 0.0;
            }
            q.samples.clear();
            q.pending_onset = None;
            q.active = false;
            self.shared.done_cvar.notify_all();
        }
    }

    /// Low-latency microphone capture stream that delivers 16 kHz mono f32 chunks (80 ms / 1280 samples).
    pub struct CpalMicCapture {
        shutdown_tx: Option<mpsc::Sender<()>>,
        owner_thread: Option<JoinHandle<()>>,
    }

    impl CpalMicCapture {
        pub fn start<F>(on_frame_16k: F) -> Result<Self>
        where
            F: FnMut(&[f32]) + Send + 'static,
        {
            let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
            let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();

            let owner_thread = std::thread::Builder::new()
                .name("pontevoz-audio-in".into())
                .spawn(move || {
                    let init_res = (|| -> Result<cpal::Stream> {
                        let host = cpal::default_host();
                        let device = host
                            .default_input_device()
                            .ok_or_else(|| anyhow!("no default microphone device found"))?;
                        let supported = device
                            .default_input_config()
                            .context("querying default input config")?;
                        let input_sr = supported.sample_rate().0;
                        let channels = supported.channels() as usize;
                        let sample_format = supported.sample_format();
                        let config: StreamConfig = supported.into();

                        let state = Arc::new(Mutex::new(MicAccum {
                            buf_16k: Vec::with_capacity(2560),
                            on_frame: Box::new(on_frame_16k),
                        }));
                        let err_fn = |err| tracing::error!("mic capture stream error: {err}");

                        let stream = match sample_format {
                            SampleFormat::F32 => {
                                let st = Arc::clone(&state);
                                device.build_input_stream(
                                    &config,
                                    move |data: &[f32], _| {
                                        push_mic_f32(&st, data, channels, input_sr)
                                    },
                                    err_fn,
                                    None,
                                )?
                            }
                            SampleFormat::I16 => {
                                let st = Arc::clone(&state);
                                device.build_input_stream(
                                    &config,
                                    move |data: &[i16], _| {
                                        let tmp: Vec<f32> =
                                            data.iter().map(|&v| v as f32 / 32768.0).collect();
                                        push_mic_f32(&st, &tmp, channels, input_sr);
                                    },
                                    err_fn,
                                    None,
                                )?
                            }
                            SampleFormat::U16 => {
                                let st = Arc::clone(&state);
                                device.build_input_stream(
                                    &config,
                                    move |data: &[u16], _| {
                                        let tmp: Vec<f32> = data
                                            .iter()
                                            .map(|&v| (v as f32 / 65535.0) * 2.0 - 1.0)
                                            .collect();
                                        push_mic_f32(&st, &tmp, channels, input_sr);
                                    },
                                    err_fn,
                                    None,
                                )?
                            }
                            other => {
                                return Err(anyhow!("unsupported mic sample format: {other:?}"));
                            }
                        };

                        stream
                            .play()
                            .context("starting microphone capture stream")?;
                        Ok(stream)
                    })();

                    match init_res {
                        Ok(_stream) => {
                            let _ = ready_tx.send(Ok(()));
                            let _ = shutdown_rx.recv();
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                        }
                    }
                })
                .context("spawning microphone capture thread")?;

            match ready_rx.recv() {
                Ok(Ok(())) => Ok(Self {
                    shutdown_tx: Some(shutdown_tx),
                    owner_thread: Some(owner_thread),
                }),
                Ok(Err(msg)) => {
                    let _ = owner_thread.join();
                    Err(anyhow!("{msg}"))
                }
                Err(_) => {
                    let _ = owner_thread.join();
                    Err(anyhow!("microphone capture thread exited unexpectedly"))
                }
            }
        }
    }

    impl Drop for CpalMicCapture {
        fn drop(&mut self) {
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
            if let Some(handle) = self.owner_thread.take() {
                let _ = handle.join();
            }
        }
    }

    struct MicAccum {
        buf_16k: Vec<f32>,
        on_frame: Box<dyn FnMut(&[f32]) + Send>,
    }

    fn push_mic_f32(st: &Mutex<MicAccum>, data: &[f32], channels: usize, input_sr: u32) {
        let ch = channels.max(1);
        let mono: Vec<f32> = if ch == 1 {
            data.to_vec()
        } else {
            data.chunks(ch)
                .map(|f| f.iter().sum::<f32>() / ch as f32)
                .collect()
        };
        let resampled = resample_mono(&mono, input_sr, 16_000);
        let mut guard = st.lock().unwrap();
        guard.buf_16k.extend_from_slice(&resampled);

        // Emit 80ms (1280 samples @ 16 kHz) streaming frames.
        const CHUNK_SAMPLES: usize = 1280;
        while guard.buf_16k.len() >= CHUNK_SAMPLES {
            let chunk: Vec<f32> = guard.buf_16k.drain(..CHUNK_SAMPLES).collect();
            (guard.on_frame)(&chunk);
        }
    }

    fn resample_mono(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
        if src_sr == dst_sr || input.is_empty() || src_sr == 0 || dst_sr == 0 {
            return input.to_vec();
        }
        let ratio = src_sr as f64 / dst_sr as f64;
        let out_len = ((input.len() as f64) / ratio).floor().max(1.0) as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx = (pos as usize).min(input.len() - 1);
            let frac = (pos - idx as f64) as f32;
            let s0 = input[idx];
            let s1 = input.get(idx + 1).copied().unwrap_or(s0);
            out.push(s0 + (s1 - s0) * frac);
        }
        out
    }
}

#[cfg(not(feature = "audio-cpal"))]
mod imp {
    use anyhow::{Result, bail};
    use live_translator_core::{AudioChunk, AudioPlayback, Clock, CoreError};
    use std::sync::Arc;

    pub struct CpalHeadphonePlayback;

    impl CpalHeadphonePlayback {
        pub fn open_default(_clock: Arc<dyn Clock>) -> Result<Self> {
            bail!("desktop binary was built without the `audio-cpal` feature")
        }
    }

    impl AudioPlayback for CpalHeadphonePlayback {
        fn play_blocking(
            &self,
            _seq_id: u64,
            _audio: AudioChunk,
            _on_onset: Box<dyn FnOnce(i64) + Send>,
        ) -> Result<(), CoreError> {
            Err(CoreError::Playback("audio-cpal disabled".into()))
        }

        fn stop_and_flush(&self) {}
    }

    pub struct CpalMicCapture;

    impl CpalMicCapture {
        pub fn start<F>(_on_frame_16k: F) -> Result<Self>
        where
            F: FnMut(&[f32]) + Send + 'static,
        {
            bail!("desktop binary was built without the `audio-cpal` feature")
        }
    }
}

pub use imp::{CpalHeadphonePlayback, CpalMicCapture};
