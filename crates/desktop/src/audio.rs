#[cfg(feature = "audio-cpal")]
mod imp {
    use anyhow::{Context, Result, anyhow};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{FromSample, Sample, SampleFormat, StreamConfig};
    use live_translator_core::{AudioChunk, AudioPlayback, Clock, CoreError};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::thread::JoinHandle;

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
        samples: VecDeque<f32>,
        pending_onset: Option<Box<dyn FnOnce(i64) + Send>>,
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

                        macro_rules! output_stream {
                            ($sample:ty) => {
                                device.build_output_stream(
                                    &config,
                                    move |data: &mut [$sample], info: &cpal::OutputCallbackInfo| {
                                        let ts = info.timestamp();
                                        let device_latency_ms = ts
                                            .playback
                                            .duration_since(&ts.callback)
                                            .map_or(0, |d| d.as_millis().min(2000) as i64);
                                        fill_output(
                                            &shared_cb,
                                            data,
                                            channels,
                                            output_sample_rate,
                                            device_latency_ms,
                                        );
                                    },
                                    err_fn,
                                    None,
                                )?
                            };
                        }

                        let stream = match sample_format {
                            SampleFormat::F32 => output_stream!(f32),
                            SampleFormat::F64 => output_stream!(f64),
                            SampleFormat::I8 => output_stream!(i8),
                            SampleFormat::I16 => output_stream!(i16),
                            SampleFormat::I32 => output_stream!(i32),
                            SampleFormat::I64 => output_stream!(i64),
                            SampleFormat::U8 => output_stream!(u8),
                            SampleFormat::U16 => output_stream!(u16),
                            SampleFormat::U32 => output_stream!(u32),
                            SampleFormat::U64 => output_stream!(u64),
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

    /// `device_latency_ms`: how long until the first frame of `out` is audible, as
    /// predicted by the host. The onset is reported for when the phrase's first
    /// sample is heard, not when it is handed to the driver.
    fn fill_output<T: Sample + FromSample<f32>>(
        shared: &PlaybackShared,
        out: &mut [T],
        channels: usize,
        sample_rate: u32,
        device_latency_ms: i64,
    ) {
        let mut onset_to_fire: Option<(Box<dyn FnOnce(i64) + Send>, i64)> = None;
        let mut finished = false;

        {
            let mut q = shared.state.lock().unwrap();
            for (index, frame) in out.chunks_exact_mut(channels).enumerate() {
                let sample = if let Some(sample) = q.samples.pop_front() {
                    if let Some(cb) = q.pending_onset.take() {
                        let offset_ms = index as i64 * 1000 / i64::from(sample_rate.max(1));
                        onset_to_fire =
                            Some((cb, shared.clock.now_ms() + device_latency_ms + offset_ms));
                    }
                    T::from_sample(sample.clamp(-1.0, 1.0 - f32::EPSILON))
                } else {
                    T::EQUILIBRIUM
                };
                frame.fill(sample);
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

    const MIC_FRAME_SAMPLES: usize = 1280;
    /// ~3 s of 80 ms frames. ASR decodes in bursts (one encoder chunk, or a pause
    /// flush) while MT/TTS compete for the CPU; dropped frames corrupt recognition,
    /// so buffer generously and let the stale-audio rule absorb any lag.
    const MIC_QUEUE_FRAMES: usize = 38;
    type MicFrame = ([f32; MIC_FRAME_SAMPLES], i64);

    pub struct CpalMicCapture {
        shutdown_tx: Option<mpsc::Sender<()>>,
        owner_thread: Option<JoinHandle<()>>,
        ingest_thread: Option<JoinHandle<()>>,
        ingest_cancelled: Arc<AtomicBool>,
    }

    impl CpalMicCapture {
        pub fn start<F>(clock: Arc<dyn Clock>, mut on_frame_16k: F) -> Result<Self>
        where
            F: FnMut(&[f32], i64) + Send + 'static,
        {
            let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
            let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();

            let (frame_tx, frame_rx) = mpsc::sync_channel::<MicFrame>(MIC_QUEUE_FRAMES);
            let ingest_cancelled = Arc::new(AtomicBool::new(false));
            let worker_cancelled = Arc::clone(&ingest_cancelled);
            let ingest_thread = std::thread::Builder::new()
                .name("pontevoz-audio-ingest".into())
                .spawn(move || {
                    while let Ok((frame, end_ms)) = frame_rx.recv() {
                        if worker_cancelled.load(Ordering::Relaxed) {
                            break;
                        }
                        on_frame_16k(&frame, end_ms);
                    }
                })
                .context("spawning microphone ingest thread")?;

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

                        let err_fn = |err| tracing::error!("mic capture stream error: {err}");

                        macro_rules! input_stream {
                            ($sample:ty) => {{
                                let mut state = MicAccum::new(input_sr, clock, frame_tx);
                                device.build_input_stream(
                                    &config,
                                    move |data: &[$sample], info: &cpal::InputCallbackInfo| {
                                        let ts = info.timestamp();
                                        let capture_lag_ms = ts
                                            .callback
                                            .duration_since(&ts.capture)
                                            .map(|d| d.as_millis().min(2000) as i64);
                                        state.push(
                                            data,
                                            channels,
                                            Sample::to_sample::<f32>,
                                            capture_lag_ms,
                                        );
                                    },
                                    err_fn,
                                    None,
                                )?
                            }};
                        }

                        let stream = match sample_format {
                            SampleFormat::F32 => input_stream!(f32),
                            SampleFormat::F64 => input_stream!(f64),
                            SampleFormat::I8 => input_stream!(i8),
                            SampleFormat::I16 => input_stream!(i16),
                            SampleFormat::I32 => input_stream!(i32),
                            SampleFormat::I64 => input_stream!(i64),
                            SampleFormat::U8 => input_stream!(u8),
                            SampleFormat::U16 => input_stream!(u16),
                            SampleFormat::U32 => input_stream!(u32),
                            SampleFormat::U64 => input_stream!(u64),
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
                    ingest_thread: Some(ingest_thread),
                    ingest_cancelled,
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
            self.ingest_cancelled.store(true, Ordering::Relaxed);
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
            if let Some(handle) = self.owner_thread.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.ingest_thread.take() {
                let _ = handle.join();
            }
        }
    }

    struct MicAccum {
        frame: [f32; MIC_FRAME_SAMPLES],
        len: usize,
        input_rate: u32,
        filled: u32,
        sum: f32,
        clock: Arc<dyn Clock>,
        frame_tx: mpsc::SyncSender<MicFrame>,
        dropped_frames: u64,
    }

    impl MicAccum {
        fn new(
            input_rate: u32,
            clock: Arc<dyn Clock>,
            frame_tx: mpsc::SyncSender<MicFrame>,
        ) -> Self {
            Self {
                frame: [0.0; MIC_FRAME_SAMPLES],
                len: 0,
                input_rate,
                filled: 0,
                sum: 0.0,
                clock,
                frame_tx,
                dropped_frames: 0,
            }
        }

        /// `capture_lag_ms`: how long before this callback the first frame of `data`
        /// was captured, if the host reports it. Without it, the last frame is
        /// assumed to have been captured just now.
        fn push<T: Copy>(
            &mut self,
            data: &[T],
            channels: usize,
            to_float: impl Fn(T) -> f32,
            capture_lag_ms: Option<i64>,
        ) {
            let frames = data.len() / channels;
            let callback_ms = self.clock.now_ms();
            let rate = i64::from(self.input_rate);
            for (index, input) in data.chunks_exact(channels).enumerate() {
                let mono = input.iter().copied().map(&to_float).sum::<f32>() / channels as f32;
                let mut remaining = 16_000;
                while remaining > 0 {
                    let take = remaining.min(self.input_rate - self.filled);
                    self.filled += take;
                    self.sum += mono * take as f32;
                    remaining -= take;
                    if self.filled == self.input_rate {
                        self.frame[self.len] = self.sum / self.input_rate as f32;
                        self.sum = 0.0;
                        self.filled = 0;
                        self.len += 1;
                        if self.len == MIC_FRAME_SAMPLES {
                            let end_ms = match capture_lag_ms {
                                Some(lag) => callback_ms - lag + (index as i64 + 1) * 1000 / rate,
                                None => callback_ms - (frames - index - 1) as i64 * 1000 / rate,
                            };
                            if let Err(mpsc::TrySendError::Full(_)) =
                                self.frame_tx.try_send((self.frame, end_ms))
                            {
                                self.dropped_frames += 1;
                                if self.dropped_frames.is_power_of_two() {
                                    tracing::warn!(
                                        dropped_frames = self.dropped_frames,
                                        "ASR is falling behind the microphone; dropping audio"
                                    );
                                }
                            }
                            self.len = 0;
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        struct TestClock;

        impl Clock for TestClock {
            fn now_ms(&self) -> i64 {
                1000
            }
        }

        #[test]
        fn capture_resamples_stereo_across_uneven_callbacks() {
            let (tx, rx) = mpsc::sync_channel(4);
            let mut capture = MicAccum::new(44_100, Arc::new(TestClock), tx);
            let stereo: Vec<_> = (0..7056).flat_map(|_| [16_384_i16, 8192]).collect();
            for callback in stereo.chunks(254) {
                capture.push(callback, 2, |sample| f32::from(sample) / 32768.0, None);
            }

            for _ in 0..2 {
                let (frame, _) = rx.try_recv().unwrap();
                assert!(frame.iter().all(|&sample| sample == 0.375));
            }
            assert!(rx.try_recv().is_err());
            assert_eq!(capture.len, 0);
            assert_eq!(capture.filled, 0);
        }

        #[test]
        fn frames_are_stamped_with_capture_time_when_the_host_reports_it() {
            let (tx, rx) = mpsc::sync_channel(4);
            let mut capture = MicAccum::new(16_000, Arc::new(TestClock), tx);
            let mono = vec![0_i16; MIC_FRAME_SAMPLES];

            // Host says the buffer's first sample was captured 300 ms before the
            // callback (clock reads 1000): the 80 ms frame ends at 700 + 80.
            capture.push(&mono, 1, |s| f32::from(s), Some(300));
            assert_eq!(rx.try_recv().unwrap().1, 780);

            // Without a host timestamp the last sample is assumed captured now.
            capture.push(&mono, 1, |s| f32::from(s), None);
            assert_eq!(rx.try_recv().unwrap().1, 1000);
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
        pub fn start<F>(_clock: Arc<dyn Clock>, _on_frame_16k: F) -> Result<Self>
        where
            F: FnMut(&[f32], i64) + Send + 'static,
        {
            bail!("desktop binary was built without the `audio-cpal` feature")
        }
    }
}

pub use imp::{CpalHeadphonePlayback, CpalMicCapture};
