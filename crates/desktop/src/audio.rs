#[cfg(feature = "audio-cpal")]
mod imp {
    use anyhow::{Context, Result, anyhow};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{FromSample, Sample, SampleFormat, StreamConfig};
    use live_translator_core::{AudioChunk, AudioPlayback, Clock, CoreError};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread::{JoinHandle, sleep};
    use std::time::Duration;

    /// One-shot onset handoff from the audio callback to a non-RT thread.
    /// The platform onset closure may lock, serialize JSON, write to disk and
    /// repaint (desktop sinks do all four), so it must never run on the CPAL
    /// callback thread — only its computed timestamp and a pointer travel here.
    enum OnsetEvent {
        Fire(usize, i64),
        Discard(usize),
    }

    /// Minimal lock-free single-producer/single-consumer ring buffer of f32
    /// samples. The producer is the playback worker thread (`play_blocking`);
    /// the consumer is the CPAL output callback. Neither side locks or
    /// allocates per sample: the callback only moves atomic cursors and copies
    /// one slot.
    ///
    /// # Safety of sharing the raw buffer
    /// Exactly one thread ever calls `push` (the producer) and exactly one ever
    /// calls `pop`/`drain` (the consumer). The producer writes only the slot at
    /// `head` and then publishes it with a `Release` store; the consumer reads
    /// only slots below `head` after an `Acquire` load, so every read is
    /// happens-after its write. The consumer's `Release` store on `tail` lets
    /// the producer's `Acquire` load observe reclaimed slots. No two threads
    /// touch the same slot at the same instant, so the raw pointer is sound.
    struct SpscRing {
        buf: *mut f32,
        cap: usize,
        mask: usize,
        head: AtomicUsize,
        tail: AtomicUsize,
    }

    // SAFETY: see the type-level note — single producer, single consumer, with
    // Release/Acquire handoff on the head/tail cursors.
    unsafe impl Send for SpscRing {}
    unsafe impl Sync for SpscRing {}

    impl SpscRing {
        fn new(capacity: usize) -> Self {
            let cap = capacity.next_power_of_two().max(2);
            let layout = std::alloc::Layout::array::<f32>(cap).expect("ring layout overflow");
            // SAFETY: `layout` is valid (non-zero size, cap >= 2).
            let buf = unsafe { std::alloc::alloc_zeroed(layout) as *mut f32 };
            assert!(!buf.is_null(), "SpscRing allocation failed");
            Self {
                buf,
                cap,
                mask: cap - 1,
                head: AtomicUsize::new(0),
                tail: AtomicUsize::new(0),
            }
        }

        fn is_empty(&self) -> bool {
            self.tail.load(Ordering::Acquire) == self.head.load(Ordering::Acquire)
        }

        fn push(&self, sample: f32) -> bool {
            let head = self.head.load(Ordering::Relaxed);
            let tail = self.tail.load(Ordering::Acquire);
            if head.wrapping_sub(tail) >= self.cap {
                return false;
            }
            // SAFETY: single producer; slot `head & mask` belongs to this
            // producer and is not read by the consumer until head is published.
            unsafe { self.buf.add(head & self.mask).write(sample) };
            self.head.store(head.wrapping_add(1), Ordering::Release);
            true
        }

        fn pop(&self) -> Option<f32> {
            let tail = self.tail.load(Ordering::Relaxed);
            let head = self.head.load(Ordering::Acquire);
            if tail == head {
                return None;
            }
            // SAFETY: single consumer; slot `tail & mask` was written by the
            // producer and published via the head Release/Acquire pair above.
            let sample = unsafe { self.buf.add(tail & self.mask).read() };
            self.tail.store(tail.wrapping_add(1), Ordering::Release);
            Some(sample)
        }

        /// Consumer-side reset: discards every buffered sample. Only the
        /// consumer (the audio callback) may call it, keeping `tail`
        /// single-owner.
        fn drain(&self) {
            self.tail
                .store(self.head.load(Ordering::Acquire), Ordering::Release);
        }
    }

    impl Drop for SpscRing {
        fn drop(&mut self) {
            let layout = std::alloc::Layout::array::<f32>(self.cap).expect("ring layout overflow");
            // SAFETY: `buf` was allocated with this layout and not yet freed.
            unsafe { std::alloc::dealloc(self.buf as *mut u8, layout) };
        }
    }

    /// ~21.8 s of mono audio at 48 kHz; longer utterances stream through it
    /// (the producer waits for space instead of the callback ever waiting).
    const RING_CAPACITY_SAMPLES: usize = 1 << 20;

    struct PlaybackShared {
        clock: Arc<dyn Clock>,
        ring: SpscRing,
        /// Set by the producer after every sample of an utterance is pushed
        /// (release), cleared by the callback once the ring drains.
        active: AtomicBool,
        cancelled: AtomicBool,
        /// Boxed `FnOnce(i64)` onset closure, one per in-flight utterance.
        /// Swapped out (acq_rel) by whoever claims it; 0 means "none".
        onset_slot: AtomicUsize,
    }

    pub struct CpalHeadphonePlayback {
        output_sample_rate: u32,
        shared: Arc<PlaybackShared>,
        shutdown_tx: Mutex<Option<mpsc::Sender<()>>>,
        owner_thread: Mutex<Option<JoinHandle<()>>>,
        onset_tx: Mutex<Option<mpsc::Sender<OnsetEvent>>>,
        onset_thread: Mutex<Option<JoinHandle<()>>>,
    }

    impl PlaybackShared {
        fn new(clock: Arc<dyn Clock>) -> Self {
            Self {
                clock,
                ring: SpscRing::new(RING_CAPACITY_SAMPLES),
                active: AtomicBool::new(false),
                cancelled: AtomicBool::new(false),
                onset_slot: AtomicUsize::new(0),
            }
        }

        fn discard_pending_onset(&self, onset_tx: &mpsc::Sender<OnsetEvent>) {
            let ptr = self.onset_slot.swap(0, Ordering::AcqRel);
            if ptr != 0 {
                let _ = onset_tx.send(OnsetEvent::Discard(ptr));
            }
        }
    }

    impl CpalHeadphonePlayback {
        pub fn open_default(clock: Arc<dyn Clock>) -> Result<Self> {
            let shared = Arc::new(PlaybackShared::new(clock));

            let (ready_tx, ready_rx) = mpsc::channel::<Result<u32, String>>();
            let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();
            let (onset_tx, onset_rx) = mpsc::channel::<OnsetEvent>();

            // Non-RT thread that actually invokes (or drops) onset closures.
            let onset_thread = std::thread::Builder::new()
                .name("pontevoz-audio-onset".into())
                .spawn(move || {
                    while let Ok(event) = onset_rx.recv() {
                        match event {
                            OnsetEvent::Fire(ptr, onset_ms) => {
                                let boxed: Box<Box<dyn FnOnce(i64) + Send>> =
                                    unsafe { Box::from_raw(ptr as *mut Box<dyn FnOnce(i64) + Send>) };
                                (*boxed)(onset_ms);
                            }
                            OnsetEvent::Discard(ptr) => {
                                let _boxed: Box<Box<dyn FnOnce(i64) + Send>> =
                                    unsafe { Box::from_raw(ptr as *mut Box<dyn FnOnce(i64) + Send>) };
                            }
                        }
                    }
                })
                .context("spawning onset dispatcher thread")?;

            let shared_thread = Arc::clone(&shared);
            let onset_tx_cb = onset_tx.clone();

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
                        let onset_tx_stream = onset_tx_cb.clone();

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
                                            &onset_tx_stream,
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
                    drop(onset_tx);
                    let _ = onset_thread.join();
                    return Err(anyhow!("{msg}"));
                }
                Err(_) => {
                    let _ = owner_thread.join();
                    drop(onset_tx);
                    let _ = onset_thread.join();
                    return Err(anyhow!("audio output thread exited unexpectedly"));
                }
            };

            Ok(Self {
                output_sample_rate,
                shared,
                shutdown_tx: Mutex::new(Some(shutdown_tx)),
                owner_thread: Mutex::new(Some(owner_thread)),
                onset_tx: Mutex::new(Some(onset_tx)),
                onset_thread: Mutex::new(Some(onset_thread)),
            })
        }

        /// Releases a pending onset closure through the dispatcher thread
        /// (used when playback is cancelled before the first sample played).
        fn discard_onset(&self) {
            if let Ok(tx) = self.onset_tx.lock() {
                if let Some(tx) = tx.as_ref() {
                    self.shared.discard_pending_onset(tx);
                }
            }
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
            // The stream (and the callback's onset-sender clone) is gone with
            // the owner thread; close the channel so the dispatcher finishes,
            // then join it.
            if let Ok(mut tx) = self.onset_tx.lock() {
                tx.take();
            }
            if let Ok(mut th) = self.onset_thread.lock() {
                if let Some(handle) = th.take() {
                    let _ = handle.join();
                }
            }
        }
    }

    /// CPAL real-time output callback. Lock-free and allocation-free: it only
    /// moves atomic ring indices, copies samples, and hands the onset closure
    /// to the dispatcher thread. No mutexes, no I/O, no closures invoked here.
    fn fill_output<T: Sample + FromSample<f32>>(
        shared: &PlaybackShared,
        onset_tx: &mpsc::Sender<OnsetEvent>,
        out: &mut [T],
        channels: usize,
        sample_rate: u32,
        device_latency_ms: i64,
    ) {
        // Cancelled: emit silence, drop buffered audio and any pending onset.
        // Draining writes `tail` only, so it stays single-owner (this thread).
        if shared.cancelled.load(Ordering::Acquire) {
            for frame in out.chunks_exact_mut(channels) {
                frame.fill(T::EQUILIBRIUM);
            }
            shared.ring.drain();
            shared.discard_pending_onset(onset_tx);
            return;
        }

        let mut onset_fired = false;
        for (index, frame) in out.chunks_exact_mut(channels).enumerate() {
            let sample = match shared.ring.pop() {
                Some(sample) => {
                    if !onset_fired {
                        onset_fired = true;
                        // Claim the one-shot onset closure and hand it to the
                        // non-RT dispatcher; running it here could lock,
                        // serialize JSON, write to disk and repaint.
                        let ptr = shared.onset_slot.swap(0, Ordering::AcqRel);
                        if ptr != 0 {
                            let offset_ms = index as i64 * 1000 / i64::from(sample_rate.max(1));
                            let onset_ms = shared.clock.now_ms() + device_latency_ms + offset_ms;
                            let _ = onset_tx.send(OnsetEvent::Fire(ptr, onset_ms));
                        }
                    }
                    T::from_sample(sample.clamp(-1.0, 1.0 - f32::EPSILON))
                }
                None => T::EQUILIBRIUM,
            };
            frame.fill(sample);
        }

        // Completion: the producer sets `active` only after every sample is
        // pushed (release), so an empty ring while active means the utterance
        // finished. play_blocking observes the flip; no condvar needed.
        if shared.active.load(Ordering::Acquire) && shared.ring.is_empty() {
            shared.active.store(false, Ordering::Release);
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

            // Install the one-shot onset closure before any sample becomes
            // audible. Sequential dispatch guarantees the previous utterance's
            // onset was already claimed; the defensive discard covers a dead
            // stream leaving a stale closure behind.
            self.discard_onset();
            self.shared.onset_slot.store(
                Box::into_raw(Box::new(on_onset)) as usize,
                Ordering::Release,
            );

            // Stream samples into the lock-free ring. The audio thread never
            // waits on us; utterances longer than the ring simply run ahead.
            for sample in resampled {
                while !self.shared.ring.push(sample) {
                    if self.shared.cancelled.load(Ordering::Acquire) {
                        self.discard_onset();
                        return Ok(());
                    }
                    sleep(Duration::from_millis(1));
                }
            }

            self.shared.active.store(true, Ordering::Release);

            // Wait for playback to finish or be cancelled. The callback only
            // flips `active`; no lock or condvar is involved on the audio side.
            while self.shared.active.load(Ordering::Acquire)
                && !self.shared.cancelled.load(Ordering::Acquire)
            {
                sleep(Duration::from_millis(2));
            }
            if self.shared.cancelled.load(Ordering::Acquire) {
                self.discard_onset();
            }
            Ok(())
        }

        fn stop_and_flush(&self) {
            // The audio thread performs the actual drain on its next callback
            // (cancel path); this thread never touches the ring or the queue.
            self.shared.cancelled.store(true, Ordering::SeqCst);
        }
    }

    const MIC_FRAME_SAMPLES: usize = 1280;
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
        fn spsc_ring_push_pop_and_capacity() {
            let ring = SpscRing::new(4);
            assert!(ring.is_empty());
            assert!(ring.push(1.0));
            assert!(ring.push(2.0));
            assert!(ring.push(3.0));
            assert!(ring.push(4.0));
            assert!(!ring.push(5.0), "ring must report full at capacity");
            assert!(!ring.is_empty());
            assert_eq!(ring.pop(), Some(1.0));
            assert!(ring.push(5.0), "space freed by pop");
            assert_eq!(ring.pop(), Some(2.0));
            assert_eq!(ring.pop(), Some(3.0));
            assert_eq!(ring.pop(), Some(4.0));
            assert_eq!(ring.pop(), Some(5.0));
            assert_eq!(ring.pop(), None);
            assert!(ring.is_empty());
        }

        #[test]
        fn spsc_ring_drain_drops_buffered_samples() {
            let ring = SpscRing::new(8);
            for i in 0..5 {
                assert!(ring.push(i as f32));
            }
            ring.drain();
            assert!(ring.is_empty());
            assert_eq!(ring.pop(), None);
            assert!(ring.push(9.0), "ring reusable after drain");
        }

        #[test]
        fn spsc_ring_survives_concurrent_producer_and_consumer() {
            let ring = Arc::new(SpscRing::new(1024));
            const TOTAL: usize = 200_000;
            let producer_ring = Arc::clone(&ring);
            let producer = std::thread::spawn(move || {
                let mut pushed = 0usize;
                let mut value = 0f32;
                while pushed < TOTAL {
                    if producer_ring.push(value) {
                        value += 1.0;
                        pushed += 1;
                    } else {
                        std::thread::yield_now();
                    }
                }
            });
            let consumer_ring = Arc::clone(&ring);
            let consumer = std::thread::spawn(move || {
                let mut received: Vec<f32> = Vec::with_capacity(TOTAL);
                while received.len() < TOTAL {
                    match consumer_ring.pop() {
                        Some(sample) => received.push(sample),
                        None => std::thread::yield_now(),
                    }
                }
                received
            });
            producer.join().unwrap();
            let received = consumer.join().unwrap();
            assert_eq!(received.len(), TOTAL);
            assert!(received.iter().zip(0..TOTAL).all(|(s, i)| *s == i as f32));
            assert!(ring.is_empty());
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

            capture.push(&mono, 1, |s| f32::from(s), Some(300));
            assert_eq!(rx.try_recv().unwrap().1, 780);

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
