#[cfg(feature = "android-jni")]
mod android {
    use crate::asr::{AsrRuntimeConfig, SherpaStreamingAsr};
    use crate::model_store::ModelBundle;
    use crate::translator::{MtRuntimeConfig, OptimaMtTranslator};
    use crate::tts::{SherpaSynthesizer, TtsRuntimeConfig};
    use jni::objects::{GlobalRef, JClass, JFloatArray, JObject, JString, JValue};
    use jni::sys::{JNI_FALSE, JNI_TRUE, jboolean, jint, jlong};
    use jni::{JNIEnv, JavaVM};
    use live_translator_core::{
        AudioChunk, AudioPlayback, Clock, CoreError, LiveSession, MetricsEvent, MetricsSink,
        SessionConfig, SessionState, SystemClock, UiEvent, UiSink,
    };
    use std::path::Path;
    use std::sync::Arc;

    struct AndroidEngine {
        session: LiveSession,
        clock: Arc<SystemClock>,
    }

    struct JniBridgeSink {
        jvm: JavaVM,
        callback_obj: GlobalRef,
    }

    impl JniBridgeSink {
        fn call_ui(&self, kind: i32, seq_id: u64, ts_ms: i64, text: &str) {
            let Ok(mut env) = self.jvm.attach_current_thread() else {
                return;
            };
            let Ok(jtext) = env.new_string(text) else {
                return;
            };
            let _ = env.call_method(
                self.callback_obj.as_obj(),
                "onUiEvent",
                "(IJJLjava/lang/String;)V",
                &[
                    JValue::Int(kind),
                    JValue::Long(seq_id as i64),
                    JValue::Long(ts_ms),
                    JValue::Object(&jtext),
                ],
            );
        }
    }

    impl UiSink for JniBridgeSink {
        fn emit(&self, event: UiEvent) {
            match event {
                UiEvent::StateChanged(SessionState::Idle) => self.call_ui(0, 0, 0, ""),
                UiEvent::StateChanged(SessionState::Listening) => self.call_ui(1, 0, 0, ""),
                UiEvent::StateChanged(SessionState::Stopping) => {}
                UiEvent::ActiveCaptionShown(e) => {
                    self.call_ui(2, e.seq_id, e.timestamp_ms, &e.text)
                }
                UiEvent::StaleCaptionInserted(e) => {
                    self.call_ui(3, e.seq_id, e.timestamp_ms, &e.text)
                }
                UiEvent::UnclearMarkerShown(e) => {
                    self.call_ui(4, e.seq_id, e.timestamp_ms, &e.text)
                }
                UiEvent::SessionCleared => self.call_ui(5, 0, 0, ""),
            }
        }
    }

    impl MetricsSink for JniBridgeSink {
        fn record(&self, event: MetricsEvent) {
            let Ok(line) = serde_json::to_string(&event) else {
                return;
            };
            let Ok(mut env) = self.jvm.attach_current_thread() else {
                return;
            };
            let Ok(jline) = env.new_string(&line) else {
                return;
            };
            let _ = env.call_method(
                self.callback_obj.as_obj(),
                "onMetricsJson",
                "(Ljava/lang/String;)V",
                &[JValue::Object(&jline)],
            );
        }
    }

    impl AudioPlayback for JniBridgeSink {
        fn play_blocking(
            &self,
            seq_id: u64,
            mut audio: AudioChunk,
            on_onset: Box<dyn FnOnce(i64) + Send>,
        ) -> Result<(), CoreError> {
            if audio.samples.is_empty() {
                return Ok(());
            }
            let mut env = self
                .jvm
                .attach_current_thread()
                .map_err(|e| CoreError::Playback(e.to_string()))?;
            let jarr = env
                .new_float_array(audio.samples.len() as i32)
                .map_err(|e| CoreError::Playback(e.to_string()))?;
            env.set_float_array_region(&jarr, 0, &audio.samples)
                .map_err(|e| CoreError::Playback(e.to_string()))?;
            let sample_rate = audio.sample_rate as i32;
            audio.wipe();

            // Kotlin `AudioEngine.playBlocking` writes the first chunk to AudioTrack and invokes
            // `NativeBridge.nativeNotifyOnset(onsetPtr, onsetMs)` right at audible onset, or
            // `NativeBridge.nativeDropOnset(onsetPtr)` if cancelled before audio started.
            let onset_ptr = Box::into_raw(Box::new(on_onset)) as jlong;
            env.call_method(
                self.callback_obj.as_obj(),
                "playAudioBlocking",
                "(J[FIJ)V",
                &[
                    JValue::Long(seq_id as i64),
                    JValue::Object(&jarr),
                    JValue::Int(sample_rate),
                    JValue::Long(onset_ptr),
                ],
            )
            .map_err(|e| CoreError::Playback(e.to_string()))?;
            Ok(())
        }

        fn stop_and_flush(&self) {
            if let Ok(mut env) = self.jvm.attach_current_thread() {
                let _ = env.call_method(self.callback_obj.as_obj(), "stopAudio", "()V", &[]);
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeCheckOfflineReady(
        mut env: JNIEnv,
        _cls: JClass,
        models_dir: JString,
        asr_profile: JString,
    ) -> jboolean {
        let Ok(dir) = env.get_string(&models_dir) else {
            return JNI_FALSE;
        };
        let asr_str = env
            .get_string(&asr_profile)
            .ok()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());
        match ModelBundle::discover(Path::new(dir.to_str().unwrap_or("")), asr_str.as_deref()) {
            Ok(b) if b.check_readiness().ready => JNI_TRUE,
            _ => JNI_FALSE,
        }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeCreate(
        mut env: JNIEnv,
        _cls: JClass,
        models_dir: JString,
        asr_profile: JString,
        num_threads: jint,
        enable_denoiser: jboolean,
        stale_cutoff_ms: jlong,
        callback: JObject,
    ) -> jlong {
        let Ok(jvm) = env.get_java_vm() else { return 0 };
        let Ok(cb_ref) = env.new_global_ref(callback) else {
            return 0;
        };
        let Ok(dir) = env.get_string(&models_dir) else {
            return 0;
        };
        let asr_str = env
            .get_string(&asr_profile)
            .ok()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());

        let Ok(bundle) =
            ModelBundle::discover(Path::new(dir.to_str().unwrap_or("")), asr_str.as_deref())
        else {
            return 0;
        };

        let threads = if num_threads > 0 { num_threads } else { 2 };
        let Ok(asr) = SherpaStreamingAsr::from_bundle(
            &bundle,
            AsrRuntimeConfig {
                num_threads: threads,
                enable_denoiser: enable_denoiser != 0,
                ..Default::default()
            },
        ) else {
            return 0;
        };
        let Ok(translator) = OptimaMtTranslator::from_dir(
            &bundle.mt_dir,
            MtRuntimeConfig {
                num_threads: threads as usize,
                ..Default::default()
            },
        ) else {
            return 0;
        };
        let Ok(synthesizer) = SherpaSynthesizer::from_paths(
            &bundle.tts,
            TtsRuntimeConfig {
                num_threads: threads,
                ..Default::default()
            },
        ) else {
            return 0;
        };

        let mut scfg = SessionConfig::default();
        if stale_cutoff_ms > 0 {
            scfg.stale_cutoff_ms = stale_cutoff_ms;
        }
        let clock = Arc::new(SystemClock::new());
        let bridge = Arc::new(JniBridgeSink {
            jvm,
            callback_obj: cb_ref,
        });

        let session = LiveSession::new(
            scfg,
            Box::new(asr),
            Arc::new(translator),
            Arc::new(synthesizer),
            bridge.clone(),
            Arc::clone(&clock) as Arc<dyn Clock>,
            bridge.clone(),
            bridge,
        );
        Box::into_raw(Box::new(AndroidEngine { session, clock })) as jlong
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeNotifyOnset(
        _env: JNIEnv,
        _cls: JClass,
        onset_ptr: jlong,
        actual_onset_ms: jlong,
    ) {
        if onset_ptr == 0 {
            return;
        }
        let boxed: Box<Box<dyn FnOnce(i64) + Send>> =
            unsafe { Box::from_raw(onset_ptr as *mut Box<dyn FnOnce(i64) + Send>) };
        (*boxed)(actual_onset_ms);
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeDropOnset(
        _env: JNIEnv,
        _cls: JClass,
        onset_ptr: jlong,
    ) {
        if onset_ptr == 0 {
            return;
        }
        let _boxed: Box<Box<dyn FnOnce(i64) + Send>> =
            unsafe { Box::from_raw(onset_ptr as *mut Box<dyn FnOnce(i64) + Send>) };
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeStart(
        _env: JNIEnv,
        _cls: JClass,
        handle: jlong,
    ) -> jlong {
        if handle == 0 {
            return 0;
        }
        unsafe { (*(handle as *mut AndroidEngine)).session.start() as jlong }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativePushAudio(
        env: JNIEnv,
        _cls: JClass,
        handle: jlong,
        pcm: JFloatArray,
    ) -> jint {
        if handle == 0 {
            return -1;
        }
        let Ok(len) = env.get_array_length(&pcm) else {
            return -1;
        };
        if len <= 0 {
            return 0;
        }
        let mut buf = vec![0.0f32; len as usize];
        if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
            return -1;
        }
        let eng = unsafe { &*(handle as *const AndroidEngine) };
        let now = eng.clock.now_ms();
        match eng.session.push_audio_frame(&buf, now) {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeNowMs(
        _env: JNIEnv,
        _cls: JClass,
        handle: jlong,
    ) -> jlong {
        if handle == 0 {
            return 0;
        }
        unsafe { (*(handle as *const AndroidEngine)).clock.now_ms() }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeStop(
        _env: JNIEnv,
        _cls: JClass,
        handle: jlong,
    ) {
        if handle == 0 {
            return;
        }
        unsafe {
            (*(handle as *mut AndroidEngine)).session.stop();
        }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_livetranslator_NativeBridge_nativeDestroy(
        _env: JNIEnv,
        _cls: JClass,
        handle: jlong,
    ) {
        if handle == 0 {
            return;
        }
        unsafe {
            let eng = Box::from_raw(handle as *mut AndroidEngine);
            eng.session.stop();
        }
    }
}
