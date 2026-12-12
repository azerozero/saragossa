//! `serve --engines N` turns off the caches carried by the shared weights.
//! Separate file: the flag is global to the test process.

#[test]
fn disabling_shared_model_caches_turns_off_decoder_and_tts_caches() {
    // TTS memo requested: the cut-off must win over the environment.
    std::env::set_var("SARAGOSSA_TTS_PREFILL_CACHE", "1");
    saragossa::runtime_flags::disable_shared_model_caches();
    assert!(!saragossa::runtime_flags::shared_model_caches_active());
}
