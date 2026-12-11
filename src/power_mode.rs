//! Mode silencieux (`--power quiet|auto`, `serve.power`), partagé par `serve` et `run`.
//!
//! Un thread lit chaque seconde la température GPU et la puissance système
//! par le SMC (IOKit, sans sudo) et règle la part GPU du rapport cyclique
//! (`set_power_share`, composée par minimum avec `--gpu-share` et le cédage
//! automatique). Seul le temps change, jamais le calcul : les tokens et le
//! décodage spéculatif restent ceux du mode par défaut.
//!
//! Loi : au-dessus du seuil de température ou du plafond de puissance moyenne
//! (fenêtre de [`WINDOW`] s), la part baisse de [`STEP_DOWN`] points ; sous
//! `seuil - HYST_C` et sous `90 %` du plafond, elle remonte de [`STEP_UP`] ;
//! entre les deux elle ne bouge pas. Bornes 10..=[`MAX_SHARE`]. Sans aucune
//! mesure lisible, la part fixe [`FALLBACK_SHARE`] s'applique.
//!
//! Capteurs (lus à la mesure sur M5 Max, sans sudo) : moyenne des clés SMC
//! `Tg*` (GPU, la même que `macmon`), `PSTR` (puissance système totale, donc
//! aussi celle des autres processus) et `F?Ac` (ventilateurs, journal seul).
//! `auto` n'agit que sur batterie (`IOPSGetTimeRemainingEstimate` ≠ -2).

#![cfg_attr(not(gpu_metal), allow(dead_code))]

use std::collections::VecDeque;

mod guarded;

/// Mode d'alimentation demandé.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Power {
    /// Comportement historique, aucune régulation.
    Default,
    /// Régulation permanente.
    Quiet,
    /// Régulation sur batterie seulement.
    Auto,
    /// Early throttling and pause of new submissions.
    Guarded,
}

/// Réglage du mode silencieux.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PowerConfig {
    pub(crate) mode: Power,
    /// GPU target (°C): average in quiet/auto, readable maximum in guarded.
    pub(crate) temp_c: f64,
    /// Mean system power cap (W) set by `--power-watts`; `None` = mode default
    /// (see [`PowerConfig::cap_watts`]).
    pub(crate) watts: Option<f64>,
}

impl PowerConfig {
    /// Effective cap: explicit value, else [`DEFAULT_WATTS`] in quiet/auto and
    /// no cap in guarded. `PSTR` is the whole machine (CPU, display, other
    /// processes); under inference it reads 52-175 W on an M5 Max, so a default
    /// 30 W cap in guarded mode held the share at 10-20 % for good (C3 v4).
    pub(crate) fn cap_watts(&self) -> Option<f64> {
        match (self.watts, self.mode) {
            (Some(watts), _) => Some(watts),
            (None, Power::Guarded) => None,
            (None, _) => Some(DEFAULT_WATTS),
        }
    }
}

/// NOTE: calibrés sur M5 Max (27B-4bit, 6 à 13 min de génération, n = 3) :
/// 55 °C / 30 W garde les ventilateurs à l'arrêt (5,1-5,5 tok/s, 21-25 W) ;
/// 60 °C / 35 W (7,5 tok/s) et 65 °C / 40 W (9,5 tok/s) les font démarrer.
pub(crate) const DEFAULT_TEMP_C: f64 = 55.0;
pub(crate) const DEFAULT_WATTS: f64 = 30.0;

impl Default for PowerConfig {
    fn default() -> Self {
        Self {
            mode: Power::Default,
            temp_c: DEFAULT_TEMP_C,
            watts: None,
        }
    }
}

/// Analyse `--power` / `serve.power`.
pub(crate) fn parse_mode(value: &str) -> Result<Power, String> {
    match value {
        "default" => Ok(Power::Default),
        "quiet" => Ok(Power::Quiet),
        "auto" => Ok(Power::Auto),
        "guarded" => Ok(Power::Guarded),
        other => Err(format!(
            "--power attend default, quiet, auto ou guarded, reçu {other}"
        )),
    }
}

/// Applique `--power`, `--power-temp-c` ou `--power-watts` (CLI `serve` et `run`).
pub(crate) fn apply_flag(config: &mut PowerConfig, flag: &str, value: &str) -> Result<(), String> {
    match flag {
        "--power" => config.mode = parse_mode(value)?,
        "--power-temp-c" => config.temp_c = parse_bounded(flag, value, 30.0, 105.0)?,
        "--power-watts" => config.watts = Some(parse_bounded(flag, value, 5.0, 300.0)?),
        other => return Err(format!("option d'alimentation inconnue : {other}")),
    }
    Ok(())
}

/// Analyse un seuil flottant borné (`--power-temp-c`, `--power-watts`).
pub(crate) fn parse_bounded(flag: &str, value: &str, min: f64, max: f64) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| (min..=max).contains(v))
        .ok_or_else(|| format!("{flag} doit être un nombre de {min} à {max}, reçu {value}"))
}

const MIN_SHARE: u8 = 10;
/// Plafond en mode silencieux : sous 100, le decode garde le chemin bridé
/// (le chemin pipeliné, choisi à part 100 en début de requête, ignorerait une
/// baisse en cours de requête).
const MAX_SHARE: u8 = 90;
const START_SHARE: u8 = 50;
/// Part fixe quand aucun capteur n'est lisible.
const FALLBACK_SHARE: u8 = 25;
const STEP_DOWN: u8 = 5;
const STEP_UP: u8 = 1;
const HYST_C: f64 = 3.0;
const POWER_MARGIN: f64 = 0.9;
/// Échantillons de puissance moyennés, un par seconde.
const WINDOW: usize = 5;

/// Un relevé des capteurs, `None` si illisible.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Reading {
    pub(crate) temp_c: Option<f64>,
    pub(crate) watts: Option<f64>,
}

/// Régulateur pur, horloge implicite (un appel par seconde).
#[derive(Debug)]
pub(crate) struct Regulator {
    share: u8,
    watts: VecDeque<f64>,
}

impl Regulator {
    pub(crate) fn new() -> Self {
        Self {
            share: START_SHARE,
            watts: VecDeque::with_capacity(WINDOW),
        }
    }

    /// Ajoute un relevé et renvoie la part à appliquer.
    pub(crate) fn push(&mut self, config: PowerConfig, reading: Reading) -> u8 {
        match reading.watts {
            Some(watts) => {
                if self.watts.len() == WINDOW {
                    self.watts.pop_front();
                }
                self.watts.push_back(watts);
            }
            None => self.watts.clear(),
        }
        if reading.temp_c.is_none() && reading.watts.is_none() {
            // La reprise repart de la part de repli, jamais d'une part périmée.
            self.share = FALLBACK_SHARE;
            return self.share;
        }
        let cap = config.cap_watts();
        let watts = (!self.watts.is_empty())
            .then(|| self.watts.iter().sum::<f64>() / self.watts.len() as f64);
        let hot = reading.temp_c.is_some_and(|t| t >= config.temp_c)
            || watts.zip(cap).is_some_and(|(w, cap)| w >= cap);
        let cool = reading.temp_c.is_none_or(|t| t <= config.temp_c - HYST_C)
            && watts
                .zip(cap)
                .is_none_or(|(w, cap)| w <= cap * POWER_MARGIN);
        self.share = if hot {
            self.share.saturating_sub(STEP_DOWN).max(MIN_SHARE)
        } else if cool {
            self.share.saturating_add(STEP_UP).min(MAX_SHARE)
        } else {
            self.share
        };
        self.share
    }
}

/// Lance le thread du mode silencieux ; sans effet en mode `default`.
pub(crate) fn spawn(config: PowerConfig) {
    if config.mode == Power::Default {
        return;
    }
    if !saragossa::runtime_flags::power_quiet_enabled() {
        eprintln!("saragossa power: SARAGOSSA_RUST_POWER_QUIET=0, mode silencieux ignoré");
        return;
    }
    #[cfg(gpu_metal)]
    {
        if config.mode == Power::Guarded {
            saragossa::thermal_guard::arm();
            saragossa::runtime_flags::set_power_share(MIN_SHARE);
        }
        let spawned = std::thread::Builder::new()
            .name("power-quiet".into())
            .spawn(move || sensors::run(config));
        if let Err(error) = spawned {
            eprintln!("saragossa power: thread non lancé: {error}");
        }
    }
    #[cfg(not(gpu_metal))]
    eprintln!("saragossa power: ignoré hors Metal");
}

#[cfg(gpu_metal)]
#[allow(
    unsafe_code,
    reason = "FFI IOKit : lecture des clés SMC et de la source d'alimentation"
)]
mod sensors {
    use super::{Power, PowerConfig, Reading, Regulator};
    use std::ffi::c_void;
    use std::time::Duration;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const std::ffi::c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
        fn IOServiceOpen(service: u32, task: u32, kind: u32, connect: *mut u32) -> i32;
        fn IOServiceClose(connect: u32) -> i32;
        fn IOObjectRelease(object: u32) -> i32;
        fn IOConnectCallStructMethod(
            connect: u32,
            selector: u32,
            input: *const c_void,
            input_size: usize,
            output: *mut c_void,
            output_size: *mut usize,
        ) -> i32;
        fn IOPSGetTimeRemainingEstimate() -> f64;
    }

    /// `SMCKeyData_t` du noyau, 80 octets.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct KeyData {
        key: u32,
        vers: [u16; 3],
        p_limit: [u32; 4],
        data_size: u32,
        data_type: u32,
        /// `dataAttributes` et le remplissage de la structure `keyInfo` en C.
        data_attributes: [u8; 4],
        result: u8,
        status: u8,
        data8: u8,
        data32: u32,
        bytes: [u8; 32],
    }
    const _: () = assert!(std::mem::size_of::<KeyData>() == 80);

    const KERNEL_INDEX_SMC: u32 = 2;
    const CMD_READ: u8 = 5;
    const CMD_FROM_INDEX: u8 = 8;
    const CMD_INFO: u8 = 9;
    const FLT: u32 = u32::from_be_bytes(*b"flt ");
    const UI32: u32 = u32::from_be_bytes(*b"ui32");

    struct Smc {
        connect: u32,
        gpu_keys: Vec<u32>,
        fan_keys: Vec<u32>,
    }

    impl Drop for Smc {
        fn drop(&mut self) {
            // SAFETY: `connect` vient d'un IOServiceOpen réussi, fermé une fois.
            unsafe { IOServiceClose(self.connect) };
        }
    }

    impl Smc {
        fn open() -> Option<Self> {
            // SAFETY: nom C statique ; le dictionnaire est consommé par l'appel
            // suivant, le service relâché après ouverture.
            let connect = unsafe {
                let matching = IOServiceMatching(c"AppleSMC".as_ptr());
                if matching.is_null() {
                    return None;
                }
                let service = IOServiceGetMatchingService(0, matching);
                if service == 0 {
                    return None;
                }
                let mut connect = 0;
                let status =
                    IOServiceOpen(service, mach_sys::traps::mach_task_self(), 0, &mut connect);
                IOObjectRelease(service);
                (status == 0).then_some(connect)?
            };
            let mut smc = Self {
                connect,
                gpu_keys: Vec::new(),
                fan_keys: Vec::new(),
            };
            let count = smc.read_raw(u32::from_be_bytes(*b"#KEY"), UI32)?;
            let count = u32::from_be_bytes([count[0], count[1], count[2], count[3]]);
            for index in 0..count {
                let Some(key) = smc
                    .call(KeyData {
                        data8: CMD_FROM_INDEX,
                        data32: index,
                        ..KeyData::default()
                    })
                    .map(|out| out.key)
                else {
                    continue;
                };
                let name = key.to_be_bytes();
                // Type seul : un ventilateur arrêté lit 0 et doit rester suivi.
                if name.starts_with(b"Tg") && smc.is_float(key) {
                    smc.gpu_keys.push(key);
                } else if name[0] == b'F' && &name[2..] == b"Ac" && smc.is_float(key) {
                    smc.fan_keys.push(key);
                }
            }
            Some(smc)
        }

        fn call(&self, input: KeyData) -> Option<KeyData> {
            let mut output = KeyData::default();
            let mut size = std::mem::size_of::<KeyData>();
            // SAFETY: tampons `repr(C)` de 80 octets valides pendant l'appel.
            let status = unsafe {
                IOConnectCallStructMethod(
                    self.connect,
                    KERNEL_INDEX_SMC,
                    std::ptr::from_ref(&input).cast(),
                    size,
                    std::ptr::from_mut(&mut output).cast(),
                    &mut size,
                )
            };
            (status == 0 && output.result == 0).then_some(output)
        }

        fn info(&self, key: u32) -> Option<KeyData> {
            self.call(KeyData {
                key,
                data8: CMD_INFO,
                ..KeyData::default()
            })
        }

        fn is_float(&self, key: u32) -> bool {
            self.info(key)
                .is_some_and(|info| info.data_type == FLT && info.data_size == 4)
        }

        /// Octets d'une clé de type `expected`, `None` sinon.
        fn read_raw(&self, key: u32, expected: u32) -> Option<[u8; 32]> {
            let info = self.info(key)?;
            if info.data_type != expected || info.data_size > 32 {
                return None;
            }
            let out = self.call(KeyData {
                key,
                data_size: info.data_size,
                data8: CMD_READ,
                ..KeyData::default()
            })?;
            Some(out.bytes)
        }

        /// Flottant `flt ` (petit-boutiste sur Apple Silicon), fini et positif.
        fn read_f32(&self, key: u32) -> Option<f64> {
            let bytes = self.read_raw(key, FLT)?;
            let value = f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            (value.is_finite() && value > 0.0).then_some(value)
        }

        fn mean(&self, keys: &[u32]) -> Option<f64> {
            let values: Vec<f64> = keys.iter().filter_map(|&k| self.read_f32(k)).collect();
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        }

        fn reading(&self) -> Reading {
            Reading {
                temp_c: self.mean(&self.gpu_keys).filter(|t| *t < 150.0),
                watts: self.read_f32(u32::from_be_bytes(*b"PSTR")),
            }
        }

        fn fan_rpm(&self) -> Option<f64> {
            // NOTE: `read_f32` écarte 0 (ventilateur arrêté) : il compte pour 0.
            let rpm: f64 = self.fan_keys.iter().filter_map(|&k| self.read_f32(k)).sum();
            (!self.fan_keys.is_empty()).then_some(rpm)
        }
    }

    fn on_ac() -> bool {
        // SAFETY: fonction C sans argument ni état partagé côté appelant.
        // -2 = kIOPSTimeRemainingUnlimited (secteur, ou Mac sans batterie).
        unsafe { IOPSGetTimeRemainingEstimate() == -2.0 }
    }

    pub(super) fn run(config: PowerConfig) {
        let smc = Smc::open();
        if config.mode == Power::Guarded {
            run_guarded(config, smc);
            return;
        }
        match &smc {
            Some(smc) => eprintln!(
                "saragossa power: mode {:?}, GPU ≤ {} °C, système ≤ {:?} W ({} capteurs GPU, {} ventilateurs)",
                config.mode,
                config.temp_c,
                config.cap_watts(),
                smc.gpu_keys.len(),
                smc.fan_keys.len()
            ),
            None => eprintln!(
                "saragossa power: SMC illisible, part fixe {} %",
                super::FALLBACK_SHARE
            ),
        }
        let mut regulator = Regulator::new();
        let mut logged: Option<u8> = None;
        loop {
            let share = if config.mode == Power::Quiet || !on_ac() {
                let reading = smc.as_ref().map(Smc::reading).unwrap_or_default();
                regulator.push(config, reading)
            } else {
                regulator = Regulator::new();
                100
            };
            saragossa::runtime_flags::set_power_share(share);
            if logged.is_none_or(|last| last.abs_diff(share) >= 10) {
                let reading = smc.as_ref().map(Smc::reading).unwrap_or_default();
                eprintln!(
                    "saragossa power: part {share} % (GPU {:?} °C, système {:?} W, ventilateurs {:?} tr/min)",
                    reading.temp_c.map(|t| t.round()),
                    reading.watts.map(|w| w.round()),
                    smc.as_ref().and_then(Smc::fan_rpm).map(|r| r.round())
                );
                logged = Some(share);
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    // SAFETY: links the system framework for the NSProcessInfo singleton;
    // this block exposes no symbol or pointer.
    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    fn thermal_state() -> super::guarded::ThermalState {
        use super::guarded::ThermalState;
        use objc::runtime::{Class, Object, Sel};
        use objc::Message;
        let Some(class) = Class::get("NSProcessInfo") else {
            return ThermalState::Critical;
        };
        // SAFETY: Foundation is linked; argument-less processInfo returns the
        // NSProcessInfo singleton, alive for the whole process lifetime.
        let info =
            unsafe { class.send_message::<_, *mut Object>(Sel::register("processInfo"), ()) };
        let Ok(info) = info else {
            return ThermalState::Critical;
        };
        if info.is_null() {
            return ThermalState::Critical;
        }
        // SAFETY: info is the non-null singleton above; argument-less
        // thermalState returns NSProcessInfoThermalState, an NSInteger.
        let raw = unsafe { (&*info).send_message::<_, isize>(Sel::register("thermalState"), ()) };
        match raw {
            Ok(0) => ThermalState::Nominal,
            Ok(1) => ThermalState::Fair,
            Ok(2) => ThermalState::Serious,
            _ => ThermalState::Critical,
        }
    }

    fn run_guarded(config: PowerConfig, smc: Option<Smc>) {
        let start = std::time::Instant::now();
        let mut regulator = super::guarded::Guarded::new();
        let mut previous = None;
        let mut last_sampled = None;
        loop {
            let sampled = std::time::Instant::now();
            let max_temp = smc.as_ref().and_then(|smc| {
                smc.gpu_keys
                    .iter()
                    .filter_map(|&key| smc.read_f32(key))
                    .filter(|t| t.is_finite() && *t > 0.0 && *t < 150.0)
                    .reduce(f64::max)
            });
            let watts = smc.as_ref().and_then(|s| s.reading().watts);
            let state = thermal_state();
            // The gate closes 3 s after the previous acquisition; if that
            // already happened, this reading must not reopen it directly.
            if last_sampled
                .is_some_and(|last: std::time::Instant| last.elapsed() > Duration::from_secs(3))
            {
                regulator.reset_after_stale_publication();
            }
            let decision = regulator.push(config, sampled - start, max_temp, watts, state);
            saragossa::runtime_flags::set_power_share(decision.share);
            saragossa::thermal_guard::publish(decision.paused, sampled);
            last_sampled = Some(sampled);
            if previous != Some(decision) {
                eprintln!("saragossa power guarded: paused={} share={} target={} GPU_max={max_temp:?} state={state:?}", decision.paused, decision.share, config.temp_c);
                previous = Some(decision);
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    /// Sonde manuelle : `cargo test --bin saragossa smc_reads -- --ignored --nocapture`.
    #[test]
    #[ignore = "lit le SMC de la machine hôte"]
    fn smc_reads_gpu_temperature_and_power() {
        let smc = Smc::open().expect("SMC ouvrable sans sudo");
        let reading = smc.reading();
        eprintln!(
            "{} clés Tg, {} ventilateurs : {reading:?}, {:?} tr/min, secteur {}",
            smc.gpu_keys.len(),
            smc.fan_keys.len(),
            smc.fan_rpm(),
            on_ac()
        );
        assert!(reading.temp_c.is_some() && reading.watts.is_some());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUIET: PowerConfig = PowerConfig {
        mode: Power::Quiet,
        temp_c: DEFAULT_TEMP_C,
        watts: None,
    };

    fn reading(temp_c: Option<f64>, watts: Option<f64>) -> Reading {
        Reading { temp_c, watts }
    }

    #[test]
    fn hot_lowers_cool_raises_band_holds() {
        let mut r = Regulator::new();
        assert_eq!(
            r.push(QUIET, reading(Some(60.0), None)),
            START_SHARE - STEP_DOWN
        );
        // Bande d'hystérésis : 52 < 54 < 55, la part ne bouge pas.
        assert_eq!(
            r.push(QUIET, reading(Some(54.0), None)),
            START_SHARE - STEP_DOWN
        );
        assert_eq!(
            r.push(QUIET, reading(Some(50.0), None)),
            START_SHARE - STEP_DOWN + STEP_UP
        );
    }

    #[test]
    fn shares_stay_within_bounds() {
        let mut r = Regulator::new();
        for _ in 0..100 {
            r.push(QUIET, reading(Some(90.0), Some(100.0)));
        }
        assert_eq!(r.push(QUIET, reading(Some(90.0), None)), MIN_SHARE);
        for _ in 0..200 {
            r.push(QUIET, reading(Some(40.0), Some(10.0)));
        }
        assert_eq!(r.push(QUIET, reading(Some(40.0), Some(10.0))), MAX_SHARE);
        // Calibration mesurée : changer ces défauts exige une nouvelle mesure.
        assert_eq!((DEFAULT_TEMP_C, DEFAULT_WATTS), (55.0, 30.0));
    }

    #[test]
    fn power_is_averaged_over_the_window() {
        let mut r = Regulator::new();
        // Un pic isolé de 40 W dans une fenêtre à 20 W : moyenne 24 W < 27 W.
        for watts in [20.0, 20.0, 20.0, 20.0] {
            r.push(QUIET, reading(None, Some(watts)));
        }
        let before = r.push(QUIET, reading(None, Some(40.0)));
        assert_eq!(before, START_SHARE + 5 * STEP_UP);
        // Moyenne ≥ plafond : baisse.
        for _ in 0..5 {
            r.push(QUIET, reading(None, Some(35.0)));
        }
        assert!(r.push(QUIET, reading(None, Some(35.0))) < before);
    }

    #[test]
    fn unreadable_sensors_fall_back_then_resume() {
        let mut r = Regulator::new();
        assert_eq!(r.push(QUIET, Reading::default()), FALLBACK_SHARE);
        assert_eq!(
            r.push(QUIET, reading(Some(50.0), None)),
            FALLBACK_SHARE + STEP_UP
        );
    }

    #[test]
    fn cap_defaults_per_mode() {
        let config = |mode, watts| PowerConfig {
            mode,
            temp_c: DEFAULT_TEMP_C,
            watts,
        };
        assert_eq!(config(Power::Quiet, None).cap_watts(), Some(DEFAULT_WATTS));
        assert_eq!(config(Power::Auto, None).cap_watts(), Some(DEFAULT_WATTS));
        assert_eq!(config(Power::Guarded, None).cap_watts(), None);
        assert_eq!(config(Power::Guarded, Some(40.0)).cap_watts(), Some(40.0));
        let mut flagged = config(Power::Guarded, None);
        assert_eq!(apply_flag(&mut flagged, "--power-watts", "45"), Ok(()));
        assert_eq!(flagged.cap_watts(), Some(45.0));
    }

    #[test]
    fn parses_flags() {
        assert_eq!(parse_mode("quiet"), Ok(Power::Quiet));
        assert_eq!(parse_mode("guarded"), Ok(Power::Guarded));
        assert!(parse_mode("silent").is_err());
        assert_eq!(parse_bounded("--power-watts", "25", 5.0, 300.0), Ok(25.0));
        assert!(parse_bounded("--power-watts", "1", 5.0, 300.0).is_err());
    }
}
