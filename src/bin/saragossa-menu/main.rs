//! AppKit accessory for a local serve process. No engine initialization or model access.

#![deny(unsafe_code)]

#[cfg(target_os = "macos")]
#[path = "../../serve/admin_peer.rs"]
mod admin_peer;
#[cfg(target_os = "macos")]
#[path = "../../serve/admin_protocol.rs"]
mod admin_protocol;
#[cfg(target_os = "macos")]
mod app;
#[cfg(target_os = "macos")]
mod client;
#[cfg(target_os = "macos")]
mod config;
#[cfg(target_os = "macos")]
#[path = "../../runtime_flags/exact.rs"]
mod exact;
#[cfg(target_os = "macos")]
mod supervisor;

#[cfg(target_os = "macos")]
fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut socket = "/tmp/saragossa-serve.sock".into();
    let mut config = None;
    while let Some(arg) = args.next() {
        let mut path = || {
            args.next()
                .map(std::path::PathBuf::from)
                .ok_or_else(|| std::io::Error::other("missing path"))
        };
        if arg == "--socket" {
            socket = path()?;
        } else if arg == "--config" {
            config = Some(path()?);
        } else if arg == "--help" || arg == "-h" {
            println!("Usage: saragossa-menu [--socket PATH] [--config MENU.toml]");
            return Ok(());
        } else {
            return Err(std::io::Error::other("unknown option, see --help"));
        }
    }
    let config = config
        .or_else(|| std::env::home_dir().map(|dir| dir.join(".config/saragossa/menu.toml")))
        .ok_or_else(|| std::io::Error::other("no home directory, specify --config"))?;
    let binary = std::env::current_exe()?.with_file_name("saragossa");
    app::run(supervisor::Supervisor::new(binary, socket, config))
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("saragossa-menu requires macOS");
    std::process::ExitCode::FAILURE
}
