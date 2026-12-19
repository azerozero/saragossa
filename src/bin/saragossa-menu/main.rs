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
mod options;
#[cfg(target_os = "macos")]
mod supervisor;

#[cfg(target_os = "macos")]
fn main() -> std::io::Result<()> {
    let Some((socket, config)) = options::paths("saragossa-menu", std::env::args_os().skip(1))?
    else {
        return Ok(());
    };
    let binary = std::env::current_exe()?.with_file_name("saragossa");
    app::run(supervisor::Supervisor::new(binary, socket, config))
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("saragossa-menu requires macOS");
    std::process::ExitCode::FAILURE
}
