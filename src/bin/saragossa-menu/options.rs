//! The menu and MCP share defaults and path overrides.
use std::path::PathBuf;

pub fn paths(
    command: &str,
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> std::io::Result<Option<(PathBuf, PathBuf)>> {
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
            println!("Usage: {command} [--socket PATH] [--config MENU.toml]");
            return Ok(None);
        } else {
            return Err(std::io::Error::other("unknown option, see --help"));
        }
    }
    let config = config
        .or_else(|| std::env::home_dir().map(|dir| dir.join(".config/saragossa/menu.toml")))
        .ok_or_else(|| std::io::Error::other("no home directory, specify --config"))?;
    Ok(Some((socket, config)))
}
