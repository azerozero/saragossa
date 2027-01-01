//! The menu only owns the listener and the model registry. Never replace the
//! original document with a serialization of our partial view of it.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, Value};

use super::admin_protocol::{Status, PROFILES};

const LIMIT: u64 = 1024 * 1024;

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Config {
    pub extends: Option<String>,
    pub listen: Option<String>,
    pub models: Vec<Model>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub path: String,
}

pub enum Edit {
    Listen(String),
    Model(Option<usize>, Model),
    Remove(usize),
    Models(Vec<Model>),
}

#[derive(Clone)]
pub struct Document {
    source: Option<String>,
    pub config: Config,
}

pub struct Change {
    pub document: Document,
    pub edit: Edit,
    pub pid: Option<u32>,
}

/// Only these arguments can cross the boundary to the process owner.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Control {
    RestartWithProfile {
        profile: String,
    },
    SetListen {
        #[serde(deserialize_with = "local_listen")]
        listen: String,
    },
    SetModels {
        models: Vec<Model>,
    },
}

// Check both stdio input and the handoff to the launcher. AppKit edits bypass Control.
fn local_listen<'de, D: serde::Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    let listen = String::deserialize(input)?;
    let address = listen.trim();
    if !Path::new(address).is_absolute()
        && !address
            .parse::<SocketAddr>()
            .is_ok_and(|a| a.ip().is_loopback())
    {
        return Err(serde::de::Error::custom(
            "MCP requires an absolute Unix socket path or a loopback IP:port",
        ));
    }
    Ok(listen)
}

impl Control {
    pub fn change(self, document: Document, pid: Option<u32>) -> io::Result<Change> {
        let edit = match self {
            Self::SetListen { listen } => Edit::Listen(listen),
            Self::SetModels { models } => Edit::Models(models),
            Self::RestartWithProfile { .. } => {
                return Err(invalid("Restart requires a running menu child"))
            }
        };
        Ok(Change {
            document,
            pid,
            edit,
        })
    }
}

pub fn require_bearer() -> io::Result<()> {
    if super::exact::env_var_exact("SARAGOSSA_API_KEY").is_some_and(|s| !s.is_empty()) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "TCP requires SARAGOSSA_API_KEY in the menu environment",
        ))
    }
}

pub fn control_path(config: &Config, default: &std::path::Path) -> PathBuf {
    config
        .listen
        .as_deref()
        .map(std::path::Path::new)
        .filter(|p| p.is_absolute())
        .unwrap_or(default)
        .to_owned()
}

impl Change {
    pub fn save(&self, path: &Path, status: Option<&Status>) -> io::Result<Config> {
        if self.pid != status.map(|s| s.pid) {
            return Err(io::Error::other("Server changed. Reopen the editor."));
        }
        if let Edit::Listen(value) = &self.edit {
            if self.document.config.models.is_empty() {
                return Err(io::Error::other("Add a model first"));
            }
            if let Ok(addr) = value.trim().parse::<SocketAddr>() {
                require_bearer()?;
                // The current child already owns its own address. Probe a new
                // one before changing the file or sending the child SIGTERM.
                if status.is_some_and(|s| s.listen.parse() != Ok(addr)) {
                    TcpListener::bind(addr).map_err(|error| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Cannot listen on {addr}: {error}"),
                        )
                    })?;
                }
            }
        }
        self.document.save(path, &self.edit)
    }
}

fn read(path: &Path, for_save: bool) -> io::Result<Option<String>> {
    let linked = || {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Cannot edit this configuration. Use a regular file without symbolic or hard links.",
        )
    };
    // Launchers may read a symlink. An atomic save would replace the link itself.
    let flags = if for_save { libc::O_NOFOLLOW } else { 0 };
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(flags | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if for_save && e.raw_os_error() == Some(libc::ELOOP) => return Err(linked()),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::other("Configuration must be a regular file"));
    }
    if for_save && meta.nlink() != 1 {
        return Err(linked());
    }
    let mut source = String::new();
    file.take(LIMIT + 1).read_to_string(&mut source)?;
    if source.len() as u64 > LIMIT {
        return Err(io::Error::other("Configuration exceeds 1 MiB"));
    }
    Ok(Some(source))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl Config {
    fn parse(source: &str) -> io::Result<Self> {
        toml::from_str(source).map_err(|error: toml::de::Error| {
            let rendered = error.to_string();
            let location = rendered.lines().next().unwrap_or("TOML parse error");
            io::Error::other(format!(
                "{location} · {}",
                error.message().replace('\n', " ")
            ))
        })
    }

    pub fn validate(&self) -> io::Result<()> {
        if self.models.is_empty() {
            return Err(io::Error::other("Add a model first"));
        }
        if self
            .extends
            .as_ref()
            .is_some_and(|p| !PROFILES.contains(&p.as_str()))
        {
            return Err(io::Error::other("Check profile and model entries"));
        }
        let mut ids = std::collections::HashSet::new();
        for model in &self.models {
            if !Path::new(&model.path).is_absolute() {
                return Err(invalid("Enter an absolute model path"));
            }
            if model.id.trim().is_empty()
                || model.id.contains('=')
                || model
                    .id
                    .chars()
                    .chain(model.path.chars())
                    .any(char::is_control)
                || !ids.insert(model.id.trim())
            {
                return Err(invalid("Check model paths and unique IDs"));
            }
        }
        if let Some(listen) = &self.listen {
            if listen.chars().any(char::is_control)
                || !(Path::new(listen).is_absolute() && listen.len() < 104
                    || listen
                        .parse::<SocketAddr>()
                        .is_ok_and(|addr| addr.port() != 0))
            {
                return Err(invalid("Enter an absolute socket path or IP:port"));
            }
        }
        Ok(())
    }
}

fn set(table: &mut Table, key: &str, text: &str) {
    if table.get(key).and_then(Item::as_str) == Some(text) {
        return;
    }
    let mut value = Value::from(text);
    if let Some(old) = table.get(key).and_then(Item::as_value) {
        *value.decor_mut() = old.decor().clone();
    }
    table[key] = Item::Value(value);
}

impl Document {
    pub fn open(path: &Path) -> io::Result<Self> {
        let source = read(path, false)?;
        let config = Config::parse(source.as_deref().unwrap_or(""))?;
        Ok(Self { source, config })
    }

    pub fn save(&self, path: &Path, edit: &Edit) -> io::Result<Config> {
        self.save_with_sync(path, edit, fs::File::sync_all)
    }

    fn apply(&self, doc: &mut DocumentMut, edit: &Edit) -> io::Result<()> {
        match edit {
            Edit::Listen(address) => set(doc.as_table_mut(), "listen", address.trim()),
            Edit::Models(models) => {
                // Apply the entire list in memory. Validate and rename the file only once.
                for (i, model) in models.iter().enumerate() {
                    let index = (i < self.config.models.len()).then_some(i);
                    self.apply(doc, &Edit::Model(index, model.clone()))?;
                }
                for i in (models.len()..self.config.models.len()).rev() {
                    self.apply(doc, &Edit::Remove(i))?;
                }
            }
            edit => {
                if !doc.contains_key("models") {
                    doc["models"] = Item::ArrayOfTables(ArrayOfTables::new());
                }
                let models = doc["models"]
                    .as_array_of_tables_mut()
                    .ok_or_else(|| io::Error::other("Use [[models]] tables"))?;
                let missing = || io::Error::other("Unknown model");
                match edit {
                    Edit::Model(index, model) => {
                        let table = if let Some(index) = index {
                            models.get_mut(*index).ok_or_else(missing)?
                        } else {
                            let index = models.len();
                            models.push(Table::new());
                            models.get_mut(index).ok_or_else(missing)?
                        };
                        set(table, "id", model.id.trim());
                        set(table, "path", model.path.trim());
                    }
                    Edit::Remove(index) if *index < models.len() => {
                        models.remove(*index);
                    }
                    _ => return Err(missing()),
                }
            }
        }
        Ok(())
    }

    fn save_with_sync(
        &self,
        path: &Path,
        edit: &Edit,
        sync_directory: impl FnOnce(&fs::File) -> io::Result<()>,
    ) -> io::Result<Config> {
        let mut doc = self
            .source
            .as_deref()
            .unwrap_or("")
            .parse::<DocumentMut>()
            .map_err(|_| io::Error::other("Invalid TOML"))?;
        self.apply(&mut doc, edit)?;
        let text = doc.to_string();
        let config = Config::parse(&text)?;
        config.validate()?;
        let edited = match edit {
            Edit::Model(_, model) => std::slice::from_ref(model),
            Edit::Models(models) => models.as_slice(),
            _ => &[],
        };
        for model in edited {
            if !Path::new(model.path.trim()).join("config.json").is_file() {
                return Err(invalid(
                    "Choose a model directory containing a config.json file",
                ));
            }
        }
        if text.len() as u64 > LIMIT {
            return Err(io::Error::other("Configuration exceeds 1 MiB"));
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let directory = fs::File::open(parent)?;
        let (temp, mut file) = private_temp(parent)?;
        let result = (|| {
            file.write_all(text.as_bytes())?;
            file.sync_all()?;
            if self.source != read(path, true)? {
                return Err(io::Error::other(
                    "Configuration changed. Reopen the editor.",
                ));
            }
            fs::rename(&temp, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result?;
        // The new file is already visible. The supervisor must still reload or restart.
        if let Err(error) = sync_directory(&directory) {
            let _ = writeln!(
                io::stderr(),
                "saragossa-menu: configuration saved, directory sync failed: {error}"
            );
        }
        Ok(config)
    }
}

fn private_temp(parent: &Path) -> io::Result<(std::path::PathBuf, fs::File)> {
    for attempt in 0..32 {
        let path = parent.join(format!(".saragossa-{}-{attempt}.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other(
        "Could not create a private configuration file",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    // The menu handoff (`/admin/menu`) decodes the same `Control` as stdio MCP.
    #[test]
    fn handoff_control_refuses_non_loopback_listen() {
        for listen in [
            "0.0.0.0:8081",
            "[::ffff:127.0.0.1]:8081",
            "192.168.1.25:8081",
        ] {
            let body = serde_json::json!({"set_listen": {"listen": listen}});
            assert!(serde_json::from_value::<Control>(body).is_err(), "{listen}");
        }
        let body = serde_json::json!({"set_listen": {"listen": "127.0.0.1:8081"}});
        assert!(serde_json::from_value::<Control>(body).is_ok());
    }

    const SOURCE: &str = r#"# Keep this file
extends = 'fast'
listen = '/tmp/first.sock' # endpoint
[serve]
queue = 7 # untouched
[[models]]
id = 'a' # alias
path = '/a' # local
[[models]]
id = 'b'
path = '/b'
[other]
name = "keep me"
"#;

    #[test]
    fn only_the_selected_keys_change_and_comments_survive() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("menu.toml");
        fs::write(&path, SOURCE)?;
        let save = |edit| Document::open(&path)?.save(&path, &edit);
        let config = save(Edit::Listen("[::1]:8080".into()))?;
        assert_eq!(config.listen.as_deref(), Some("[::1]:8080"));
        let model_dir = dir.path().join("c #\"quoted\"");
        fs::create_dir(&model_dir)?;
        fs::write(model_dir.join("config.json"), "{}")?;
        let model = Model {
            id: "c".into(),
            path: model_dir.display().to_string(),
        };
        let config = save(Edit::Model(Some(0), model.clone()))?;
        assert_eq!(config.models[0].path, model.path);
        assert_eq!(config.models[1].id, "b");
        let text = fs::read_to_string(&path)?;
        for part in [
            "# Keep this file",
            "extends = 'fast'",
            "# endpoint",
            "[serve]\nqueue = 7 # untouched",
            "# alias",
            "# local",
            "id = 'b'\npath = '/b'",
            "[other]\nname = \"keep me\"",
        ] {
            assert!(text.contains(part), "{text}");
        }
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);
        assert_eq!(save(Edit::Remove(1))?.models.len(), 1);
        assert_eq!(
            save(Edit::Model(
                None,
                Model {
                    id: "d".into(),
                    path: model.path
                }
            ))?
            .models
            .len(),
            2
        );
        Ok(())
    }

    #[test]
    fn invalid_or_stale_edits_never_overwrite_the_file() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("menu.toml");
        fs::write(&path, SOURCE)?;
        for edit in [
            Edit::Listen("https://example.org".into()),
            Edit::Listen("127.0.0.1:0".into()),
            Edit::Listen("/tmp/\naddress".into()),
            Edit::Model(
                None,
                Model {
                    id: "b".into(),
                    path: "/dup".into(),
                },
            ),
            Edit::Model(Some(1), Model::default()),
            Edit::Remove(3),
        ] {
            assert!(Document::open(&path)?.save(&path, &edit).is_err());
            assert_eq!(fs::read_to_string(&path)?, SOURCE);
        }
        let doc = Document::open(&path)?;
        fs::write(&path, "# another writer")?;
        assert!(doc.save(&path, &Edit::Remove(0)).is_err());
        assert_eq!(fs::read_to_string(&path)?, "# another writer");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn directory_sync_failure_after_rename_still_returns_the_saved_config() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("menu.toml");
        fs::write(&path, SOURCE)?;
        let mut synced = false;
        let config =
            Document::open(&path)?.save_with_sync(&path, &Edit::Remove(0), |directory| {
                assert!(directory.metadata()?.is_dir());
                assert_eq!(Document::open(&path)?.config.models[0].id, "b");
                synced = true;
                Err(io::Error::from_raw_os_error(libc::EIO))
            })?;
        assert!(synced);
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.models[0].id, "b");
        Ok(())
    }

    #[test]
    fn reading_a_device_is_refused_even_when_it_looks_empty() {
        let error = Document::open(Path::new("/dev/null"))
            .err()
            .expect("invariant: character device");
        assert!(error.to_string().contains("regular file"));
    }

    #[test]
    fn linked_files_are_readable_but_saves_never_replace_them() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("menu.toml");
        fs::write(&path, SOURCE)?;
        let link = dir.path().join("link.toml");
        std::os::unix::fs::symlink(&path, &link)?;
        let edit = Edit::Remove(0);
        let refused = |file: &Path| -> io::Result<()> {
            let doc = Document::open(file)?;
            assert_eq!(doc.config.models.len(), 2);
            let error = doc.save(file, &edit).err().expect("invariant: linked file");
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
            assert!(error.to_string().contains("symbolic or hard links"));
            assert_eq!(fs::read_to_string(file)?, SOURCE);
            Ok(())
        };
        refused(&link)?;
        assert!(link.is_symlink());
        fs::hard_link(&path, dir.path().join("hard.toml"))?;
        refused(&path)?;
        assert_eq!(fs::metadata(&path)?.nlink(), 2);
        Ok(())
    }

    #[test]
    fn model_metadata_must_be_a_file_before_save() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("menu.toml");
        fs::write(&path, SOURCE)?;
        let doc = Document::open(&path)?;
        for index in [None, Some(0)] {
            let model = Model {
                id: "new".into(),
                path: dir.path().display().to_string(),
            };
            let result = doc.save(&path, &Edit::Model(index, model));
            let error = result.err().expect("invariant: no metadata file");
            assert!(error.to_string().contains("config.json"));
            assert_eq!(fs::read_to_string(&path)?, SOURCE);
            if index.is_none() {
                fs::create_dir(dir.path().join("config.json"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn save_skips_existing_temporary_names() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("menu.toml");
        fs::write(&path, SOURCE)?;
        let other = dir
            .path()
            .join(format!(".saragossa-{}-0.tmp", std::process::id()));
        fs::write(&other, "keep")?;
        Document::open(&path)?.save(&path, &Edit::Remove(0))?;
        assert_eq!(fs::read_to_string(other)?, "keep");
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
        Ok(())
    }
}
