//! The menu only owns the listener and the model registry. Never replace the
//! original document with a serialization of our partial view of it.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

use serde::Deserialize;
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, Value};

use crate::admin_protocol::PROFILES;

const LIMIT: u64 = 1024 * 1024;

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Config {
    pub extends: Option<String>,
    pub listen: Option<String>,
    pub models: Vec<Model>,
}

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub path: String,
}

pub enum Edit {
    Listen(String),
    Model(Option<usize>, Model),
    Remove(usize),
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

fn read(path: &Path) -> io::Result<Option<String>> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(io::Error::other(
            "Expected a regular configuration file with one link",
        ));
    }
    let mut source = String::new();
    file.take(LIMIT + 1).read_to_string(&mut source)?;
    if source.len() as u64 > LIMIT {
        return Err(io::Error::other("Configuration exceeds 1 MiB"));
    }
    Ok(Some(source))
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
        if self
            .extends
            .as_ref()
            .is_some_and(|p| !PROFILES.contains(&p.as_str()))
            || self.models.is_empty()
        {
            return Err(io::Error::other("Check profile and model entries"));
        }
        let mut ids = std::collections::HashSet::new();
        for model in &self.models {
            if model.id.trim().is_empty()
                || model.id.contains('=')
                || model.path.trim().is_empty()
                || model
                    .id
                    .chars()
                    .chain(model.path.chars())
                    .any(char::is_control)
                || !ids.insert(model.id.trim())
            {
                return Err(io::Error::other("Check model paths and unique IDs"));
            }
        }
        if let Some(listen) = &self.listen {
            if listen.chars().any(char::is_control)
                || !(Path::new(listen).is_absolute() && listen.len() < 104
                    || listen
                        .parse::<SocketAddr>()
                        .is_ok_and(|addr| addr.port() != 0))
            {
                return Err(io::Error::other("Enter an absolute socket path or IP:port"));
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
        let source = read(path)?;
        let config = Config::parse(source.as_deref().unwrap_or(""))?;
        Ok(Self { source, config })
    }

    pub fn save(self, path: &Path, edit: Edit) -> io::Result<Config> {
        let mut doc = self
            .source
            .as_deref()
            .unwrap_or("")
            .parse::<DocumentMut>()
            .map_err(|_| io::Error::other("Invalid TOML"))?;
        match edit {
            Edit::Listen(address) => set(doc.as_table_mut(), "listen", address.trim()),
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
                            models.get_mut(index).ok_or_else(missing)?
                        } else {
                            let index = models.len();
                            models.push(Table::new());
                            models.get_mut(index).ok_or_else(missing)?
                        };
                        set(table, "id", model.id.trim());
                        set(table, "path", model.path.trim());
                    }
                    Edit::Remove(index) if index < models.len() => {
                        models.remove(index);
                    }
                    _ => return Err(missing()),
                }
            }
        }
        let text = doc.to_string();
        let config = Config::parse(&text)?;
        config.validate()?;
        if text.len() as u64 > LIMIT {
            return Err(io::Error::other("Configuration exceeds 1 MiB"));
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        temp.write_all(text.as_bytes())?;
        temp.as_file().sync_all()?;
        if self.source != read(path)? {
            return Err(io::Error::other(
                "Configuration changed. Reopen the editor.",
            ));
        }
        temp.persist(path)?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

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
        let save = |edit| Document::open(&path)?.save(&path, edit);
        let config = save(Edit::Listen("[::1]:8080".into()))?;
        assert_eq!(config.listen.as_deref(), Some("[::1]:8080"));
        let model = Model {
            id: "c".into(),
            path: "/c #\"quoted\"".into(),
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
                    path: "/d".into()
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
            assert!(Document::open(&path)?.save(&path, edit).is_err());
            assert_eq!(fs::read_to_string(&path)?, SOURCE);
        }
        let doc = Document::open(&path)?;
        fs::write(&path, "# another writer")?;
        assert!(doc.save(&path, Edit::Remove(0)).is_err());
        assert_eq!(fs::read_to_string(&path)?, "# another writer");
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(path, &link)?;
        assert!(Document::open(&link).is_err());
        Ok(())
    }
}
