use std::fs;
use std::path::PathBuf;
use std::process::Command;

use crate::backend::setup::jacobi_home;
use crate::error::{Error, Result};
use crate::runtime::fnv64;

pub fn is_url(path: &str) -> bool {
    path.starts_with("http://") || path.starts_with("https://")
}

/// Download a URL once into `~/.jacobi/downloads/` and return the cached local path.
pub fn fetch(url: &str) -> Result<PathBuf> {
    let bare = url.split(['?', '#']).next().unwrap_or(url);
    let ext = bare
        .rsplit('/')
        .next()
        .and_then(|s| s.rsplit_once('.'))
        .map(|(_, e)| e)
        .unwrap_or("bin");
    let dir = PathBuf::from(jacobi_home()?).join("downloads");
    let path = dir.join(format!("{:016x}.{}", fnv64(url.as_bytes()), ext));
    if fs::metadata(&path).is_ok() {
        return Ok(path);
    }
    fs::create_dir_all(&dir)?;
    let tmp = path.with_extension(format!("{}.part", ext));
    let status = Command::new("curl")
        .args(["-fL", "--progress-bar", "-o"])
        .arg(&tmp)
        .arg(url)
        .status()?;
    if !status.success() {
        let _ = fs::remove_file(&tmp);
        return Err(Error::msg(format!("failed to download {}", url)));
    }
    fs::rename(&tmp, &path)?;
    Ok(path)
}
