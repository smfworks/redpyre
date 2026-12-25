//! OS-portable cache directory helper.
//!
//! Lookup order:
//! 1. `REDPYRE_CACHE_DIR` if set
//! 2. Windows: `%LOCALAPPDATA%\redpyre`
//! 3. macOS: `$HOME/Library/Caches/redpyre`
//! 4. Linux / other Unix: `$XDG_CACHE_HOME/redpyre`, else `$HOME/.cache/redpyre`
//! 5. `std::env::temp_dir()/redpyre`

use std::path::PathBuf;

/// Return the RedPyre cache directory for the current OS.
pub fn cache_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("REDPYRE_CACHE_DIR") {
        if !override_dir.is_empty() {
            return PathBuf::from(override_dir);
        }
    }
    platform_cache_dir().unwrap_or_else(|| std::env::temp_dir().join("redpyre"))
}

fn platform_cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("redpyre"))
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|p| PathBuf::from(p).join("Library/Caches/redpyre"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return Some(PathBuf::from(xdg).join("redpyre"));
            }
        }
        std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache/redpyre"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_dir_is_non_empty_and_ends_with_redpyre_unless_overridden() {
        let dir = cache_dir();
        assert!(!dir.as_os_str().is_empty());
        if std::env::var_os("REDPYRE_CACHE_DIR").is_none() {
            assert_eq!(
                dir.file_name().and_then(|s| s.to_str()),
                Some("redpyre"),
                "cache dir {dir:?}"
            );
        }
    }
}
