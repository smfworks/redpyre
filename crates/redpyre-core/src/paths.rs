//! OS-portable cache directory helper.
//!
//! Lookup order:
//! 1. `REDPYRE_CACHE_DIR` if set and non-empty
//! 2. Windows: `%LOCALAPPDATA%\redpyre`
//! 3. macOS: `$HOME/Library/Caches/redpyre`
//! 4. Linux / other Unix: `$XDG_CACHE_HOME/redpyre`, else `$HOME/.cache/redpyre`
//! 5. `std::env::temp_dir()/redpyre`

use std::ffi::OsString;
use std::path::PathBuf;

fn non_empty_var(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|v| !v.is_empty())
}

/// Return the RedPyre cache directory for the current OS.
pub fn cache_dir() -> PathBuf {
    if let Some(override_dir) = non_empty_var("REDPYRE_CACHE_DIR") {
        return PathBuf::from(override_dir);
    }
    platform_cache_dir().unwrap_or_else(|| std::env::temp_dir().join("redpyre"))
}

fn platform_cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        non_empty_var("LOCALAPPDATA").map(|p| PathBuf::from(p).join("redpyre"))
    }
    #[cfg(target_os = "macos")]
    {
        non_empty_var("HOME").map(|p| PathBuf::from(p).join("Library/Caches/redpyre"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = non_empty_var("XDG_CACHE_HOME") {
            return Some(PathBuf::from(xdg).join("redpyre"));
        }
        non_empty_var("HOME").map(|p| PathBuf::from(p).join(".cache/redpyre"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvRestore {
        key: &'static str,
        prev: Option<OsString>,
    }

    impl EnvRestore {
        fn set(key: &'static str, value: &str) -> Self {
            let prev = std::env::var_os(key);
            unsafe { std::env::set_var(key, value) };
            Self { key, prev }
        }
    }

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => unsafe { std::env::set_var(self.key, v) },
                None => unsafe { std::env::remove_var(self.key) },
            }
        }
    }

    #[test]
    fn cache_dir_is_non_empty_and_ends_with_redpyre_unless_overridden() {
        let dir = cache_dir();
        assert!(!dir.as_os_str().is_empty());
        if non_empty_var("REDPYRE_CACHE_DIR").is_none() {
            assert_eq!(
                dir.file_name().and_then(|s| s.to_str()),
                Some("redpyre"),
                "cache dir {dir:?}"
            );
        }
    }

    #[test]
    fn empty_cache_override_falls_back_to_platform_dir() {
        let _guard = ENV_LOCK.lock().unwrap();
        let _restore = EnvRestore::set("REDPYRE_CACHE_DIR", "");
        let dir = cache_dir();
        assert!(!dir.as_os_str().is_empty());
        assert_ne!(dir, PathBuf::from("redpyre"));
        assert_eq!(
            dir.file_name().and_then(|s| s.to_str()),
            Some("redpyre"),
            "empty override must not produce a relative cache path: {dir:?}"
        );
        assert!(
            dir.is_absolute() || dir.starts_with(std::env::temp_dir()),
            "fallback cache dir should be absolute, got {dir:?}"
        );
    }

    #[test]
    fn empty_platform_home_or_localappdata_is_ignored() {
        let _guard = ENV_LOCK.lock().unwrap();
        let _cache = EnvRestore::set("REDPYRE_CACHE_DIR", "");
        #[cfg(target_os = "windows")]
        let _platform = EnvRestore::set("LOCALAPPDATA", "");
        #[cfg(not(target_os = "windows"))]
        let _platform = EnvRestore::set("HOME", "");
        #[cfg(all(unix, not(target_os = "macos")))]
        let _xdg = EnvRestore::set("XDG_CACHE_HOME", "");
        let dir = cache_dir();
        assert_eq!(dir, std::env::temp_dir().join("redpyre"));
    }

    #[test]
    fn non_empty_var_rejects_empty_os_string() {
        let _guard = ENV_LOCK.lock().unwrap();
        let _restore = EnvRestore::set("REDPYRE_CACHE_DIR", "");
        assert!(non_empty_var("REDPYRE_CACHE_DIR").is_none());
    }
}
