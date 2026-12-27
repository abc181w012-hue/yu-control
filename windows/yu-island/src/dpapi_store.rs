use std::fs;
use std::path::{Path, PathBuf};

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde_json::{Map, Value};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{LocalFree, HLOCAL};
use windows::Win32::Security::Cryptography::{
    CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
};

const SENSITIVE_KEYS: &[&str] = &["token", "asr_api_key"];

pub fn settings_file_path(data_dir: &Path) -> PathBuf {
    data_dir.join("settings.json")
}

pub fn dpapi_protect(plain: &str) -> Option<String> {
    if plain.is_empty() {
        return Some(String::new());
    }
    let bytes = plain.as_bytes();
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: bytes.len() as u32,
        pbData: bytes.as_ptr() as *mut u8,
    };
    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    unsafe {
        if CryptProtectData(
            &in_blob,
            PCWSTR::null(),
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
        .is_err()
        {
            return None;
        }
        if out_blob.pbData.is_null() || out_blob.cbData == 0 {
            return None;
        }
        let slice = std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize);
        let encoded = format!("dpapi:{}", B64.encode(slice));
        let _ = LocalFree(Some(HLOCAL(out_blob.pbData as *mut core::ffi::c_void)));
        Some(encoded)
    }
}

pub fn dpapi_unprotect(stored: &str) -> Option<String> {
    let Some(b64_part) = stored.strip_prefix("dpapi:") else {
        return Some(stored.to_string());
    };
    let mut cipher = B64.decode(b64_part.trim()).ok()?;
    if cipher.is_empty() {
        return Some(String::new());
    }
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: cipher.len() as u32,
        pbData: cipher.as_mut_ptr(),
    };
    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    unsafe {
        if CryptUnprotectData(
            &in_blob,
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
        .is_err()
        {
            return None;
        }
        if out_blob.pbData.is_null() {
            return Some(String::new());
        }
        let slice = std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize);
        let text = String::from_utf8_lossy(slice).into_owned();
        let _ = LocalFree(Some(HLOCAL(out_blob.pbData as *mut core::ffi::c_void)));
        Some(text)
    }
}

pub fn load_local_settings(data_dir: &Path) -> Map<String, Value> {
    let path = settings_file_path(data_dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return Map::new();
    };
    let Ok(Value::Object(mut obj)) =
        serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}'))
    else {
        return Map::new();
    };
    for &key in SENSITIVE_KEYS {
        if let Some(Value::String(val)) = obj.get(key).cloned() {
            if val.starts_with("dpapi:") {
                let plain = dpapi_unprotect(&val).unwrap_or_default();
                obj.insert(key.to_string(), Value::String(plain));
            }
        }
    }
    obj
}

pub fn save_local_settings(data_dir: &Path, incoming: &Map<String, Value>) -> Result<(), String> {
    let mut merged = load_local_settings(data_dir);
    for (k, v) in incoming {
        merged.insert(k.clone(), v.clone());
    }
    for &key in SENSITIVE_KEYS {
        if let Some(Value::String(secret)) = merged.get(key).cloned() {
            if !secret.is_empty() && !secret.starts_with("dpapi:") {
                if let Some(enc) = dpapi_protect(&secret) {
                    merged.insert(key.to_string(), Value::String(enc));
                }
            }
        }
    }
    if let Some(parent) = settings_file_path(data_dir).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let serialized = serde_json::to_string_pretty(&Value::Object(merged))
        .map_err(|e| format!("Failed to serialize settings.json: {e}"))?;
    fs::write(settings_file_path(data_dir), serialized)
        .map_err(|e| format!("Failed to write settings.json: {e}"))
}

#[cfg(test)]
mod tests {
    use super::{dpapi_protect, dpapi_unprotect, load_local_settings, save_local_settings};
    use serde_json::{Map, Value};

    #[test]
    fn dpapi_roundtrip_preserves_secret_and_matches_prefix() {
        let enc = dpapi_protect("sk-test-secret-123").expect("dpapi protect");
        assert!(enc.starts_with("dpapi:"));
        assert!(!enc.contains("sk-test-secret-123"));
        let dec = dpapi_unprotect(&enc).expect("dpapi unprotect");
        assert_eq!(dec, "sk-test-secret-123");

        let dir = std::env::temp_dir().join("yu_island_dpapi_test");
        let _ = std::fs::remove_dir_all(&dir);
        let mut map = Map::new();
        map.insert("token".into(), Value::String("sk-live-999".into()));
        map.insert("tts_enabled".into(), Value::Bool(true));
        save_local_settings(&dir, &map).expect("save settings");
        let raw_on_disk = std::fs::read_to_string(dir.join("settings.json")).unwrap();
        assert!(!raw_on_disk.contains("sk-live-999"));
        assert!(raw_on_disk.contains("dpapi:"));
        let loaded = load_local_settings(&dir);
        assert_eq!(loaded.get("token").and_then(Value::as_str), Some("sk-live-999"));
        assert_eq!(loaded.get("tts_enabled").and_then(Value::as_bool), Some(true));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
