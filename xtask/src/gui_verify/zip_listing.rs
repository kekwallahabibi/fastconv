//! Pure-Rust ZIP central-directory reader.
//!
//! Used to prove an APK actually packages `lib/x86_64/libfastconv_ffi.so`
//! without depending on `unzip` being installed.

const EOCD_SIGNATURE: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
const CENTRAL_DIR_SIGNATURE: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
const EOCD_MIN_LEN: usize = 22;
const CENTRAL_HEADER_MIN_LEN: usize = 46;

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset.saturating_add(2))
        .ok_or_else(|| format!("ZIP is truncated at byte {offset}"))?;
    let pair: [u8; 2] = slice
        .try_into()
        .map_err(|_| format!("ZIP is truncated at byte {offset}"))?;
    Ok(u16::from_le_bytes(pair))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset.saturating_add(4))
        .ok_or_else(|| format!("ZIP is truncated at byte {offset}"))?;
    let quad: [u8; 4] = slice
        .try_into()
        .map_err(|_| format!("ZIP is truncated at byte {offset}"))?;
    Ok(u32::from_le_bytes(quad))
}

/// Find the end-of-central-directory record, scanning backwards.
fn find_eocd(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < EOCD_MIN_LEN {
        return Err("ZIP is too short to contain an end-of-central-directory record".to_owned());
    }
    let last_start = bytes.len() - EOCD_MIN_LEN;
    for offset in (0..=last_start).rev() {
        if bytes.get(offset..offset + 4) != Some(EOCD_SIGNATURE.as_slice()) {
            continue;
        }
        // A ZIP comment may itself contain the EOCD signature, so only accept
        // a candidate whose declared comment length reaches exactly to EOF.
        let comment_len = usize::from(read_u16(bytes, offset + 20)?);
        if offset
            .checked_add(EOCD_MIN_LEN)
            .and_then(|end| end.checked_add(comment_len))
            == Some(bytes.len())
        {
            return Ok(offset);
        }
    }
    Err("no ZIP end-of-central-directory record found".to_owned())
}

/// List every file name in the archive's central directory.
pub(crate) fn entry_names(bytes: &[u8]) -> Result<Vec<String>, String> {
    let eocd = find_eocd(bytes)?;
    let disk = read_u16(bytes, eocd + 4)?;
    let directory_disk = read_u16(bytes, eocd + 6)?;
    let entries = read_u16(bytes, eocd + 10)?;
    let directory_size = read_u32(bytes, eocd + 12)?;
    let directory_offset = read_u32(bytes, eocd + 16)?;
    if disk != 0 || directory_disk != 0 {
        return Err("multi-disk ZIP archives are not supported".to_owned());
    }
    if entries == u16::MAX || directory_offset == u32::MAX || directory_size == u32::MAX {
        return Err("ZIP64 archives are not supported".to_owned());
    }

    let mut names = Vec::with_capacity(usize::from(entries));
    let directory_start = usize::try_from(directory_offset)
        .map_err(|err| format!("central directory offset does not fit: {err}"))?;
    let directory_size = usize::try_from(directory_size)
        .map_err(|err| format!("central directory size does not fit: {err}"))?;
    let directory_end = directory_start
        .checked_add(directory_size)
        .ok_or_else(|| "central directory range overflows".to_owned())?;
    if directory_end > eocd {
        return Err(format!(
            "central directory ends at byte {directory_end}, past the end record at byte {eocd}"
        ));
    }
    let mut cursor = directory_start;
    for _ in 0..entries {
        if cursor
            .checked_add(CENTRAL_HEADER_MIN_LEN)
            .is_none_or(|end| end > directory_end)
        {
            return Err(format!(
                "central directory entry at byte {cursor} extends past the declared directory end"
            ));
        }
        if bytes.get(cursor..cursor + 4) != Some(CENTRAL_DIR_SIGNATURE.as_slice()) {
            return Err(format!(
                "central directory entry at byte {cursor} has no valid signature"
            ));
        }
        let name_len = usize::from(read_u16(bytes, cursor + 28)?);
        let extra_len = usize::from(read_u16(bytes, cursor + 30)?);
        let comment_len = usize::from(read_u16(bytes, cursor + 32)?);
        let name_start = cursor + CENTRAL_HEADER_MIN_LEN;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| "ZIP entry name offset overflows".to_owned())?;
        let record_end = name_end
            .checked_add(extra_len)
            .and_then(|value| value.checked_add(comment_len))
            .ok_or_else(|| "ZIP central directory offset overflows".to_owned())?;
        if record_end > directory_end {
            return Err(format!(
                "central directory entry at byte {cursor} ends at byte {record_end}, past the declared directory end {directory_end}"
            ));
        }
        let name_bytes = bytes
            .get(name_start..name_end)
            .ok_or_else(|| format!("ZIP entry name at byte {name_start} is truncated"))?;
        names.push(String::from_utf8_lossy(name_bytes).into_owned());
        cursor = record_end;
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::entry_names;

    fn push_u16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn synthetic_zip(names: &[&str]) -> Result<Vec<u8>, String> {
        let mut directory = Vec::new();
        for name in names {
            directory.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            directory.extend_from_slice(&[20, 0]); // version made by
            directory.extend_from_slice(&[20, 0]); // version needed
            push_u16(&mut directory, 0); // flags
            push_u16(&mut directory, 0); // compression
            push_u16(&mut directory, 0); // mod time
            push_u16(&mut directory, 0); // mod date
            push_u32(&mut directory, 0); // crc32
            push_u32(&mut directory, 0); // compressed size
            push_u32(&mut directory, 0); // uncompressed size
            let length = u16::try_from(name.len()).map_err(|err| err.to_string())?;
            push_u16(&mut directory, length);
            push_u16(&mut directory, 0);
            push_u16(&mut directory, 0);
            push_u16(&mut directory, 0);
            push_u16(&mut directory, 0);
            push_u32(&mut directory, 0);
            push_u32(&mut directory, 0);
            directory.extend_from_slice(name.as_bytes());
        }
        let prefix = b"local-entry-prefix";
        let directory_offset = u32::try_from(prefix.len()).map_err(|err| err.to_string())?;
        let directory_size = u32::try_from(directory.len()).map_err(|err| err.to_string())?;
        let mut out = prefix.to_vec();
        out.extend_from_slice(&directory);
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        let count = u16::try_from(names.len()).map_err(|err| err.to_string())?;
        push_u16(&mut out, count);
        push_u16(&mut out, count);
        push_u32(&mut out, directory_size);
        push_u32(&mut out, directory_offset);
        push_u16(&mut out, 0);
        Ok(out)
    }

    #[test]
    fn lists_apk_native_library_names() -> Result<(), String> {
        let zip = synthetic_zip(&[
            "AndroidManifest.xml",
            "classes.dex",
            "lib/x86_64/libfastconv_ffi.so",
        ])?;
        let names = entry_names(&zip)?;
        assert!(
            names
                .iter()
                .any(|name| name == "lib/x86_64/libfastconv_ffi.so")
        );
        assert_eq!(names.len(), 3);
        Ok(())
    }

    #[test]
    fn missing_native_library_is_visible_in_the_listing() -> Result<(), String> {
        let zip = synthetic_zip(&["AndroidManifest.xml", "lib/arm64-v8a/libfastconv_ffi.so"])?;
        let names = entry_names(&zip)?;
        assert!(
            !names
                .iter()
                .any(|name| name == "lib/x86_64/libfastconv_ffi.so")
        );
        Ok(())
    }

    #[test]
    fn garbage_input_is_an_error() {
        assert!(entry_names(b"not a zip").is_err());
    }

    #[test]
    fn truncated_central_directory_is_an_error() -> Result<(), String> {
        let zip = synthetic_zip(&["a"])?;
        let truncated = &zip[..zip.len() - 22];
        assert!(entry_names(truncated).is_err());
        Ok(())
    }

    #[test]
    fn signature_inside_the_zip_comment_does_not_confuse_eocd() -> Result<(), String> {
        let mut zip = synthetic_zip(&["lib/x86_64/libfastconv_ffi.so"])?;
        let comment = b"note: PK\x05\x06 is only comment text, not the real record";
        let len = u16::try_from(comment.len()).map_err(|err| err.to_string())?;
        let comment_len_offset = zip.len() - 2;
        zip[comment_len_offset..].copy_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(comment);
        let names = entry_names(&zip)?;
        assert_eq!(names, vec!["lib/x86_64/libfastconv_ffi.so".to_owned()]);
        Ok(())
    }

    #[test]
    fn entry_outside_the_declared_central_directory_is_rejected() -> Result<(), String> {
        let mut zip = synthetic_zip(&["lib/x86_64/libfastconv_ffi.so"])?;
        let eocd = zip.len() - 22;
        // Shrink the declared directory size so the entry no longer fits.
        zip[eocd + 12..eocd + 16].copy_from_slice(&1_u32.to_le_bytes());
        assert!(entry_names(&zip).is_err());
        Ok(())
    }

    #[test]
    fn zip64_sentinel_is_rejected() -> Result<(), String> {
        let mut zip = synthetic_zip(&["a"])?;
        let eocd = zip.len() - 22;
        // entries = 0xFFFF
        zip[eocd + 10] = 0xFF;
        zip[eocd + 11] = 0xFF;
        assert!(entry_names(&zip).is_err());
        Ok(())
    }
}
