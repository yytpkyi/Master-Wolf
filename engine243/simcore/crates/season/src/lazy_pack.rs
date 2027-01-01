// Included only in the training build of simcore-season. Keep original indices
// and original JSON bytes, including every possible DIY and summon loadout.
struct TrainingDefs {
    file: std::sync::Mutex<std::fs::File>,
    entries: Vec<(u64, usize, std::sync::OnceLock<Result<Value,String>>)>,
}

impl TrainingDefs {
    fn get(&self, i: usize) -> Result<Value,String> {
        use std::io::{Read,Seek,SeekFrom};
        let (offset,len,cell)=self.entries.get(i).ok_or("missing packed definition")?;
        cell.get_or_init(|| {
            let mut buf=vec![0;*len];
            let mut f=self.file.lock().map_err(|_|"training pack lock")?;
            f.seek(SeekFrom::Start(*offset)).and_then(|_|f.read_exact(&mut buf))
                .map_err(|e|format!("training definition {i}: {e}"))?;
            serde_json::from_slice(&buf).map_err(|e|format!("training definition {i}: {e}"))
        }).clone()
    }
}

impl Pack {
    pub fn training_file(path:&str) -> Result<Self,String> {
        use std::io::Read;
        use serde_json::value::RawValue;
        #[derive(serde::Deserialize)]
        struct Index<'a> { #[serde(borrow)] defs:&'a RawValue }
        let mut file=std::fs::File::open(path).map_err(|e|e.to_string())?;
        let mut bytes=Vec::with_capacity(file.metadata().map_err(|e|e.to_string())?.len() as usize);
        file.read_to_end(&mut bytes).map_err(|e|e.to_string())?;
        let idx:Index=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
        let raw=idx.defs.get();
        let defs:Vec<&RawValue>=serde_json::from_str(raw).map_err(|e|e.to_string())?;
        let offset=|s:&str|s.as_ptr() as usize - bytes.as_ptr() as usize;
        let entries=defs.iter().map(|v|(offset(v.get()) as u64,v.get().len(),Default::default())).collect();
        // Preserve the original global timing checks. Retain a witness for
        // each existential check, scanning without caching unrelated rows.
        let mut checks:Vec<_>=REQUIRED_TIMINGS.iter().chain(OPTIONAL_TIMINGS.iter())
            .filter(|t|t.0=="defs").collect();
        let mut meta=bytes[..offset(raw)].to_vec();
        meta.push(b'[');
        let mut first=true;
        for v in defs {
            if checks.is_empty(){break}
            let row:Value=serde_json::from_str(v.get()).map_err(|e|e.to_string())?;
            let before=checks.len();
            checks.retain(|t|!row.pointer(t.1).is_some_and(t.2));
            if checks.len()!=before {
                if !first {meta.push(b',');}
                first=false;
                meta.extend_from_slice(v.get().as_bytes());
            }
        }
        meta.push(b']');
        meta.extend_from_slice(&bytes[offset(raw)+raw.len()..]);
        let mut pack=Self::parse(&meta)?;
        pack.1=Some(TrainingDefs{file:std::sync::Mutex::new(file),entries});
        Ok(pack)
    }
}
