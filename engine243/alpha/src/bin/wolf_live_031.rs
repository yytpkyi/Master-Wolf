fn main() { if let Err(e) = stronghold_rs::wolf_live::main() { eprintln!("{e}"); std::process::exit(1); } }
