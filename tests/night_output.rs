use std::{fs, process::Command};

#[test]
fn dry_run_preserves_an_existing_dated_output_directory() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("config.toml");
    let output = root.path().join("nights");
    let date = chrono::Local::now().format("%Y-%m-%d").to_string();
    let existing = output.join(date);
    fs::create_dir_all(&existing).unwrap();
    let note = existing.join("notes.md");
    fs::write(&note, "my existing notes").unwrap();
    fs::write(
        &config,
        "[sources]\nonly = []\n[agents.fixture]\ncommand = [\"git\", \"--version\"]\n",
    )
    .unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_sleepytoken"))
        .env("SLEEPYTOKEN_HOME", root.path())
        .args(["--config"])
        .arg(config)
        .args([
            "run",
            "--dry-run",
            "--for",
            "1m",
            "--agents",
            "fixture",
            "--out",
        ])
        .arg(&output)
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    assert_eq!(fs::read_to_string(&note).unwrap(), "my existing notes");
    assert_eq!(fs::read_dir(&output).unwrap().count(), 1);
}
