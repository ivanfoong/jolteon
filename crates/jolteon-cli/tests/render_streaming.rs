use std::{
    io::Write,
    process::{Command, Stdio},
};

/// `render` a triangle in `pt` to a PNG under a directory that does not exist. A frame in bands opens
/// its file before the first band, so it stops there with no summary; a frame held whole renders first,
/// prints its summary and stops at the write.
fn render_pt_to_absent(bloom: Option<&str>) -> std::process::Output {
    let absent = std::env::temp_dir()
        .join(format!("jolteon-render-absent-{}", std::process::id()))
        .join("frame.png");
    let mut command = Command::new(env!("CARGO_BIN_EXE_jolteon"));
    command
        .args(["render", "-", "--format", "obj", "--backend", "cpu", "--mode", "pt", "--res", "2048x1025", "--spp", "1", "--denoise", "off", "--out"])
        .arg(&absent);
    if let Some(bloom) = bloom {
        command.args(["--bloom", bloom]);
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn render_streams_a_pt_frame_only_when_its_post_fx_runs_in_bands() {
    // 2048x1025 is over 2 MP. No denoiser and `--bloom 0` leave the frame to the bands.
    let bands = render_pt_to_absent(Some("0"));
    let stderr = String::from_utf8_lossy(&bands.stderr);
    assert!(bands.stdout.is_empty(), "a frame in bands printed a summary: {}", String::from_utf8_lossy(&bands.stdout));
    assert!(stderr.contains("ERR: create"), "{stderr}");

    // The default bloom holds the whole frame.
    let whole = render_pt_to_absent(None);
    let stderr = String::from_utf8_lossy(&whole.stderr);
    assert!(String::from_utf8_lossy(&whole.stdout).contains("cpu:pt 1spp"), "{stderr}");
    assert!(stderr.contains("ERR: write"), "{stderr}");
}
