//! Best-effort diagnostics shared by the engine and CLI.

// A hangup can close stderr while the engine is still serving requests.
// Keep each line together and let a failed write leave the request alone.
macro_rules! stderrln {
    ($($arg:tt)*) => {
        $crate::diagnostic::write_line(format_args!($($arg)*), std::io::stderr().lock())
    };
}

pub(crate) fn write_line(args: std::fmt::Arguments<'_>, mut out: impl std::io::Write) {
    let _ = writeln!(out, "{args}");
}

#[test]
fn diagnostic_ignores_broken_pipe() -> std::io::Result<()> {
    let mut line = Vec::new();
    write_line(format_args!("request {}", 42), &mut line);
    assert_eq!(line, b"request 42\n");

    let (reader, writer) = std::io::pipe()?;
    drop(reader);
    write_line(format_args!("request {}", 42), writer);
    Ok(())
}
