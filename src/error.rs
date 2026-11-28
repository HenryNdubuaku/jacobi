use std::fmt;
use std::panic::Location;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn msg(s: impl Into<String>) -> Self {
        Self(s.into())
    }

    /// Attach a caller source location (`at file:line:col`) if the error does not already
    /// carry a source trace from an earlier failing op.
    pub fn with_location(self, loc: &'static Location<'static>) -> Self {
        if self.0.contains("\n  at ") {
            return self;
        }
        Self(format!(
            "{}\n  at {}:{}:{}",
            self.0,
            loc.file(),
            loc.line(),
            loc.column()
        ))
    }

    /// Attach a named operation context (such as `"matmul"` or `"reshape"`) plus caller location.
    pub fn with_op_location(self, op: &str, loc: &'static Location<'static>) -> Self {
        if self.0.contains("\n  at ") {
            return self;
        }
        Self(format!(
            "{}\n  at {} ({}:{}:{})",
            self.0,
            op,
            loc.file(),
            loc.line(),
            loc.column()
        ))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}
