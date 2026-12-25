//! Crate-wide error type.
use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// Invalid user input / configuration (CLI exit code 2).
    Invalid(String),
    /// Index schema / model mismatch (needs `mboost index --full`).
    Schema(String),
    /// Lint-ack store could not be read or parsed.
    AckLoad(String),
    /// Item not found (missing file, missing ack id ...).
    NotFound(String),
    Io(std::io::Error),
    Sqlite(rusqlite::Error),
    Json(serde_json::Error),
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(m)
            | Error::Schema(m)
            | Error::AckLoad(m)
            | Error::NotFound(m)
            | Error::Other(m) => f.write_str(m),
            Error::Io(e) => write!(f, "{e}"),
            Error::Sqlite(e) => write!(f, "{e}"),
            Error::Json(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Sqlite(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl Error {
    pub fn invalid(m: impl Into<String>) -> Self {
        Error::Invalid(m.into())
    }
    pub fn other(m: impl fmt::Display) -> Self {
        Error::Other(m.to_string())
    }
}
