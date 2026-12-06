use std::fmt;

/// Errors returned while decompressing or parsing a `.blend` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DnaError {
    UnexpectedEof { context: &'static str },
    InvalidMagic,
    InvalidHeader(String),
    DecompressionError(String),
    BudgetExceeded { kind: &'static str, limit: usize, actual: usize },
    InvalidBlock { offset: usize, reason: &'static str },
    MissingDna1,
    MalformedDna1(String),
}

impl fmt::Display for DnaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DnaError::UnexpectedEof { context } => {
                write!(f, "unexpected end of file while reading {context}")
            }
            DnaError::InvalidMagic => {
                write!(f, "invalid .blend magic (expected BLENDER, gzip, or zstd)")
            }
            DnaError::InvalidHeader(msg) => write!(f, "invalid .blend header: {msg}"),
            DnaError::DecompressionError(msg) => write!(f, "decompression failed: {msg}"),
            DnaError::BudgetExceeded { kind, limit, actual } => {
                write!(f, "{kind} budget exceeded: {actual} > limit {limit}")
            }
            DnaError::InvalidBlock { offset, reason } => {
                write!(f, "invalid block at offset {offset}: {reason}")
            }
            DnaError::MissingDna1 => write!(f, "missing DNA1 SDNA block"),
            DnaError::MalformedDna1(msg) => write!(f, "malformed DNA1 block: {msg}"),
        }
    }
}

impl std::error::Error for DnaError {}
