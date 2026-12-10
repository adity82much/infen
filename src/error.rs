use std::io;

/// An error returned by the inference library.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A filesystem operation failed.
    #[error("I/O error while {context}: {source}")]
    Io {
        /// The operation that was in progress.
        context: String,
        /// The underlying operating-system error.
        #[source]
        source: io::Error,
    },

    /// Model configuration is malformed or internally inconsistent.
    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),

    /// Tensor metadata, shape, layout, or storage is invalid.
    #[error("invalid tensor: {0}")]
    InvalidTensor(String),

    /// The requested model or execution feature is not supported.
    #[error("unsupported feature: {0}")]
    Unsupported(String),

    /// A token ID or token operation is invalid.
    #[error("invalid token: {0}")]
    InvalidToken(String),

    /// A request exceeds a preallocated capacity.
    #[error("capacity exceeded: requested {requested}, available {available}")]
    CapacityExceeded {
        /// The requested number of elements or positions.
        requested: usize,
        /// The configured number of elements or positions.
        available: usize,
    },

    /// A numerical operation received or produced an invalid value.
    #[error("numeric error: {0}")]
    Numeric(String),

    /// An operation is invalid for the object's current lifecycle state.
    #[error("invalid state: {0}")]
    InvalidState(String),
}

/// The result type used by the inference library.
pub type Result<T> = std::result::Result<T, Error>;

