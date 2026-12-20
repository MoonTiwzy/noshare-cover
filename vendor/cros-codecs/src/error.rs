// Lightweight zero-dependency error helper replacing `anyhow` inside vendored cros-codecs.

use std::fmt;

/// Internal error type convertible from any `std::error::Error`, `String`, or `&str`,
/// and convertible into plain `String` at public trait/enum boundaries.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct AnyError(pub String);

pub(crate) type AnyResult<T> = std::result::Result<T, AnyError>;

impl AnyError {
    #[inline]
    pub(crate) fn msg(m: impl fmt::Display) -> Self {
        Self(m.to_string())
    }
}

impl fmt::Display for AnyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Debug for AnyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for AnyError {
    #[inline]
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for AnyError {
    #[inline]
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<std::io::Error> for AnyError {
    #[inline]
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}

impl From<std::num::TryFromIntError> for AnyError {
    #[inline]
    fn from(e: std::num::TryFromIntError) -> Self {
        Self(e.to_string())
    }
}

impl From<crate::decoder::stateless::StatelessBackendError> for AnyError {
    #[inline]
    fn from(e: crate::decoder::stateless::StatelessBackendError) -> Self {
        Self(e.to_string())
    }
}

impl From<crate::decoder::stateless::DecodeError> for AnyError {
    #[inline]
    fn from(e: crate::decoder::stateless::DecodeError) -> Self {
        Self(e.to_string())
    }
}

impl From<crate::codec::h264::dpb::StorePictureError> for AnyError {
    #[inline]
    fn from(e: crate::codec::h264::dpb::StorePictureError) -> Self {
        Self(e.to_string())
    }
}

impl From<crate::codec::h264::dpb::MmcoError> for AnyError {
    #[inline]
    fn from(e: crate::codec::h264::dpb::MmcoError) -> Self {
        Self(e.to_string())
    }
}

impl From<AnyError> for String {
    #[inline]
    fn from(e: AnyError) -> Self {
        e.0
    }
}

/// Extension trait matching `anyhow::Context` for `Result` and `Option`.
pub(crate) trait Context<T> {
    fn context<C: fmt::Display>(self, msg: C) -> AnyResult<T>;
    fn with_context<C: fmt::Display, F: FnOnce() -> C>(self, f: F) -> AnyResult<T>;
}

impl<T, E: fmt::Display> Context<T> for std::result::Result<T, E> {
    #[inline]
    fn context<C: fmt::Display>(self, msg: C) -> AnyResult<T> {
        self.map_err(|e| AnyError(format!("{msg}: {e}")))
    }

    #[inline]
    fn with_context<C: fmt::Display, F: FnOnce() -> C>(self, f: F) -> AnyResult<T> {
        self.map_err(|e| AnyError(format!("{}: {e}", f())))
    }
}

impl<T> Context<T> for Option<T> {
    #[inline]
    fn context<C: fmt::Display>(self, msg: C) -> AnyResult<T> {
        self.ok_or_else(|| AnyError(msg.to_string()))
    }

    #[inline]
    fn with_context<C: fmt::Display, F: FnOnce() -> C>(self, f: F) -> AnyResult<T> {
        self.ok_or_else(|| AnyError(f().to_string()))
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! __cc_err {
    ($msg:expr $(,)?) => {
        $crate::error::AnyError::msg($msg)
    };
    ($fmt:expr, $($arg:tt)+) => {
        $crate::error::AnyError(format!($fmt, $($arg)+))
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! __cc_bail {
    ($($tt:tt)+) => {
        return Err($crate::error::err!($($tt)+))
    };
}

pub(crate) use __cc_bail as bail;
pub(crate) use __cc_err as err;
