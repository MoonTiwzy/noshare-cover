// Lightweight zero-dependency String error helper for vendored cros-codecs-vaapi.

use std::fmt;

pub(crate) type AnyResult<T> = std::result::Result<T, String>;

/// Extension trait matching `anyhow::Context` for `Result` and `Option`.
pub(crate) trait Context<T> {
    fn context<C: fmt::Display>(self, msg: C) -> AnyResult<T>;
    #[allow(dead_code)]
    fn with_context<C: fmt::Display, F: FnOnce() -> C>(self, f: F) -> AnyResult<T>;
}

impl<T, E: fmt::Display> Context<T> for std::result::Result<T, E> {
    #[inline]
    fn context<C: fmt::Display>(self, msg: C) -> AnyResult<T> {
        self.map_err(|e| format!("{msg}: {e}"))
    }

    #[inline]
    fn with_context<C: fmt::Display, F: FnOnce() -> C>(self, f: F) -> AnyResult<T> {
        self.map_err(|e| format!("{}: {e}", f()))
    }
}

impl<T> Context<T> for Option<T> {
    #[inline]
    fn context<C: fmt::Display>(self, msg: C) -> AnyResult<T> {
        self.ok_or_else(|| msg.to_string())
    }

    #[inline]
    fn with_context<C: fmt::Display, F: FnOnce() -> C>(self, f: F) -> AnyResult<T> {
        self.ok_or_else(|| f().to_string())
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! __ccv_err {
    ($msg:expr $(,)?) => {
        $msg.to_string()
    };
    ($fmt:expr, $($arg:tt)+) => {
        format!($fmt, $($arg)+)
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! __ccv_bail {
    ($($tt:tt)+) => {
        return Err($crate::__ccv_err!($($tt)+).into())
    };
}

#[allow(unused_imports)]
pub(crate) use crate::__ccv_bail as bail;
#[allow(unused_imports)]
pub(crate) use crate::__ccv_err as err;
