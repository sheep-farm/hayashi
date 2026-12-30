//! Language-level econometric adaptation layer for Hayashi hosts.
//!
//! The crate implements [`HostExtension`] on top of the neutral core API.
//! It owns formula adaptation, diagnostic display and post-estimation command
//! orchestration while numerical work stays in registered plugins.

mod iv;

use hayashi_lang::lang::ast::{Expr, Opt};
use hayashi_lang::lang::error::Result;
use hayashi_lang::lang::host_extension::{HostContext, HostExtension};
use hayashi_lang::lang::interpreter::value::Value;
use std::collections::HashMap;

/// First-party language-level econometrics extension.
#[derive(Default)]
pub struct EconExtension;

impl EconExtension {
    pub fn new() -> Self {
        Self
    }
}

impl HostExtension for EconExtension {
    fn name(&self) -> &str {
        "hay-econ"
    }

    fn builtin_names(&self) -> &'static [&'static str] {
        &[
            "weak_iv",
            "estat_overid",
            "sargan",
            "overid",
            "sargan_test",
            "estat_endog",
            "endog_test",
            "dwh",
        ]
    }

    fn try_call(
        &self,
        host: &mut HostContext<'_>,
        func: &str,
        args: &[Expr],
        _opts: &[Opt],
        _opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let value = match func {
            "weak_iv" => Some(iv::weak_iv(host, args)?),
            "estat_overid" | "sargan" | "overid" | "sargan_test" => {
                Some(iv::estat_overid(host, args)?)
            }
            "estat_endog" | "endog_test" | "dwh" => Some(iv::estat_endog(host, args)?),
            _ => None,
        };
        Ok(value)
    }
}
