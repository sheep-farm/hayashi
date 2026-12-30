use super::*;
mod cross_section;
mod finance;

impl Interpreter {
    pub(super) fn eval_call_estimators_micro(
        &mut self,
        func: &str,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let result: Result<Value> = match func {
            #[cfg(feature = "ols")]
            "reg" | "regress" => self.eval_call("ols", args, opts),
            #[cfg(feature = "diagnostics")]
            "fmb" | "fama_macbeth" | "xtfmb" => self.fmb(func, args, opts, opt_map),
            "portsort" | "portfolio_sort" | "psort" => self.portsort(func, args, opts, opt_map),
            "doublesort" | "double_sort" | "bivariate_sort" => {
                self.doublesort(func, args, opts, opt_map)
            }
            #[cfg(feature = "ols")]
            "ols" => self.ols(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "iv" => self.iv(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "qreg" => self.qreg(func, args, opts, opt_map),
            #[cfg(feature = "ols")]
            "wls" => self.wls(func, args, opts, opt_map),
            #[cfg(feature = "diagnostics")]
            "testparm" => self.testparm(func, args, opts, opt_map),
            "anova" => self.anova(func, args, opts, opt_map),
            "manova" => self.manova(func, args, opts, opt_map),
            _ => return Ok(None),
        };
        result.map(Some)
    }
}
