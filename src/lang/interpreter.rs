use crate::lang::ast::*;
use crate::lang::dap::model_expansion;
use crate::lang::dap::protocol::*;
use crate::lang::error::{HayashiError, Result};
use crate::lang::lexer::Lexer;
use crate::lang::parser::{parse_formula_text, Parser};

use crate::lang::host_extension::HostExtension;
use crate::lang::interpreter::helpers::t_quantile;
use hay_data::DataFrame;
use hay_data::Formula as GFormula;
use ndarray::{Array1, Array2, Array3};
use serde_json::{json, Value as JsonValue};
use std::collections::{HashMap, HashSet};
use std::io::{self, Write as _};
use std::sync::Arc;

#[derive(Clone, Copy)]
enum FormulaInterceptPolicy {
    RequireIntercept,
    AllowNoIntercept,
}

/// Language automatic output: respects `quiet_mode` and `capturing`.
/// Use for every print that is not explicit user output (print/display).
#[macro_export]
macro_rules! emit {
    ($self:expr, $($arg:tt)*) => {
        if !$self.capturing && !$self.env.quiet_mode() {
            print!($($arg)*);
        }
    };
}

#[macro_export]
macro_rules! emitln {
    ($self:expr) => {
        if !$self.capturing && !$self.env.quiet_mode() {
            println!();
        }
    };
    ($self:expr, $($arg:tt)*) => {
        if !$self.capturing && !$self.env.quiet_mode() {
            println!($($arg)*);
        }
    };
}

// ── eval_call() split by category (see src/lang/interpreter/) ───────────────
// Each submodule implements `impl Interpreter { fn eval_call_X(...) -> Result<Option<Value>> }`
// Returns `Ok(None)` when `func` does not belong to the category, so the dispatcher can try the next.
pub mod binary_view;
mod builtins;
mod data_manipulation;
mod descriptive_lang;
mod dispatch;
mod env;
mod eval_expr;
mod execution;
mod helpers;
pub mod model;
pub mod model_view;
pub mod ols_view;
pub mod value;
mod visualization;

use self::helpers::*;

pub use builtins::BUILTIN_NAMES;
pub use env::Env;
pub use model::Model;
#[cfg(feature = "ols")]
pub use value::{DiagResult, ErrorValue, ParallelItem, SendValue, Series, UserFn, Value};

pub(crate) fn t_critical_95(df: f64) -> f64 {
    t_quantile(0.975, df)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugAction {
    Continue,
    StepOver,
    StepIn,
    StepOut,
    Pause,
}

pub struct DebugState {
    pub current_file: std::path::PathBuf,
    pub breakpoints: HashSet<(std::path::PathBuf, usize)>,
    pub action: DebugAction,
    pub step_target_depth: Option<usize>,
    pub pending_command: Option<DebugCommand>,
    pub initialized_sent: bool,
    pub variable_refs: HashMap<i64, Value>,
    pub next_var_ref: i64,
    pub event_tx: std::sync::mpsc::Sender<DebugEvent>,
    pub control_rx: std::sync::mpsc::Receiver<ControlMessage>,
}

/// Child variable references in DAP start at this value.
/// Scope references are below this threshold (e.g. frame_id * 2 + 1/2).
const DAP_CHILD_REF_BASE: i64 = 1_000_000;

#[derive(Debug, Clone)]
pub enum DebugEvent {
    Initialized,
    Stopped {
        reason: String,
        description: Option<String>,
        thread_id: i64,
        preserve_focus_hint: bool,
    },
    Output {
        category: String,
        output: String,
    },
    Terminated,
    Exited(i64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugCommand {
    Continue,
    StepOver,
    StepIn,
    StepOut,
    Pause,
    Disconnect,
}

#[derive(Debug, Clone)]
pub enum ControlMessage {
    Command(DebugCommand),
    Request(
        crate::lang::dap::protocol::Request,
        std::sync::mpsc::Sender<crate::lang::dap::protocol::Response>,
    ),
}

impl DebugState {
    pub fn new(
        current_file: std::path::PathBuf,
        event_tx: std::sync::mpsc::Sender<DebugEvent>,
        control_rx: std::sync::mpsc::Receiver<ControlMessage>,
    ) -> Self {
        Self {
            current_file,
            breakpoints: HashSet::new(),
            action: DebugAction::Continue,
            step_target_depth: None,
            pending_command: None,
            initialized_sent: false,
            variable_refs: HashMap::new(),
            next_var_ref: DAP_CHILD_REF_BASE,
            event_tx,
            control_rx,
        }
    }
}

// ── Interpreter ──────────────────────────────────────────────────────────────

pub struct Interpreter {
    pub env: Env,
    ts_info: HashMap<String, String>,
    panel_info: HashMap<String, (String, String)>,
    rng_seed: Option<u64>,
    rng: rand::rngs::StdRng,
    preserved: HashMap<String, Value>,
    stored_models: Vec<Value>,
    return_value: Option<Value>,
    labels: HashMap<String, HashMap<String, String>>,
    current_line: usize,
    imported: HashSet<String>,
    plugin_paths: Vec<String>,
    pub plugins: HashMap<String, Box<dyn super::plugin::HayashiPlugin>>,
    /// Builtin name -> (plugin namespace, plugin function).
    pub(crate) builtin_bindings: HashMap<String, (String, String)>,
    /// Language-level command extensions registered by the host.
    pub(crate) extensions: Vec<Arc<dyn HostExtension>>,
    capturing: bool,
    /// When false, the last expression of a cell is captured but not auto-printed.
    /// Used by the Jupyter kernel to avoid duplicate output.
    auto_display: bool,
    /// Value of the last evaluated expression (set by `Stmt::Expr`).
    last_expr_value: Option<Value>,
    // (function name, call site line, env scope depth at call)
    call_stack: Vec<(String, usize, usize)>,
    pub debug_state: Option<DebugState>,
    pub current_source: std::path::PathBuf,
    /// Tracks nested t-string evaluations to prevent infinite recursion.
    template_eval_depth: usize,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpreter {
    pub fn new() -> Self {
        Self {
            env: Env::new(),
            ts_info: HashMap::new(),
            panel_info: HashMap::new(),
            rng_seed: None,
            rng: {
                use rand::SeedableRng;
                #[cfg(not(target_arch = "wasm32"))]
                let r = rand::rngs::StdRng::from_entropy();
                #[cfg(target_arch = "wasm32")]
                let r = rand::rngs::StdRng::seed_from_u64(0x4841_5951);
                r
            },
            preserved: HashMap::new(),
            stored_models: Vec::new(),
            return_value: None,
            labels: HashMap::new(),
            current_line: 0,
            imported: HashSet::new(),
            plugin_paths: Vec::new(),
            plugins: HashMap::new(),
            builtin_bindings: HashMap::new(),
            extensions: Vec::new(),
            capturing: false,
            auto_display: true,
            last_expr_value: None,
            call_stack: Vec::new(),
            debug_state: None,
            current_source: std::path::PathBuf::new(),
            template_eval_depth: 0,
        }
    }

    pub fn set_current_source(&mut self, path: impl Into<std::path::PathBuf>) {
        self.current_source = path.into();
    }

    /// Controls whether `Stmt::Expr` auto-prints its value.
    /// When `false`, the value is still captured by `take_last_expr_value`.
    pub(super) fn is_capturing(&self) -> bool {
        self.capturing
    }

    pub(super) fn stored_models_len(&self) -> usize {
        self.stored_models.len()
    }

    pub(super) fn push_stored_model(&mut self, value: Value) {
        self.stored_models.push(value);
    }

    pub(super) fn clear_stored_models(&mut self) {
        self.stored_models.clear();
    }

    pub(super) fn stored_models_clone(&self) -> Vec<Value> {
        self.stored_models.clone()
    }

    pub(super) fn var_labels(
        &self,
        df_name: &str,
    ) -> Option<std::collections::HashMap<String, String>> {
        self.labels.get(df_name).cloned()
    }

    pub(super) fn set_var_label(&mut self, df_name: &str, var_name: &str, description: &str) {
        self.labels
            .entry(df_name.to_string())
            .or_default()
            .insert(var_name.to_string(), description.to_string());
    }

    pub fn set_auto_display(&mut self, enabled: bool) {
        self.auto_display = enabled;
    }

    /// Returns the value of the last `Stmt::Expr` evaluated and clears it.
    pub fn take_last_expr_value(&mut self) -> Option<Value> {
        self.last_expr_value.take()
    }

    pub fn enable_debug(
        &mut self,
        current_file: std::path::PathBuf,
        event_tx: std::sync::mpsc::Sender<DebugEvent>,
        control_rx: std::sync::mpsc::Receiver<ControlMessage>,
    ) {
        self.debug_state = Some(DebugState::new(current_file, event_tx, control_rx));
    }

    /// Blocks until the DAP client sends `configurationDone`. While waiting,
    /// it answers `initialize`, `launch`, `setBreakpoints` and other requests.
    pub fn debug_wait_for_start(&mut self) -> Result<()> {
        loop {
            let ds = self
                .debug_state
                .as_ref()
                .ok_or_else(|| HayashiError::Runtime("debugger not enabled".into()))?;
            let msg = ds.control_rx.recv();
            match msg {
                Ok(ControlMessage::Request(req, tx)) => {
                    let is_start = req.command == "configurationDone";
                    let resp = self.process_dap_request(&req);
                    let _ = tx.send(resp);
                    if is_start {
                        return Ok(());
                    }
                }
                Ok(ControlMessage::Command(DebugCommand::Disconnect)) => {
                    return Err(HayashiError::Runtime("debugger disconnected".into()));
                }
                Ok(ControlMessage::Command(_)) => {
                    // Ignore stray control commands before the session starts.
                }
                Err(_) => {
                    return Err(HayashiError::Runtime("debugger disconnected".into()));
                }
            }
        }
    }

    pub fn debug_set_breakpoints(&mut self, file: std::path::PathBuf, lines: Vec<usize>) {
        if let Some(ds) = self.debug_state.as_mut() {
            ds.breakpoints.retain(|(f, _)| f != &file);
            for line in lines {
                ds.breakpoints.insert((file.clone(), line));
            }
        }
    }

    pub fn debug_clear_breakpoints(&mut self) {
        if let Some(ds) = self.debug_state.as_mut() {
            ds.breakpoints.clear();
        }
    }

    pub fn call_stack(&self) -> &[(String, usize, usize)] {
        &self.call_stack
    }

    pub fn current_line(&self) -> usize {
        self.current_line
    }

    pub fn current_source(&self) -> &std::path::Path {
        &self.current_source
    }

    /// Writes interpreter output. In DAP mode it is sent as an `Output` event
    /// so the client can display it line-by-line while stepping; otherwise it is
    /// written to stdout and flushed immediately.
    pub(crate) fn print_output(&self, output: impl AsRef<str>) {
        let output = output.as_ref();
        if let Some(ds) = self.debug_state.as_ref() {
            let _ = ds.event_tx.send(DebugEvent::Output {
                category: "stdout".into(),
                output: output.to_string(),
            });
        } else {
            let _ = io::stdout().write_all(output.as_bytes());
            let _ = io::stdout().flush();
        }
    }

    /// Called at the start of every statement execution.
    pub(crate) fn debug_check(&mut self, file: &std::path::Path, line: usize) -> Result<()> {
        if self.debug_state.is_none() {
            return Ok(());
        }

        self.current_line = line;
        {
            let ds = self.debug_state.as_mut().unwrap();
            ds.current_file = file.to_path_buf();
        }

        // Non-blocking drain of any pending control messages while running.
        self.debug_drain_pending()?;

        // Apply any command that arrived before we decide whether to stop.
        let pending = {
            let ds = self.debug_state.as_mut().unwrap();
            ds.pending_command.take()
        };
        if let Some(cmd) = pending {
            self.apply_debug_command(cmd)?;
        }

        // Decide whether to stop using a snapshot of the debug action state.
        let call_stack_len = self.call_stack.len();
        let (should_stop, reason) = self.debug_should_stop(file, line, call_stack_len);

        if !should_stop {
            return Ok(());
        }

        self.debug_handle_stop(&reason)
    }

    fn debug_should_stop(
        &self,
        file: &std::path::Path,
        line: usize,
        call_stack_len: usize,
    ) -> (bool, String) {
        let ds = self.debug_state.as_ref().unwrap();
        let mut should_stop = false;

        if ds.breakpoints.contains(&(file.to_path_buf(), line)) && ds.action != DebugAction::StepIn
        {
            should_stop = true;
        }

        match ds.action {
            DebugAction::StepIn => should_stop = true,
            DebugAction::StepOver => {
                if let Some(target) = ds.step_target_depth {
                    if call_stack_len <= target {
                        should_stop = true;
                    }
                }
            }
            DebugAction::StepOut => {
                if let Some(target) = ds.step_target_depth {
                    if call_stack_len <= target {
                        should_stop = true;
                    }
                }
            }
            DebugAction::Pause => should_stop = true,
            DebugAction::Continue => {}
        }

        let reason = match ds.action {
            DebugAction::StepIn | DebugAction::StepOver | DebugAction::StepOut => "step",
            DebugAction::Pause => "pause",
            _ => "breakpoint",
        }
        .to_string();

        (should_stop, reason)
    }

    fn debug_handle_stop(&mut self, reason: &str) -> Result<()> {
        {
            let ds = self.debug_state.as_mut().unwrap();
            ds.action = DebugAction::Continue;
            ds.step_target_depth = None;
            ds.event_tx
                .send(DebugEvent::Stopped {
                    reason: reason.to_string(),
                    description: None,
                    thread_id: 1,
                    preserve_focus_hint: false,
                })
                .ok();
        }

        loop {
            let msg = {
                let ds = self.debug_state.as_ref().unwrap();
                ds.control_rx.recv()
            };
            match msg {
                Ok(ControlMessage::Command(cmd)) => {
                    self.apply_debug_command(cmd)?;
                    break;
                }
                Ok(ControlMessage::Request(req, tx)) => {
                    let resp = self.process_dap_request(&req);
                    let _ = tx.send(resp);
                }
                Err(_) => {
                    return Err(HayashiError::Runtime("debugger disconnected".into()));
                }
            }
        }

        Ok(())
    }

    fn apply_debug_command(&mut self, cmd: DebugCommand) -> Result<()> {
        let ds = self.debug_state.as_mut().unwrap();
        match cmd {
            DebugCommand::Continue => {
                ds.action = DebugAction::Continue;
            }
            DebugCommand::StepOver => {
                ds.action = DebugAction::StepOver;
                ds.step_target_depth = Some(self.call_stack.len());
            }
            DebugCommand::StepIn => {
                ds.action = DebugAction::StepIn;
            }
            DebugCommand::StepOut => {
                ds.action = DebugAction::StepOut;
                ds.step_target_depth = self.call_stack.len().checked_sub(1);
            }
            DebugCommand::Pause => {}
            DebugCommand::Disconnect => {
                return Err(HayashiError::Runtime("debugger disconnected".into()));
            }
        }
        Ok(())
    }

    fn debug_drain_pending(&mut self) -> Result<()> {
        if self.debug_state.is_none() {
            return Ok(());
        }
        loop {
            let msg = {
                let ds = self.debug_state.as_ref().unwrap();
                ds.control_rx.try_recv()
            };
            match msg {
                Ok(ControlMessage::Command(DebugCommand::Pause)) => {
                    let ds = self.debug_state.as_mut().unwrap();
                    ds.action = DebugAction::Pause;
                }
                Ok(ControlMessage::Command(DebugCommand::Disconnect)) => {
                    return Err(HayashiError::Runtime("debugger disconnected".into()));
                }
                Ok(ControlMessage::Command(cmd)) => {
                    let ds = self.debug_state.as_mut().unwrap();
                    ds.pending_command = Some(cmd);
                }
                Ok(ControlMessage::Request(req, tx)) => {
                    let resp = self.process_dap_request(&req);
                    let _ = tx.send(resp);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(HayashiError::Runtime("debugger disconnected".into()));
                }
            }
        }
        Ok(())
    }

    fn process_dap_request(&mut self, req: &Request) -> Response {
        match req.command.as_str() {
            "initialize" => self.dap_initialize(req),
            "setBreakpoints" => self.dap_set_breakpoints(req),
            "launch" => self.dap_launch(req),
            "threads" => self.dap_threads(req),
            "stackTrace" => self.dap_stack_trace(req),
            "scopes" => self.dap_scopes(req),
            "variables" => self.dap_variables(req),
            "evaluate" => self.dap_evaluate(req),
            "attach" | "configurationDone" => self.dap_attach_or_configuration_done(req),
            _ => Response::ok(0, req.seq, &req.command),
        }
    }

    fn dap_initialize(&mut self, req: &Request) -> Response {
        Response::ok(0, req.seq, &req.command).with_body(Capabilities::default())
    }

    fn dap_set_breakpoints(&mut self, req: &Request) -> Response {
        match serde_json::from_value::<SetBreakpointsArguments>(
            req.arguments.clone().unwrap_or(JsonValue::Null),
        ) {
            Ok(args) => {
                let path = std::path::PathBuf::from(&args.source.path);
                let source_for_bp = Source {
                    path: args.source.path.clone(),
                    name: args.source.name.clone(),
                };
                let lines: Vec<usize> = args.breakpoints.iter().map(|b| b.line as usize).collect();
                self.debug_set_breakpoints(path.clone(), lines.clone());
                let breakpoints: Vec<Breakpoint> = lines
                    .iter()
                    .enumerate()
                    .map(|(i, l)| Breakpoint {
                        id: Some(i as i64),
                        line: *l as i64,
                        verified: Some(true),
                        message: None,
                        source: Some(source_for_bp.clone()),
                    })
                    .collect();
                Response::ok(0, req.seq, &req.command)
                    .with_body(json!({ "breakpoints": breakpoints }))
            }
            Err(e) => Response::err(0, req.seq, &req.command, format!("invalid arguments: {e}")),
        }
    }

    fn dap_launch(&mut self, req: &Request) -> Response {
        if let Some(ds) = self.debug_state.as_mut() {
            if !ds.initialized_sent {
                ds.initialized_sent = true;
                let _ = ds.event_tx.send(DebugEvent::Initialized);
            }
        }
        Response::ok(0, req.seq, &req.command)
    }

    fn dap_threads(&mut self, req: &Request) -> Response {
        Response::ok(0, req.seq, &req.command)
            .with_body(json!({ "threads": [Thread { id: 1, name: "main".into() }] }))
    }

    fn dap_stack_trace(&mut self, req: &Request) -> Response {
        let mut frames: Vec<StackFrame> = Vec::new();
        let current_file = self.current_source().to_string_lossy().to_string();
        let source = Some(Source {
            path: current_file.clone(),
            name: None,
        });
        frames.push(StackFrame {
            id: 0,
            name: "main".into(),
            source: source.clone(),
            line: self.current_line() as i64,
            column: 0,
        });
        for (i, (name, line, _)) in self.call_stack().iter().enumerate() {
            frames.push(StackFrame {
                id: (i + 1) as i64,
                name: name.clone(),
                source: source.clone(),
                line: *line as i64,
                column: 0,
            });
        }
        Response::ok(0, req.seq, &req.command)
            .with_body(json!({ "stackFrames": frames, "totalFrames": frames.len() as i64 }))
    }

    fn dap_scopes(&mut self, req: &Request) -> Response {
        let frame_id = req
            .arguments
            .as_ref()
            .and_then(|a| a.get("frameId"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let scopes = vec![
            Scope {
                name: "Locals".into(),
                presentation_hint: Some("locals".into()),
                variables_reference: frame_id * 2 + 1,
                expensive: false,
            },
            Scope {
                name: "Globals".into(),
                presentation_hint: Some("globals".into()),
                variables_reference: frame_id * 2 + 2,
                expensive: false,
            },
        ];
        Response::ok(0, req.seq, &req.command).with_body(json!({ "scopes": scopes }))
    }

    fn dap_variables(&mut self, req: &Request) -> Response {
        let reference = req
            .arguments
            .as_ref()
            .and_then(|a| a.get("variablesReference"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let variables = self.variables_for_reference(reference);
        Response::ok(0, req.seq, &req.command).with_body(json!({ "variables": variables }))
    }

    fn dap_evaluate(&mut self, req: &Request) -> Response {
        let expr = match req
            .arguments
            .as_ref()
            .and_then(|a| a.get("expression"))
            .and_then(|v| v.as_str())
        {
            Some(expr) => expr,
            None => {
                return Response::err(0, req.seq, &req.command, "missing expression");
            }
        };

        let tokens = match Lexer::new(expr).tokenize() {
            Ok(tokens) => tokens,
            Err(e) => {
                return Response::err(0, req.seq, &req.command, format!("lexer: {e}"));
            }
        };

        let ast = match Parser::new(tokens).parse_expr() {
            Ok(ast) => ast,
            Err(e) => {
                return Response::err(0, req.seq, &req.command, format!("parse: {e}"));
            }
        };

        // Suppress debug_check while evaluating a watch/repl expression so the
        // debugger does not stop inside the expression itself.
        let saved = self.debug_state.take();
        let value = match self.eval_expr(&ast) {
            Ok(v) => v,
            Err(e) => {
                self.debug_state = saved;
                return Response::err(0, req.seq, &req.command, format!("eval: {e}"));
            }
        };
        self.debug_state = saved;

        let var = self.variable_for_value(expr, &value);
        let mut body = serde_json::Map::new();
        body.insert("result".to_string(), json!(var.value));
        if let Some(t) = &var.type_field {
            body.insert("type".to_string(), json!(t));
        }
        body.insert(
            "variablesReference".to_string(),
            json!(var.variables_reference),
        );
        if let Some(n) = var.named_variables {
            body.insert("namedVariables".to_string(), json!(n));
        }
        Response::ok(0, req.seq, &req.command).with_body(body)
    }

    fn dap_attach_or_configuration_done(&mut self, req: &Request) -> Response {
        Response::ok(0, req.seq, &req.command)
    }

    fn levenshtein(a: &str, b: &str) -> usize {
        let (_m, n) = (a.len(), b.len());
        let mut prev: Vec<usize> = (0..=n).collect();
        let mut curr = vec![0; n + 1];
        for (i, ca) in a.chars().enumerate() {
            curr[0] = i + 1;
            for (j, cb) in b.chars().enumerate() {
                let cost = if ca == cb { 0 } else { 1 };
                curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[n]
    }

    fn suggest(name: &str, candidates: &[String]) -> Option<String> {
        let max_dist = match name.len() {
            0..=2 => 1,
            3..=5 => 2,
            _ => 3,
        };
        candidates
            .iter()
            .filter_map(|c| {
                let d = Self::levenshtein(name, c);
                if d > 0 && d <= max_dist {
                    Some((d, c.clone()))
                } else {
                    None
                }
            })
            .min_by_key(|(d, _)| *d)
            .map(|(_, c)| c)
    }

    #[allow(dead_code)]
    fn format_stack_trace(&self, innermost: &str, line: usize) -> String {
        let mut frames = Vec::new();
        for (name, ln, _) in self.call_stack.iter().rev() {
            frames.push(format!("  in {name}() at line {ln}"));
        }
        frames.push(format!("  in {innermost}() at line {line}"));
        format!("Stack trace:\n{}", frames.join("\n"))
    }

    pub(crate) fn rt_err(&self, msg: impl Into<String>) -> HayashiError {
        let m = msg.into();
        if self.current_line > 0 {
            HayashiError::Runtime(format!("line {}: {}", self.current_line, m))
        } else {
            HayashiError::Runtime(m)
        }
    }

    fn type_name(v: &Value) -> &'static str {
        match v {
            Value::Float(_) => "Float",
            Value::Int(_) => "Int",
            Value::Bool(_) => "Bool",
            Value::Str(_) => "String",
            Value::Nil => "Nil",
            Value::List(_) => "List",
            Value::Dict(_) => "Dict",
            Value::DataFrame(_) => "DataFrame",
            Value::UserFn(_) => "Function",
            Value::Error(_) => "Error",
            Value::Model(_) => "Model",
            _ => "Object",
        }
    }

    pub(super) fn type_mismatch(&self, expected: &str, got: &Value) -> HayashiError {
        self.type_err(format!("expected {expected}, got {}", Self::type_name(got)))
    }

    pub(super) fn eval_as_int(&mut self, expr: &Expr, ctx: &str) -> Result<i64> {
        match self.eval_expr(expr)? {
            Value::Int(i) => Ok(i),
            Value::Float(f) => Ok(f as i64),
            v => Err(self.type_err(format!(
                "{ctx} must be integer, got {}",
                Self::type_name(&v)
            ))),
        }
    }

    pub(super) fn resolve_var_list(
        &mut self,
        args: &[Expr],
        df: &hay_data::DataFrame,
    ) -> Result<Vec<String>> {
        let col_names = df.column_names();
        let mut names = Vec::new();
        for a in args {
            match a {
                Expr::Str(s) => names.push(s.clone()),
                Expr::Var(name) if col_names.contains(name) => {
                    names.push(name.clone());
                }
                other => match self.eval_expr(other)? {
                    Value::Str(s) => names.push(s),
                    Value::List(lst) => {
                        for v in lst.iter() {
                            match v {
                                Value::Str(s) => names.push(s.clone()),
                                _ => {
                                    return Err(self.type_err("variable list items must be strings"))
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(
                            self.type_err("expected column name, string, or list of strings")
                        )
                    }
                },
            }
        }
        Ok(names)
    }

    pub(super) fn type_err(&self, msg: impl Into<String>) -> HayashiError {
        let m = msg.into();
        if self.current_line > 0 {
            HayashiError::Type(format!("line {}: {}", self.current_line, m))
        } else {
            HayashiError::Type(m)
        }
    }

    pub(super) fn call_value_fn(&mut self, f: &Value, args: &[Value]) -> Result<Value> {
        match f {
            Value::UserFn(uf) => self.call_user_fn(uf, args),
            _ => Err(self.rt_err("expected a function or closure")),
        }
    }

    fn call_user_fn(&mut self, uf: &UserFn, args: &[Value]) -> Result<Value> {
        if args.len() > uf.params.len() {
            return Err(self.rt_err(format!(
                "function expects at most {} arguments, got {}",
                uf.params.len(),
                args.len()
            )));
        }
        self.env.push_scope();
        for (param, val) in uf.params.iter().zip(args.iter()) {
            self.env.declare_const(param, val.clone());
        }
        for i in args.len()..uf.params.len() {
            let param = &uf.params[i];
            let val = if let Some(default_expr) = &uf.defaults[i] {
                self.eval_expr(default_expr)?
            } else {
                return Err(self.rt_err(format!("missing required argument '{param}'")));
            };
            self.env.declare_const(param, val);
        }
        let body = uf.body.clone();
        let mut ret = Value::Nil;
        for s in &body {
            match self.exec(s) {
                Ok(()) => {}
                Err(HayashiError::Return) => break,
                Err(e) => {
                    self.env.pop_scope();
                    return Err(e);
                }
            }
        }
        if let Some(rv) = self.return_value.take() {
            ret = rv;
        }
        self.env.pop_scope();
        Ok(ret)
    }

    pub(super) fn dict_to_dataframe(
        &self,
        map: &HashMap<String, Value>,
    ) -> Result<hay_data::DataFrame> {
        let mut columns: indexmap::IndexMap<String, hay_data::Column> = indexmap::IndexMap::new();
        let mut expected_len: Option<usize> = None;

        for (col_name, val) in map {
            // Accept both List and Series as column values.
            let list: Vec<Value> = match val {
                Value::List(lst) => lst.as_ref().clone(),
                Value::Series(s) => s.values.clone(),
                _ => {
                    return Err(
                        self.type_err(format!("column '{col_name}' must be a list or series"))
                    )
                }
            };

            let len = list.len();
            if let Some(expected) = expected_len {
                if len != expected {
                    return Err(self.rt_err(format!(
                        "all columns must have the same length (column '{}' has length {}, expected {})",
                        col_name, len, expected
                    )));
                }
            } else {
                expected_len = Some(len);
            }

            let col = if len == 0 {
                hay_data::Column::Float(ndarray::Array1::from(vec![]))
            } else {
                self.values_to_column(col_name, &list, len)?
            };

            columns.insert(col_name.clone(), col);
        }

        if expected_len.is_none() {
            return Err(self.rt_err("cannot create empty dataframe (no columns)"));
        }

        hay_data::DataFrame::from_columns(columns)
            .map_err(|e| self.rt_err(format!("failed to create dataframe: {e}")))
    }

    fn values_to_column(
        &self,
        col_name: &str,
        values: &[Value],
        len: usize,
    ) -> Result<hay_data::Column> {
        let first = &values[0];
        let col = match first {
            Value::Float(_) => {
                let mut data = Vec::with_capacity(len);
                for (i, v) in values.iter().enumerate() {
                    match v {
                        Value::Float(f) => data.push(*f),
                        Value::Int(i_val) => data.push(*i_val as f64),
                        other => {
                            return Err(self.type_err(format!(
                                "element at index {} of column '{}' is not numeric (got {})",
                                i, col_name, other
                            )))
                        }
                    }
                }
                hay_data::Column::Float(ndarray::Array1::from(data))
            }
            Value::Int(_) => {
                let mut data = Vec::with_capacity(len);
                for (i, v) in values.iter().enumerate() {
                    match v {
                        Value::Int(i_val) => data.push(*i_val),
                        Value::Float(f) => data.push(*f as i64),
                        other => {
                            return Err(self.type_err(format!(
                                "element at index {} of column '{}' is not an integer (got {})",
                                i, col_name, other
                            )))
                        }
                    }
                }
                hay_data::Column::Int(ndarray::Array1::from(data))
            }
            Value::Bool(_) => {
                let mut data = Vec::with_capacity(len);
                for (i, v) in values.iter().enumerate() {
                    match v {
                        Value::Bool(b) => data.push(*b),
                        other => {
                            return Err(self.type_err(format!(
                                "element at index {} of column '{}' is not boolean (got {})",
                                i, col_name, other
                            )))
                        }
                    }
                }
                hay_data::Column::Bool(ndarray::Array1::from(data))
            }
            Value::Str(_) => {
                let mut data = Vec::with_capacity(len);
                for (i, v) in values.iter().enumerate() {
                    match v {
                        Value::Str(s) => data.push(s.clone()),
                        other => {
                            return Err(self.type_err(format!(
                                "element at index {} of column '{}' is not a string (got {})",
                                i, col_name, other
                            )))
                        }
                    }
                }
                hay_data::Column::from_strings(data)
            }
            other => {
                return Err(self.type_err(format!(
                    "unsupported type for column '{}': {}",
                    col_name, other
                )))
            }
        };

        Ok(col)
    }

    /// Registers an in-process Rust plugin implementing the neutral
    /// `hay_plugin_api::Plugin` contract (API v2).
    ///
    /// First-party plugins (Greeners, Frenchrs, etc.) can be linked into the
    /// host and registered here without going through a C ABI/JSON boundary.
    pub fn register_plugin(
        &mut self,
        namespace: &str,
        plugin: Box<dyn hay_plugin_api::Plugin>,
    ) -> Result<()> {
        let namespace = namespace.trim();
        if namespace.is_empty() {
            return Err(HayashiError::Runtime(
                "register_plugin: namespace cannot be empty".into(),
            ));
        }
        if namespace.contains("::") {
            return Err(HayashiError::Runtime(
                "register_plugin: namespace cannot contain '::'".into(),
            ));
        }
        let adapter = crate::lang::plugin::inprocess::InProcessPlugin::new(plugin)
            .map_err(HayashiError::Runtime)?;
        let bindings: Vec<hay_plugin_api::PluginBuiltin> =
            crate::lang::plugin::HayashiPlugin::builtins(&adapter).to_vec();
        for binding in &bindings {
            if binding.name.is_empty() || binding.function.is_empty() {
                return Err(HayashiError::Runtime(
                    "register_plugin: builtin binding name and function cannot be empty".into(),
                ));
            }
            if let Some((existing_ns, _)) = self.builtin_bindings.get(binding.name) {
                if existing_ns != namespace {
                    return Err(HayashiError::Runtime(format!(
                        "register_plugin: builtin '{}' is already provided by plugin '{}'",
                        binding.name, existing_ns
                    )));
                }
            }
        }
        if self.plugins.remove(namespace).is_some() {
            self.builtin_bindings
                .retain(|_, (owner, _)| owner != namespace);
        }
        self.plugins
            .insert(namespace.to_string(), Box::new(adapter));
        for binding in bindings {
            self.builtin_bindings.insert(
                binding.name.to_string(),
                (namespace.to_string(), binding.function.to_string()),
            );
        }
        Ok(())
    }

    /// Removes a registered plugin namespace; returns true if it existed.
    pub fn unregister_plugin(&mut self, namespace: &str) -> bool {
        let removed = self.plugins.remove(namespace).is_some();
        if removed {
            self.builtin_bindings
                .retain(|_, (owner, _)| owner != namespace);
        }
        removed
    }

    /// Calls the plugin registered for a global builtin, if any.
    ///
    /// Returns `Ok(None)` when no plugin backs the builtin so the caller can
    /// keep a legacy implementation as fallback.
    pub(super) fn call_builtin_plugin(
        &mut self,
        builtin: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let Some((namespace, function)) = self.builtin_bindings.get(builtin).cloned() else {
            return Ok(None);
        };
        self.call_plugin_in_namespace(&namespace, &function, args, options)
    }

    /// Calls a helper function on the same plugin that owns `builtin`.
    ///
    /// Used for post-estimation helpers (forecasts, IRF/FEVD, etc.) so the
    /// host does not need to know the plugin namespace or touch Greeners
    /// result structs directly.
    pub(super) fn call_builtin_peer(
        &mut self,
        builtin: &str,
        function: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let Some((namespace, _)) = self.builtin_bindings.get(builtin).cloned() else {
            return Ok(None);
        };
        self.call_plugin_in_namespace(&namespace, function, args, options)
    }

    pub(super) fn call_plugin_in_namespace(
        &mut self,
        namespace: &str,
        function: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Option<Value>> {
        let Some(mut plugin) = self.plugins.remove(namespace) else {
            return Ok(None);
        };
        let result = plugin
            .call_with_options(function, &args, &options)
            .map_err(|error| HayashiError::Runtime(format!("plugin '{namespace}' error: {error}")));
        self.plugins.insert(namespace.to_string(), plugin);
        result.map(Some)
    }

    /// Returns true when a plugin namespace is registered.
    /// Runs a plugin tensor helper (IRF/FEVD) and reconstructs the
    /// `steps × k × k` tensor plus metadata from the neutral plugin response.
    #[allow(clippy::type_complexity)]
    pub(super) fn plugin_tensor_result(
        &mut self,
        builtin: &str,
        helper: &str,
        model_val: Value,
        steps: usize,
        error_prefix: &str,
    ) -> Result<(Array3<f64>, usize, Vec<String>, usize, Option<String>)> {
        let mut options = HashMap::new();
        options.insert("steps".into(), Value::Int(steps as i64));
        let value = self
            .call_builtin_peer(builtin, helper, vec![model_val], options)?
            .ok_or_else(|| {
                HayashiError::Runtime(format!(
                    "{error_prefix}: no plugin registered for builtin '{builtin}' (register GreenersPlugin as 'greeners')"
                ))
            })?;
        let dict = match value {
            Value::Dict(dict) => dict,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{error_prefix}: plugin returned an unexpected value"
                )))
            }
        };
        let parse_usize = |key: &str| -> Result<usize> {
            match dict.get(key) {
                Some(Value::Int(value)) => Ok(*value as usize),
                Some(Value::Float(value)) => Ok(*value as usize),
                _ => Err(HayashiError::Runtime(format!(
                    "{error_prefix}: plugin response missing '{key}'"
                ))),
            }
        };
        let k = parse_usize("k")?;
        let lags = parse_usize("lags")?;
        let names: Vec<String> = match dict.get("names") {
            Some(Value::List(items)) => items
                .iter()
                .map(|item| match item {
                    Value::Str(name) => Ok(name.clone()),
                    _ => Err(HayashiError::Runtime(format!(
                        "{error_prefix}: plugin response has non-string names"
                    ))),
                })
                .collect::<Result<_>>()?,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{error_prefix}: plugin response missing 'names'"
                )))
            }
        };
        let values: Vec<f64> = match dict.get("values") {
            Some(Value::Series(series)) => series
                .values
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Ok(*v),
                    Value::Int(v) => Ok(*v as f64),
                    _ => Err(HayashiError::Runtime(format!(
                        "{error_prefix}: plugin response contains non-numeric values"
                    ))),
                })
                .collect::<Result<_>>()?,
            Some(Value::List(items)) => items
                .iter()
                .map(|value| match value {
                    Value::Float(v) => Ok(*v),
                    Value::Int(v) => Ok(*v as f64),
                    _ => Err(HayashiError::Runtime(format!(
                        "{error_prefix}: plugin response contains non-numeric values"
                    ))),
                })
                .collect::<Result<_>>()?,
            _ => {
                return Err(HayashiError::Runtime(format!(
                    "{error_prefix}: plugin response missing 'values'"
                )))
            }
        };
        let expected = steps * k * k;
        if values.len() != expected {
            return Err(HayashiError::Runtime(format!(
                "{error_prefix}: expected {expected} tensor values, got {}",
                values.len()
            )));
        }
        let tensor = Array3::from_shape_vec((steps, k, k), values)
            .map_err(|error| HayashiError::Runtime(format!("{error_prefix}: {error}")))?;
        let identification = match dict.get("identification") {
            Some(Value::Str(text)) => Some(text.clone()),
            _ => None,
        };
        Ok((tensor, k, names, lags, identification))
    }

    pub(super) fn call_greeners_helper(
        &mut self,
        function: &str,
        args: Vec<Value>,
        options: HashMap<String, Value>,
    ) -> Result<Value> {
        let op = if function == "margins_peer" {
            match args.first() {
                Some(Value::Str(op)) => op.clone(),
                _ => {
                    return Err(HayashiError::Runtime(
                        "margins_peer: op must be a string".into(),
                    ))
                }
            }
        } else {
            match options.get("op") {
                Some(Value::Str(op)) => op.clone(),
                _ => {
                    return Err(HayashiError::Runtime(format!(
                        "{function}: helper contract requires an 'op' option"
                    )))
                }
            }
        };
        let value = self
            .call_builtin_peer("ols", function, args, options)?
            .ok_or_else(|| {
                HayashiError::Runtime(format!(
                    "{function}: no plugin registered for builtin 'ols' (register GreenersPlugin as 'greeners')"
                ))
            })?;
        Self::validate_peer_response(function, &op, &value)?;
        Ok(value)
    }

    pub(super) fn helper_bool(value: &Value, key: &str) -> Result<bool> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::Bool(flag)) => Ok(*flag),
                _ => Err(HayashiError::Runtime(format!(
                    "helper response missing boolean '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_bool_vec(value: &Value, key: &str) -> Result<Vec<bool>> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::List(items)) => items
                    .iter()
                    .map(|item| match item {
                        Value::Bool(flag) => Ok(*flag),
                        _ => Err(HayashiError::Runtime(format!(
                            "helper '{key}' contains non-boolean values"
                        ))),
                    })
                    .collect(),
                _ => Err(HayashiError::Runtime(format!(
                    "helper response missing boolean array '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_i64_vec(value: &Value, key: &str) -> Result<Vec<i64>> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::List(items)) => items
                    .iter()
                    .map(|item| match item {
                        Value::Int(v) => Ok(*v),
                        Value::Float(v) => Ok(*v as i64),
                        _ => Err(HayashiError::Runtime(format!(
                            "helper '{key}' contains non-integer values"
                        ))),
                    })
                    .collect(),
                Some(Value::Series(series)) => series
                    .values
                    .iter()
                    .map(|item| match item {
                        Value::Int(v) => Ok(*v),
                        Value::Float(v) => Ok(*v as i64),
                        _ => Err(HayashiError::Runtime(format!(
                            "helper '{key}' contains non-integer values"
                        ))),
                    })
                    .collect(),
                _ => Err(HayashiError::Runtime(format!(
                    "helper response missing integer array '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_string_vec(value: &Value, key: &str) -> Result<Vec<String>> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::List(items)) => items
                    .iter()
                    .map(|item| match item {
                        Value::Str(text) => Ok(text.clone()),
                        _ => Err(HayashiError::Runtime(format!(
                            "helper '{key}' contains non-string values"
                        ))),
                    })
                    .collect(),
                Some(Value::Series(series)) => series
                    .values
                    .iter()
                    .map(|item| match item {
                        Value::Str(text) => Ok(text.clone()),
                        _ => Err(HayashiError::Runtime(format!(
                            "helper '{key}' contains non-string values"
                        ))),
                    })
                    .collect(),
                _ => Err(HayashiError::Runtime(format!(
                    "helper response missing string array '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_matrix(value: &Value, key: &str) -> Result<Array2<f64>> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::DataFrame(df)) => {
                    let names = df.column_names();
                    let mut cols = Vec::with_capacity(names.len());
                    for name in names {
                        let col = df
                            .get(&name)
                            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
                        cols.push(col.to_vec());
                    }
                    numeric_columns_to_matrix(&cols).ok_or_else(|| {
                        HayashiError::Runtime(format!("helper '{key}' has invalid shape"))
                    })
                }
                Some(Value::List(columns)) => {
                    let mut parsed = Vec::with_capacity(columns.len());
                    for col in columns.iter() {
                        let values = match col {
                            Value::List(items) => items
                                .iter()
                                .map(|item| match item {
                                    Value::Float(v) => Ok(*v),
                                    Value::Int(v) => Ok(*v as f64),
                                    _ => Err(HayashiError::Runtime(format!(
                                        "helper '{key}' contains non-numeric values"
                                    ))),
                                })
                                .collect::<Result<Vec<_>>>()?,
                            Value::Series(series) => series
                                .values
                                .iter()
                                .map(|item| match item {
                                    Value::Float(v) => Ok(*v),
                                    Value::Int(v) => Ok(*v as f64),
                                    _ => Err(HayashiError::Runtime(format!(
                                        "helper '{key}' contains non-numeric values"
                                    ))),
                                })
                                .collect::<Result<Vec<_>>>()?,
                            _ => {
                                return Err(HayashiError::Runtime(format!(
                                    "helper '{key}' columns must be numeric arrays"
                                )))
                            }
                        };
                        parsed.push(values);
                    }
                    numeric_columns_to_matrix(&parsed).ok_or_else(|| {
                        HayashiError::Runtime(format!("helper '{key}' has invalid shape"))
                    })
                }
                _ => Err(HayashiError::Runtime(format!(
                    "helper response missing matrix '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn call_transform_plugin(&mut self, op: &str, args: Vec<Value>) -> Result<Value> {
        apply_transform(op, &args)
    }

    pub(super) fn transform_f64_vec(value: &Value) -> Result<Vec<f64>> {
        match value {
            Value::Series(series) => series
                .values
                .iter()
                .map(|item| match item {
                    Value::Float(v) => Ok(*v),
                    Value::Int(v) => Ok(*v as f64),
                    _ => Err(HayashiError::Runtime(
                        "transform response contains non-numeric values".into(),
                    )),
                })
                .collect(),
            Value::List(items) => items
                .iter()
                .map(|item| match item {
                    Value::Float(v) => Ok(*v),
                    Value::Int(v) => Ok(*v as f64),
                    _ => Err(HayashiError::Runtime(
                        "transform response contains non-numeric values".into(),
                    )),
                })
                .collect(),
            _ => Err(HayashiError::Runtime(
                "transform returned a non-array value".into(),
            )),
        }
    }

    pub(super) fn transform_string_vec(value: &Value) -> Result<Vec<String>> {
        match value {
            Value::Series(series) => series
                .values
                .iter()
                .map(|item| match item {
                    Value::Str(text) => Ok(text.clone()),
                    _ => Err(HayashiError::Runtime(
                        "transform response contains non-string values".into(),
                    )),
                })
                .collect(),
            Value::List(items) => items
                .iter()
                .map(|item| match item {
                    Value::Str(text) => Ok(text.clone()),
                    _ => Err(HayashiError::Runtime(
                        "transform response contains non-string values".into(),
                    )),
                })
                .collect(),
            _ => Err(HayashiError::Runtime(
                "transform returned a non-array value".into(),
            )),
        }
    }

    pub(super) fn f64_value_list(values: &[f64]) -> Value {
        Value::List(Arc::new(values.iter().map(|&v| Value::Float(v)).collect()))
    }

    pub(super) fn string_value_list(values: &[String]) -> Value {
        Value::List(Arc::new(values.iter().cloned().map(Value::Str).collect()))
    }

    pub(super) fn call_panel_helper(
        &mut self,
        op: &str,
        args: Vec<Value>,
        mut options: HashMap<String, Value>,
    ) -> Result<Value> {
        options.insert("op".into(), Value::Str(op.to_string()));
        let value = self
            .call_builtin_peer("panel_tobit", "panel_diag", args, options)?
            .ok_or_else(|| {
                HayashiError::Runtime(
                    "panel diagnostics: no plugin registered for builtin 'panel_tobit' (register GreenersPlugin as 'greeners')"
                        .into(),
                )
            })?;
        Self::validate_peer_response("panel_diag", op, &value)?;
        Ok(value)
    }

    fn validate_peer_response(function: &str, op: &str, value: &Value) -> Result<()> {
        let id = format!("{function}.{op}");
        let spec = hay_plugin_api::contracts::record_spec(&id)
            .ok_or_else(|| HayashiError::Runtime(format!("unknown peer helper contract '{id}'")))?;
        match spec.shape {
            hay_plugin_api::contracts::RecordShape::FloatArray => match value {
                Value::List(_) | Value::Series(_) => Ok(()),
                _ => Err(HayashiError::Runtime(format!(
                    "{id}: peer helper must return a numeric array"
                ))),
            },
            hay_plugin_api::contracts::RecordShape::Record(_) => match value {
                Value::Dict(map) => {
                    let keys: Vec<String> = map.keys().cloned().collect();
                    hay_plugin_api::contracts::validate_record_keys(&id, &keys)
                        .map_err(HayashiError::Runtime)
                }
                _ => Err(HayashiError::Runtime(format!(
                    "{id}: peer helper must return a record"
                ))),
            },
        }
    }

    fn ols_inference_call(
        &mut self,
        op: &str,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        mut extra_args: Vec<Value>,
    ) -> Result<Value> {
        let mut args = vec![
            self.matrix_value_table("x", &ols.x)?,
            Self::f64_value_list(&ols.params.to_vec()),
            Value::Float(ols.sigma),
            Value::Int(ols.df_resid as i64),
            Value::Str(ols.inference_type.clone()),
        ];
        args.append(&mut extra_args);
        self.call_greeners_helper(
            "ols_inference",
            args,
            HashMap::from([("op".to_string(), Value::Str(op.to_string()))]),
        )
    }

    pub(super) fn ols_t_test(
        &mut self,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        r: &Array1<f64>,
        q: f64,
    ) -> Result<(f64, f64)> {
        let helper = self.ols_inference_call(
            "t_test",
            ols,
            vec![Self::f64_value_list(&r.to_vec()), Value::Float(q)],
        )?;
        Ok((
            Self::helper_f64(&helper, "t_stat")?,
            Self::helper_f64(&helper, "p_value")?,
        ))
    }

    pub(super) fn ols_f_test(
        &mut self,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        indices: &[usize],
    ) -> Result<(f64, f64)> {
        let helper = self.ols_inference_call(
            "f_test",
            ols,
            vec![Self::i64_list_value(
                &indices
                    .iter()
                    .map(|&index| index as i64)
                    .collect::<Vec<_>>(),
            )],
        )?;
        Ok((
            Self::helper_f64(&helper, "f_stat")?,
            Self::helper_f64(&helper, "p_value")?,
        ))
    }

    pub(super) fn ols_delta_method(
        &mut self,
        ols: &crate::lang::interpreter::ols_view::OlsView,
        grad: &Array1<f64>,
        g_hat: f64,
    ) -> Result<(f64, f64, f64)> {
        let helper = self.ols_inference_call(
            "delta",
            ols,
            vec![Self::f64_value_list(&grad.to_vec()), Value::Float(g_hat)],
        )?;
        Ok((
            Self::helper_f64(&helper, "se")?,
            Self::helper_f64(&helper, "t_stat")?,
            Self::helper_f64(&helper, "p_value")?,
        ))
    }

    pub(super) fn helper_f64(value: &Value, key: &str) -> Result<f64> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::Float(value)) => Ok(*value),
                Some(Value::Int(value)) => Ok(*value as f64),
                _ => Err(HayashiError::Runtime(format!(
                    "panel helper response missing numeric '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "panel helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_i64(value: &Value, key: &str) -> Result<i64> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::Int(value)) => Ok(*value),
                Some(Value::Float(value)) => Ok(*value as i64),
                _ => Err(HayashiError::Runtime(format!(
                    "panel helper response missing integer '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "panel helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_str(value: &Value, key: &str) -> Result<String> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::Str(text)) => Ok(text.clone()),
                _ => Err(HayashiError::Runtime(format!(
                    "panel helper response missing string '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "panel helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn helper_vec_f64(value: &Value, key: &str) -> Result<Vec<f64>> {
        match value {
            Value::Dict(dict) => match dict.get(key) {
                Some(Value::List(items)) => items
                    .iter()
                    .map(|item| match item {
                        Value::Float(v) => Ok(*v),
                        Value::Int(v) => Ok(*v as f64),
                        _ => Err(HayashiError::Runtime(format!(
                            "panel helper '{key}' contains non-numeric values"
                        ))),
                    })
                    .collect(),
                Some(Value::Series(series)) => series
                    .values
                    .iter()
                    .map(|item| match item {
                        Value::Float(v) => Ok(*v),
                        Value::Int(v) => Ok(*v as f64),
                        _ => Err(HayashiError::Runtime(format!(
                            "panel helper '{key}' contains non-numeric values"
                        ))),
                    })
                    .collect(),
                _ => Err(HayashiError::Runtime(format!(
                    "panel helper response missing array '{key}'"
                ))),
            },
            _ => Err(HayashiError::Runtime(
                "panel helper returned a non-dict value".into(),
            )),
        }
    }

    pub(super) fn f64_list_value(values: &[f64]) -> Value {
        Value::List(Arc::new(values.iter().map(|&v| Value::Float(v)).collect()))
    }

    pub(super) fn i64_list_value(values: &[i64]) -> Value {
        Value::List(Arc::new(values.iter().map(|&v| Value::Int(v)).collect()))
    }

    pub(super) fn matrix_value_table(&self, prefix: &str, matrix: &Array2<f64>) -> Result<Value> {
        let mut columns = indexmap::IndexMap::new();
        for col in 0..matrix.ncols() {
            columns.insert(
                format!("{prefix}{col}"),
                hay_data::Column::Float(matrix.column(col).to_owned()),
            );
        }
        let df = hay_data::DataFrame::from_columns(columns)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    pub(super) fn equation_value_table(&self, y: &Array1<f64>, x: &Array2<f64>) -> Result<Value> {
        let mut columns = indexmap::IndexMap::new();
        columns.insert("y".to_string(), hay_data::Column::Float(y.clone()));
        for col in 0..x.ncols() {
            columns.insert(
                format!("x{col}"),
                hay_data::Column::Float(x.column(col).to_owned()),
            );
        }
        let df = hay_data::DataFrame::from_columns(columns)
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok(Value::DataFrame(Arc::new(df)))
    }

    pub fn has_plugin(&self, namespace: &str) -> bool {
        self.plugins.contains_key(namespace)
    }

    /// Returns metadata for a registered plugin namespace.
    pub fn plugin_metadata(&self, namespace: &str) -> Option<hay_plugin_api::PluginMetadata> {
        self.plugins.get(namespace).map(|plugin| plugin.metadata())
    }

    pub fn load_plugins(&mut self) {
        let home = match std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            Some(h) => h,
            None => return,
        };
        let plugin_dir = std::path::Path::new(&home).join(".hay").join("plugins");
        if !plugin_dir.is_dir() {
            return;
        }

        let mut entries: Vec<_> = match std::fs::read_dir(&plugin_dir) {
            Ok(rd) => rd.filter_map(|e| e.ok()).collect(),
            Err(_) => return,
        };
        entries.sort_by_key(|e| e.file_name());

        for entry in entries {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("hay") {
                let name = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                if self.imported.contains(&name) {
                    continue;
                }
                if let Ok(src) = std::fs::read_to_string(&path) {
                    self.imported.insert(name);
                    let _ = crate::lang::run_source_with_path(&src, self, Some(&path));
                }
            }
        }
    }

    fn resolve_import(&self, name: &str) -> Result<String> {
        let has_ext = name.ends_with(".hay")
            || name.ends_with(".wasm")
            || name.ends_with(".so")
            || name.ends_with(".dll")
            || name.ends_with(".dylib");
        let candidates = if has_ext {
            vec![name.to_string()]
        } else {
            vec![
                format!("{name}.hay"),
                format!("{name}.wasm"),
                format!("{name}.so"),
                format!("{name}.dll"),
                format!("{name}.dylib"),
            ]
        };

        for cand in &candidates {
            if let Some(path) = self.resolve_import_candidate(cand) {
                return Ok(path);
            }
        }

        Err(HayashiError::Runtime(format!(
            "import: module '{}' not found (searched: ./, exe dir, ~/.hay/plugins/, ~/.hay/packages/, plugin_path, $HAYASHI_PATH)",
            name
        )))
    }

    fn resolve_import_candidate(&self, cand: &str) -> Option<String> {
        let is_native_or_wasm = cand.ends_with(".wasm")
            || cand.ends_with(".so")
            || cand.ends_with(".dll")
            || cand.ends_with(".dylib");

        // In release builds, restrict native/WASM plugins
        // to be loaded only from ~/.hay/packages/ or exe dir.
        let restrict_to_packages = is_native_or_wasm && !cfg!(debug_assertions);

        // 1. Current directory
        if !restrict_to_packages && std::path::Path::new(cand).exists() {
            return Some(cand.to_string());
        }

        // 2. Directory of the running executable (e.g. portable Windows installs)
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                let p = exe_dir.join(cand);
                if p.exists() {
                    return Some(p.to_string_lossy().to_string());
                }
                // Also check exe_dir/plugins/ and exe_dir/.hay/plugins/
                for sub in &["plugins", ".hay/plugins"] {
                    let p = exe_dir.join(sub).join(cand);
                    if p.exists() {
                        return Some(p.to_string_lossy().to_string());
                    }
                }
            }
        }

        // 3. ~/.hay/plugins/ (or %USERPROFILE%\.hay\plugins\ on Windows)
        if !restrict_to_packages {
            if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
            {
                let plugin_path = std::path::Path::new(&home)
                    .join(".hay")
                    .join("plugins")
                    .join(cand);
                if plugin_path.exists() {
                    return Some(plugin_path.to_string_lossy().to_string());
                }
            }
        }

        // 4. ~/.hay/packages/ (installed packages)
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            let pkg_path = std::path::Path::new(&home)
                .join(".hay")
                .join("packages")
                .join(cand);
            if pkg_path.exists() {
                return Some(pkg_path.to_string_lossy().to_string());
            }
        }

        // 5. User-declared plugin_paths
        if !restrict_to_packages {
            for dir in &self.plugin_paths {
                let p = std::path::Path::new(dir).join(cand);
                if p.exists() {
                    return Some(p.to_string_lossy().to_string());
                }
            }
        }

        // 6. HAYASHI_PATH env var (colon or semicolon separated)
        if !restrict_to_packages {
            if let Ok(paths) = std::env::var("HAYASHI_PATH") {
                let sep = if cfg!(windows) { ';' } else { ':' };
                for dir in paths.split(sep) {
                    let p = std::path::Path::new(dir).join(cand);
                    if p.exists() {
                        return Some(p.to_string_lossy().to_string());
                    }
                }
            }
        }

        None
    }

    pub fn get_rng(&mut self) -> Box<dyn rand::RngCore> {
        use rand::{RngCore, SeedableRng};
        let derived_seed = self.rng.next_u64();
        Box::new(rand::rngs::StdRng::seed_from_u64(derived_seed))
    }

    // ── Expression evaluation ───────────────────────────────────────────────

    pub(super) fn maybe_filter_df(
        &mut self,
        df: &Arc<DataFrame>,
        opts: &[Opt],
    ) -> Result<Arc<DataFrame>> {
        if let Some(if_opt) = opts.iter().find(|o| o.name == "if") {
            let mask = self.eval_col_expr(&if_opt.value, df)?;
            filter_df_by_mask(df, &mask)
        } else {
            Ok(df.clone())
        }
    }

    // ── Built-in functions ────────────────────────────────────────────────────

    pub(super) fn resolve_formula(&mut self, expr: &Expr) -> Result<Formula> {
        self.resolve_formula_with_policy(expr, FormulaInterceptPolicy::RequireIntercept)
    }

    pub(super) fn resolve_formula_allow_no_intercept(&mut self, expr: &Expr) -> Result<Formula> {
        self.resolve_formula_with_policy(expr, FormulaInterceptPolicy::AllowNoIntercept)
    }

    fn resolve_formula_with_policy(
        &mut self,
        expr: &Expr,
        policy: FormulaInterceptPolicy,
    ) -> Result<Formula> {
        let formula = match expr {
            Expr::Formula(f) => Ok(f.clone()),
            other => {
                let val = self.eval_expr(other)?;
                match val {
                    Value::Str(s) => parse_formula_text(&s),
                    _ => Err(HayashiError::Type(
                        "first argument must be a formula or string".into(),
                    )),
                }
            }
        }?;
        if matches!(policy, FormulaInterceptPolicy::RequireIntercept) && !formula.intercept {
            return Err(HayashiError::Runtime(
                "no-intercept formulas are not supported by this estimator".into(),
            ));
        }
        Ok(formula)
    }

    pub(super) fn stats_t_pvalue_two(t: f64, df: f64) -> f64 {
        t_pvalue_two(t, df)
    }

    pub(super) fn stats_chi2_pvalue(stat: f64, df: f64) -> f64 {
        chi2_pvalue(stat, df)
    }

    pub(super) fn stats_norm_cdf(x: f64) -> f64 {
        norm_cdf(x)
    }
    pub(super) fn stats_f_pvalue(stat: f64, df1: f64, df2: f64) -> f64 {
        f_pvalue(stat, df1, df2)
    }

    pub(super) fn stats_nan_last_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
        nan_last_cmp(a, b)
    }

    pub(super) fn set_panel_info(&mut self, df_name: &str, id_col: &str, time_col: &str) {
        self.panel_info.insert(
            df_name.to_string(),
            (id_col.to_string(), time_col.to_string()),
        );
    }

    pub(super) fn panel_id(&self, df_name: &str) -> Option<String> {
        self.panel_info
            .get(df_name)
            .map(|(id, _)| id.clone())
            .filter(|id| !id.is_empty())
    }

    pub(super) fn panel_time(&self, df_name: &str) -> Option<String> {
        self.panel_info
            .get(df_name)
            .map(|(_, time)| time.clone())
            .filter(|time| !time.is_empty())
    }

    pub(super) fn extract_formula_args(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        allow_no_intercept: bool,
    ) -> Result<(Formula, Arc<DataFrame>)> {
        let policy = if allow_no_intercept {
            FormulaInterceptPolicy::AllowNoIntercept
        } else {
            FormulaInterceptPolicy::RequireIntercept
        };
        self.extract_binary_args_filtered_with_policy(args, opts, policy)
    }

    fn extract_binary_args_filtered_with_policy(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        policy: FormulaInterceptPolicy,
    ) -> Result<(Formula, Arc<DataFrame>)> {
        if args.len() < 2 {
            return Err(HayashiError::Runtime(
                "estimator requires (formula, dataframe)".into(),
            ));
        }
        let formula_ast = self.resolve_formula_with_policy(&args[0], policy)?;
        let df_name = match &args[1] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a DataFrame variable".into(),
                ))
            }
        };
        let df_raw = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let df = self.maybe_filter_df(&df_raw, opts)?;
        Ok((formula_ast, df))
    }

    /// Extract formula and (optionally separate) low/high-frequency DataFrames for MIDAS.
    pub(super) fn extract_midas_args(
        &mut self,
        args: &[Expr],
        opts: &[Opt],
        opt_map: &HashMap<String, Value>,
    ) -> Result<(Formula, Arc<hay_data::DataFrame>, Arc<hay_data::DataFrame>)> {
        if args.is_empty() {
            return Err(HayashiError::Runtime(
                "midas: missing formula argument".into(),
            ));
        }
        let formula_ast = self.resolve_formula(&args[0])?;

        // Legacy: second positional argument is the only DataFrame.
        if let Some(y_df_name) = opt_map.get("y_df").and_then(|v| match v {
            Value::Str(s) => Some(s.clone()),
            _ => None,
        }) {
            let x_df_name = opt_map
                .get("x_df")
                .and_then(|v| match v {
                    Value::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .ok_or_else(|| {
                    HayashiError::Runtime(
                        "midas: x_df option required when y_df is provided".into(),
                    )
                })?;
            let y_df = match self.env.get(&y_df_name) {
                Some(Value::DataFrame(df)) => df.clone(),
                _ => return Err(self.rt_err(format!("'{y_df_name}' is not a DataFrame"))),
            };
            let x_df = match self.env.get(&x_df_name) {
                Some(Value::DataFrame(df)) => df.clone(),
                _ => return Err(self.rt_err(format!("'{x_df_name}' is not a DataFrame"))),
            };
            let y_df = self.maybe_filter_df(&y_df, opts)?;
            let x_df = self.maybe_filter_df(&x_df, opts)?;
            return Ok((formula_ast, y_df, x_df));
        }

        // Fall back to single DataFrame for the legacy interface.
        let df_name = match &args[1] {
            Expr::Var(name) => name.clone(),
            _ => {
                return Err(HayashiError::Type(
                    "second argument must be a DataFrame variable".into(),
                ))
            }
        };
        let df = match self.env.get(&df_name) {
            Some(Value::DataFrame(df)) => df.clone(),
            _ => return Err(self.rt_err(format!("'{df_name}' is not a DataFrame"))),
        };
        let df = self.maybe_filter_df(&df, opts)?;
        Ok((formula_ast, df.clone(), df))
    }

    // ── Formula materialization ─────────────────────────────────────────────

    /// Safe default for formula-based estimators. No-intercept support requires
    /// an explicit, audited call to `prepare_formula_allow_no_intercept()`.
    pub(super) fn prepare_formula(
        &mut self,
        formula: &Formula,
        df: &Arc<hay_data::DataFrame>,
    ) -> Result<(Arc<hay_data::DataFrame>, GFormula, Vec<String>)> {
        if !formula.intercept {
            return Err(HayashiError::Runtime(
                "no-intercept formulas are not supported by this estimator".into(),
            ));
        }
        self.prepare_formula_allow_no_intercept(formula, df)
    }

    /// Materialises formulas for estimator paths whose matrix, metadata, and
    /// post-estimation contracts have been audited for a missing intercept.
    pub(super) fn prepare_formula_allow_no_intercept(
        &mut self,
        formula: &Formula,
        df: &Arc<hay_data::DataFrame>,
    ) -> Result<(Arc<hay_data::DataFrame>, GFormula, Vec<String>)> {
        self.materialize_formula(formula, df)
    }

    /// Materializa os termos de uma fórmula em colunas concretas do DataFrame,
    /// retornando um DataFrame aumentado e uma `GFormula` com apenas nomes planos.
    ///
    /// Isso elimina a serialização `formula_to_string → GFormula::parse` que
    /// impedia `log(K):log(L)`, `I(x^2)`, etc. O Greeners recebe colunas já
    /// computadas; nunca precisa parsear strings como `"log(K)"`.
    ///
    /// # Nomes de exibição
    /// Retorna também um `Vec<String>` paralelo com os nomes legíveis
    /// (`"log(K)"`, `"I(experience^2)"`, …) para usar em `summary()` / `tidy()`.
    pub(super) fn materialize_formula(
        &mut self,
        formula: &Formula,
        df: &Arc<hay_data::DataFrame>,
    ) -> Result<(Arc<hay_data::DataFrame>, GFormula, Vec<String>)> {
        let mut augmented: hay_data::DataFrame = df.as_ref().clone();
        let mut col_names: Vec<String> = Vec::new();
        let mut display_names: Vec<String> = Vec::new();
        let mut counter: usize = 0;

        for term in &formula.rhs {
            let (col, display) = self.materialize_term(term, df, &mut augmented, &mut counter)?;
            col_names.push(col);
            display_names.push(display);
        }

        let g_formula = GFormula {
            dependent: formula.lhs.clone(),
            independents: col_names,
            intercept: formula.intercept,
        };

        Ok((Arc::new(augmented), g_formula, display_names))
    }

    /// Materializa um único `RhsTerm` em uma coluna do `augmented` DataFrame,
    /// retornando `(col_name, display_name)`.
    fn materialize_term(
        &mut self,
        term: &RhsTerm,
        original_df: &Arc<hay_data::DataFrame>,
        augmented: &mut hay_data::DataFrame,
        counter: &mut usize,
    ) -> Result<(String, String)> {
        match term {
            RhsTerm::Expr(e) => self.materialize_expr_term(e, original_df, augmented, counter),
            RhsTerm::Categorical(e) => {
                self.materialize_categorical_term(e, original_df, augmented, counter)
            }
            RhsTerm::Interaction(lhs, rhs) => {
                self.materialize_interaction_term(lhs, rhs, original_df, augmented, counter)
            }
        }
    }

    fn materialize_expr_term(
        &mut self,
        e: &Expr,
        original_df: &Arc<hay_data::DataFrame>,
        augmented: &mut hay_data::DataFrame,
        counter: &mut usize,
    ) -> Result<(String, String)> {
        // Variável simples que já existe no df — sem cópia
        if let Expr::Var(v) = e {
            return Ok((v.clone(), v.clone()));
        }

        // Qualquer outra expressão: avalia element-wise e insere como coluna
        let display = crate::lang::ast::expr_display(e);
        let col_name = format!("__term_{counter}");
        *counter += 1;
        let vals = self.eval_col_expr(e, original_df)?;
        augmented
            .insert(col_name.clone(), ndarray::Array1::from(vals))
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        Ok((col_name, display))
    }

    fn materialize_categorical_term(
        &mut self,
        e: &Expr,
        original_df: &Arc<hay_data::DataFrame>,
        augmented: &mut hay_data::DataFrame,
        counter: &mut usize,
    ) -> Result<(String, String)> {
        // C(Var(v)) simples — delega para o Greeners (ele já expande dummies)
        if let Expr::Var(v) = e {
            let col_name = format!("C({v})");
            let display = col_name.clone();
            return Ok((col_name, display));
        }

        // C(expr) composta: materializa a expr, depois envolve com C(...)
        let display = format!("C({})", crate::lang::ast::expr_display(e));
        let inner_col = format!("__cat_{counter}");
        *counter += 1;
        let vals = self.eval_col_expr(e, original_df)?;
        augmented
            .insert(inner_col.clone(), ndarray::Array1::from(vals))
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;
        let col_name = format!("C({inner_col})");
        Ok((col_name, display))
    }

    fn materialize_interaction_term(
        &mut self,
        lhs: &RhsTerm,
        rhs: &RhsTerm,
        original_df: &Arc<hay_data::DataFrame>,
        augmented: &mut hay_data::DataFrame,
        counter: &mut usize,
    ) -> Result<(String, String)> {
        let (lcol, ldisp) = self.materialize_term(lhs, original_df, augmented, counter)?;
        let (rcol, rdisp) = self.materialize_term(rhs, original_df, augmented, counter)?;

        let col_name = format!("__inter_{counter}");
        *counter += 1;
        let display = format!("{ldisp}:{rdisp}");

        // Produto element-wise das duas colunas já materializadas
        // Usa get_column (que funciona tanto para colunas originais quanto
        // para colunas inseridas via insert())
        let lvals = augmented
            .get_column(&lcol)
            .map(|c| c.to_float().to_vec())
            .map_err(|e| {
                HayashiError::Runtime(format!("interaction: left column '{lcol}': {e}"))
            })?;
        let rvals = augmented
            .get_column(&rcol)
            .map(|c| c.to_float().to_vec())
            .map_err(|e| {
                HayashiError::Runtime(format!("interaction: right column '{rcol}': {e}"))
            })?;

        let prod: Vec<f64> = lvals.iter().zip(rvals.iter()).map(|(a, b)| a * b).collect();
        augmented
            .insert(col_name.clone(), ndarray::Array1::from(prod))
            .map_err(|e| HayashiError::Runtime(e.to_string()))?;

        Ok((col_name, display))
    }

    // ── Object methods ──────────────────────────────────────────────────────

    // ── Element-wise expression evaluation over DataFrame columns ───────────

    // ── Statement execution ─────────────────────────────────────────────────
}

impl Interpreter {
    fn variable_for_value(&mut self, name: impl Into<String>, v: &Value) -> Variable {
        let name = name.into();
        let (value, type_name, child_count) = model_expansion::value_summary(v);
        let mut var = Variable {
            name,
            value,
            type_field: Some(type_name),
            variables_reference: 0,
            named_variables: None,
            indexed_variables: None,
        };
        if child_count > 0 {
            if let Some(ds) = self.debug_state.as_mut() {
                let reference = ds.next_var_ref;
                ds.next_var_ref += 1;
                ds.variable_refs.insert(reference, v.clone());
                var.variables_reference = reference;
                var.named_variables = Some(child_count as i64);
            }
        }
        var
    }

    fn variables_for_reference(&mut self, reference: i64) -> Vec<Variable> {
        if reference > 0 && reference < DAP_CHILD_REF_BASE {
            // Scope reference: encoded as frame_id * 2 + 1 (locals) or + 2 (globals).
            let frame_id = ((reference as usize).saturating_sub(1)) / 2;
            let is_global = reference % 2 == 0;
            let values = if is_global {
                self.env
                    .global_scope_names()
                    .iter()
                    .filter_map(|name| self.env.get(name).map(|v| (name.clone(), v.clone())))
                    .collect()
            } else {
                let start = if frame_id == 0 {
                    0
                } else {
                    self.call_stack
                        .get(frame_id - 1)
                        .map(|(_, _, d)| *d)
                        .unwrap_or(0)
                };
                let end = if frame_id == self.call_stack.len() {
                    self.env.scope_count()
                } else {
                    self.call_stack
                        .get(frame_id)
                        .map(|(_, _, d)| *d)
                        .unwrap_or(0)
                };
                self.env.values_in_range(start, end)
            };
            return values
                .iter()
                .map(|(name, v)| self.variable_for_value(name, v))
                .collect();
        }
        let v = self
            .debug_state
            .as_ref()
            .and_then(|ds| ds.variable_refs.get(&reference))
            .cloned();
        if let Some(v) = v {
            self.children_of_value(&v)
        } else {
            Vec::new()
        }
    }

    fn children_of_value(&mut self, v: &Value) -> Vec<Variable> {
        model_expansion::value_children(v)
            .into_iter()
            .map(|(name, value)| self.variable_for_value(name, &value))
            .collect()
    }
}
