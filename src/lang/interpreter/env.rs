use super::value::Value;
use crate::lang::error::{HayashiError, Result};
use std::collections::{HashMap, HashSet};

struct Scope {
    vars: HashMap<String, Value>,
    consts: HashSet<String>,
    using_namespaces: Vec<String>,
}

impl Scope {
    fn new() -> Self {
        Self {
            vars: HashMap::new(),
            consts: HashSet::new(),
            using_namespaces: Vec::new(),
        }
    }
}

pub struct Env {
    scopes: Vec<Scope>,
    pub(crate) quiet_mode: bool,
    quiet_stack: Vec<bool>,
}

impl Default for Env {
    fn default() -> Self {
        Self::new()
    }
}

impl Env {
    pub fn new() -> Self {
        Self {
            scopes: vec![Scope::new()],
            quiet_mode: false,
            quiet_stack: Vec::new(),
        }
    }

    /// Returns a mutable reference to the innermost active scope.
    ///
    /// # Panics
    /// Only if the interpreter is constructed without a global scope — which
    /// `Env::new()` guarantees never happens.  An unreachable panic here
    /// signals an internal invariant violation, not a user error.
    #[inline]
    fn current_scope_mut(&mut self) -> &mut Scope {
        self.scopes
            .last_mut()
            .expect("Env invariant violated: scope stack is empty")
    }

    pub fn push_scope(&mut self) {
        self.quiet_stack.push(self.quiet_mode);
        self.scopes.push(Scope::new());
    }

    pub fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
            self.quiet_mode = self.quiet_stack.pop().unwrap_or(false);
        }
    }

    pub fn quiet_mode(&self) -> bool {
        self.quiet_mode
    }

    pub fn set_quiet_mode(&mut self, mode: bool) {
        self.quiet_mode = mode;
    }

    pub fn declare(&mut self, name: &str, val: Value) -> Result<()> {
        for scope in self.scopes.iter().rev() {
            if scope.consts.contains(name) {
                return Err(HayashiError::Runtime(format!(
                    "cannot redeclare const '{name}'"
                )));
            }
        }
        self.current_scope_mut().vars.insert(name.to_string(), val);
        Ok(())
    }

    pub fn declare_const(&mut self, name: &str, val: Value) {
        let scope = self.current_scope_mut();
        scope.vars.insert(name.to_string(), val);
        scope.consts.insert(name.to_string());
    }

    pub fn set(&mut self, name: &str, val: Value) -> Result<()> {
        for scope in self.scopes.iter().rev() {
            if scope.consts.contains(name) {
                return Err(HayashiError::Runtime(format!(
                    "cannot reassign const '{name}'"
                )));
            }
        }
        for scope in self.scopes.iter_mut().rev() {
            if scope.vars.contains_key(name) {
                scope.vars.insert(name.to_string(), val);
                return Ok(());
            }
        }
        self.current_scope_mut().vars.insert(name.to_string(), val);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.vars.get(name) {
                return Some(v);
            }
        }
        None
    }

    pub fn all_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .scopes
            .iter()
            .flat_map(|s| s.vars.keys().cloned())
            .collect();
        names.sort();
        names.dedup();
        names
    }

    pub fn remove(&mut self, name: &str) {
        for scope in self.scopes.iter_mut().rev() {
            if scope.vars.remove(name).is_some() {
                scope.consts.remove(name);
                return;
            }
        }
    }

    pub fn var_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for scope in self.scopes.iter().rev() {
            for key in scope.vars.keys() {
                if !names.contains(key) {
                    names.push(key.clone());
                }
            }
        }
        names
    }

    pub fn scope_count(&self) -> usize {
        self.scopes.len()
    }

    /// Adds a namespace to the current lexical scope for unqualified calls.
    pub fn push_using_namespace(&mut self, namespace: &str) {
        let scope = self.current_scope_mut();
        if !scope.using_namespaces.iter().any(|ns| ns == namespace) {
            scope.using_namespaces.push(namespace.to_string());
        }
    }

    /// Active `using namespace` entries from outermost to innermost, deduplicated.
    pub fn using_namespaces(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for scope in &self.scopes {
            for ns in &scope.using_namespaces {
                if !out.contains(ns) {
                    out.push(ns.clone());
                }
            }
        }
        out
    }

    /// Returns the innermost value for each variable name across the half-open
    /// scope range `[start, end)`.
    pub fn values_in_range(&self, start: usize, end: usize) -> Vec<(String, Value)> {
        let end = end.min(self.scopes.len());
        if start >= end {
            return Vec::new();
        }
        let mut seen = HashMap::new();
        for scope in self.scopes[start..end].iter().rev() {
            for (name, value) in scope.vars.iter() {
                seen.entry(name.clone()).or_insert_with(|| value.clone());
            }
        }
        let mut result: Vec<(String, Value)> = seen.into_iter().collect();
        result.sort_by(|a, b| a.0.cmp(&b.0));
        result
    }

    pub fn current_scope_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .scopes
            .last()
            .map(|s| s.vars.keys().cloned().collect())
            .unwrap_or_default();
        names.sort();
        names
    }

    pub fn global_scope_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .scopes
            .first()
            .map(|s| s.vars.keys().cloned().collect())
            .unwrap_or_default();
        names.sort();
        names
    }
}
