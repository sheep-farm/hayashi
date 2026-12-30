//! Stable plugin contract for Hayashi.
//!
//! This crate is intentionally independent of Greeners, Frenchrs and the
//! Hayashi interpreter. Plugins implement [`Plugin`] over neutral
//! [`PluginValue`] values (Arrow-backed tables/arrays, scalars, lists, dicts
//! and generic models). The host converts between these values and its
//! internal runtime types in a single adapter layer.
//!
//! The first-party econometrics/finance plugins should depend on this crate
//! (not on `hayashi-lang`) and are registered in-process by the host. Native
//! `.so` plugins remain supported at the outer boundary through a versioned
//! C ABI; `PLUGIN_API_VERSION` versions both contracts.

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

pub mod contracts;

/// Version of the plugin contract. Bump on any breaking change to
/// `Plugin`, `PluginValue`, `PluginTable` or `PluginModel`.
pub const PLUGIN_API_VERSION: u32 = 2;

/// Error returned by a plugin call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginError {
    message: String,
}

impl PluginError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for PluginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PluginError {}

impl From<String> for PluginError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for PluginError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

/// Identity and compatibility metadata for a plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginMetadata {
    pub name: String,
    pub version: String,
    pub api_version: u32,
    pub description: Option<String>,
}

/// A tabular value transported between the host and a plugin.
///
/// Columns are Arrow arrays with names; all columns must have the same length.
#[derive(Clone)]
pub struct PluginTable {
    pub columns: Vec<(String, ArrayRef)>,
}

impl fmt::Debug for PluginTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginTable")
            .field("num_rows", &self.num_rows())
            .field("column_names", &self.column_names())
            .finish()
    }
}

impl PluginTable {
    /// Builds a table, validating that all columns have equal length.
    pub fn try_new(columns: Vec<(String, ArrayRef)>) -> Result<Self, PluginError> {
        if let Some((_, first)) = columns.first() {
            let rows = first.len();
            if let Some((name, array)) = columns.iter().find(|(_, a)| a.len() != rows) {
                return Err(PluginError::new(format!(
                    "column '{name}' has {} rows, expected {rows}",
                    array.len()
                )));
            }
        }
        Ok(Self { columns })
    }

    /// Builds a table from named f64 columns.
    pub fn from_f64_columns<I, S>(columns: I) -> Result<Self, PluginError>
    where
        I: IntoIterator<Item = (S, Vec<f64>)>,
        S: Into<String>,
    {
        let cols = columns
            .into_iter()
            .map(|(name, values)| {
                (
                    name.into(),
                    Arc::new(Float64Array::from(values)) as ArrayRef,
                )
            })
            .collect();
        Self::try_new(cols)
    }

    /// Extracts numeric (f64/int) columns as named vectors.
    pub fn to_f64_columns(&self) -> Result<Vec<(String, Vec<f64>)>, PluginError> {
        let mut out = Vec::with_capacity(self.columns.len());
        for (name, array) in &self.columns {
            let values = if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                values.iter().map(|v| v.unwrap_or(f64::NAN)).collect()
            } else if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                values.iter().map(|v| v.unwrap_or(0) as f64).collect()
            } else {
                return Err(PluginError::new(format!(
                    "column '{name}' is not numeric (Arrow type {:?})",
                    array.data_type()
                )));
            };
            out.push((name.clone(), values));
        }
        Ok(out)
    }

    /// Builds a table from an Arrow record batch.
    pub fn from_record_batch(batch: &RecordBatch) -> Self {
        let columns = batch
            .schema()
            .fields()
            .iter()
            .zip(batch.columns().iter())
            .map(|(field, array)| (field.name().clone(), array.clone()))
            .collect();
        Self { columns }
    }

    /// Converts the table back to an Arrow record batch.
    pub fn to_record_batch(&self) -> Result<RecordBatch, PluginError> {
        let fields: Vec<Field> = self
            .columns
            .iter()
            .map(|(name, array)| Field::new(name, array.data_type().clone(), true))
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let arrays: Vec<ArrayRef> = self.columns.iter().map(|(_, a)| a.clone()).collect();
        RecordBatch::try_new(schema, arrays)
            .map_err(|error| PluginError::new(format!("invalid table: {error}")))
    }

    pub fn num_rows(&self) -> usize {
        self.columns.first().map(|(_, a)| a.len()).unwrap_or(0)
    }

    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    pub fn column_names(&self) -> Vec<&str> {
        self.columns.iter().map(|(name, _)| name.as_str()).collect()
    }

    pub fn column(&self, name: &str) -> Option<&ArrayRef> {
        self.columns
            .iter()
            .find(|(column_name, _)| column_name == name)
            .map(|(_, array)| array)
    }
}

/// A generic model result returned by a plugin.
///
/// The host maps this to its `ModelView`/generic model interface, so plugins
/// do not need to depend on Hayashi or Greeners result types. `fit` carries
/// scalar fit statistics; model-specific structured values can be placed in
/// `extras`.
#[derive(Clone, Debug, Default)]
pub struct PluginModel {
    pub type_name: String,
    pub summary: String,
    /// Optional full rendered display (e.g. a formatted regression table).
    /// When absent the host falls back to `summary`.
    pub display: Option<String>,
    pub terms: Vec<String>,
    pub estimates: Vec<f64>,
    pub std_errors: Vec<f64>,
    pub test_values: Vec<f64>,
    pub p_values: Vec<f64>,
    pub conf_lower: Option<Vec<f64>>,
    pub conf_upper: Option<Vec<f64>>,
    pub fit: BTreeMap<String, f64>,
    pub residuals: Option<Vec<f64>>,
    pub fitted_values: Option<Vec<f64>>,
    /// Design matrix (columns in coefficient/term order) for diagnostics and
    /// post-estimation that need X without re-reading the source DataFrame.
    pub design_matrix: Option<PluginTable>,
    pub extras: BTreeMap<String, PluginValue>,
}

impl PluginModel {
    pub fn new(type_name: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            summary: summary.into(),
            ..Self::default()
        }
    }

    pub fn with_coefficients(
        mut self,
        terms: Vec<String>,
        estimates: Vec<f64>,
        std_errors: Vec<f64>,
        test_values: Vec<f64>,
        p_values: Vec<f64>,
    ) -> Self {
        self.terms = terms;
        self.estimates = estimates;
        self.std_errors = std_errors;
        self.test_values = test_values;
        self.p_values = p_values;
        self
    }

    pub fn with_fit(mut self, key: impl Into<String>, value: f64) -> Self {
        self.fit.insert(key.into(), value);
        self
    }

    pub fn with_display(mut self, display: impl Into<String>) -> Self {
        self.display = Some(display.into());
        self
    }

    pub fn with_design_matrix(mut self, design_matrix: PluginTable) -> Self {
        self.design_matrix = Some(design_matrix);
        self
    }
}

/// Opaque plugin-owned object (handle).
///
/// The host stores the object and returns it unchanged to the plugin in later
/// calls; only the plugin knows how to downcast the payload. This is the
/// in-process escape hatch for domain structures that are not naturally
/// scalars, tables or models (meshes, sparse matrices, solver states, CAD
/// documents, ...). External C ABI/WASM plugins cannot exchange these values.
#[derive(Clone)]
pub struct PluginObject {
    type_name: String,
    inner: Arc<dyn Any + Send + Sync>,
}

impl PluginObject {
    pub fn new<T: Any + Send + Sync>(type_name: impl Into<String>, value: T) -> Self {
        Self {
            type_name: type_name.into(),
            inner: Arc::new(value),
        }
    }

    pub fn type_name(&self) -> &str {
        &self.type_name
    }

    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.inner.downcast_ref::<T>()
    }

    pub fn is<T: Any>(&self) -> bool {
        self.inner.is::<T>()
    }
}

impl std::fmt::Debug for PluginObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginObject")
            .field("type_name", &self.type_name)
            .finish()
    }
}

/// Neutral value exchanged with plugins.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum PluginValue {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    /// Homogeneous typed column/array (zero-copy Arrow array).
    Array(ArrayRef),
    /// Named table (zero-copy Arrow columns).
    Table(PluginTable),
    List(Vec<PluginValue>),
    Dict(BTreeMap<String, PluginValue>),
    /// Generic model result.
    Model(PluginModel),
    /// Opaque plugin-owned object.
    Object(PluginObject),
}

impl PluginValue {
    pub fn float_array(values: Vec<f64>) -> Self {
        Self::Array(Arc::new(Float64Array::from(values)) as ArrayRef)
    }

    pub fn int_array(values: Vec<i64>) -> Self {
        Self::Array(Arc::new(Int64Array::from(values)) as ArrayRef)
    }

    pub fn string_array(values: Vec<String>) -> Self {
        Self::Array(Arc::new(StringArray::from(values)) as ArrayRef)
    }

    pub fn dict(pairs: Vec<(&str, PluginValue)>) -> Self {
        Self::Dict(
            pairs
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        )
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(value) => Some(*value),
            Self::Int(value) => Some(*value as f64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(value) => Some(*value),
            Self::Float(value) if value.fract() == 0.0 => Some(*value as i64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_table(&self) -> Option<&PluginTable> {
        match self {
            Self::Table(table) => Some(table),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&ArrayRef> {
        match self {
            Self::Array(array) => Some(array),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[PluginValue]> {
        match self {
            Self::List(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_dict(&self) -> Option<&BTreeMap<String, PluginValue>> {
        match self {
            Self::Dict(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&PluginObject> {
        match self {
            Self::Object(object) => Some(object),
            _ => None,
        }
    }

    /// Extracts numeric values from a numeric array/list/scalar.
    pub fn to_f64_vec(&self) -> Result<Vec<f64>, PluginError> {
        match self {
            Self::Float(value) => Ok(vec![*value]),
            Self::Int(value) => Ok(vec![*value as f64]),
            Self::Array(array) => {
                if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                    return Ok(values.iter().map(|v| v.unwrap_or(f64::NAN)).collect());
                }
                if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
                    return Ok(values.iter().map(|v| v.unwrap_or(0) as f64).collect());
                }
                Err(PluginError::new(format!(
                    "expected numeric array, got Arrow type {:?}",
                    array.data_type()
                )))
            }
            Self::List(values) => values
                .iter()
                .map(|value| {
                    value
                        .as_f64()
                        .ok_or_else(|| PluginError::new("expected numeric list"))
                })
                .collect(),
            _ => Err(PluginError::new("expected numeric scalar, array, or list")),
        }
    }
}

/// A global Hayashi builtin backed by a plugin function.
///
/// The host may call `function` when the user invokes `name(...)` as a
/// top-level builtin. The plugin remains responsible for the function's
/// domain-specific argument convention; the host owns formula/table
/// adaptation for language-level syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PluginBuiltin {
    pub name: &'static str,
    pub function: &'static str,
}

/// Implemented by Hayashi plugins (first-party in-process or external).
///
/// In-process plugins are `Send` so hosts can move independent copies into
/// worker threads (e.g. `parallel for`). Implement [`Plugin::clone_box`] to
/// opt into worker cloning; plugins that manage shared external state can keep
/// the default `None`.
pub trait Plugin: Send {
    fn name(&self) -> &str;

    fn version(&self) -> &str {
        "0.0.0"
    }

    fn description(&self) -> Option<&str> {
        None
    }

    fn api_version(&self) -> u32 {
        PLUGIN_API_VERSION
    }

    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: self.name().to_string(),
            version: self.version().to_string(),
            api_version: self.api_version(),
            description: self.description().map(str::to_string),
        }
    }

    /// Global language builtins backed by this plugin.
    ///
    /// Defaults to none: a plugin is reachable only through its namespace
    /// unless it explicitly binds a builtin name.
    fn builtins(&self) -> &'static [PluginBuiltin] {
        &[]
    }

    /// Returns an independent copy for a worker thread, when supported.
    fn clone_box(&self) -> Option<Box<dyn Plugin>> {
        None
    }

    fn call(&mut self, func_name: &str, args: &[PluginValue]) -> Result<PluginValue, PluginError>;

    /// Options-aware call (named args such as `cov="HC1"` or `time="t"`).
    /// Plugins that do not use named options keep the default delegation to
    /// [`Plugin::call`].
    fn call_with_options(
        &mut self,
        func_name: &str,
        args: &[PluginValue],
        _options: &BTreeMap<String, PluginValue>,
    ) -> Result<PluginValue, PluginError> {
        self.call(func_name, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_roundtrip_and_validation() {
        let table =
            PluginTable::from_f64_columns(vec![("a", vec![1.0, 2.0]), ("b", vec![3.0, 4.0])])
                .unwrap();
        assert_eq!(table.num_rows(), 2);
        assert_eq!(table.num_columns(), 2);
        assert_eq!(table.column_names(), vec!["a", "b"]);
        let batch = table.to_record_batch().unwrap();
        let table2 = PluginTable::from_record_batch(&batch);
        assert_eq!(table2.num_rows(), 2);
        assert_eq!(table2.column_names(), vec!["a", "b"]);

        let bad = PluginTable::try_new(vec![
            (
                "a".into(),
                Arc::new(Float64Array::from(vec![1.0])) as ArrayRef,
            ),
            (
                "b".into(),
                Arc::new(Float64Array::from(vec![1.0, 2.0])) as ArrayRef,
            ),
        ]);
        assert!(bad.is_err());
    }

    #[test]
    fn value_helpers() {
        let value = PluginValue::float_array(vec![1.0, 2.5, 3.0]);
        assert_eq!(value.to_f64_vec().unwrap(), vec![1.0, 2.5, 3.0]);
        let dict = PluginValue::dict(vec![
            ("n", PluginValue::Int(2)),
            ("x", PluginValue::Float(1.5)),
        ]);
        assert_eq!(dict.as_dict().unwrap()["n"].as_i64(), Some(2));
        assert_eq!(dict.as_dict().unwrap()["x"].as_f64(), Some(1.5));
    }
}
