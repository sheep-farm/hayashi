use chrono::NaiveDateTime;
use indexmap::IndexMap;
use ndarray::Array1;

/// Data type of a column
#[derive(Debug, Clone, PartialEq)]
pub enum DataType {
    Float,
    Categorical,
    Bool,
    Int,
    DateTime,
    String,
}

/// Categorical column with string levels and integer codes
#[derive(Debug, Clone)]
pub struct CategoricalColumn {
    /// Unique category levels (e.g. ["SP", "RJ", "MG"])
    pub levels: Vec<String>,
    /// Integer codes mapping to levels (e.g. [0, 1, 0, 2])
    pub codes: Vec<u32>,
    /// Reverse mapping: level name -> code
    level_to_code: IndexMap<String, u32>,
}

impl CategoricalColumn {
    /// Create a new categorical column from string values
    pub fn from_strings(values: Vec<String>) -> Self {
        let mut levels = Vec::new();
        let mut level_to_code = IndexMap::new();
        let mut codes = Vec::new();

        for value in values {
            let code = if let Some(&existing_code) = level_to_code.get(&value) {
                existing_code
            } else {
                let new_code = levels.len() as u32;
                levels.push(value.clone());
                level_to_code.insert(value.clone(), new_code);
                new_code
            };
            codes.push(code);
        }

        CategoricalColumn {
            levels,
            codes,
            level_to_code,
        }
    }

    /// Create from existing levels and codes (for internal use)
    pub fn from_codes(levels: Vec<String>, codes: Vec<u32>) -> Self {
        let level_to_code = levels
            .iter()
            .enumerate()
            .map(|(i, level)| (level.clone(), i as u32))
            .collect();

        CategoricalColumn {
            levels,
            codes,
            level_to_code,
        }
    }

    /// Get the number of rows
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// Get level name by code
    pub fn get_level(&self, code: u32) -> Option<&str> {
        self.levels.get(code as usize).map(|s| s.as_str())
    }

    /// Get code by level name
    pub fn get_code(&self, level: &str) -> Option<u32> {
        self.level_to_code.get(level).copied()
    }

    /// Get string value at index
    pub fn get_string(&self, index: usize) -> Option<&str> {
        self.codes.get(index).and_then(|&code| self.get_level(code))
    }

    /// Convert to string vector
    pub fn to_strings(&self) -> Vec<String> {
        self.codes
            .iter()
            .map(|&code| {
                self.get_level(code)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "NA".to_string())
            })
            .collect()
    }

    /// Convert to float codes (for numeric operations)
    pub fn to_float_codes(&self) -> Array1<f64> {
        Array1::from(self.codes.iter().map(|&c| c as f64).collect::<Vec<_>>())
    }

    /// Get number of unique levels
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// Get value counts
    pub fn value_counts(&self) -> IndexMap<String, usize> {
        let mut counts = IndexMap::new();
        for &code in &self.codes {
            if let Some(level) = self.get_level(code) {
                *counts.entry(level.to_string()).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Filter by indices
    pub fn filter_indices(&self, indices: &[usize]) -> Self {
        let codes = indices.iter().map(|&i| self.codes[i]).collect();
        CategoricalColumn::from_codes(self.levels.clone(), codes)
    }

    /// Create dummy variables (one-hot encoding)
    /// Returns HashMap of column_name -> `Array1<f64>`
    pub fn get_dummies(&self, prefix: &str, drop_first: bool) -> IndexMap<String, Array1<f64>> {
        let mut dummies = IndexMap::new();
        let start_idx = if drop_first { 1 } else { 0 };

        for (i, level) in self.levels.iter().enumerate().skip(start_idx) {
            let col_name = format!("{}_{}", prefix, level);
            let values: Vec<f64> = self
                .codes
                .iter()
                .map(|&code| if code == i as u32 { 1.0 } else { 0.0 })
                .collect();
            dummies.insert(col_name, Array1::from(values));
        }

        dummies
    }
}

/// Column enum supporting multiple data types
#[derive(Debug, Clone)]
pub enum Column {
    /// Numeric floating-point column
    Float(Array1<f64>),
    /// Categorical column with string levels
    Categorical(CategoricalColumn),
    /// Boolean column
    Bool(Array1<bool>),
    /// Integer column (signed 64-bit)
    Int(Array1<i64>),
    /// DateTime column (without timezone)
    DateTime(Array1<NaiveDateTime>),
    /// String column (free text, not categorical)
    String(Array1<String>),
}

impl Column {
    /// Get the data type of this column
    pub fn dtype(&self) -> DataType {
        match self {
            Column::Float(_) => DataType::Float,
            Column::Categorical(_) => DataType::Categorical,
            Column::Bool(_) => DataType::Bool,
            Column::Int(_) => DataType::Int,
            Column::DateTime(_) => DataType::DateTime,
            Column::String(_) => DataType::String,
        }
    }

    /// Get the number of elements in this column
    pub fn len(&self) -> usize {
        match self {
            Column::Float(arr) => arr.len(),
            Column::Categorical(cat) => cat.len(),
            Column::Bool(arr) => arr.len(),
            Column::Int(arr) => arr.len(),
            Column::DateTime(arr) => arr.len(),
            Column::String(arr) => arr.len(),
        }
    }

    /// Check if the column is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Try to get as float array
    pub fn as_float(&self) -> Option<&Array1<f64>> {
        match self {
            Column::Float(arr) => Some(arr),
            Column::Categorical(_) => None,
            Column::Bool(_) => None,
            Column::Int(_) => None,
            Column::DateTime(_) => None,
            Column::String(_) => None,
        }
    }

    /// Try to get as categorical
    pub fn as_categorical(&self) -> Option<&CategoricalColumn> {
        match self {
            Column::Float(_) => None,
            Column::Categorical(cat) => Some(cat),
            Column::Bool(_) => None,
            Column::Int(_) => None,
            Column::DateTime(_) => None,
            Column::String(_) => None,
        }
    }

    /// Try to get as bool array
    pub fn as_bool(&self) -> Option<&Array1<bool>> {
        match self {
            Column::Float(_) => None,
            Column::Categorical(_) => None,
            Column::Bool(arr) => Some(arr),
            Column::Int(_) => None,
            Column::DateTime(_) => None,
            Column::String(_) => None,
        }
    }

    /// Try to get as int array
    pub fn as_int(&self) -> Option<&Array1<i64>> {
        match self {
            Column::Float(_) => None,
            Column::Categorical(_) => None,
            Column::Bool(_) => None,
            Column::Int(arr) => Some(arr),
            Column::DateTime(_) => None,
            Column::String(_) => None,
        }
    }

    /// Try to get as datetime array
    pub fn as_datetime(&self) -> Option<&Array1<NaiveDateTime>> {
        match self {
            Column::Float(_) => None,
            Column::Categorical(_) => None,
            Column::Bool(_) => None,
            Column::Int(_) => None,
            Column::DateTime(arr) => Some(arr),
            Column::String(_) => None,
        }
    }

    /// Try to get as string array
    pub fn as_string(&self) -> Option<&Array1<String>> {
        match self {
            Column::Float(_) => None,
            Column::Categorical(_) => None,
            Column::Bool(_) => None,
            Column::Int(_) => None,
            Column::DateTime(_) => None,
            Column::String(arr) => Some(arr),
        }
    }

    /// Convert to float array (categorical -> codes as f64, bool -> 1.0/0.0, int -> f64, datetime -> timestamp, string -> NaN)
    pub fn to_float(&self) -> Array1<f64> {
        match self {
            Column::Float(arr) => arr.clone(),
            Column::Categorical(cat) => cat.to_float_codes(),
            Column::Bool(arr) => Array1::from(
                arr.iter()
                    .map(|&b| if b { 1.0 } else { 0.0 })
                    .collect::<Vec<_>>(),
            ),
            Column::Int(arr) => Array1::from(arr.iter().map(|&i| i as f64).collect::<Vec<_>>()),
            Column::DateTime(arr) => Array1::from(
                arr.iter()
                    .map(|dt| dt.and_utc().timestamp() as f64)
                    .collect::<Vec<_>>(),
            ),
            Column::String(arr) => Array1::from(vec![f64::NAN; arr.len()]),
        }
    }

    /// Filter by indices (for DataFrame operations)
    pub fn filter_indices(&self, indices: &[usize]) -> Self {
        match self {
            Column::Float(arr) => {
                let filtered: Vec<f64> = indices.iter().map(|&i| arr[i]).collect();
                Column::Float(Array1::from(filtered))
            }
            Column::Categorical(cat) => Column::Categorical(cat.filter_indices(indices)),
            Column::Bool(arr) => {
                let filtered: Vec<bool> = indices.iter().map(|&i| arr[i]).collect();
                Column::Bool(Array1::from(filtered))
            }
            Column::Int(arr) => {
                let filtered: Vec<i64> = indices.iter().map(|&i| arr[i]).collect();
                Column::Int(Array1::from(filtered))
            }
            Column::DateTime(arr) => {
                let filtered: Vec<NaiveDateTime> = indices.iter().map(|&i| arr[i]).collect();
                Column::DateTime(Array1::from(filtered))
            }
            Column::String(arr) => {
                let filtered: Vec<String> = indices.iter().map(|&i| arr[i].clone()).collect();
                Column::String(Array1::from(filtered))
            }
        }
    }

    /// Create from float array
    pub fn from_float(arr: Array1<f64>) -> Self {
        Column::Float(arr)
    }

    /// Create from string vector
    pub fn from_strings(values: Vec<String>) -> Self {
        Column::Categorical(CategoricalColumn::from_strings(values))
    }

    /// Create from bool array
    pub fn from_bool(arr: Array1<bool>) -> Self {
        Column::Bool(arr)
    }

    /// Create from int array
    pub fn from_int(arr: Array1<i64>) -> Self {
        Column::Int(arr)
    }

    /// Create from datetime array
    pub fn from_datetime(arr: Array1<NaiveDateTime>) -> Self {
        Column::DateTime(arr)
    }

    /// Create from string array (non-categorical free text)
    pub fn from_string_array(arr: Array1<String>) -> Self {
        Column::String(arr)
    }
}
